// Fused multi-component trilinear field-map sampler.
//
// Replaces the per-component scipy RegularGridInterpolator calls in
// FieldMap3D field sampling: ONE pass computes the cell indices and
// weights per particle and applies them to all M field components of a
// channel (scipy recomputes them per component, plus generic-ND
// overhead — measured ~800 ns/particle vs ~tens of ns here).
//
// BIT-IDENTITY CONTRACT (pinned by tests/elements/test_fieldmap_kernels.py):
// this kernel reproduces scipy 1.x RGI(method="linear", bounds_error=False,
// fill_value=0.0) BITWISE. That requires mirroring its arithmetic exactly:
//   * index: scipy's compiled find_indices uses RIGHT-side search
//     semantics — i = searchsorted_right(grid, v) - 1, clipped to
//     [0, n-2] (an exact interior node v == g[k] lands in cell k with
//     norm 0, NOT cell k-1 with norm 1; identical for finite fields but
//     it decides which neighbor multiplies the zero weight, which
//     matters when a map value is non-finite: 0*inf = NaN)
//   * norm distance: y = (v - g[i]) / (g[i+1] - g[i])
//   * corner order: itertools.product over (low, high) per axis
//     -> (x lo/hi outermost, z lo/hi innermost)
//   * weight product order: ((1 * wx) * wy) * wz
//   * accumulation: out = out + f * w in corner order, starting from 0
//   * out of bounds on ANY axis -> exactly 0.0, EXCEPT that a NaN in any
//     coordinate wins over out-of-bounds: scipy fills OOB first and then
//     overwrites rows with any-NaN coordinates with NaN
// The build disables FP contraction (-ffp-contract=off in CMakeLists) so
// the compiler cannot re-round f*w + out into an FMA.
//
// Threading: OpenMP over particles. Each particle's result is computed
// independently (no cross-particle reduction), so the output is bitwise
// identical for any thread count.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "helix_threads.h"

namespace py = pybind11;

namespace {

// scipy find_indices: right-side search, i in [0, n-2].
// std::upper_bound = first element GREATER than v == searchsorted right;
// an exact node v == g[k] therefore selects cell k (norm distance 0).
inline long cell_index(const double* g, long n, double v) {
    const double* it = std::upper_bound(g, g + n, v);
    long i = static_cast<long>(it - g) - 1;
    if (i < 0) i = 0;
    if (i > n - 2) i = n - 2;
    return i;
}

// One map: strictly ascending axes and M stacked C-contiguous components
// of shape (nx, ny, nz).
struct Map3 {
    const double* gx; const double* gy; const double* gz;
    std::int64_t nx, ny, nz;  // 64-bit: flat offsets below never overflow
    const double* f;          // (M, nx, ny, nz)
    std::int64_t M;
};

// The z part of one sample: NaN flag, out-of-box flag, cell and weights.
struct ZCell { bool nan; bool out; std::int64_t iz; double wz0, wz1; };

inline ZCell z_cell(const Map3& m, double zp) {
    ZCell c{std::isnan(zp), false, 0, 0.0, 0.0};
    if (c.nan) return c;
    if (zp < m.gz[0] || zp > m.gz[m.nz - 1]) { c.out = true; return c; }
    c.iz = cell_index(m.gz, static_cast<long>(m.nz), zp);
    const double yz = (zp - m.gz[c.iz]) / (m.gz[c.iz + 1] - m.gz[c.iz]);
    c.wz0 = 1.0 - yz;
    c.wz1 = yz;
    return c;
}

// Sample the M components of `m` at (xp, yp, z of `zc`) into out[0..M-1],
// with the arithmetic of scipy RGI(linear, bounds_error=False,
// fill_value=0) documented above.  NaN in any coordinate wins over out
// of the box.
inline void sample_xy(const Map3& m, const ZCell& zc, double xp, double yp,
                      double* out) {
    if (std::isnan(xp) || std::isnan(yp) || zc.nan) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        for (std::int64_t c = 0; c < m.M; ++c) out[c] = qnan;
        return;
    }
    if (xp < m.gx[0] || xp > m.gx[m.nx - 1] || yp < m.gy[0]
        || yp > m.gy[m.ny - 1] || zc.out) {
        for (std::int64_t c = 0; c < m.M; ++c) out[c] = 0.0;
        return;
    }
    const std::int64_t ix = cell_index(m.gx, static_cast<long>(m.nx), xp);
    const std::int64_t iy = cell_index(m.gy, static_cast<long>(m.ny), yp);
    const std::int64_t iz = zc.iz;
    const double yx = (xp - m.gx[ix]) / (m.gx[ix + 1] - m.gx[ix]);
    const double yy = (yp - m.gy[iy]) / (m.gy[iy + 1] - m.gy[iy]);

    // corner weights in scipy's product order (x outer .. z inner),
    // each built as ((1 * wx) * wy) * wz
    const double wx0 = 1.0 - yx, wx1 = yx;
    const double wy0 = 1.0 - yy, wy1 = yy;
    const double wz0 = zc.wz0, wz1 = zc.wz1;
    double w[8];
    w[0] = ((1.0 * wx0) * wy0) * wz0;
    w[1] = ((1.0 * wx0) * wy0) * wz1;
    w[2] = ((1.0 * wx0) * wy1) * wz0;
    w[3] = ((1.0 * wx0) * wy1) * wz1;
    w[4] = ((1.0 * wx1) * wy0) * wz0;
    w[5] = ((1.0 * wx1) * wy0) * wz1;
    w[6] = ((1.0 * wx1) * wy1) * wz0;
    w[7] = ((1.0 * wx1) * wy1) * wz1;

    const std::int64_t sz = m.nz, sy = m.ny * m.nz, sm = m.nx * m.ny * m.nz;
    for (std::int64_t c = 0; c < m.M; ++c) {
        const double* f = m.f + c * sm;
        // corner values in the same order
        const double f000 = f[ix * sy + iy * sz + iz];
        const double f001 = f[ix * sy + iy * sz + iz + 1];
        const double f010 = f[ix * sy + (iy + 1) * sz + iz];
        const double f011 = f[ix * sy + (iy + 1) * sz + iz + 1];
        const double f100 = f[(ix + 1) * sy + iy * sz + iz];
        const double f101 = f[(ix + 1) * sy + iy * sz + iz + 1];
        const double f110 = f[(ix + 1) * sy + (iy + 1) * sz + iz];
        const double f111 = f[(ix + 1) * sy + (iy + 1) * sz + iz + 1];
        // accumulate in scipy's corner order starting from 0
        double v = 0.0;
        v = v + f000 * w[0];
        v = v + f001 * w[1];
        v = v + f010 * w[2];
        v = v + f011 * w[3];
        v = v + f100 * w[4];
        v = v + f101 * w[5];
        v = v + f110 * w[6];
        v = v + f111 * w[7];
        out[c] = v;
    }
}

// One full sample at (xp, yp, zp).
inline void sample_point(const Map3& m, double xp, double yp, double zp,
                         double* out) {
    sample_xy(m, z_cell(m, zp), xp, yp, out);
}

}  // namespace

// xs, ys, zs           : (N,) particle coordinates (same units as axes)
// gx, gy, gz           : (nx,), (ny,), (nz,) strictly ascending axes
// fields               : (M, nx, ny, nz) C-contiguous stacked components
// returns              : (M, N) sampled values (0.0 outside the box)
py::array_t<double> interp3_multi(
    py::array_t<double, py::array::c_style | py::array::forcecast> xs,
    py::array_t<double, py::array::c_style | py::array::forcecast> ys,
    py::array_t<double, py::array::c_style | py::array::forcecast> zs,
    py::array_t<double, py::array::c_style | py::array::forcecast> gx,
    py::array_t<double, py::array::c_style | py::array::forcecast> gy,
    py::array_t<double, py::array::c_style | py::array::forcecast> gz,
    py::array_t<double, py::array::c_style | py::array::forcecast> fields)
{
    auto x = xs.unchecked<1>();
    auto y = ys.unchecked<1>();
    auto z = zs.unchecked<1>();
    auto ax = gx.unchecked<1>();
    auto ay = gy.unchecked<1>();
    auto az = gz.unchecked<1>();
    auto f = fields.unchecked<4>();

    const long N = x.shape(0);
    const long M = f.shape(0);
    if (y.shape(0) != N || z.shape(0) != N)
        throw std::invalid_argument("xs, ys and zs must have the same length");
    const long nx = ax.shape(0), ny = ay.shape(0), nz = az.shape(0);
    if (f.shape(1) != nx || f.shape(2) != ny || f.shape(3) != nz)
        throw std::invalid_argument("fields shape does not match axes");
    if (nx < 2 || ny < 2 || nz < 2)
        throw std::invalid_argument("each axis needs >= 2 points");

    py::array_t<double> out({M, N});
    auto o = out.mutable_unchecked<2>();
    const Map3 map{ax.data(0), ay.data(0), az.data(0), nx, ny, nz,
                   f.data(0, 0, 0, 0), M};

    py::gil_scoped_release release;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(helix::num_threads())
#endif
    for (long p = 0; p < N; ++p) {
        double v[64];
        double* dst = (M <= 64) ? v : nullptr;
        if (dst == nullptr) {
            // more components than the stack buffer: sample one at a time
            for (long c = 0; c < M; ++c) {
                const Map3 one{map.gx, map.gy, map.gz, nx, ny, nz,
                               map.f + c * nx * ny * nz, 1};
                double vc;
                sample_point(one, x(p), y(p), z(p), &vc);
                o(c, p) = vc;
            }
            continue;
        }
        sample_point(map, x(p), y(p), z(p), dst);
        for (long c = 0; c < M; ++c) o(c, p) = dst[c];
    }
    return out;
}

// ---------------------------------------------------------------------------
// One kick-then-drift step of FieldMap3D._track_kd for the particles in
// `idx`, in place.  BIT-IDENTICAL to the numpy path: the same expressions
// in the same order, each particle on its own (no cross-particle sums);
// identical for every non-NaN value (a NaN stays NaN, but which operand's
// NaN payload or sign survives a NaN*NaN product is up to the compiler):
//   fields   F = sample(channel map at x, y, z_pos)   (0 for absent comps)
//            s = (F * amp) * phasor                    (phasor 1: static)
//            E += s (electric channels) / B += s (magnetic), from 0
//   energy   dW = (charge * Ez) * ds_m;  W = W + (dW - dW_ref)
//   damping  d = 1 / (1 + dW / damp_denom);  x' = x' * d;  y' = y' * d
//   slip     phi = phi + slip * W               (W after the energy kick)
//   kick     x' = x' + charge * (fE*Ex + fB*(y'0*1e-3*Bz - By)) * 1e3
//            y' = y' + charge * (fE*Ey + fB*(Bx - x'0*1e-3*Bz)) * 1e3
//                                       (x'0, y'0: angles before the step)
//            turn (a static magnetic map): t = 0.5 * (charge * (fB*Bz)),
//            c = (1 - t*t) / (1 + t*t), s = (2*t) / (1 + t*t),
//            x' = (c*x' + s*y') + charge * (fE*Ex - fB*By) * 1e3,
//            y' = (-s*x' + c*y') + charge * (fE*Ey + fB*Bx) * 1e3
//                                       (x', y' after the damping)
//   turn and exact: exact_kick below for the energy, the damping and the kick
//   drift    x = x + x' * ds_m;  y = y + y' * ds_m
// The phasors (cos / sin of each particle's phase) come in from numpy, so
// no transcendental function is evaluated here.  Built without FP
// contraction (-ffp-contract=off / MSVC /fp:precise), like interp3_multi.
//
// particles : (N, 6) float64 C-contiguous, writeable -- updated in place
// idx       : (n,) int64 strictly increasing indices of the particles
// channels  : list of (gx, gy, gz, fields (M,nx,ny,nz), slots (3,) int64
//             -- the row of Fx, Fy, Fz in `fields` or -1 --, amp,
//             is_electric, phasor (n,) float64 or None for static)
// Each particle's own beta, gamma (linac_gen.core.momentum.beta_gamma_at's arithmetic, then the numpy step's
// expressions, in the same order): the damping denominator and the two kick factors of a particle of kinetic
// energy w_ref + off.  A particle at or below zero kinetic energy takes w_ref's.
static inline void own_factors(double w_ref, double off, double mass, double ds_m, double c_light,
                               double& denom, double& fE, double& fB) {
    double g1 = (w_ref + off) / mass;
    if (!(g1 > 0.0)) g1 = w_ref / mass;
    const double gam = 1.0 + g1;
    const double bg = std::sqrt(g1 * (gam + 1.0));
    const double bet = bg / gam;
    denom = ((bet * bet) * gam) * mass;
    fE = ds_m / (((gam * bet) * bet) * mass);
    fB = (ds_m * c_light) / ((gam * bet) * mass);
}

// gamma and (beta gamma)^2 of a particle of kinetic energy w_ref + off, at or below zero w_ref's (field_map._gamma_bg2)
static inline void gamma_bg2(double w_ref, double off, double mass, double& gam, double& bg2) {
    double g1 = (w_ref + off) / mass;
    if (!(g1 > 0.0)) g1 = w_ref / mass;
    gam = 1.0 + g1;
    bg2 = g1 * (gam + 1.0);
}

// The kick of one slice of a map with a static magnetic field, from the whole Lorentz force: field_map.exact_kick, the
// same expressions in the same order, on the slopes p[1], p[3] (mrad) and the energy offset p[5] (MeV).
//   axial_kick     the energy grows by dW, p_x and p_y stay, p_z^2 takes up the change of p^2
//   static_b_step  u = p_x / p, v = p_y / p turn by theta * w (w = p / p_z), then u loses gy and v gains gx (written as
//                  differences, so that a compiler cannot turn the sign of a NaN and the bits stay numpy's); p_z / p =
//                  sqrt(1 - u^2 - v^2) is kept at 1e-3 or more (field_map._PZ2_MIN)
//   electric_kick  the transverse electric field leaves p_z alone and does work: a hyperbolic turn of the total energy
//                  and the momentum along the field
// Returns 1 for a particle turned to 90 degrees or back, or stopped (its slope is at the limit, field_map._TURNED_BACK;
// the caller records it as lost), else 0.
static inline long exact_kick(double* p, double charge, double ds_m, double mass, double c_light,
                              double w_start, double dW_ref, double Ex, double Ey, double Ez,
                              double Bx, double By, double Bz) {
    const double w_end = w_start + dW_ref;
    const double dW = (charge * Ez) * ds_m;
    if (dW != 0.0) {                                                        // axial_kick
        const double a = p[1] * 1e-3, b = p[3] * 1e-3;
        const double t = a * a + b * b;
        if (t < 0.999e6) {
            double gam, bg2;
            gamma_bg2(w_start, p[5], mass, gam, bg2);
            const double e = dW / mass;
            const double q = 1.0 + ((e * (2.0 * gam + e)) * (1.0 + t)) / bg2;
            if (q < 1e-6 || gam + e <= 1.0) {                               // stopped
                p[1] = 1e6;
                p[3] = 0.0;
                p[5] = p[5] + (0.0 - dW_ref);
                return 1;
            }
            const double f = 1.0 / std::sqrt(q);
            p[1] = p[1] * f;
            p[3] = p[3] * f;
        }
    }
    p[5] = p[5] + (dW - dW_ref);
    {                                                                       // static_b_step
        double d0, e0, fb;
        own_factors(w_end, p[5], mass, ds_m, c_light, d0, e0, fb);
        const double theta = charge * (fb * Bz), gx = charge * (fb * Bx), gy = charge * (fb * By);
        const double a = p[1] * 1e-3, b = p[3] * 1e-3;
        const double w = std::sqrt((1.0 + a * a) + b * b);
        const double u = a / w, v = b / w;
        const double t = 0.5 * (theta * w);
        const double tt = t * t;
        const double den = 1.0 + tt;
        const double c = (1.0 - tt) / den;
        const double s = (2.0 * t) / den;
        const double u1 = (c * u + s * v) - gy;
        const double v1 = (c * v - s * u) + gx;
        double q = (1.0 - u1 * u1) - v1 * v1;
        if (q < 1e-6) q = 1e-6;             // a NaN stays one, as in np.maximum
        const double r = std::sqrt(q);
        p[1] = (u1 / r) * 1e3;
        p[3] = (v1 / r) * 1e3;
    }
    const double ex = (charge * Ex) * ds_m, ey = (charge * Ey) * ds_m;
    if (ex != 0.0 || ey != 0.0) {                                           // electric_kick
        const double a = p[1] * 1e-3, b = p[3] * 1e-3;
        const double t = a * a + b * b;
        if (t < 0.999e6) {
            double gam, bg2;
            gamma_bg2(w_end, p[5], mass, gam, bg2);
            const double pz = std::sqrt(bg2 / (1.0 + t));
            double kx = ex / (mass * pz), ky = ey / (mass * pz);
            double h = kx * kx + ky * ky;
            const double f = (1.0 + h / 60.0) / (1.0 + h / 10.0);           // 2 tanh(k dz / 2) / (k dz)
            kx = kx * f;
            ky = ky * f;
            const double g = a * kx + b * ky;
            h = kx * kx + ky * ky;
            const double den = 1.0 - 0.25 * h;
            if (den <= 0.0) {
                p[1] = 1e6;
                p[3] = 0.0;
            } else {
                const double s = (0.5 * g + gam / pz) / den;
                p[1] = p[1] + (kx * s) * 1e3;
                p[3] = p[3] + (ky * s) * 1e3;
                p[5] = p[5] + mass * ((pz * g + (0.5 * h) * gam) / den);
            }
        }
    }
    return (p[1] * p[1] + p[3] * p[3]) * 1e-6 >= 0.999e6 ? 1 : 0;
}

// Returns the number of particles a static magnetic map turned back (exact), else 0.
long kd_step(py::array particles, py::array idx_in,
             double z_pos, py::list channels,
             double charge, double ds_m, double dW_ref,
             bool do_damp, double damp_denom,
             bool do_slip, double slip,
             bool do_kick, double factor_E, double factor_B,
             bool turn, bool each, double mass, double w_ref, double c_light, bool exact)
{
    if (particles.ndim() != 2 || particles.shape(1) != 6
        || !py::isinstance<py::array_t<double>>(particles)
        || !(particles.flags() & py::array::c_style)
        || !particles.writeable())
        throw std::invalid_argument(
            "particles must be a writeable C-contiguous float64 (N, 6) array");
    double* P = static_cast<double*>(particles.mutable_data());
    const long N = static_cast<long>(particles.shape(0));
    // indices: int64, 1-D, strictly increasing (so each particle once --
    // the threads write disjoint rows)
    if (!py::isinstance<py::array_t<std::int64_t>>(idx_in)
        || idx_in.ndim() != 1)
        throw std::invalid_argument("idx must be a 1-D int64 array");
    auto idx = py::array_t<std::int64_t, py::array::c_style>::ensure(idx_in);
    auto ix = idx.unchecked<1>();
    const long n = static_cast<long>(ix.shape(0));

    struct Chan {
        Map3 map; ZCell zc; long slot[3]; double amp; bool electric;
        const double* phasor;          // nullptr: static (phasor 1)
    };
    std::vector<Chan> chans;
    std::vector<py::object> keep;      // holds converted arrays alive
    for (auto item : channels) {
        py::tuple t = py::reinterpret_borrow<py::tuple>(item);
        if (t.size() != 8)
            throw std::invalid_argument("channel tuple needs 8 entries");
        using arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
        arr gx = arr::ensure(t[0]), gy = arr::ensure(t[1]),
            gz = arr::ensure(t[2]), fl = arr::ensure(t[3]);
        auto sl = py::array_t<int64_t, py::array::c_style
                              | py::array::forcecast>::ensure(t[4]);
        if (!gx || !gy || !gz || !fl || !sl || gx.ndim() != 1
            || gy.ndim() != 1 || gz.ndim() != 1 || fl.ndim() != 4
            || sl.ndim() != 1 || sl.shape(0) != 3)
            throw std::invalid_argument("malformed channel arrays");
        const long nx = gx.shape(0), ny = gy.shape(0), nz = gz.shape(0);
        const long M = fl.shape(0);
        if (fl.shape(1) != nx || fl.shape(2) != ny || fl.shape(3) != nz
            || nx < 2 || ny < 2 || nz < 2 || M < 1 || M > 3)
            throw std::invalid_argument("fields shape does not match axes");
        Chan c;
        c.map = Map3{gx.data(), gy.data(), gz.data(), nx, ny, nz,
                     fl.data(), M};
        c.zc = z_cell(c.map, z_pos);   // every particle sits at z_pos
        for (const auto* g : {&gx, &gy, &gz}) {
            const double* d = g->data();
            for (py::ssize_t k = 1; k < g->shape(0); ++k)
                if (!(d[k] > d[k - 1]))
                    throw std::invalid_argument(
                        "map axes must be strictly ascending");
        }
        for (int a = 0; a < 3; ++a) {
            c.slot[a] = static_cast<long>(sl.at(a));
            if (c.slot[a] < -1 || c.slot[a] >= M)
                throw std::invalid_argument("component slot out of range");
        }
        c.amp = t[5].cast<double>();
        c.electric = t[6].cast<bool>();
        c.phasor = nullptr;
        if (!t[7].is_none()) {
            arr ph = arr::ensure(t[7]);
            if (!ph || ph.ndim() != 1 || ph.shape(0) != n)
                throw std::invalid_argument("phasor must have shape (n,)");
            c.phasor = ph.data();
            keep.push_back(ph);
        }
        keep.push_back(gx); keep.push_back(gy); keep.push_back(gz);
        keep.push_back(fl);
        chans.push_back(c);
    }
    for (long k = 0; k < n; ++k) {
        if (ix(k) < 0 || ix(k) >= N)
            throw std::invalid_argument("particle index out of range");
        if (k > 0 && ix(k) <= ix(k - 1))
            throw std::invalid_argument(
                "particle indices must be strictly increasing");
    }

    long turned = 0;       // an atomic count, not an OpenMP reduction: that costs every call 60 us, more than twelve probes
    py::gil_scoped_release release;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(helix::num_threads())
#endif
    for (long k = 0; k < n; ++k) {
        double* p = P + 6 * ix(k);
        const double x = p[0], y = p[2];
        const double xp_rad = p[1] * 1e-3;
        const double yp_rad = p[3] * 1e-3;
        double Ex = 0.0, Ey = 0.0, Ez = 0.0;
        double Bx = 0.0, By = 0.0, Bz = 0.0;
        for (const Chan& c : chans) {
            double v[3];
            sample_xy(c.map, c.zc, x, y, v);
            const double Fx = c.slot[0] >= 0 ? v[c.slot[0]] : 0.0;
            const double Fy = c.slot[1] >= 0 ? v[c.slot[1]] : 0.0;
            const double Fz = c.slot[2] >= 0 ? v[c.slot[2]] : 0.0;
            const double ph = c.phasor ? c.phasor[k] : 1.0;
            const double sx = (Fx * c.amp) * ph;
            const double sy = (Fy * c.amp) * ph;
            const double sz = (Fz * c.amp) * ph;
            if (c.electric) { Ex = Ex + sx; Ey = Ey + sy; Ez = Ez + sz; }
            else            { Bx = Bx + sx; By = By + sy; Bz = Bz + sz; }
        }
        if (turn && exact) {                // w_ref: the reference at the step's start
            if (exact_kick(p, charge, ds_m, mass, c_light, w_ref, dW_ref, Ex, Ey, Ez, Bx, By, Bz)) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                ++turned;
            }
            p[0] = p[0] + p[1] * ds_m;
            p[2] = p[2] + p[3] * ds_m;
            continue;
        }
        const double dW = (charge * Ez) * ds_m;
        // each particle's own beta, gamma at the step's start (its offset before the energy kick), where the
        // 3-D step takes the reference's
        double denom = damp_denom, fE = factor_E, fB = factor_B;
        if (each) own_factors(w_ref, p[5], mass, ds_m, c_light, denom, fE, fB);
        p[5] = p[5] + (dW - dW_ref);
        if (do_damp) {
            const double d = 1.0 / (1.0 + dW / denom);
            p[1] = p[1] * d;
            p[3] = p[3] * d;
        }
        if (do_slip) p[4] = p[4] + slip * p[5];
        if (do_kick) {
            if (turn) {
                // static magnetic map: the B_z turn as an exact (Cayley,
                // Boris) rotation of the post-damping angles, then the E and
                // B_perp kicks -- field_map.bz_turn and the numpy step, the
                // same expressions in the same order
                const double t = 0.5 * (charge * (fB * Bz));
                const double tt = t * t;
                const double den = 1.0 + tt;
                const double c = (1.0 - tt) / den;
                const double s = (2.0 * t) / den;
                const double ax = charge * (fE * Ex - fB * By);
                const double ay = charge * (fE * Ey + fB * Bx);
                const double xq = p[1], yq = p[3];
                p[1] = (c * xq + s * yq) + ax * 1e3;
                p[3] = (-s * xq + c * yq) + ay * 1e3;
            } else {
                const double dxp = charge * (fE * Ex
                                             + fB * (yp_rad * Bz - By));
                const double dyp = charge * (fE * Ey
                                             + fB * (Bx - xp_rad * Bz));
                p[1] = p[1] + dxp * 1e3;
                p[3] = p[3] + dyp * 1e3;
            }
        }
        p[0] = p[0] + p[1] * ds_m;
        p[2] = p[2] + p[3] * ds_m;
    }
    return turned;
}

// The particle part of one FieldMap.track_rk4 slice for maps whose every
// channel is 1-D on-axis (geometry 1), bit for bit -- the numpy code's
// arithmetic, not kd_step's, which differs in three places: the scaling is
// (scale * phasor) * F, the damping factor's denominator comes from the
// caller (ref.beta ** 2 * ref.gamma * mass, computed in Python), and the
// Lorentz kick reads x' and y' AFTER the damping.  Per channel (in the
// caller's order): (scale, electric, phasor or None, Fz on axis, dFz/dz on
// axis), an electric one beside a static magnetic field (exact) also the
// factor of r^2 in Fz (FieldMap._ez_r2); the paraxial field is Fr = (-0.5 * r) * dFz/dz, decomposed as
// Fr * (x / safe_r) with safe_r = r if r > 1e-12 else 1, and set to +0.0
// where r < 1e-12 (numpy's two comparisons, kept apart).  r = hypot(x, y)
// comes from numpy (rs), as do the phasors; the accumulators start at +0.0
// and add term by term, as numpy's in-place sums do.  Each particle is
// independent (disjoint rows), so the result does not depend on the thread
// count; every thread computes in the caller's floating-point environment.
// The team grows as the square root of the particle count (helix::team_for).
// Returns the number of particles a static magnetic map turned back (exact).
long fm1d_step(py::array particles, py::array idx_in, py::array rs_in,
               py::list channels, double charge, double ds_m, double dW_ref,
               bool do_damp, double damp_denom, bool do_slip, double slip,
               bool do_kick, double factor_E, double factor_B,
               double team_particles, bool turn, bool each, double mass,
               double w_ref, double c_light, double w_damp, bool exact) {
    if (particles.ndim() != 2 || particles.shape(1) != 6
        || !py::isinstance<py::array_t<double>>(particles)
        || !(particles.flags() & py::array::c_style)
        || !particles.writeable())
        throw std::invalid_argument(
            "particles must be a writeable C-contiguous float64 (N, 6) array");
    double* P = static_cast<double*>(particles.mutable_data());
    const long N = static_cast<long>(particles.shape(0));
    if (!py::isinstance<py::array_t<std::int64_t>>(idx_in)
        || idx_in.ndim() != 1)
        throw std::invalid_argument("idx must be a 1-D int64 array");
    auto idx = py::array_t<std::int64_t, py::array::c_style>::ensure(idx_in);
    auto ix = idx.unchecked<1>();
    const long n = static_cast<long>(ix.shape(0));
    using arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
    arr rs_arr = arr::ensure(rs_in);
    if (!rs_arr || rs_arr.ndim() != 1 || rs_arr.shape(0) != n)
        throw std::invalid_argument("rs must have shape (n,)");
    const double* rs = rs_arr.data();

    struct Chan1 {
        double scale; bool electric; const double* phasor; double fz, dfz;
        bool r2; double fz2;
    };
    std::vector<Chan1> chans;
    std::vector<py::object> keep;      // holds converted arrays alive
    for (auto item : channels) {
        if (!py::isinstance<py::tuple>(item))
            throw std::invalid_argument("each channel must be a tuple");
        py::tuple t = py::reinterpret_borrow<py::tuple>(item);
        if (t.size() != 5 && t.size() != 6)
            throw std::invalid_argument("channel tuple needs 5 or 6 entries");
        Chan1 c;
        c.scale = t[0].cast<double>();
        c.electric = t[1].cast<bool>();
        c.phasor = nullptr;
        if (!t[2].is_none()) {
            arr ph = arr::ensure(t[2]);
            if (!ph || ph.ndim() != 1 || ph.shape(0) != n)
                throw std::invalid_argument("phasor must have shape (n,)");
            c.phasor = ph.data();
            keep.push_back(ph);
        }
        c.fz = t[3].cast<double>();
        c.dfz = t[4].cast<double>();
        c.r2 = t.size() == 6;
        c.fz2 = c.r2 ? t[5].cast<double>() : 0.0;
        chans.push_back(c);
    }
    for (long k = 0; k < n; ++k) {
        if (ix(k) < 0 || ix(k) >= N)
            throw std::invalid_argument("particle index out of range");
        if (k > 0 && ix(k) <= ix(k - 1))
            throw std::invalid_argument(
                "particle indices must be strictly increasing");
    }

    const helix::FpEnv fpenv;           // the caller's, for every thread
    // about sqrt(n / team_particles) threads (helix::team_for; with the
    // default 1500 the best teams measured on a 14-core Mac: 1 at 2k
    // particles, 4 at 5k-20k, 8 at 50k-200k); a few particles -- the
    // envelope's twelve probes -- on this thread
    const int team = helix::team_for(static_cast<double>(n), team_particles);
    long turned = 0;
    py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel num_threads(team) if(team > 1)
#endif
    {
    const helix::FpEnv::Use use_fpenv(fpenv);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (long k = 0; k < n; ++k) {
        double* p = P + 6 * ix(k);
        const double x = p[0], y = p[2], r = rs[k];
        double Ex = 0.0, Ey = 0.0, Ez = 0.0;
        double Bx = 0.0, By = 0.0, Bz = 0.0;
        for (const Chan1& c : chans) {
            const double Fr = (-0.5 * r) * c.dfz;
            const double safe_r = r > 1e-12 ? r : 1.0;
            double Fx = Fr * (x / safe_r);
            double Fy = Fr * (y / safe_r);
            if (r < 1e-12) { Fx = 0.0; Fy = 0.0; }
            const double Fz = c.r2 ? c.fz + c.fz2 * (r * r) : c.fz;
            const double sp = c.scale * (c.phasor ? c.phasor[k] : 1.0);
            if (c.electric) {
                Ex = Ex + sp * Fx; Ey = Ey + sp * Fy; Ez = Ez + sp * Fz;
            } else {
                Bx = Bx + sp * Fx; By = By + sp * Fy; Bz = Bz + sp * Fz;
            }
        }
        if (turn && exact) {
            if (exact_kick(p, charge, ds_m, mass, c_light, w_damp, dW_ref, Ex, Ey, Ez, Bx, By, Bz)) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                ++turned;
            }
            p[0] = p[0] + p[1] * ds_m;
            p[2] = p[2] + p[3] * ds_m;
            continue;
        }
        const double dW = (charge * Ez) * ds_m;
        // each particle's own beta, gamma: in the damping at the step's start (w_damp + its offset before the
        // energy kick), in the kick at the step's end (w_ref + its offset after), as the numpy step
        double denom = damp_denom, fE = factor_E, fB = factor_B;
        if (each) { double e0, b0; own_factors(w_damp, p[5], mass, ds_m, c_light, denom, e0, b0); }
        p[5] = p[5] + (dW - dW_ref);
        if (each) { double d1; own_factors(w_ref, p[5], mass, ds_m, c_light, d1, fE, fB); }
        if (do_damp) {
            const double d = 1.0 / (1.0 + dW / denom);
            p[1] = p[1] * d;
            p[3] = p[3] * d;
        }
        if (do_slip) p[4] = p[4] + slip * p[5];
        if (do_kick) {
            if (turn) {
                // static magnetic map: the B_z turn as an exact (Cayley,
                // Boris) rotation of the post-damping angles, then the E and
                // B_perp kicks -- field_map.bz_turn and the numpy step, the
                // same expressions in the same order
                const double t = 0.5 * (charge * (fB * Bz));
                const double tt = t * t;
                const double den = 1.0 + tt;
                const double c = (1.0 - tt) / den;
                const double s = (2.0 * t) / den;
                const double ax = charge * (fE * Ex - fB * By);
                const double ay = charge * (fE * Ey + fB * Bx);
                const double xq = p[1], yq = p[3];
                p[1] = (c * xq + s * yq) + ax * 1e3;
                p[3] = (-s * xq + c * yq) + ay * 1e3;
            } else {
                const double xp_rad = p[1] * 1e-3;     // after the damping
                const double yp_rad = p[3] * 1e-3;
                const double dxp = charge * (fE * Ex
                                             + fB * (yp_rad * Bz - By));
                const double dyp = charge * (fE * Ey
                                             + fB * (Bx - xp_rad * Bz));
                p[1] = p[1] + dxp * 1e3;
                p[3] = p[3] + dyp * 1e3;
            }
        }
        p[0] = p[0] + p[1] * ds_m;
        p[2] = p[2] + p[3] * ds_m;
    }
    }
    return turned;
}

// ---------------------------------------------------------------------------
// Curved field-map clusters (TraceWin SUPERPOSE_MAP_OUT): RK4 steps in the
// path length s of a precomputed reference trajectory, in the planes
// orthogonal to it -- the compiled twin of curved_rk4_numpy
// (linac_gen/elements/curved_field_map.py), BIT FOR BIT: the same
// expressions in the same order, sqrt and division only, no FP contraction,
// each particle on its own (OpenMP over particles; any thread count gives
// the same bits).  Exact equations for a static magnetic field, with
// r = r0 + x e1 + y e2, h = 1 - k1 x - k2 y, u = u1 e1 + u2 e2 + ut t:
//   dx/ds = (h/ut) u1, dy/ds = (h/ut) u2,
//   du1/ds = (h/ut) kq (u x B).e1 - k1 ut,  du2/ds = (h/ut) kq (u x B).e2 - k2 ut,
//   dphi/ds = c_phi ((h/ut) / beta - 1 / beta_ref)          (W unchanged).
//
// particles : (N, 6) float64 C-contiguous, writeable -- every row is pushed
// frames    : (2 n + 1, 14) stage frames at s0, s0 + ds/2, ..., s0 + n ds:
//             r0 (3), t (3), e1 (3), e2 (3), k1, k2   (mm, 1/mm)
// packs     : list of (gx, gy, gz, fields (M,nx,ny,nz), slots (3,) int64,
//             amp, R (3,3) map -> cluster axes, o (3,) map origin, zstart):
//             B += R (amp F(R^T (r - o) + zstart e_z)), summed in list order
// kq        : (N,) charge / (B rho) [1/(T mm)];  inv_beta : (N,) 1 / beta
// ---------------------------------------------------------------------------
namespace {

struct CPack { Map3 map; long slot[3]; double amp; double R[9]; double o[3];
               double zstart; };

inline void cluster_field_pt(const std::vector<CPack>& packs, double rx,
                             double ry, double rz, double& Bx, double& By,
                             double& Bz) {
    Bx = 0.0; By = 0.0; Bz = 0.0;
    for (const CPack& p : packs) {
        const double* R = p.R;
        const double dx = rx - p.o[0];
        const double dy = ry - p.o[1];
        const double dz = rz - p.o[2];
        const double xm = (R[0] * dx + R[3] * dy) + R[6] * dz;
        const double ym = (R[1] * dx + R[4] * dy) + R[7] * dz;
        const double zm = ((R[2] * dx + R[5] * dy) + R[8] * dz) + p.zstart;
        double v[3];
        sample_point(p.map, xm, ym, zm, v);
        double fx = p.slot[0] >= 0 ? v[p.slot[0]] : 0.0;
        double fy = p.slot[1] >= 0 ? v[p.slot[1]] : 0.0;
        double fz = p.slot[2] >= 0 ? v[p.slot[2]] : 0.0;
        fx = fx * p.amp;
        fy = fy * p.amp;
        fz = fz * p.amp;
        Bx = Bx + ((R[0] * fx + R[1] * fy) + R[2] * fz);
        By = By + ((R[3] * fx + R[4] * fy) + R[5] * fz);
        Bz = Bz + ((R[6] * fx + R[7] * fy) + R[8] * fz);
    }
}

inline void curved_deriv(const double* f, double x, double y, double u1,
                         double u2, const std::vector<CPack>& packs,
                         double kq, double inv_beta, double inv_beta_ref,
                         double c_phi, double* out) {
    const double r0x = f[0], r0y = f[1], r0z = f[2];
    const double tx = f[3], ty = f[4], tz = f[5];
    const double e1x = f[6], e1y = f[7], e1z = f[8];
    const double e2x = f[9], e2y = f[10], e2z = f[11];
    const double k1 = f[12], k2 = f[13];
    const double h = (1.0 - k1 * x) - k2 * y;
    const double ut = std::sqrt((1.0 - u1 * u1) - u2 * u2);
    const double rx = (r0x + x * e1x) + y * e2x;
    const double ry = (r0y + x * e1y) + y * e2y;
    const double rz = (r0z + x * e1z) + y * e2z;
    double bx, by, bz;
    cluster_field_pt(packs, rx, ry, rz, bx, by, bz);
    const double ux = (u1 * e1x + u2 * e2x) + ut * tx;
    const double uy = (u1 * e1y + u2 * e2y) + ut * ty;
    const double uz = (u1 * e1z + u2 * e2z) + ut * tz;
    const double cx = uy * bz - uz * by;
    const double cy = uz * bx - ux * bz;
    const double cz = ux * by - uy * bx;
    const double fe1 = (cx * e1x + cy * e1y) + cz * e1z;
    const double fe2 = (cx * e2x + cy * e2y) + cz * e2z;
    const double g = h / ut;
    out[0] = g * u1;
    out[1] = g * u2;
    out[2] = g * (kq * fe1) - k1 * ut;
    out[3] = g * (kq * fe2) - k2 * ut;
    out[4] = c_phi * (g * inv_beta - inv_beta_ref);
}

}  // namespace

void curved_rk4_steps(py::array particles, py::array frames_in, double ds,
                      long n_steps, py::list packs_in, py::array kq_in,
                      py::array inv_beta_in, double inv_beta_ref,
                      double c_phi) {
    if (particles.ndim() != 2 || particles.shape(1) != 6
        || !py::isinstance<py::array_t<double>>(particles)
        || !(particles.flags() & py::array::c_style)
        || !particles.writeable())
        throw std::invalid_argument(
            "particles must be a writeable C-contiguous float64 (N, 6) array");
    double* P = static_cast<double*>(particles.mutable_data());
    const long N = static_cast<long>(particles.shape(0));
    using arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
    arr fr = arr::ensure(frames_in);
    if (n_steps < 1 || !fr || fr.ndim() != 2 || fr.shape(1) != 14
        || fr.shape(0) != 2 * n_steps + 1)
        throw std::invalid_argument("frames must have shape (2 n_steps + 1, 14)");
    const double* F = fr.data();
    arr kq_a = arr::ensure(kq_in), ib_a = arr::ensure(inv_beta_in);
    if (!kq_a || !ib_a || kq_a.ndim() != 1 || ib_a.ndim() != 1
        || kq_a.shape(0) != N || ib_a.shape(0) != N)
        throw std::invalid_argument("kq and inv_beta must have shape (N,)");
    const double* KQ = kq_a.data();
    const double* IB = ib_a.data();

    std::vector<CPack> packs;
    std::vector<py::object> keep;      // holds converted arrays alive
    for (auto item : packs_in) {
        py::tuple t = py::reinterpret_borrow<py::tuple>(item);
        if (t.size() != 9)
            throw std::invalid_argument("pack tuple needs 9 entries");
        arr gx = arr::ensure(t[0]), gy = arr::ensure(t[1]),
            gz = arr::ensure(t[2]), fl = arr::ensure(t[3]);
        auto sl = py::array_t<int64_t, py::array::c_style
                              | py::array::forcecast>::ensure(t[4]);
        arr Rm = arr::ensure(t[6]), om = arr::ensure(t[7]);
        if (!gx || !gy || !gz || !fl || !sl || !Rm || !om || gx.ndim() != 1
            || gy.ndim() != 1 || gz.ndim() != 1 || fl.ndim() != 4
            || sl.ndim() != 1 || sl.shape(0) != 3 || Rm.ndim() != 2
            || Rm.shape(0) != 3 || Rm.shape(1) != 3 || om.ndim() != 1
            || om.shape(0) != 3)
            throw std::invalid_argument("malformed pack arrays");
        const long nx = gx.shape(0), ny = gy.shape(0), nz = gz.shape(0);
        const long M = fl.shape(0);
        if (fl.shape(1) != nx || fl.shape(2) != ny || fl.shape(3) != nz
            || nx < 2 || ny < 2 || nz < 2 || M < 1 || M > 3)
            throw std::invalid_argument("fields shape does not match axes");
        for (const auto* g : {&gx, &gy, &gz}) {
            const double* d = g->data();
            for (py::ssize_t k = 1; k < g->shape(0); ++k)
                if (!(d[k] > d[k - 1]))
                    throw std::invalid_argument(
                        "map axes must be strictly ascending");
        }
        CPack c;
        c.map = Map3{gx.data(), gy.data(), gz.data(), nx, ny, nz,
                     fl.data(), M};
        for (int a = 0; a < 3; ++a) {
            c.slot[a] = static_cast<long>(sl.at(a));
            if (c.slot[a] < -1 || c.slot[a] >= M)
                throw std::invalid_argument("component slot out of range");
        }
        c.amp = t[5].cast<double>();
        for (int a = 0; a < 9; ++a) c.R[a] = Rm.data()[a];
        for (int a = 0; a < 3; ++a) c.o[a] = om.data()[a];
        c.zstart = t[8].cast<double>();
        keep.push_back(gx); keep.push_back(gy); keep.push_back(gz);
        keep.push_back(fl); keep.push_back(Rm); keep.push_back(om);
        packs.push_back(c);
    }

    const helix::FpEnv fpenv;           // the caller's, for every thread
    py::gil_scoped_release release;

#ifdef _OPENMP
#pragma omp parallel num_threads(helix::num_threads())
#endif
    {
    const helix::FpEnv::Use use_fpenv(fpenv);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (long k = 0; k < N; ++k) {
        double* p = P + 6 * k;
        const double kq = KQ[k], ib = IB[k];
        const double xp = p[1] * 1e-3;
        const double yp = p[3] * 1e-3;
        const double inv = 1.0 / std::sqrt((1.0 + xp * xp) + yp * yp);
        double x = p[0], y = p[2], u1 = xp * inv, u2 = yp * inv, phi = p[4];
        const double half = 0.5 * ds;
        const double sixth = ds / 6.0;
        for (long s = 0; s < n_steps; ++s) {
            const double* fa = F + (2 * s) * 14;
            const double* fm = F + (2 * s + 1) * 14;
            const double* fb = F + (2 * s + 2) * 14;
            double a[5], b[5], c[5], d[5];
            curved_deriv(fa, x, y, u1, u2, packs, kq, ib, inv_beta_ref,
                         c_phi, a);
            curved_deriv(fm, x + half * a[0], y + half * a[1],
                         u1 + half * a[2], u2 + half * a[3], packs, kq, ib,
                         inv_beta_ref, c_phi, b);
            curved_deriv(fm, x + half * b[0], y + half * b[1],
                         u1 + half * b[2], u2 + half * b[3], packs, kq, ib,
                         inv_beta_ref, c_phi, c);
            curved_deriv(fb, x + ds * c[0], y + ds * c[1], u1 + ds * c[2],
                         u2 + ds * c[3], packs, kq, ib, inv_beta_ref, c_phi,
                         d);
            x = x + sixth * (((a[0] + 2.0 * b[0]) + 2.0 * c[0]) + d[0]);
            y = y + sixth * (((a[1] + 2.0 * b[1]) + 2.0 * c[1]) + d[1]);
            u1 = u1 + sixth * (((a[2] + 2.0 * b[2]) + 2.0 * c[2]) + d[2]);
            u2 = u2 + sixth * (((a[3] + 2.0 * b[3]) + 2.0 * c[3]) + d[3]);
            phi = phi + sixth * (((a[4] + 2.0 * b[4]) + 2.0 * c[4]) + d[4]);
        }
        const double ut = std::sqrt((1.0 - u1 * u1) - u2 * u2);
        p[0] = x;
        p[1] = (u1 / ut) * 1e3;
        p[2] = y;
        p[3] = (u2 / ut) * 1e3;
        p[4] = phi;
    }
    }
}

PYBIND11_MODULE(_fieldmap_kernels, m) {
    m.doc() = "Fused trilinear field-map sampling (bitwise-mirrors scipy "
              "RGI linear with fill_value=0) and the fused KD step";
    m.def("interp3_multi", &interp3_multi,
          py::arg("xs"), py::arg("ys"), py::arg("zs"),
          py::arg("gx"), py::arg("gy"), py::arg("gz"), py::arg("fields"));
    m.def("kd_step", &kd_step,
          py::arg("particles"), py::arg("idx"), py::arg("z_pos"),
          py::arg("channels"), py::arg("charge"), py::arg("ds_m"),
          py::arg("dW_ref"), py::arg("do_damp"), py::arg("damp_denom"),
          py::arg("do_slip"), py::arg("slip"), py::arg("do_kick"),
          py::arg("factor_E"), py::arg("factor_B"), py::arg("turn") = false,
          py::arg("each") = false, py::arg("mass") = 0.0, py::arg("w_ref") = 0.0,
          py::arg("c_light") = 0.0, py::arg("exact") = false);
    m.def("fm1d_step", &fm1d_step,
          py::arg("particles"), py::arg("idx"), py::arg("rs"),
          py::arg("channels"), py::arg("charge"), py::arg("ds_m"),
          py::arg("dW_ref"), py::arg("do_damp"), py::arg("damp_denom"),
          py::arg("do_slip"), py::arg("slip"), py::arg("do_kick"),
          py::arg("factor_E"), py::arg("factor_B"),
          py::arg("team_particles") = 1500.0, py::arg("turn") = false,
          py::arg("each") = false, py::arg("mass") = 0.0, py::arg("w_ref") = 0.0,
          py::arg("c_light") = 0.0, py::arg("w_damp") = 0.0, py::arg("exact") = false);
    m.def("curved_rk4_steps", &curved_rk4_steps,
          py::arg("particles"), py::arg("frames"), py::arg("ds"),
          py::arg("n_steps"), py::arg("packs"), py::arg("kq"),
          py::arg("inv_beta"), py::arg("inv_beta_ref"), py::arg("c_phi"));
    // kd_step / fm1d_step take turn= (the exact B_z turn of static magnetic
    // maps, field_map.bz_turn); a module built before it has no such flag
    m.attr("bz_turn") = true;
    // kd_step / fm1d_step take each= (each particle's own beta, gamma: linac_gen.core.momentum)
    m.attr("each_momentum") = true;
    // fm1d_step takes w_damp= (the 1-D step damps at the step's start)
    m.attr("each_momentum_damp_start") = true;
    // kd_step / fm1d_step take exact= (the whole Lorentz force in maps with a static magnetic field,
    // field_map.exact_kick) and return the number of particles turned back or stopped
    m.attr("exact_kick") = true;
    m.def("set_num_threads", &helix::set_num_threads, py::arg("n"),
          "Threads for this module's OpenMP loops (0 = the OpenMP default)");
    m.def("get_num_threads", &helix::num_threads,
          "Threads this module's OpenMP loops use");
    m.def("_team_size", &helix::team_size,
          "Team a parallel region gets from the calling thread (tests)");
#ifdef _OPENMP
    m.attr("_openmp_enabled") = true;
#else
    m.attr("_openmp_enabled") = false;
#endif
}
