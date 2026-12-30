// The particles of a group of superposed field maps through one slice, with
// the numbers a network gives for it (linac_gen.surrogates.groups).
//
// Per slice the network's answer is kept as a short series over the
// particle's energy (w = its energy against the training's, over the trained
// range: 1, w, w^2) and, where an RF field acts, its phase (1, cos, sin,
// cos^2, cos sin): nb = 3 or 15 rows of 62 numbers.  Each particle sums the
// series for its own energy and phase, and moves by
//   0-5    what a particle on the axis gets: x, x', y, y', phase, energy
//   6-29   the 6 x 4 derivatives by x, x', y, y' at the slice's start
//   30-56  the kicks x', y' and the energy beyond that away from the axis,
//          9 terms each (x, y, x2, xy, y2, x3, x2y, xy2, y3), at the
//          particle's place in the middle of the slice
//   57-61  the turn of the slopes by the longitudinal magnetic field away
//          from the axis (x, y, x2, xy, y2)
// and by its own time of flight (linac_gen.core.momentum.phase_slip_deg, the
// same formula in the same order).  Units mm, mrad, deg, MeV.
//
// exact: the slopes are taken as p_x / p and p_y / p inside the slice (the
// equation of motion of a map with a static magnetic field at any slope,
// field_map.exact_kick), with the longer way and the larger turn of a
// particle that moves at an angle.
//
// A particle outside the trained range -- further from the axis than r_max,
// |w| above w_max, the cosine of its phase below cos_min -- or not a number,
// or turned nearly across the axis, is left as it is and marked in
// `outside`: the caller takes it through the field maps.
//
// linac_gen.surrogates.groups._push_numpy is the same loop in numpy, bit for
// bit (tests/surrogates/test_groups_kernel.py): the cosines and sines come
// in from numpy, and the build disables FP contraction.  Each particle is
// computed on its own, so the thread count does not change a result.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "helix_threads.h"

namespace py = pybind11;

namespace {

constexpr int N_OUT = 62;
constexpr double Q_MIN = 1e-2;      // (p_z / p)^2 at the slice's end: groups.Q_MIN

inline double poly3(const double* g, double x, double y) {
    return ((((g[5] * x + g[6] * y) + g[2]) * x + (g[7] * y + g[3]) * y) + g[0]) * x
           + ((g[8] * y + g[4]) * y + g[1]) * y;
}

long slice_push(py::array particles, py::array lost_in, py::array coef_in,
                py::object cos_in, py::object sin_in, double w_range,
                double w_max, double dw_ref, double ref_phase, double ref_energy,
                double length, double w0, double wavelength, double mass,
                bool exact, double r_max, double cos_min, py::array outside_in,
                double team_particles) {
    using arr = py::array_t<double, py::array::c_style>;
    if (particles.ndim() != 2 || particles.shape(1) != 6
        || !py::isinstance<py::array_t<double>>(particles)
        || !(particles.flags() & py::array::c_style) || !particles.writeable())
        throw std::invalid_argument(
            "particles must be a writeable C-contiguous float64 (N, 6) array");
    const long n = static_cast<long>(particles.shape(0));
    if (!py::isinstance<py::array_t<bool>>(lost_in) || lost_in.ndim() != 1
        || lost_in.shape(0) != n || !(lost_in.flags() & py::array::c_style))
        throw std::invalid_argument("lost must be a bool array of shape (N,)");
    if (!py::isinstance<py::array_t<bool>>(outside_in) || outside_in.ndim() != 1
        || outside_in.shape(0) != n || !(outside_in.flags() & py::array::c_style)
        || !outside_in.writeable())
        throw std::invalid_argument(
            "outside must be a writeable bool array of shape (N,)");
    if (!py::isinstance<py::array_t<double>>(coef_in) || coef_in.ndim() != 2
        || coef_in.shape(1) != N_OUT || !(coef_in.flags() & py::array::c_style))
        throw std::invalid_argument("coef must be a C-contiguous float64 (nb, 62) array");
    const bool rf = !cos_in.is_none();
    const int nb = static_cast<int>(coef_in.shape(0));
    if (nb != (rf ? 15 : 3))
        throw std::invalid_argument("coef needs 3 rows, or 15 where an RF field acts");
    arr cos_a, sin_a;
    const double* co = nullptr;
    const double* si = nullptr;
    if (rf) {
        cos_a = py::cast<arr>(cos_in);
        sin_a = py::cast<arr>(sin_in);
        if (cos_a.ndim() != 1 || cos_a.shape(0) != n || sin_a.ndim() != 1
            || sin_a.shape(0) != n)
            throw std::invalid_argument("the cosines and sines need shape (N,)");
        co = cos_a.data();
        si = sin_a.data();
    }
    double* P = static_cast<double*>(particles.mutable_data());
    const bool* gone = static_cast<const bool*>(lost_in.data());
    bool* out = static_cast<bool*>(outside_in.mutable_data());
    const double* C = static_cast<const double*>(coef_in.data());

    const double pc0_2 = w0 * (w0 + 2.0 * mass);
    const double inv_b0 = (w0 + mass) / std::sqrt(pc0_2);
    const double h = 0.5e-3 * length;
    const double r2 = r_max * r_max;
    const double to_deg = 360.0 / wavelength;

    long count = 0;             // (added up atomically: an OpenMP reduction costs every call 60 us)
    py::gil_scoped_release release;
    const helix::FpEnv env;
#ifdef _OPENMP
    const int team = helix::team_for(static_cast<double>(n), team_particles);
    #pragma omp parallel num_threads(team)
#endif
    {
        const helix::FpEnv::Use use(env);
        double G[N_OUT];
        long mine = 0;
#ifdef _OPENMP
        #pragma omp for schedule(static) nowait
#endif
        for (long i = 0; i < n; ++i) {
            if (gone[i]) { out[i] = false; continue; }
            double* p = P + 6 * i;
            double x = p[0], y = p[2];
            const double xp = p[1], yp = p[3], dphi = p[4], dw = p[5];
            const double w = (dw_ref + dw) / w_range;
            if (!(x * x + y * y <= r2) || !(std::fabs(w) <= w_max)
                || (rf && !(co[i] >= cos_min))) {
                out[i] = true;
                ++mine;
                continue;
            }
            double B[15];
            B[0] = 1.0; B[1] = w; B[2] = w * w;
            if (rf) {
                const double c = co[i], s = si[i];
                const double t[4] = {c, s, c * c, c * s};
                for (int k = 0; k < 4; ++k) {
                    B[3 + 3 * k] = t[k];
                    B[4 + 3 * k] = t[k] * w;
                    B[5 + 3 * k] = t[k] * B[2];
                }
            }
            for (int j = 0; j < N_OUT; ++j) G[j] = B[0] * C[j];
            for (int b = 1; b < nb; ++b) {
                const double v = B[b];
                const double* c = C + N_OUT * b;
                for (int j = 0; j < N_OUT; ++j) G[j] = G[j] + v * c[j];
            }
            double u = xp, v = yp, wi = 1.0;
            if (exact) {
                const double a = xp * 1e-3, b = yp * 1e-3;
                wi = std::sqrt((1.0 + a * a) + b * b);
                u = xp / wi;
                v = yp / wi;
                x = x + h * ((wi - 1.0) * u);
                y = y + h * ((wi - 1.0) * v);
            }
            double Q[6];
            for (int k = 0; k < 6; ++k) {
                const double* g = G + 6 + 4 * k;
                Q[k] = (((G[k] + g[0] * x) + g[1] * u) + g[2] * y) + g[3] * v;
            }
            const double xm = x + h * u, ym = y + h * v;
            double n1 = poly3(G + 30, xm, ym);
            double n3 = poly3(G + 39, xm, ym);
            const double n5 = poly3(G + 48, xm, ym);
            double turn = ((G[59] * xm + G[60] * ym) + G[57]) * xm
                          + (G[61] * ym + G[58]) * ym;
            if (exact) turn = turn * wi + (0.5 * (G[13] - G[19])) * (wi - 1.0);
            n1 = n1 + (turn * 0.5) * (v + Q[3]);
            n3 = n3 - (turn * 0.5) * (u + Q[1]);
            Q[1] = Q[1] + n1;
            Q[3] = Q[3] + n3;
            Q[5] = Q[5] + n5;
            Q[0] = Q[0] + h * n1;
            Q[2] = Q[2] + h * n3;
            if (exact) {
                const double a = Q[1] * 1e-3, b = Q[3] * 1e-3;
                const double q = (1.0 - a * a) - b * b;
                if (!(q > Q_MIN)) {
                    out[i] = true;
                    ++mine;
                    continue;
                }
                const double wo = 1.0 / std::sqrt(q);
                Q[0] = Q[0] + h * ((wo - 1.0) * Q[1]);
                Q[2] = Q[2] + h * ((wo - 1.0) * Q[3]);
                Q[1] = Q[1] * wo;
                Q[3] = Q[3] * wo;
            }
            // the time of flight: the slice's length at the particle's own speed, along its own way
            const double a = 0.5 * (((xp * xp + yp * yp) + Q[1] * Q[1]) + Q[3] * Q[3]) * 1e-6;
            const double dW = dw_ref + dw;
            const double W = w0 + dW;
            const double pc_2 = W * (W + 2.0 * mass);
            const double inv_b = (W + mass) / std::sqrt(pc_2);
            const double d_inv_b = -(mass * mass) * dW * (W + w0 + 2.0 * mass)
                                   / (pc_2 * pc0_2 * (inv_b + inv_b0));
            const double way = length * d_inv_b
                               + (length * (a / (std::sqrt(1.0 + a) + 1.0))) * inv_b;
            p[0] = Q[0];
            p[1] = Q[1];
            p[2] = Q[2];
            p[3] = Q[3];
            p[4] = (dphi - ref_phase) + (Q[4] + to_deg * way);
            p[5] = (dw - ref_energy) + Q[5];
            out[i] = false;
        }
#ifdef _OPENMP
        #pragma omp atomic
#endif
        count += mine;
    }
    return count;
}

}  // namespace

PYBIND11_MODULE(_slice_map_kernels, m) {
    m.doc() = "The particles of a group of superposed field maps through one "
              "slice, with a network's numbers (linac_gen.surrogates.groups)";
    m.def("slice_push", &slice_push,
          py::arg("particles"), py::arg("lost"), py::arg("coef"),
          py::arg("cos"), py::arg("sin"), py::arg("w_range"),
          py::arg("w_max"), py::arg("dw_ref"), py::arg("ref_phase"),
          py::arg("ref_energy"), py::arg("length"), py::arg("w0"),
          py::arg("wavelength"), py::arg("mass"), py::arg("exact"),
          py::arg("r_max"), py::arg("cos_min"), py::arg("outside"),
          py::arg("team_particles") = 400.0,
          "Moves every particle that is not lost through the slice, in place; "
          "returns how many it left for the field maps (marked in outside)");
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
