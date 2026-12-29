"""PIC space-charge solver: orchestrates the full kick cycle.

Each call to :meth:`kick` performs:
1. Extract spatial coordinates from beam
2. Lorentz boost to rest frame
3. Set up / reuse the PIC grid
4. Compute macro-particle charges from beam current
5. Deposit charge with CIC
6. Solve Poisson equation (FFT) in the rest frame
7. Interpolate E-fields back to particles
8. Apply transverse and longitudinal momentum kicks
"""
import logging
import os

import numpy as np

from linac_gen.pic.coordinates import beam_to_spatial
from linac_gen.pic.lorentz_boost import boost_to_rest_frame
from linac_gen.pic.charge_deposition import (
    deposit_cic as _py_deposit_cic,
    deposit_tsc as _py_deposit_tsc,
)
from linac_gen.pic.poisson_solver import PoissonSolverFFT
from linac_gen.pic.field_interpolation import (
    interpolate_cic as _py_interpolate_cic,
    interpolate_tsc as _py_interpolate_tsc,
)
from linac_gen.core.config import SpaceChargeConfig
from linac_gen.core.constants import E_CHARGE, C_LIGHT

_log = logging.getLogger(__name__)

# Preload torch (if installed) BEFORE loading our C++ kernel.  Both link
# against libomp.dylib; on macOS, torch bundles its own copy and our kernel
# links the same one by install_name.  If our kernel loads first, it pulls
# in the libomp image; when torch later imports for the MPS backend it
# brings in a *second* libomp image and OpenMP errors with "libomp.dylib
# already initialized".  Importing torch first ensures dyld de-duplicates
# to a single image.  Silently no-op when torch is unavailable.
try:  # noqa: SIM105
    import torch  # type: ignore  # noqa: F401
except Exception:
    pass
else:
    # a run that loads torch here keeps its CPU work on one thread
    from linac_gen.parallel.threads import sync_torch as _sync_torch
    _sync_torch()

# Thread count: the kernels take the HELIX setting
# (linac_gen.parallel.threads), not OMP_NUM_THREADS, and their results do
# not depend on it -- the CIC deposit sums every cell in particle order.

try:
    from linac_gen._pic_kernels import (
        deposit_cic as _cpp_deposit,
        interpolate_cic as _cpp_interpolate,
    )
    _USE_CPP = True
    _log.info("PIC: using C++ kernels (linac_gen._pic_kernels)")
except ImportError:
    _USE_CPP = False
    _log.warning(
        "PIC: C++ kernels unavailable (linac_gen._pic_kernels not importable); "
        "falling back to slower Python implementation. Rebuild the extension "
        "with `pip install -e .` to regain C++ speed (a failed kernel build "
        "prints a warning in the install log; a C++ compiler is required)."
    )

# TSC: separate C++ module, bit-identical to the Python kernels (same
# expressions, np.add.at summation order, no FMA contraction -- pinned by
# tests/pic/test_tsc_kernels_cpp.py on every CI platform).
# LINAC_GEN_TSC_KERNEL=0 forces the Python kernels.  The deposit runs on
# HELIX's threads (deposit_tsc_planes: whole x-planes per thread, every
# cell's terms in the same order, so the same bits) when the module has it;
# LINAC_GEN_TSC_DEPOSIT_PLANES=0, or a module built before it, keeps the
# one-thread deposit_tsc.
_USE_CPP_TSC = False
_cpp_deposit_tsc_planes = None
if os.environ.get("LINAC_GEN_TSC_KERNEL", "1") != "0":
    try:
        from linac_gen._tsc_kernels import (
            deposit_tsc as _cpp_deposit_tsc,
            interpolate_tsc as _cpp_interpolate_tsc,
        )
        _USE_CPP_TSC = True
        _log.info("PIC: using C++ TSC kernels (linac_gen._tsc_kernels)")
    except ImportError:
        _log.info("PIC: C++ TSC kernels unavailable; using the Python TSC kernels")
    else:
        try:
            from linac_gen._tsc_kernels import (
                deposit_tsc_planes as _cpp_deposit_tsc_planes)
        except ImportError:                 # a module built before it
            _cpp_deposit_tsc_planes = None

if _USE_CPP or _USE_CPP_TSC:
    # the HELIX thread setting for the kernels' OpenMP loops
    from linac_gen.parallel.threads import sync_kernels as _sync_kernels
    _sync_kernels()


def _cpp_tsc_ok(positions, grid_min, grid_max, n_grid) -> bool:
    """Constant-time admission test for the C++ TSC twin.

    Admits float64 (N, 3) positions with N > 0, float64 (3,) bounds and an
    integer (3,) array of at least 3 nodes per axis.  Inputs outside that
    (numpy's negative-index wrap for n < 3, lower-precision arithmetic for
    float32, non-integral or list grid sizes) keep the Python kernels.  The
    twin itself declines -- returns None, and the dispatcher runs Python --
    when any particle maps to a grid coordinate that is not finite or lies
    2**62 or more cells out (non-finite positions or bounds, zero spacing),
    where numpy's float-to-int cast is platform-dependent.  Every PicSolver
    call with finite grid bounds is admitted and accepted.
    """
    return (isinstance(positions, np.ndarray)
            and positions.dtype == np.float64 and positions.ndim == 2
            and positions.shape[1] == 3 and positions.shape[0] > 0
            and all(isinstance(g, np.ndarray) and g.dtype == np.float64
                    and g.shape == (3,) for g in (grid_min, grid_max))
            and isinstance(n_grid, np.ndarray)
            and np.issubdtype(n_grid.dtype, np.integer)
            and n_grid.shape == (3,) and int(n_grid.min()) >= 3)


def _cpp_tsc_deposit_kernel():
    """The C++ TSC deposit to use: the threaded one unless switched off
    (LINAC_GEN_TSC_DEPOSIT_PLANES=0) or absent; the same bits either way."""
    if (_cpp_deposit_tsc_planes is not None
            and os.environ.get("LINAC_GEN_TSC_DEPOSIT_PLANES", "1") != "0"):
        return _cpp_deposit_tsc_planes
    return _cpp_deposit_tsc


def _deposit_tsc_dispatch(positions, charges, grid_min, grid_max, n_grid):
    if _cpp_tsc_ok(positions, grid_min, grid_max, n_grid):
        q = np.broadcast_to(np.asarray(charges, dtype=np.float64),
                            (positions.shape[0],))
        rho = _cpp_tsc_deposit_kernel()(positions, q, grid_min, grid_max,
                                        n_grid)
        if rho is not None:
            return rho
    return _py_deposit_tsc(positions, charges, grid_min, grid_max, n_grid)


def _interpolate_tsc_dispatch(field_x, field_y, field_z, positions,
                              grid_min, grid_max, n_grid):
    shape = tuple(int(v) for v in n_grid)
    if (_cpp_tsc_ok(positions, grid_min, grid_max, n_grid)
            and all(np.shape(f) == shape for f in (field_x, field_y, field_z))):
        e = _cpp_interpolate_tsc(field_x, field_y, field_z, positions,
                                 grid_min, grid_max, n_grid)
        if e is not None:
            return e
    return _py_interpolate_tsc(field_x, field_y, field_z, positions,
                               grid_min, grid_max, n_grid)


# CIC: C++ when available.  TSC: the C++ twin when available (see above).
deposit_cic = _cpp_deposit if _USE_CPP else _py_deposit_cic
interpolate_cic = _cpp_interpolate if _USE_CPP else _py_interpolate_cic
deposit_tsc = _deposit_tsc_dispatch if _USE_CPP_TSC else _py_deposit_tsc
interpolate_tsc = (_interpolate_tsc_dispatch if _USE_CPP_TSC
                   else _py_interpolate_tsc)


def _select_kernel(kind: str):
    """Return the (deposit, interpolate) pair for the given kernel kind."""
    if kind == "tsc":
        return deposit_tsc, interpolate_tsc
    return deposit_cic, interpolate_cic


# ---------------------------------------------------------------------------
# Analytic 2-D continuous-beam (DC) space-charge kick
#
# For a continuous (unbunched) beam the longitudinal SC force is zero and the
# transverse SC field of a uniformly-charged elliptical beam-pipe cross
# section is (lab frame, dropping common factors):
#
#     E_x(x, y) = K · x / (a · (a + b))
#     E_y(x, y) = K · y / (b · (a + b))
#
# with generalised perveance ``K = 2 · q · I / (4πε₀ · m₀c³ · β³γ³)`` and
# semi-axes a = 2σ_x, b = 2σ_y of the uniform-density equivalent ellipse.
# This is TraceWin's continuous-beam formula (manual §"Continuous beam").
# Apply as momentum kicks:
#
#     Δx'[rad]  = (q · E_x / (γ · m₀c²)) · Δs        (in consistent units)
#     Δy'[rad]  = analogous
#
# No ΔW kick (no longitudinal SC force in a DC beam).
# ---------------------------------------------------------------------------
def kick_continuous_2d(beam, ds_mm: float) -> None:
    """Apply one 2-D analytic DC space-charge kick over ``ds_mm``.

    Parameters
    ----------
    beam : Beam
        Must have ``beam.continuous == True``; modified in place.
    ds_mm : float
        Step length in millimetres.
    """
    if beam.current == 0 or beam.n_alive < 2 or ds_mm <= 0:
        return

    alive = beam.alive_mask
    xs = beam.particles[alive, 0]   # mm
    ys = beam.particles[alive, 2]   # mm
    # The beam's SELF-field is centred on the beam's own centroid — the
    # analytic formulas below take positions RELATIVE to the charge
    # distribution.  Evaluating them at raw (axis-relative) coordinates
    # gave a displaced beam a spurious coherent self-deflection
    # (momentum non-conserving; 2026-07-25 review).  The 2-D PIC DC
    # kernel was always centred (beam-centred grid); these two now match.
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    # Tilted spatial ellipse (⟨xy⟩ ≠ 0): kick along the principal axes
    # and rotate back — mirrors _sc_kick_matrix_2d_dc's tilt path so
    # envelope and MP stay in agreement for coupled (solenoid) lines.
    # Gate at 4× the sampling-noise floor of the covariance estimator
    # (std ≈ √(σx²σy²/N) for an uncorrelated beam): a finite ensemble
    # ALWAYS has |cov| ~ σxσy/√N, and reacting to that noise would
    # break bit-identity for every upright beam.
    var_x = float(np.var(xs))
    var_y = float(np.var(ys))
    cov_xy = float(np.mean((xs - cx) * (ys - cy)))
    n_alive = xs.size
    noise_floor = 4.0 * float(np.sqrt(max(var_x * var_y, 0.0)
                                      / max(n_alive, 1)))
    if abs(cov_xy) > noise_floor:
        _kick_continuous_2d_tilted(beam, ds_mm, xs, ys, cx, cy,
                                   var_x, var_y, cov_xy)
        return
    # RMS sizes in metres.  Uniform-density equivalent semi-axes a, b = 2σ.
    sigma_x_m = float(np.std(xs)) * 1e-3
    sigma_y_m = float(np.std(ys)) * 1e-3
    if sigma_x_m <= 0 or sigma_y_m <= 0:
        return
    a_m = 2.0 * sigma_x_m
    b_m = 2.0 * sigma_y_m
    ab_sum = a_m + b_m

    ref = beam.ref
    beta  = float(ref.beta)
    gamma = float(ref.gamma)
    mass_MeV = float(ref.species.mass)
    q_abs = abs(ref.species.charge) * E_CHARGE
    # Loss-scaled current — the macrocharge convention (pic/macrocharge.py):
    # every LAUNCHED macroparticle carries a fixed share of the configured
    # current, so the transported current decays with transmission.  The
    # bunched 3-D PIC always did this; the DC kernels used the configured
    # current outright, overdriving the field by 1/transmission after
    # scraping (PXIE LEBT at 77 % transmission: σ_x +16 % at the SOL2 exit
    # vs TW partran; loss-scaled it agrees to ~1 %, 2026-08-01).  For a
    # lossless beam the fraction is exactly 1.0 → bit-identical.
    I_A = (abs(beam.current) * 1e-3) * (beam.n_alive / beam.n_particles)
    # Generalised perveance K = 2·q·I / (4πε₀·m₀c³·β³γ³) — SI (N/m per mm⁻¹).
    # Using 4πε₀ implicitly: E_x = (2/4πε₀) · I / (v·a·(a+b)) · x
    # where v = β·c.  Simpler: use constant K in terms of (E/r) per unit r.
    # We'll compute directly:
    #   E_x[V/m] = I / (2πε₀·v·a·(a+b)) · x[m]
    EPS0 = 8.8541878128e-12                             # F/m
    v_m_s = beta * C_LIGHT
    if v_m_s <= 0:
        return
    # Uniform elliptic-cylinder SC field (e.g. Wiedemann §3.3):
    #   E_x = λ·x / (π·ε₀·a·(a+b))
    #   E_y = λ·y / (π·ε₀·b·(a+b))
    # with line charge density λ = I/v.  In the round-beam limit (a=b=r)
    # this correctly reduces to E_r = λ·r/(2πε₀·r²).
    factor = I_A / (np.pi * EPS0 * v_m_s * ab_sum)      # [V/m per m]
    k_x = factor / a_m                                  # [V/m per m of x]
    k_y = factor / b_m

    # Convert E-field → x' kick.  The beam's current carries a magnetic
    # field B = βE/c whose force, −qβcB, cancels β² of the electric one: the
    # net transverse force is qE/γ² (the 3-D PIC's rest-frame solve has the
    # same factor; the ring's DC kernels too).  At an H⁻ LEBT's 30 keV this
    # is 6e-5; for electrons it is everything (γ² = 100 at 4.6 MeV):
    #   Δx'[rad] = (q·E·Δs) / (β²γ³ · m₀c²[J])
    # In our mm/mrad convention, x[mm]×1e-3 → m, then Δx'[rad] = Δx' = ...;
    # since 1 rad == 1 mrad numerically after unit cancellation (both sides
    # scaled by 1e-3), we write the formula with positions in metres and
    # obtain Δx' directly in rad == mrad.
    mc2_J = mass_MeV * 1e6 * E_CHARGE                   # rest energy in J
    ds_m = ds_mm * 1e-3
    pre  = q_abs * ds_m / (beta * beta * gamma ** 3 * mc2_J)  # rad per V/m per m-of-r (1/γ²: magnetic force)
    # Kick per particle:
    #   Δx'[rad] = pre · E_x[V/m] = pre · k_x · x[m]
    alive_idx = np.where(alive)[0]
    xs_m = (xs - cx) * 1e-3          # centroid-relative (self-field)
    ys_m = (ys - cy) * 1e-3
    beam.particles[alive_idx, 1] += (pre * k_x * xs_m) * 1e3   # rad → mrad
    beam.particles[alive_idx, 3] += (pre * k_y * ys_m) * 1e3


# ---------------------------------------------------------------------------
# Bassetti-Erskine 2-D Gaussian DC SC kick.  Bassetti & Erskine, CERN-ISR-
# TH/80-06 (1980).  For a Gaussian charge density of σ_x, σ_y the transverse
# E-field has a closed form involving the Faddeeva function w(z) = exp(-z²)
# erfc(-iz).  It is evaluated in the first quadrant, where its two terms do not
# cancel catastrophically, and the signs are restored by symmetry (just past the
# switch below, near the centre of a nearly round beam, they still cancel in part:
# 2-3e-10 of the field where it is 1e-3 of its peak).  Below 1e-4 asymmetry, where
# the closed form degenerates, the exact field is expanded about the round beam.
# ---------------------------------------------------------------------------
_NEAR_ROUND_ASYM = 1.0e-4


def _h_moments(kappa, mmax: int):
    """h_m(κ) = ∫_0^1 v^m e^(−κv) dv for m = 0..mmax, κ >= 0: a positive series for κ <= 1
    (each term at most 1/(j+1)! of the first), the incomplete gamma function above."""
    import math

    from scipy.special import gammainc
    kappa = np.asarray(kappa, dtype=float)
    shape = kappa.shape
    kappa = kappa.reshape(-1)               # a scalar too
    out = np.empty((mmax + 1, kappa.size))
    small = kappa <= 1.0
    if small.any():
        k = kappa[small]
        ek = np.exp(-k)
        for m in range(mmax + 1):
            term = np.full(k.shape, 1.0 / (m + 1))
            acc = term.copy()
            for j in range(1, 22):
                term = term * k / (m + j + 1)
                acc += term
            out[m, small] = ek * acc
    big = ~small
    if big.any():
        k = kappa[big]
        for m in range(mmax + 1):
            out[m, big] = gammainc(m + 1, k) * math.factorial(m) / k ** (m + 1)
    return out.reshape((mmax + 1,) + shape)


def _gauss_field_near_round(xs_m, ys_m, sigma_x_m: float, sigma_y_m: float, lam: float):
    """The exact field to second order in d = σx² − σy² about the round beam of
    s² = (σx² + σy²)/2 (truncation 0.44·asym³, 4e-13 at the 1e-4 switch):

        E_x = P x [J0 − d(J1 + w J2) + d²(3/2 J2 − 2x² J3 + 1/2 w² J4)]
        E_y = P y [J0 + d(J1 − w J2) + d²(3/2 J2 − 2y² J3 + 1/2 w² J4)]

    with P = λ/(2πε0), w = y² − x², J_m = ∫_0^U u^m e^(−r²u) du = U^(m+1) h_m(r²U),
    U = 1/(2s²)."""
    EPS0 = 8.8541878128e-12
    x = np.asarray(xs_m, dtype=float)
    y = np.asarray(ys_m, dtype=float)
    s2 = 0.5 * (sigma_x_m * sigma_x_m + sigma_y_m * sigma_y_m)
    d = sigma_x_m * sigma_x_m - sigma_y_m * sigma_y_m
    U = 1.0 / (2.0 * s2)
    h = _h_moments((x * x + y * y) * U, 4)
    J0, J1, J2, J3, J4 = (U ** (m + 1) * h[m] for m in range(5))
    w = y * y - x * x
    P = lam / (2.0 * np.pi * EPS0)
    bx = J0 - d * (J1 + w * J2) + d * d * (1.5 * J2 - 2.0 * x * x * J3 + 0.5 * w * w * J4)
    by = J0 + d * (J1 - w * J2) + d * d * (1.5 * J2 - 2.0 * y * y * J3 + 0.5 * w * w * J4)
    return P * x * bx, P * y * by


def _gauss_field_2d(xs_m, ys_m, sigma_x_m: float, sigma_y_m: float,
                    lam: float):
    """(E_x, E_y) [V/m] of a 2-D Gaussian line-charge distribution.

    Bassetti-Erskine at (|x|, |y|), every Faddeeva argument in the closed
    upper half plane, with E_x odd in x and E_y odd in y restored; below
    1e-4 asymmetry the exact second-order expansion about the round beam.
    Within 1e-10 of the field wherever it is above 1e-2 of its peak (5e-10
    above 1e-3, where the closed form still loses a little near the centre of
    a beam just past the switch), and 1e-12 of the peak everywhere; a scalar
    position gives a scalar field — factored out of
    :func:`kick_continuous_2d_gauss` so the frozen-field tune-footprint
    kicker replays EXACTLY the same field formula with taped σ values.
    """
    from scipy.special import wofz
    EPS0 = 8.8541878128e-12

    if abs(sigma_x_m - sigma_y_m) / max(sigma_x_m, sigma_y_m) < _NEAR_ROUND_ASYM:
        return _gauss_field_near_round(xs_m, ys_m, sigma_x_m, sigma_y_m, lam)
    xs_m = np.asarray(xs_m, dtype=float)
    ys_m = np.asarray(ys_m, dtype=float)
    # Convention: σ_x > σ_y; if not, swap the axes.
    if sigma_y_m > sigma_x_m:
        sx, sy = sigma_y_m, sigma_x_m
        x_eff, y_eff = ys_m, xs_m
        swap = True
    else:
        sx, sy = sigma_x_m, sigma_y_m
        x_eff, y_eff = xs_m, ys_m
        swap = False
    # With Im z < 0 the two terms below cancel to round-off times
    # exp((y² − x²)/K) (×1e118 at 5 % asymmetry): evaluate in the first quadrant.
    ax = np.abs(x_eff)
    ay = np.abs(y_eff)
    K = 2.0 * (sx * sx - sy * sy)
    sqrtK = np.sqrt(K)
    z1 = (ax + 1j * ay) / sqrtK
    z2 = ((sy / sx) * ax + 1j * (sx / sy) * ay) / sqrtK
    decay = np.exp(-ax * ax / (2.0 * sx * sx) - ay * ay / (2.0 * sy * sy))
    # Bassetti & Erskine: E_y + i·E_x = (λ/2ε₀√(πK)) [w(z1) − decay·w(z2)]
    psi = (lam / (2.0 * EPS0 * np.sqrt(np.pi * K))) * (
        wofz(z1) - decay * wofz(z2)
    )
    Ey_eff = psi.real * np.sign(y_eff)          # exactly zero across the axis
    Ex_eff = psi.imag * np.sign(x_eff)
    if swap:
        return Ey_eff, Ex_eff
    return Ex_eff, Ey_eff


def _kick_continuous_2d_tilted(beam, ds_mm: float, xs, ys,
                               cx: float, cy: float,
                               var_x: float, var_y: float,
                               cov_xy: float) -> None:
    """Tilted-ellipse branch of :func:`kick_continuous_2d`.

    Same uniform-elliptic-cylinder physics and loss-scaled current, but
    evaluated in the spatial principal frame: rotate centroid-relative
    coordinates by the principal-axes angle, kick with the upright
    formula there, rotate the kick back.  Mirrors the envelope kernel's
    ``sigma_xy_mm2`` path, so envelope↔MP parity holds for tilted (e.g.
    solenoid-coupled) DC beams ABOVE the caller's 4/√N sampling-noise
    gate; below it (tilt indistinguishable from ensemble noise — e.g.
    ρ = 0.1 needs N > 1600 to fire) the beam keeps the historical
    upright kick, whose neglected cross term is then ≲ (2/3)·ρ of the
    main gradient, at or under MP shot noise (adversarial review
    2026-08-07).
    """
    th = 0.5 * float(np.arctan2(2.0 * cov_xy, var_x - var_y))
    c, s = float(np.cos(th)), float(np.sin(th))
    v1 = c * c * var_x + 2.0 * c * s * cov_xy + s * s * var_y
    v2 = s * s * var_x - 2.0 * c * s * cov_xy + c * c * var_y
    if v1 <= 0:
        return
    # Degenerate (line-like) cloud: v2 is float dust of either sign —
    # clamp to a deterministic flat-beam floor instead of letting the
    # dust sign decide kick-vs-no-kick (adversarial review, edge case).
    v2 = max(v2, 1e-12 * v1)
    a_m = 2.0 * float(np.sqrt(v1)) * 1e-3
    b_m = 2.0 * float(np.sqrt(v2)) * 1e-3
    ab_sum = a_m + b_m

    ref = beam.ref
    beta = float(ref.beta)
    gamma = float(ref.gamma)
    mass_MeV = float(ref.species.mass)
    q_abs = abs(ref.species.charge) * E_CHARGE
    I_A = (abs(beam.current) * 1e-3) * (beam.n_alive / beam.n_particles)
    EPS0 = 8.8541878128e-12
    v_m_s = beta * C_LIGHT
    if v_m_s <= 0:
        return
    factor = I_A / (np.pi * EPS0 * v_m_s * ab_sum)
    k_u = factor / a_m
    k_v = factor / b_m
    mc2_J = mass_MeV * 1e6 * E_CHARGE
    ds_m = ds_mm * 1e-3
    pre = q_abs * ds_m / (beta * beta * gamma ** 3 * mc2_J)   # 1/γ²: the beam's magnetic force (kick_continuous_2d)

    xr = xs - cx
    yr = ys - cy
    u_m = (c * xr + s * yr) * 1e-3       # principal-frame coords [m]
    v_m = (-s * xr + c * yr) * 1e-3
    du = (pre * k_u * u_m) * 1e3         # principal-frame kicks [mrad]
    dv = (pre * k_v * v_m) * 1e3
    alive_idx = np.where(beam.alive_mask)[0]
    beam.particles[alive_idx, 1] += c * du - s * dv
    beam.particles[alive_idx, 3] += s * du + c * dv


def kick_continuous_2d_gauss(beam, ds_mm: float) -> None:
    """Apply one Bassetti-Erskine DC space-charge kick over ``ds_mm``.

    Uses the per-particle non-linear field of a 2-D Gaussian charge
    distribution with σ_x, σ_y measured from the alive particles.  This is
    the closest analytic equivalent to TraceWin's PICNIC_2D solver and
    captures the core-vs-tail field non-linearity that the linear uniform-
    elliptical-cylinder kick (``kick_continuous_2d``) cannot.

    Parameters
    ----------
    beam : Beam
        Must have ``beam.continuous == True``; modified in place.
    ds_mm : float
        Step length in millimetres.
    """
    if beam.current == 0 or beam.n_alive < 2 or ds_mm <= 0:
        return
    alive = beam.alive_mask
    alive_idx = np.where(alive)[0]
    xs = beam.particles[alive, 0]   # mm
    ys = beam.particles[alive, 2]
    # Self-field is centroid-centred — see kick_continuous_2d (2026-07-25).
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    sigma_x_m = float(np.std(xs)) * 1e-3
    sigma_y_m = float(np.std(ys)) * 1e-3
    if sigma_x_m <= 0 or sigma_y_m <= 0:
        return

    ref = beam.ref
    beta  = float(ref.beta)
    gamma = float(ref.gamma)
    mass_MeV = float(ref.species.mass)
    q_abs = abs(ref.species.charge) * E_CHARGE
    # Loss-scaled current — macrocharge convention; see kick_continuous_2d.
    I_A = (abs(beam.current) * 1e-3) * (beam.n_alive / beam.n_particles)
    v_m_s = beta * C_LIGHT
    if v_m_s <= 0:
        return
    lam = I_A / v_m_s                     # line charge density [C/m]

    Ex, Ey = _gauss_field_2d((xs - cx) * 1e-3, (ys - cy) * 1e-3,
                             sigma_x_m, sigma_y_m, lam)

    mc2_J = mass_MeV * 1e6 * E_CHARGE
    ds_m = ds_mm * 1e-3
    pre = q_abs * ds_m / (beta * beta * gamma ** 3 * mc2_J)   # 1/γ²: the beam's magnetic force (kick_continuous_2d)
    beam.particles[alive_idx, 1] += (pre * Ex) * 1e3
    beam.particles[alive_idx, 3] += (pre * Ey) * 1e3


# ---------------------------------------------------------------------------
# 2-D Hockney FFT PIC for continuous (DC) beams.  Mirrors what TraceWin's
# PICNIC_2D does: deposit particles into an (x, y) grid, solve 2-D open-BC
# Poisson via a doubled-grid FFT with the 2-D Coulomb Green's function
# G(x, y) = -ln(r)/(2πε₀), gather E-field per particle via CIC, apply per-
# particle kicks.  Captures the per-particle non-linearity of the actual
# distribution (not just rigid σ), which is what neither the linear
# uniform-cylinder nor the rigid-Gaussian Bassetti-Erskine kick can do.
# ---------------------------------------------------------------------------
def kick_continuous_2d_pic(beam, ds_mm: float, *,
                           nx: int = 128, ny: int = 128,
                           grid_extent: float = 6.0) -> None:
    """Apply one 2-D Hockney FFT PIC space-charge kick over ``ds_mm``.

    Parameters
    ----------
    beam : Beam
        Must have ``beam.continuous == True``; modified in place.
    ds_mm : float
        Step length in millimetres.
    nx, ny : int
        2-D grid resolution.  Defaults are tuned for LEBT-class beams
        (σ ≈ 1–10 mm) where 128² gives ~0.1–0.5 mm resolution.
    grid_extent : float
        Grid half-width in σ.  6σ keeps the Gaussian tails inside the
        domain so the doubled-grid open-BC trick is accurate.
    """
    if beam.current == 0 or beam.n_alive < 2 or ds_mm <= 0:
        return

    alive = beam.alive_mask
    alive_idx = np.where(alive)[0]
    xs_mm = beam.particles[alive, 0]
    ys_mm = beam.particles[alive, 2]
    xs = xs_mm * 1e-3
    ys = ys_mm * 1e-3
    n = xs.size

    sx = max(float(np.std(xs)), 1e-12)
    sy = max(float(np.std(ys)), 1e-12)
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    half_x = grid_extent * sx
    half_y = grid_extent * sy
    x_lo, x_hi = cx - half_x, cx + half_x
    y_lo, y_hi = cy - half_y, cy + half_y
    dx = (x_hi - x_lo) / nx
    dy = (y_hi - y_lo) / ny

    ref = beam.ref
    beta  = float(ref.beta)
    gamma = float(ref.gamma)
    mass_MeV = float(ref.species.mass)
    q_abs = abs(ref.species.charge) * E_CHARGE
    I_A = abs(beam.current) * 1e-3
    EPS0 = 8.8541878128e-12
    v_m_s = beta * C_LIGHT
    if v_m_s <= 0:
        return
    # Charge-per-macroparticle, expressed as charge per unit beam-length.
    # A continuous beam carries λ = I/v [C/m] spread over the LAUNCHED
    # macro count (macrocharge convention — see kick_continuous_2d):
    # dividing by the alive count instead pinned the deposited total at
    # the configured current no matter how many particles were scraped.
    # Only alive particles are deposited, so the transported charge now
    # decays with transmission.  Lossless: n_particles == n → identical.
    q_macro = (I_A / v_m_s) / beam.n_particles

    # CIC deposit into rho [C / (m of beam · m² of (x,y))]
    fx = (xs - x_lo) / dx
    fy = (ys - y_lo) / dy
    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    wx = fx - ix
    wy = fy - iy
    inside = (ix >= 0) & (ix < nx - 1) & (iy >= 0) & (iy < ny - 1)
    ix_in = ix[inside]; iy_in = iy[inside]
    wx_in = wx[inside]; wy_in = wy[inside]

    rho = np.zeros((nx, ny))
    np.add.at(rho, (ix_in,     iy_in),     (1.0 - wx_in) * (1.0 - wy_in))
    np.add.at(rho, (ix_in + 1, iy_in),     wx_in         * (1.0 - wy_in))
    np.add.at(rho, (ix_in,     iy_in + 1), (1.0 - wx_in) * wy_in)
    np.add.at(rho, (ix_in + 1, iy_in + 1), wx_in         * wy_in)
    rho *= q_macro / (dx * dy)

    # 2-D Hockney: doubled grid + open-BC Coulomb Green's function.
    Nx2, Ny2 = 2 * nx, 2 * ny
    rho_pad = np.zeros((Nx2, Ny2))
    rho_pad[:nx, :ny] = rho

    # Wrap-around offsets so the doubled-grid FFT acts as open-BC convolution
    # for the inner Nx×Ny domain.  Index i → min(i, Nx2-i) gives the absolute
    # offset for the periodic-image trick.
    ig = np.arange(Nx2)
    jg = np.arange(Ny2)
    ix_off = np.minimum(ig, Nx2 - ig)
    iy_off = np.minimum(jg, Ny2 - jg)
    XOFF, YOFF = np.meshgrid(ix_off, iy_off, indexing="ij")
    rsq = (XOFF * dx) ** 2 + (YOFF * dy) ** 2
    # Self-cell regularisation: replace r=0 with the Gauss-equivalent radius
    # of a square cell, r_eff = √(dx·dy / π), giving the right asymptotic
    # field at distances >> cell-size.
    r_eff_sq = (dx * dy) / np.pi
    rsq[0, 0] = r_eff_sq
    G = -0.5 * np.log(rsq) / (2.0 * np.pi * EPS0)  # G(x,y) = −ln(r)/(2πε₀)

    rho_hat = np.fft.rfft2(rho_pad)
    G_hat   = np.fft.rfft2(G)
    # Discrete convolution → continuous integral: multiply by cell area.
    phi_pad = np.fft.irfft2(rho_hat * G_hat, s=(Nx2, Ny2)) * (dx * dy)
    phi = phi_pad[:nx, :ny]

    # E = -∇φ on the grid (central differences for interior; first-order at
    # the edges — those particles are far in the tail and their kick error
    # is dominated by the deposition itself).
    Ex = np.zeros_like(phi)
    Ey = np.zeros_like(phi)
    Ex[1:-1, :] = -(phi[2:,    :] - phi[:-2, :]) / (2.0 * dx)
    Ex[0,    :] = -(phi[1,     :] - phi[0,    :]) / dx
    Ex[-1,   :] = -(phi[-1,    :] - phi[-2,   :]) / dx
    Ey[:, 1:-1] = -(phi[:,    2:] - phi[:, :-2]) / (2.0 * dy)
    Ey[:,    0] = -(phi[:,     1] - phi[:,    0]) / dy
    Ey[:,   -1] = -(phi[:,    -1] - phi[:,   -2]) / dy

    # CIC gather to particles
    Ex_p = np.zeros(n)
    Ey_p = np.zeros(n)
    Ex_p[inside] = (
        (1.0 - wx_in) * (1.0 - wy_in) * Ex[ix_in,     iy_in]
        + wx_in         * (1.0 - wy_in) * Ex[ix_in + 1, iy_in]
        + (1.0 - wx_in) * wy_in         * Ex[ix_in,     iy_in + 1]
        + wx_in         * wy_in         * Ex[ix_in + 1, iy_in + 1]
    )
    Ey_p[inside] = (
        (1.0 - wx_in) * (1.0 - wy_in) * Ey[ix_in,     iy_in]
        + wx_in         * (1.0 - wy_in) * Ey[ix_in + 1, iy_in]
        + (1.0 - wx_in) * wy_in         * Ey[ix_in,     iy_in + 1]
        + wx_in         * wy_in         * Ey[ix_in + 1, iy_in + 1]
    )

    mc2_J = mass_MeV * 1e6 * E_CHARGE
    ds_m = ds_mm * 1e-3
    pre = q_abs * ds_m / (beta * beta * gamma ** 3 * mc2_J)   # 1/γ²: the beam's magnetic force (kick_continuous_2d)
    beam.particles[alive_idx, 1] += (pre * Ex_p) * 1e3
    beam.particles[alive_idx, 3] += (pre * Ey_p) * 1e3


class PicSolver:
    """Orchestrates one PIC space-charge kick per call to :meth:`kick`."""

    #: A kick of this solver instance is undone exactly by a kick with the
    #: opposite step at the same place: the field depends only on the
    #: particle positions, which a kick does not change, and a fixed grid
    #: is the one the forward kicks froze, as long as it was there
    #: (``period_of``).  A backtrack walk may then
    #: reuse the forward run's solver.  (The walk does not undo the extent
    #: change of an applied HELIX_SC_GRID card; across one the undo is
    #: approximate and the walk warns.)
    exact_backward: bool = True

    def __init__(self, config: SpaceChargeConfig):
        self.config = config
        # Lazily-built companion solver for bunch-train neighbour images
        # (3× nz grid, train_images forced off — see _kick_bunch_train).
        self._train_solver: "PicSolver | None" = None
        self._train_engaged: bool = False
        self._solver: PoissonSolverFFT | None = None
        self._gpu_particle_kicks = 0       # kicks with deposit+gather on GPU
        self._grid_min: np.ndarray | None = None
        self._grid_max: np.ndarray | None = None
        self._n_grid: np.ndarray | None = None
        # Mid-run grid-extent override (HELIX_SC_GRID card).  Kept on the
        # SOLVER instance, never written into ``config`` — the config
        # object is caller-owned and reused across runs, so mutating it
        # would leak this run's override into the next one.
        self._extent_override: float | None = None
        self._extent_dirty: bool = False
        #: The particles are one period of this frequency [MHz], of a beam
        #: that was injected continuous (0.0: not known, or a bunch).  The
        #: trackers tell it in front of every element (``bunching.tell``): the
        #: first RF may cut one of ITS periods out of the beam
        #: (``tracking.tracker.first_rf_step``), which then has another length
        #: at once.  A fixed grid then is as many times as long as it was
        #: where it was fitted; x and y stay.
        self.period_of: float = 0.0
        # The fixed grid as it was fitted, with ``period_of`` there, and how
        # many times as long the one in use is.
        self._fitted: tuple[np.ndarray, np.ndarray, float] | None = None
        self._stretch: float = 1.0
        # ------------------------------------------------------------------
        # Bunch-train image controls (multibunch M5) — ALL opt-in, set by
        # the train driver (or directly for API use); defaults leave every
        # existing path bit-identical.
        #
        # ``train_image_factors = (f_lead, f_trail)``, each in [0, 1]:
        # per-image charge factors from the pulse pattern.  ``f_lead``
        # scales the image AHEAD of this bunch — the neighbour injected
        # one filled slot EARLIER (dphi −360·h → z > 0, since
        # z = −dphi·βλ/360); ``f_trail`` the image BEHIND (injected one
        # slot LATER, dphi +360·h → z < 0).  None (default) ≡ (1, 1) and
        # takes the historical exact-copy path unchanged (the
        # TW/Toutatis-validated benchmark).  (0, 0) routes to the
        # isolated solve — a lone bunch has no neighbours and the
        # isolated grid is the finer one.
        self.train_image_factors: tuple | None = None
        # Force the σφ engagement gate ON: an explicit train study must
        # not be silently disengaged downstream when the core bunches
        # below the 25°/35° hysteresis (or because the beam was born
        # bunched).  Costs self-field resolution for short bunches (the
        # 3×-span grid) — strictly opt-in; never set implicitly.
        self.train_force_engage: bool = False
        # Distinct-neighbour seam (M5b, opt-in): ``train_snapshot_recorder``
        # is called at engaged-SC-kick cadence as recorder(ordinal, beam)
        # to record THIS bunch for the next one; ``train_neighbor_provider``
        # is provider(ordinal) -> snapshot-dict | None giving the PREVIOUS
        # bunch's subsampled state for the leading image (keys: "xyphi"
        # (n, 3) [x mm, y mm, dphi deg], "n_alive", "ref_phi_s",
        # "ref_w_kin").  Managed per-pass by the train driver.
        self.train_snapshot_recorder = None
        self.train_neighbor_provider = None
        # Per-pass SC-kick ordinal: incremented on EVERY kick() call so
        # consecutive bunches of a train align snapshots by call sequence
        # (the tracker's SC cadence is lattice-driven, not state-driven).
        self._train_kick_ordinal: int = -1
        # True once the train images engaged at least once this pass —
        # the driver reads it to refuse silent inertness loudly.
        self._train_ever_engaged: bool = False
        # Per-kick particle deposit weights (set by the train image
        # machinery on the COMPANION solver only; cleared in a finally).
        self._deposit_weights: np.ndarray | None = None

    # ------------------------------------------------------------------
    def set_grid_extent(self, extent_sigma: float) -> None:
        """Change the grid extent (in beam sigmas) from now on.

        Called by the multi-particle tracker when it reaches a
        ``; HELIX_SC_GRID`` card.  Takes effect on the NEXT kick: in
        adaptive grid mode the extent is re-read every kick anyway; in
        fixed mode the ``_extent_dirty`` flag forces one re-derivation
        of the frozen grid from the CURRENT beam, after which fixed
        mode freezes again at the new extent.

        The value is checked here as well, because a card's extent can be
        changed after the deck is parsed (``--set``, the assistant).
        """
        from linac_gen.core.config import (MAX_GRID_EXTENT_SIGMA,
                                           valid_grid_extent)
        if not valid_grid_extent(extent_sigma):
            raise ValueError(
                "grid extent must be a finite value in (0, "
                f"{MAX_GRID_EXTENT_SIGMA:g}] sigma, got {extent_sigma!r}")
        self._extent_override = float(extent_sigma)
        self._extent_dirty = True

    # ------------------------------------------------------------------
    @staticmethod
    def _train_spacing(beam) -> float:
        """The distance of the neighbouring bunches in periods of the local
        RF: its frequency over that of the train.  A whole number where the RF
        is a harmonic of the train (detuned cavities included).  It need not
        be: behind a harmonic buncher the main RF is slower than the bunches
        come, and a cavity that is switched off may have any frequency.  With
        a bunch rate that was set by hand to another value than the train's:
        whole periods, at least one."""
        f_train = getattr(beam, "bunch_train_frequency", 0.0) or 0.0
        if not f_train > 0:
            return 1
        ratio = beam.ref.frequency / f_train
        whole = max(1, int(round(ratio)))
        if (abs(ratio - whole) < 0.01
                or abs(beam.bunch_frequency / f_train - 1.0) > 0.01):
            return whole
        return ratio

    def _kick_bunch_train(self, beam, ds: float) -> None:
        """One SC kick with ±1 bunch-train neighbour images.

        Deposits the alive beam three times (centre and copies shifted
        ±360° in phase), solves on a 3×-long grid (nz tripled so the
        per-bunch resolution is unchanged), and applies the gathered
        kicks to the centre copy only.  Charge bookkeeping is exact:
        current ×3 with launched-count ×3 leaves the macro-charge and
        the loss-scaled current untouched.  ±1 image suffices — the ±2
        shell scales as (σ_z/2βλ)³ (measured inert on the PXIE RFQ).
        Validated against the TW/Toutatis 5 mA identical-beam benchmark
        (2026-08-02): isolated 78.5 % → train 80.7 % vs Toutatis 80.3.

        Pattern-aware factors (multibunch M5a): ``train_image_factors``
        = (f_lead, f_trail) scales each image's deposited charge (the
        pulse pattern's chopped gaps).  A factor-0 image is OMITTED
        entirely — no phantom particles widening the adaptive grid —
        and the launched-count/current bookkeeping scales with the
        number of stacked copies, so the macro-charge is invariant.
        None/(1, 1) reproduces the historical exact-copy construction
        BIT-identically (weights never built, same stack, same solve).

        Distinct neighbours (M5b, opt-in): ``train_neighbor_provider``
        replaces the LEADING image (the previously tracked bunch, one
        train period ahead) with its recorded subsampled snapshot,
        re-framed by −360·h plus the ref-phase difference between the
        two passes; each snapshot particle carries the neighbour's
        loss-scaled charge share n_alive/n_sub (per-particle weights →
        deposition).  The TRAILING image stays a self-copy: that bunch
        has not been tracked yet (causal approximation).  Both bunches
        share THIS beam's Lorentz boost — first order in the
        neighbour's energy offset; the image's deposit reads only
        (x, y, dphi), so a neighbour dW cannot enter at all (the
        shared-boost approximation, documented by test).
        """
        import dataclasses as _dc

        from linac_gen.core.beam import Beam as _Beam
        from linac_gen.core.reference import ReferenceParticle as _Ref

        if self._train_solver is None:
            self._train_solver = PicSolver(_dc.replace(
                self.config, nz=3 * self.config.nz, train_images=False))
        # deck HELIX_SC_GRID extent overrides must reach the companion
        self._train_solver._extent_override = self._extent_override
        self._train_solver.period_of = self.period_of
        al = beam.alive_mask
        idx = np.where(al)[0]
        q = beam.particles[al]
        ncen = len(q)
        # neighbour spacing in LOCAL RF degrees: one bunch period =
        # 360 * (f_local / f_train) -- for a sub-harmonic train the
        # images sit h periods away, not one (adversarial review
        # 2026-08-02, finding 6)
        shift = 360.0 * self._train_spacing(beam)
        fac = self.train_image_factors
        f_lead, f_trail = ((1.0, 1.0) if fac is None
                           else (float(fac[0]), float(fac[1])))
        # Record BEFORE the kick: the snapshot is this bunch as the NEXT
        # bunch's leading neighbour will see it here (deposit reads only
        # positions, which this kick does not change).
        if self.train_snapshot_recorder is not None:
            self.train_snapshot_recorder(self._train_kick_ordinal, beam)
        snap = None
        if self.train_neighbor_provider is not None and f_lead > 0.0:
            snap = self.train_neighbor_provider(self._train_kick_ordinal)
        # Stack order [centre, trailing(+shift), leading(−shift)] is the
        # historical one — preserved for bit-identity at (1, 1).
        blocks = [(q, 1.0)]
        if f_trail > 0.0:
            qp = q.copy()
            qp[:, 4] += shift
            blocks.append((qp, f_trail))
        if f_lead > 0.0:
            if snap is None:
                qm = q.copy()
                qm[:, 4] -= shift
                blocks.append((qm, f_lead))
            else:
                xyphi = snap["xyphi"]
                n_lead = int(xyphi.shape[0])
                qm = np.zeros((n_lead, q.shape[1]))
                qm[:, 0] = xyphi[:, 0]
                qm[:, 2] = xyphi[:, 1]
                # Phase re-frame: the snapshot dphi is relative to the
                # PREVIOUS bunch's ref clock at this location; shift one
                # train period ahead and absorb any ref-phase difference
                # (e.g. beam-loading-shifted later refs).  Image momenta
                # and dW stay zero — the deposit never reads them.
                qm[:, 4] = (xyphi[:, 2] - shift
                            + (float(snap["ref_phi_s"])
                               - float(beam.ref.phi_s)))
                # Loss-scaled neighbour charge, subsample-invariant:
                # n_sub particles carry n_alive_prev macro shares.
                blocks.append(
                    (qm, f_lead * (float(snap["n_alive"]) / n_lead)))
        m = len(blocks)
        aug = _Beam(ref=_Ref(species=beam.ref.species,
                             w_kin=beam.ref.w_kin,
                             frequency=beam.ref.frequency),
                    n_particles=m * beam.n_particles,
                    current=m * beam.current)
        rows = np.vstack([b for b, _w in blocks])
        n_rows = rows.shape[0]
        aug.particles[:n_rows] = rows
        aug.lost[n_rows:] = True
        aug.bunch_frequency = beam.bunch_frequency
        aug.continuous = False
        aug.bunch_train = False              # recursion guard
        before = aug.particles[:ncen, [1, 3, 5]].copy()
        if any(w != 1.0 for _b, w in blocks):
            self._train_solver._deposit_weights = np.concatenate(
                [np.full(b.shape[0], w) for b, w in blocks])
        try:
            self._train_solver.kick(aug, ds)
        finally:
            self._train_solver._deposit_weights = None
        d = aug.particles[:ncen, [1, 3, 5]] - before
        for col_j, col_b in ((0, 1), (1, 3), (2, 5)):
            beam.particles[idx, col_b] += d[:, col_j]

    def kick(self, beam, ds: float) -> None:
        """Apply one space-charge kick over step *ds* (mm).

        Parameters
        ----------
        beam : Beam
            Beam object (modified in-place).
        ds : float
            Step length in mm.
        """
        # Per-pass SC-kick ordinal — pure bookkeeping (int), no numerics.
        # Counted on every call so train-driver snapshots align across
        # consecutive bunches by call sequence.
        self._train_kick_ordinal += 1
        if beam.current <= 0 or beam.n_alive < 2:
            return

        # Bunch-train neighbour images (config.train_images; None = on
        # exactly when the beam was injected DC and bunched in flight).
        # Only while the bunch is LONG — gated with hysteresis on the
        # CORE σφ (half the 16-84 percentile spread; engage ≥ 35°,
        # release ≤ 25°, rationale at the computation below): there the
        # charge still overlaps the neighbouring periods and the images
        # are real physics.  Once bunched, the neighbours (a full βλ
        # away) are negligible while the 3×-span train grid would
        # degrade the self-field resolution — so short bunches use the
        # isolated solve, which is also TraceWin's downstream
        # semantics.  Two paths bypass the σφ gate: train_force_engage
        # (multibunch M5) engages regardless of σφ, and (0, 0) image
        # factors fall through to the isolated solve even while
        # engaged.
        use_train = self.config.train_images
        if use_train is None:
            # train_force_engage (multibunch M5) also declares the beam
            # part of a real train — e.g. a born-bunched pulse whose
            # neighbours the driver wants modelled; an EXPLICIT
            # train_images=False still wins (the driver refuses that
            # combination loudly instead of overriding it here).
            use_train = (bool(getattr(beam, "bunch_train", False))
                         or self.train_force_engage)
        if use_train:
            if self.train_force_engage:
                # Multibunch M5 override: the train driver has declared
                # this bunch part of a real train — engage regardless of
                # σφ so the study's physics cannot be silently switched
                # off downstream (at the documented cost of self-field
                # resolution for short bunches).
                self._train_engaged = True
            else:
                # CORE phase spread, not np.std: out-of-bucket slippers
                # can drag a plain std to hundreds of degrees forever,
                # so a bunched core downstream would never leave the
                # train path (adversarial review 2026-08-02).  Half the
                # 16-84 percentile span equals sigma for a Gaussian and
                # ignores the tails.  Where the neighbours are less
                # than one RF period away: in degrees of their distance.
                phis = beam.particles[beam.alive_mask, 4]
                p16, p84 = np.percentile(phis, (16.0, 84.0))
                core = (0.5 * float(p84 - p16)
                        / min(1.0, self._train_spacing(beam)))
                # Hysteresis (engage >=35 deg, release <=25 deg): the
                # train and isolated solves differ at the few-percent
                # level, so a loss-driven drift across one fixed
                # threshold must not toggle the solver back and forth.
                if self._train_engaged:
                    self._train_engaged = core > 25.0
                else:
                    self._train_engaged = core >= 35.0
            if self._train_engaged:
                self._train_ever_engaged = True
                fac = self.train_image_factors
                if (fac is None
                        or float(fac[0]) != 0.0 or float(fac[1]) != 0.0):
                    return self._kick_bunch_train(beam, ds)
                # (0, 0): both neighbours chopped away — the isolated
                # solve IS the zero-image train solve, on the finer
                # single-bunch grid (falls through bit-identically).

        alive_mask = beam.alive_mask

        # 1. Spatial coordinates (mm)
        coords_lab = beam_to_spatial(beam)  # (N_alive, 3)

        # 2. Lorentz boost to rest frame.  Longitudinal positions stretch
        #    by γ; total charge is conserved.  Since the grid is built on
        #    the boosted coords (below), the rest-frame cell_vol grows by
        #    γ automatically, so ρ_rest = Σq/cell_vol is correctly reduced
        #    by 1/γ vs the lab density (no explicit rescale needed).
        gamma = beam.ref.gamma
        coords_rest = boost_to_rest_frame(coords_lab, gamma)

        # 3.-7. Rest-frame field at every alive particle, in solver units
        # (grid set-up, charges, deposit, Poisson solve, gather).  A stage
        # of its own so solver variants can change how the field is
        # obtained while the kick below stays the same.
        E_at_particles = self._rest_frame_field(coords_rest, beam)

        # 8. Apply kicks
        ds_m = ds * 1e-3  # mm -> m
        beta = beam.ref.beta
        mass = beam.ref.species.mass   # MeV/c^2

        # ---------------------------------------------------------------
        # Sign convention: we always deposit UNSIGNED |q|/N per macroparticle
        # (step 4 above), so the Poisson solve returns the field a *positive*
        # test charge would see from a positive charge cloud.  Inside such a
        # cloud E points outward.  The physical force on a particle of charge
        # q_real (signed) is F = q_real·E_real.  Because we modelled the cloud
        # as positive, E_real = sign(q_real) · E_code.  Substituting:
        #   F = q_real · sign(q_real) · E_code = |q_real| · E_code
        # → like charges always repel, which is the correct physics — no
        # species-sign multiplier belongs in the kick formula.  (The older
        # `charge_sign` prefix here used to FLIP the force for negative
        # species, turning the SC kick attractive; that is why H- beams
        # appeared to pinch instead of expand.)
        # ---------------------------------------------------------------
        # Units: the Poisson solver uses r_mm (millimetre grid) in the
        # Green's function, so
        #   phi_solver = Q / (4 pi eps0 * r_mm) = phi_SI / 1000
        # and the finite-difference gradient dphi/dx_mm shrinks by another
        # factor of 1000, giving
        #   E_solver = E_SI / 1e6.
        # We multiply by 1e6 to recover SI V/m before the kick formula.
        #
        # Field frame: E_* returned here is the REST-frame field (Poisson
        # was solved on rest-frame positions).  E_z is Lorentz-invariant
        # under a z-boost, so E_z_lab = E_z_rest.  E_perp transforms by γ,
        # but the transverse Lorentz force in the lab (E_perp + v×B) picks
        # up a (1−β²)=1/γ² cancellation from the induced B-field, so the
        # net lab-frame transverse force on the particle is |q|·E_rest_perp/γ.
        # Hence the β²γ² in factor_t: one γ from the force cancellation and
        # one βγ from the p_z used to convert Δp_perp → Δx'.
        # ---------------------------------------------------------------
        E_si = E_at_particles * 1e6  # V/m

        # Test-particle charge-state magnitude |Z| (units of e).  The bunch
        # charge deposited above (I/f) fixes the SOURCE field; the kick on
        # each particle still scales with its own |q| = |Z|·e.  For protons
        # and H- (|Z| = 1) this is a no-op; omitting it under-kicked
        # multiply charged ions by |Z| (fixed 2026-07-10).
        z_state = abs(beam.ref.species.charge)

        # Transverse angular kick (derivation in comment above):
        #   Δx'[rad] = |q| · E_x_rest[V/m] · Δs[m] / (β²γ²·m·c²)
        #   with |q| = |Z|·e and m·c²[J] = mass_MeV · 1e6 · e, the e cancels:
        #   Δx'[rad] = |Z| · E_x · Δs / (β²γ² · mass_MeV · 1e6); × 1e3 → mrad.
        factor_t = z_state * ds_m * 1e3 / (mass * 1e6 * beta**2 * gamma**2)

        # Longitudinal energy kick:
        #   ΔW[J] = |q| · E_z_rest[V/m] · Δs[m]   (no γ; like-charge repulsion)
        #   ΔW[MeV] = |Z| · E_z · Δs · 1e-6.
        factor_z = z_state * ds_m * 1e-6

        # Apply to alive particles
        alive_indices = np.where(alive_mask)[0]
        beam.particles[alive_indices, 1] += factor_t * E_si[:, 0]  # xp
        beam.particles[alive_indices, 3] += factor_t * E_si[:, 1]  # yp
        beam.particles[alive_indices, 5] += factor_z * E_si[:, 2]  # dW

    # ------------------------------------------------------------------
    def _rest_frame_field(self, coords_rest: np.ndarray, beam) -> np.ndarray:
        """Steps 3-7 of :meth:`kick`: grid set-up, macro-particle charges,
        charge deposition, Poisson solve and gather.

        Returns the rest-frame field at every alive particle, shape
        ``(N_alive, 3)``, in solver units (V/m divided by 1e6, see the unit
        note in :meth:`kick`).
        """
        # 3. Grid setup
        self._setup_grid(coords_rest)

        # 4. Macro-particle charges
        charges = self._macro_charges(beam)

        # 5-7 on an NVIDIA GPU when asked for and possible
        # (linac_gen.pic.gpu_particles): the deposit, the solve and the
        # gather there, the particles over once per kick
        from linac_gen.pic import gpu_particles
        if gpu_particles.requested(self.config):
            why = gpu_particles.unavailable_reason(self._solver)
            if why is None:
                E = gpu_particles.rest_frame_field(
                    self._solver, coords_rest, charges, self._grid_min,
                    self._grid_max, self._n_grid,
                    getattr(self.config, "kernel", "cic"), device="cuda")
                self._gpu_particle_kicks += 1
                return E
            gpu_particles.warn_once(
                "unavailable", "gpu_particles: the charge deposit and field "
                "gather stay on the CPU: %s", why)

        # 5. Charge deposition (CIC or TSC, selected by config)
        deposit_fn, interpolate_fn = _select_kernel(
            getattr(self.config, "kernel", "cic")
        )
        rho = deposit_fn(
            coords_rest, charges,
            self._grid_min, self._grid_max, self._n_grid,
        )

        # 6. Poisson solve in rest frame
        Ex_rest, Ey_rest, Ez_rest = self._solver.solve(rho)

        # 7. Interpolate E-field to particles (matching shape function)
        return interpolate_fn(
            Ex_rest, Ey_rest, Ez_rest,
            coords_rest, self._grid_min, self._grid_max, self._n_grid,
        )  # (N_alive, 3) in solver units

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Counters for the results provenance: Green's-function builds on
        the bunch grid and, when bunch-train images were engaged, on the
        3x-long companion grid."""
        out = {"green_builds": int(getattr(self._solver, "n_green_builds",
                                           0))}
        gpu_kicks = self._gpu_particle_kicks + (
            self._train_solver._gpu_particle_kicks
            if self._train_solver is not None else 0)
        if gpu_kicks:
            out["gpu_particle_kicks"] = int(gpu_kicks)
        if self._train_solver is not None:
            out["train_green_builds"] = int(getattr(
                self._train_solver._solver, "n_green_builds", 0))
        return out

    # ------------------------------------------------------------------
    def _macro_charges(self, beam) -> np.ndarray:
        """Charge of every alive macro-particle [C].

        Q = I / f_bunch per the TW manual ("FREQ command changes the R.F.
        frequency of the following structure, the beam frequency is not
        affected") and the partran SC DLL signature ("freq : beam
        frequency (Hz)").  After the FREQ-jump dphi rescale fix, this
        convention beats the prior cavity-freq choice on the
        MEBT+HWR+SSR1+SSR2 lattice: combined |σ LG/TW − 1|_avg drops from
        0.053 → 0.037, σ_y oscillation std collapses 4× (0.057 → 0.014).
        Residual ~3-4 % LG bias at SSR2 is the kernel calibration offset
        (separate concern, see project_lg_pic_kernel_calibration_offset.md).
        """
        n_alive = beam.n_alive
        from linac_gen.pic.macrocharge import macro_charge_for
        macro_charge = macro_charge_for(beam)   # shared convention
        if self._deposit_weights is None:
            return np.full(n_alive, macro_charge)
        # Bunch-train image factors / neighbour snapshots (multibunch
        # M5) — the only per-particle-charge consumer; every other
        # path stays on the scalar convention above.
        from linac_gen.pic.macrocharge import macro_charges_weighted
        if len(self._deposit_weights) != n_alive:
            raise ValueError(
                f"_deposit_weights length {len(self._deposit_weights)}"
                f" != n_alive {n_alive} — the train image machinery "
                "must build weights for exactly the alive stack")
        return macro_charges_weighted(beam, self._deposit_weights)

    # ------------------------------------------------------------------
    def _setup_grid(self, coords_rest: np.ndarray) -> None:
        """Set up or reuse the PIC grid.

        Fixed mode short-circuits after the first call (its length follows
        ``period_of``).  Adaptive mode recomputes extent every kick and either:
          * builds a fresh ``PoissonSolverFFT`` on the very first kick, or
          * calls ``solver.update_grid(...)`` to rebuild the Green's function
            in place on subsequent kicks (preserves backend, FFT plan cache,
            and device buffers — order-of-magnitude wall-time saving).
        """
        if (self._solver is not None and self.config.grid_mode == "fixed"
                and not self._extent_dirty):
            low, high, then = self._fitted
            stretch = then / self.period_of if then and self.period_of else 1.0
            if stretch != self._stretch:
                scale = np.array([1.0, 1.0, stretch])
                self._grid_min, self._grid_max = low * scale, high * scale
                self._stretch = stretch
                self._solver.update_grid(self._grid_min, self._grid_max)
            return

        extent = (self._extent_override if self._extent_override is not None
                  else self.config.grid_extent)
        self._extent_dirty = False
        std = np.std(coords_rest, axis=0)
        mean = np.mean(coords_rest, axis=0)
        half_size = extent * std
        half_size = np.maximum(half_size, 1e-6)  # prevent zero-size grid

        self._grid_min = mean - half_size
        self._grid_max = mean + half_size
        self._fitted = self._grid_min, self._grid_max, self.period_of
        self._stretch = 1.0
        self._n_grid = np.array(
            [self.config.nx, self.config.ny, self.config.nz], dtype=np.int64,
        )
        if self._solver is None:
            self._solver = PoissonSolverFFT(
                self._grid_min, self._grid_max, self._n_grid,
                use_gpu=getattr(self.config, "use_gpu", "auto"),
                green_kind=getattr(self.config, "green_kind", "igf"),
                green_build=getattr(self.config, "green_build", "exact"),
            )
        else:
            # Adaptive: reuse existing solver instance, just retarget the grid.
            self._solver.update_grid(self._grid_min, self._grid_max)
