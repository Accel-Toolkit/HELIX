# linac_gen/elements/field_map.py
"""FieldMap element — 1-D, 2-D cylindrical, and 1-D quad-gradient tracking.

Supports geometries:
  * 1  — 1-D on-axis tabulation; paraxial off-axis via Er = -(r/2)·dFz/dz
          and, for an RF electric map, Bθ = (r/2c²)·∂Ez/∂t (_paraxial_b_theta)
  * 4  — 2-D cyl E-type (rf_E) with bilinear (r, z) interpolation;
          optional Fq = Bθ (TM-mode cross-field component)
  * 5  — 2-D cyl B-type (rf_B) with bilinear (r, z) interpolation;
          optional Fq = Eθ (TE-mode cross-field component)
  * 9  — 1-D quad gradient G(z) in T/m; Bx = G·y, By = G·x

Phasor rules (TraceWin manual §18122):
  * static E or B : phasor = 1
  * RF electric   : phasor = cos(φ)
  * RF magnetic   : phasor = sin(φ)

Lorentz kick (engineering units):
  E in MV/m, B in T, positions in mm, angles in mrad, Δs in m.

    Δx' [rad] = q · Δs · E_x / (γβ² · mc²)
              + q · Δs · (y'·Bz − By) · 299.792458 / (γβ · mc²)
    Δy' [rad] = q · Δs · E_y / (γβ² · mc²)
              + q · Δs · (Bx − x'·Bz) · 299.792458 / (γβ · mc²)

where q is in units of e, mc² in MeV, and the factor 299.792458 = c/(10⁶)
converts B[T] to MV/m-equivalent units.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from linac_gen.core import momentum

from linac_gen.elements.base import FieldMapElement as FieldMapBase
from linac_gen.elements.base import angle_nearest, wrap_deg
from linac_gen.io.field_map_data import FieldMapData, FieldChannel
from linac_gen.io.tracewin_geom import Channel
from linac_gen.tracking.rk4 import numerical_jacobian_batched

# Speed-of-light conversion c [m/s] × 1e-6 [MeV/V].
# Ensures B[T] × _C_LIGHT is numerically equivalent to E[MV/m].
_C_LIGHT = 299.792458


def has_static_b(channels) -> bool:
    """True when one of *channels* (``Channel`` members) is a static magnetic
    field -- a solenoid, corrector or other magnet map.  The B_z turn of such
    a map is applied as an exact rotation (:func:`bz_turn`); maps with
    electric and RF channels only keep the explicit kick, bit for bit."""
    return any(ch.is_magnetic and ch.is_static for ch in channels)


def bz_turn(theta):
    """(c, s) of the B_z turn of (x', y') in one slice, as an exact rotation.

    ``theta = q * factor_B * B_z`` (rad) is the turn that the explicit kick
    x' += theta y', y' -= theta x' applies to first order; that kick also
    stretches (x', y') by sqrt(1 + theta**2) every slice, a first-order error
    that adds up through a solenoid.  The Cayley (Boris) form
    x'' = c x' + s y', y'' = -s x' + c y' with t = theta / 2,
    c = (1 - t**2) / (1 + t**2), s = 2 t / (1 + t**2) keeps the length of
    (x', y') exactly and turns by 2 atan(theta / 2) = theta - theta**3 / 12 + ...
    It uses no transcendental function, so the compiled steps
    (csrc/fieldmap_kernels.cpp: kd_step, fm1d_step) give the same bits.
    Works on floats and numpy arrays."""
    t = 0.5 * theta
    tt = t * t
    den = 1.0 + tt
    return (1.0 - tt) / den, (2.0 * t) / den


# The smallest (p_z / p)^2 of the exact static-magnetic step: a slope of 1000, 89.94 degrees to the axis.  A particle the
# field turns further does not go on along z (a magnetic mirror): the step leaves it with a slope at this limit, and
# lose_turned_back records it as lost there.
_PZ2_MIN = 1e-6
_TURNED_BACK = 0.999e6          # x'^2 + y'^2 (rad^2) of such a particle
_AT_LIMIT = 1e6                 # the slope x' (mrad) given to a particle the electric field stops


def exact_static_b(beam) -> bool:
    """Whether the slice of a static magnetic map follows the exact equation of motion (:func:`exact_kick`): with each
    particle's own momentum (``linac_gen.core.momentum``, the default), except for the probe particles a linear matrix
    is built from (``beam.linear_probe``) -- the matrix is the derivative on the axis, where the terms it lacks vanish
    (in a map that bends the beam they are the squares of the angle to the axis)."""
    return momentum.enabled() and not getattr(beam, "linear_probe", False)


def _to_momentum(xp, yp):
    """(u, v, w) of the slopes x', y' (mrad): u = p_x / p = x' / w, v = p_y / p = y' / w, w = sqrt(1 + x'^2 + y'^2)."""
    a = xp * 1e-3
    b = yp * 1e-3
    w = np.sqrt((1.0 + a * a) + b * b)
    return a / w, b / w, w


def _to_slopes(u, v):
    """The slopes (mrad) of u = p_x / p, v = p_y / p."""
    r = np.sqrt(np.maximum((1.0 - u * u) - v * v, _PZ2_MIN))
    return (u / r) * 1e3, (v / r) * 1e3


def static_b_step(xp, yp, turn, gx, gy):
    """The slopes x', y' (mrad) after one slice of a static magnetic field, from the exact equation of motion

        x'' = (q/p) w [y' Bz - (1 + x'^2) By + x' y' Bx],
        y'' = (q/p) w [-x' Bz + (1 + y'^2) Bx - x' y' By],      w = sqrt(1 + x'^2 + y'^2).

    A magnetic field keeps |p|, and for u = p_x / p = x' / w, v = p_y / p = y' / w the equation is simply
    du/dz = (q/p) (y' Bz - By), dv/dz = (q/p) (Bx - x' Bz): the slice turns (u, v) by ``turn * w`` (:func:`bz_turn`;
    the path is w times the slice), takes ``gy`` off u and adds ``gx`` to v; ``turn, gx, gy = (q/p) (Bz, Bx, By) dz``.
    For small slopes (w = 1) this is the turn and the kick of the slopes themselves, which HELIX applied to them up to
    1.26.2.  In a solenoid of a 30 keV line the particles spiral with some 100 mrad, and there the terms move the beam
    size by per cents."""
    u, v, w = _to_momentum(xp, yp)
    c, s = bz_turn(turn * w)
    return _to_slopes((c * u + s * v) - gy, (c * v - s * u) + gx)      # differences as the compiler forms them (NaN sign)


def static_b_unstep(xp, yp, turn, gx, gy):
    """The inverse of :func:`static_b_step`: the kick off, then the turn back by the same angle (the turn keeps
    u^2 + v^2, so w is found again).  A particle that no slope before the slice leads to comes out with a slope at the
    limit (``_PZ2_MIN``): it cannot have come along z."""
    u, v, _ = _to_momentum(xp, yp)
    u = u + gy
    v = v - gx
    c, s = bz_turn(turn / np.sqrt(np.maximum((1.0 - u * u) - v * v, _PZ2_MIN)))
    return _to_slopes(c * u - s * v, s * u + c * v)


def static_b_step_mid(xp, yp, turn, hx, hy):
    """:func:`static_b_step` for the drift-kick-drift step: half of the kick (``hx, hy = gx / 2, gy / 2``), the turn,
    the other half -- second order in the slice, and undone by the same function with ``-turn, -hx, -hy``.  A particle
    the first half turns back stays at the limit, wherever the rest of the step would take it."""
    u, v, _ = _to_momentum(xp, yp)
    u = u - hy
    v = v + hx
    q = (1.0 - u * u) - v * v
    c, s = bz_turn(turn / np.sqrt(np.maximum(q, _PZ2_MIN)))
    xq, yq = _to_slopes((c * u + s * v) - hy, (c * v - s * u) + hx)
    stop = q < _PZ2_MIN
    if np.any(stop):
        xs, ys = _to_slopes(u, v)
        xq = np.where(stop, xs, xq)
        yq = np.where(stop, ys, yq)
    return xq, yq


def _gamma_bg2(w_ref, off, mass):
    """gamma and (beta gamma)^2 of particles of kinetic energy ``w_ref + off`` (MeV); at or below zero ``w_ref``'s, as
    in ``momentum.beta_gamma_at``."""
    g1 = (w_ref + off) / mass
    g1 = np.where(g1 > 0.0, g1, w_ref / mass)
    gamma = 1.0 + g1
    return gamma, g1 * (gamma + 1.0)


def axial_kick(xp, yp, off, ez, w_ref, mass):
    """The slopes x', y' (mrad) of particles of kinetic energy ``w_ref + off`` after ``ez = q Ez dz`` (MeV) of a slice
    beside a static magnetic field: the energy grows by ``ez``, p_x and p_y stay, p_z^2 takes up the whole change of
    p^2 -- x' = p_x / p_z shrinks by p_z before / p_z after.  Exact, and undone by the same function with ``-ez`` from
    the energy it leaves.  Also returns which particles the field stops (nothing left of p_z^2, or of the energy): their
    slopes are as they came."""
    a = xp * 1e-3
    b = yp * 1e-3
    t = a * a + b * b
    on = (ez != 0.0) & (t < _TURNED_BACK)
    if not np.any(on):
        return xp, yp, on
    gamma, bg2 = _gamma_bg2(w_ref, off, mass)
    e = ez / mass
    q = 1.0 + ((e * (2.0 * gamma + e)) * (1.0 + t)) / bg2           # (p_z after / p_z before)^2
    stop = on & ((q < _PZ2_MIN) | (gamma + e <= 1.0))               # below no energy at all p^2 would grow again
    f = 1.0 / np.sqrt(np.where(on & ~stop, q, 1.0))
    return xp * f, yp * f, stop


def electric_kick(xp, yp, off, ex, ey, w_ref, mass):
    """The slopes x', y' (mrad) and the energy ``w_ref + off`` (MeV) of particles after the transverse electric field
    of a slice beside a static magnetic field, ``ex, ey = q (Ex, Ey) dz`` (MeV).  The field leaves p_z alone and does
    work on the particle: with the total energy E and the momentum p_e along the field (times c),

        dp_e/dz = k E,   dE/dz = k p_e,   k = q |E_perp| / (p_z c),

    a hyperbolic turn by k dz.  The Cayley form of it, as in :func:`bz_turn`, keeps E^2 - p_e^2 exactly, needs no
    transcendental function and is undone by the same function with ``-ex, -ey``; with t (1 + t^2 / 15) / (1 + 2 t^2 / 5)
    for tanh(t), t = k dz / 2, the angle is right to 1e-5 of itself at k dz = 1.  For a small slope and a weak field it
    is x' + q Ex dz / (p v).  A particle turned back keeps its slope, by which :func:`lose_turned_back` finds it; one
    that the field would give more than 4.6 p_z c in the slice comes out at the limit, as turned back."""
    a = xp * 1e-3
    b = yp * 1e-3
    t = a * a + b * b
    on = ((ex != 0.0) | (ey != 0.0)) & (t < _TURNED_BACK)
    if not np.any(on):
        return xp, yp, off
    gamma, bg2 = _gamma_bg2(w_ref, off, mass)
    pz = np.sqrt(bg2 / (1.0 + t))                                   # p_z / (m c)
    kx = ex / (mass * pz)
    ky = ey / (mass * pz)
    h = kx * kx + ky * ky
    f = (1.0 + h / 60.0) / (1.0 + h / 10.0)                         # 2 tanh(k dz / 2) / (k dz)
    kx = kx * f
    ky = ky * f
    g = a * kx + b * ky
    h = kx * kx + ky * ky
    den = 1.0 - 0.25 * h
    s = (0.5 * g + gamma / pz) / den
    xq = xp + (kx * s) * 1e3
    yq = yp + (ky * s) * 1e3
    oq = off + mass * ((pz * g + (0.5 * h) * gamma) / den)
    far = den <= 0.0
    if np.any(far):
        xq, yq, oq = np.where(far, _AT_LIMIT, xq), np.where(far, 0.0, yq), np.where(far, off, oq)
    return np.where(on, xq, xp), np.where(on, yq, yp), np.where(on, oq, off)


def exact_kick(xp, yp, off, E, B, charge, ds_m, mass, w_start, dW_ref):
    """The slopes x', y' (mrad) and the energy offset ``off`` (MeV) after the kick of one slice of a map with a static
    magnetic field, from the whole Lorentz force of the fields ``E`` (MV/m) and ``B`` (T) at each particle: the axial
    electric field (:func:`axial_kick`), the magnetic field with the momentum it leaves (:func:`static_b_step`), the
    transverse electric field and its work (:func:`electric_kick`).  The offsets count from the reference: ``w_start``
    before the slice, ``w_start + dW_ref`` after it.  A particle turned to 90 degrees or back, or stopped, comes out
    with a slope at the limit (:func:`turned_back`), a stopped one with the energy it came with."""
    ez = charge * E[2] * ds_m
    w_end = w_start + dW_ref
    xq, yq, stop = axial_kick(xp, yp, off, ez, w_start, mass)
    halted = np.any(stop)
    oq = off + ((np.where(stop, 0.0, ez) if halted else ez) - dW_ref)
    beta, gamma = momentum.beta_gamma_at(w_end, mass, oq)
    fb = ds_m * _C_LIGHT / (gamma * beta * mass)
    xq, yq = static_b_step(xq, yq, charge * (fb * B[2]), charge * (fb * B[0]), charge * (fb * B[1]))
    xq, yq, o2 = electric_kick(xq, yq, oq, charge * E[0] * ds_m, charge * E[1] * ds_m, w_end, mass)
    if halted:
        return np.where(stop, _AT_LIMIT, xq), np.where(stop, 0.0, yq), np.where(stop, oq, o2)
    return xq, yq, o2


def exact_unkick(xp, yp, off, E, B, charge, ds_m, mass, w_start, dW_ref):
    """The inverse of :func:`exact_kick`.  Particles that no slope and energy before the slice lead to come out with a
    slope at the limit: they cannot have come along z."""
    ez = charge * E[2] * ds_m
    w_end = w_start + dW_ref
    xq, yq, oq = electric_kick(xp, yp, off, -(charge * E[0] * ds_m), -(charge * E[1] * ds_m), w_end, mass)
    far = turned_back(xq, yq)                                       # at the limit, wherever the field turns it next
    beta, gamma = momentum.beta_gamma_at(w_end, mass, oq)
    fb = ds_m * _C_LIGHT / (gamma * beta * mass)
    xq, yq = static_b_unstep(xq, yq, charge * (fb * B[2]), charge * (fb * B[0]), charge * (fb * B[1]))
    xq, yq, stop = axial_kick(xq, yq, oq, -ez, w_end, mass)
    stop = stop | far
    if np.any(stop):
        xq, yq, ez = np.where(stop, _AT_LIMIT, xq), np.where(stop, 0.0, yq), np.where(stop, 0.0, ez)
    return xq, yq, oq - (ez - dW_ref)


def exact_kick_mid(xp, yp, off, E, B, charge, ds_m, mass, w_ref):
    """:func:`exact_kick` for the drift-kick-drift step: half of the axial and of the transverse electric field, the
    magnetic field (:func:`static_b_step_mid`), the other halves in turn -- second order in the slice, and undone by
    the same function with the signs of ``E`` and ``B`` turned.  All offsets count from ``w_ref``."""
    hx, hy, hz = (charge * E[0] * ds_m) * 0.5, (charge * E[1] * ds_m) * 0.5, (charge * E[2] * ds_m) * 0.5
    xq, yq, stop = axial_kick(xp, yp, off, hz, w_ref, mass)
    xq, yq, oq = electric_kick(xq, yq, off + hz, hx, hy, w_ref, mass)
    stop = stop | turned_back(xq, yq)                               # at the limit, wherever the field turns it next
    beta, gamma = momentum.beta_gamma_at(w_ref, mass, oq)
    fb = ds_m * _C_LIGHT / (gamma * beta * mass)
    xq, yq = static_b_step_mid(xq, yq, charge * (fb * B[2]), (charge * (fb * B[0])) * 0.5, (charge * (fb * B[1])) * 0.5)
    xq, yq, oq = electric_kick(xq, yq, oq, hx, hy, w_ref, mass)
    xq, yq, late = axial_kick(xq, yq, oq, hz, w_ref, mass)
    oq = oq + hz
    stop = stop | late
    if np.any(stop):
        return np.where(stop, _AT_LIMIT, xq), np.where(stop, 0.0, yq), np.where(stop, off, oq)
    return xq, yq, oq


def exact_slice(beam, alive, E, B, ds, w_start, dW_ref, clock, name) -> None:
    """The particle part of a kick-drift slice of ``ds`` (mm) of a map with a static magnetic field: :func:`exact_kick`,
    the drift, each particle's own time of flight against the reference ``clock`` (``momentum.phase_slip_deg``), and
    the particles that do not go on along z (:func:`lose_turned_back`)."""
    P, sp, ds_m = beam.particles, beam.ref.species, ds * 1e-3
    xp, yp, off = exact_kick(P[alive, 1], P[alive, 3], P[alive, 5], E, B, sp.charge, ds_m, sp.mass, w_start, dW_ref)
    P[alive, 1], P[alive, 3], P[alive, 5] = xp, yp, off
    P[alive, 0] += xp * ds_m
    P[alive, 2] += yp * ds_m
    if clock.wavelength > 0:
        P[alive, 4] += momentum.phase_slip_deg(clock, off, ds, (xp * xp + yp * yp) * 1e-6)
    lose_turned_back(beam, alive, name, ds_m)


def exact_unslice(beam, alive, E, B, ds, ref_entry, dW_ref, name) -> None:
    """The kick of :func:`exact_slice` undone (:func:`exact_unkick`), once the time of flight and the drift are off;
    ``ref_entry``: the reference in front of the slice."""
    P, sp = beam.particles, beam.ref.species
    P[alive, 1], P[alive, 3], P[alive, 5] = exact_unkick(
        P[alive, 1], P[alive, 3], P[alive, 5], E, B, sp.charge, ds * 1e-3, sp.mass, ref_entry.w_kin, dW_ref)
    lose_turned_back(beam, alive, name, 0.0, ref_entry)


def turned_back(xp, yp):
    """Which of the slopes x', y' (mrad) are at the limit of the exact step: particles turned to 90 degrees or back, or
    stopped."""
    return (xp * xp + yp * yp) * 1e-6 >= _TURNED_BACK


def lose_turned_back(beam, alive, name, drift_m, ref_entry=None) -> None:
    """Record as lost the particles a map with a static magnetic field has just turned to 90 degrees or back, or
    stopped (their slope is at the limit), where they were before the slice's last drift of ``drift_m`` (m).  They do
    not reach the next slice; carried on with that slope they would spoil the beam's sizes and its space charge.  In a
    backward step they are particles that cannot have come through the map; ``ref_entry``, the reference in front of
    the slice, then gives the place and the energy."""
    P = beam.particles
    turned = turned_back(P[alive, 1], P[alive, 3])
    if np.any(turned):
        ref = beam.ref if ref_entry is None else ref_entry
        for i in np.flatnonzero(alive)[turned]:
            P[i, 0] -= P[i, 1] * drift_m
            P[i, 2] -= P[i, 3] * drift_m
            beam.record_loss(int(i), ref.s, name, w_ref=ref.w_kin)


# The particle part of a slice of a 1-D on-axis map (geometry 1) in the
# compiled kernel (linac_gen._fieldmap_kernels.fm1d_step), bit for bit,
# on the HELIX thread setting; LINAC_GEN_FIELDMAP1D_KERNEL=0, or a module
# built without it, keeps the numpy code (tests/elements/test_fieldmap1d_step.py).
# Looked up at the first such slice, not on import (every deck parse imports
# this module), and never by importing torch: on macOS the kernel binds the
# OpenMP runtime torch loads (as in field_map_3d.py), so until something has
# imported torch -- a PIC run's solver, a 3-D map -- the numpy code runs and
# the lookup is tried again at the next slice.
_fm1d_kernel = None                 # the kernel; False: none to be had


def _fm1d_lookup():
    """The 1-D step kernel, or None: none yet (see above), no module, or a
    module built before it."""
    global _fm1d_kernel
    kernel = _fm1d_kernel
    if kernel is None:
        if sys.platform == "darwin" and "torch" not in sys.modules:
            return None
        try:
            from linac_gen._fieldmap_kernels import fm1d_step as kernel
        except ImportError:
            kernel = False
        else:
            from linac_gen.parallel.threads import sync_kernels
            sync_kernels()
        _fm1d_kernel = kernel
    return kernel or None


_BZ_TURN_KERNEL = None


def _kernel_has_bz_turn() -> bool:
    """True when the compiled module applies the exact B_z turn (its steps
    take ``turn=``); a module built before it has no ``bz_turn`` attribute.
    A failed import is not cached: on macOS the module loads only after
    torch."""
    global _BZ_TURN_KERNEL
    if _BZ_TURN_KERNEL is None:
        try:
            import linac_gen._fieldmap_kernels as _k
        except ImportError:
            return False
        _BZ_TURN_KERNEL = bool(getattr(_k, "bz_turn", False))
    return _BZ_TURN_KERNEL


_EXACT_KERNEL = None


def _kernel_has_exact_kick() -> bool:
    """True when the compiled module's steps take ``exact=`` (the whole Lorentz force in a map with a static magnetic
    field, :func:`exact_kick`); with a module built before it the numpy step runs.  A failed import is not cached (on
    macOS the module loads only after torch)."""
    global _EXACT_KERNEL
    if _EXACT_KERNEL is None:
        try:
            import linac_gen._fieldmap_kernels as _k
        except ImportError:
            return False
        _EXACT_KERNEL = bool(getattr(_k, "exact_kick", False))
    return _EXACT_KERNEL


_EACH_KERNEL = None


def _kernel_has_each_momentum() -> bool:
    """True when the compiled module's steps take each particle's own beta, gamma (``each=``,
    linac_gen.core.momentum); a module built before it has no ``each_momentum`` attribute and the numpy step
    runs.  A failed import is not cached (on macOS the module loads only after torch)."""
    global _EACH_KERNEL
    if _EACH_KERNEL is None:
        try:
            import linac_gen._fieldmap_kernels as _k
        except ImportError:
            return False
        # the 1-D step's damping at the step's start (w_damp=) came with the second build
        _EACH_KERNEL = bool(getattr(_k, "each_momentum_damp_start", False))
    return _EACH_KERNEL


def _bilinear_2d(Fz_grid: np.ndarray, r_axis: np.ndarray, z_axis: np.ndarray,
                 r: float, z: float) -> float:
    """Bilinear interpolation on a 2-D (r, z) grid.

    ``Fz_grid`` must be laid out as ``(n_r, n_z)`` — i.e. first index is r,
    second is z.  Out-of-range values are clamped to the boundary edge.
    Returns 0.0 if *Fz_grid* is None.
    """
    if Fz_grid is None:
        return 0.0
    r = float(np.clip(r, r_axis[0], r_axis[-1]))
    z = float(np.clip(z, z_axis[0], z_axis[-1]))
    ir = int(np.searchsorted(r_axis, r)) - 1
    iz = int(np.searchsorted(z_axis, z)) - 1
    ir = max(0, min(ir, len(r_axis) - 2))
    iz = max(0, min(iz, len(z_axis) - 2))
    r0, r1 = r_axis[ir], r_axis[ir + 1]
    z0, z1 = z_axis[iz], z_axis[iz + 1]
    tr = 0.0 if r1 == r0 else (r - r0) / (r1 - r0)
    tz = 0.0 if z1 == z0 else (z - z0) / (z1 - z0)
    v00 = Fz_grid[ir,     iz]
    v10 = Fz_grid[ir + 1, iz]
    v01 = Fz_grid[ir,     iz + 1]
    v11 = Fz_grid[ir + 1, iz + 1]
    return float((1 - tr) * (1 - tz) * v00 + tr * (1 - tz) * v10
                 + (1 - tr) * tz * v01 + tr * tz * v11)


def _normalize_2d_grid(grid: np.ndarray, r_axis: np.ndarray,
                       z_axis: np.ndarray) -> np.ndarray:
    """Return *grid* in (n_r, n_z) layout, transposing if needed.

    The FieldChannel stores Fz in whichever layout the reader used.
    Detect which index aligns with r and which with z, and return (n_r, n_z).
    """
    if grid is None:
        return None
    nr, nz = len(r_axis), len(z_axis)
    if grid.shape == (nr, nz):
        return grid
    if grid.shape == (nz, nr):
        return grid.T
    # Last resort: trust shape[0] == nz → transpose
    if grid.shape[0] == nz:
        return grid.T
    return grid


from linac_gen.elements.mixins import Misalignment, FieldError


# How a field map's ``phase`` sets the phase of its RF channels: its ``p_flag``.  The
# numbers are HELIX's own; the P of a TraceWin FIELD_MAP card is read and written
# through ``p_flag_of_card`` and ``card_p``.
P_CLOCK = 0       # added to the line's running clock ``ref.phi_s``, signed charge (card P = 1)
P_SYNC = 1        # the synchronous phase (SET_SYNC_PHASE)
P_ENTRANCE = 2    # the RF phase as the reference enters the map, |q| (card P = 0)


def has_rf_channel(channels) -> bool:
    """Whether a map has a channel its ``phase`` acts on (RF E or RF B)."""
    return any(not ch.is_static for ch in channels)


def p_flag_of_card(p: int) -> int:
    """``p_flag`` of an RF map whose TraceWin card has ``P = p`` and no
    SET_SYNC_PHASE before it."""
    return P_CLOCK if int(p) == 1 else P_ENTRANCE


def card_p(p_flag: int) -> int:
    """The ``P`` a TraceWin card of an RF map with this ``p_flag`` carries.  A
    SET_SYNC_PHASE card before it decides for ``P_SYNC`` (TraceWin then ignores P)."""
    return 0 if int(p_flag) == P_ENTRANCE else 1


def clock_slip_deg(pin: float | None, at_entrance: float, ref) -> float:
    """How far a cavity held on the RF clock of a design pass is off for a reference
    that enters it at the clock ``at_entrance``, within half a turn.  ``pin`` is the
    clock it was entered at on that pass; None, a cavity that is not held: 0.  What
    ``RFGap._operating_phase`` does for a thin gap.  Below 1e-6 deg it is the rounding
    of the clock (a group's later maps are reached in other steps by its matrices than
    by its reference): 0, so that the design run itself stays bit-identical."""
    if pin is None:
        return 0.0
    slip = at_entrance + float(getattr(ref, "rf_rephase", 0.0)) - float(pin)
    slip = (slip + 180.0) % 360.0 - 180.0
    return slip if abs(slip) > 1e-6 else 0.0


def synchronous_phase_deg(fmap, ref) -> float | None:
    """The synchronous phase (deg, 0 = crest) an RF map works at for a reference that
    enters it in the state ``ref``, on the map's clock: the phase of its voltage
    integral, which SET_SYNC_PHASE sets and TraceWin lists.  Nothing on the map or
    ``ref`` changes.  None for a map with no RF electric field or no voltage."""
    if not any(ch.is_electric and not ch.is_static for ch in fmap.field_data.channels):
        return None
    entrance = fmap.effective_phase + float(getattr(ref, "rf_shift", 0.0))
    if fmap.p_flag == P_SYNC:
        entrance += clock_slip_deg(fmap.sync_clock_pin, ref.phi_s, ref)
        if fmap.sync_phase_pin is None:
            return entrance                         # (calibrated for this reference)
        entrance -= float(fmap.sync_phase_pin)
    elif fmap.p_flag == P_ENTRANCE:
        entrance += 180.0 if ref.species.charge < 0 else 0.0
        entrance += clock_slip_deg(fmap.sync_phase_pin, ref.phi_s, ref)
    else:
        entrance += ref.phi_s + float(getattr(ref, "rf_rephase", 0.0))
    re_v, im_v = fmap._probe_voltage_integral(ref, entrance)
    if re_v == 0.0 and im_v == 0.0:
        return None
    phi = entrance + float(np.rad2deg(np.arctan2(im_v, re_v)))
    return (phi + 180.0) % 360.0 - 180.0


class FieldMap(FieldMapBase, Misalignment, FieldError):
    """Element tracked through an external field map.

    Handles 1-D (geometry=1), 2-D cylindrical (geometry=4 or 5), and
    1-D quad-gradient (geometry=9) channels.  For 3-D Cartesian maps
    use :class:`~linac_gen.elements.field_map_3d.FieldMap3D`.

    Parameters
    ----------
    name : str
        Element name.
    length : float
        Physical length (mm).
    field_data : FieldMapData
        Field data; each channel's geometry must be 1, 4, 5, or 9.
    scale : float
        Global field amplitude multiplier.
    kb : float
        Additional magnetic-channel amplitude factor (default 1.0).
    ke : float
        Additional electric-channel amplitude factor (default 1.0).
    ki : float
        Space-charge compensation intensity factor (default 0.0).
    ka : int
        Aperture flag (default 1).
    phase : float
        RF phase offset in degrees.
    frequency : float
        RF frequency in MHz.
    aperture : float
        Aperture radius (mm); 0 = no check.
    n_steps : int
        Number of integration sub-steps.
    p_flag : int
        How ``phase`` sets the RF phase: ``P_CLOCK`` (0, the default), ``P_SYNC``
        (1) or ``P_ENTRANCE`` (2) -- see :meth:`_phi_sync_rad`.
    """

    # Matrix-affecting params for the opt-in `get_element_matrix(cache=)`
    # path.  fitted_matrix runs an RK4 jacobian through the 1-D / 2-D
    # field map — it reads length, scale, ke, kb, ki, ka, phase,
    # frequency, voltage_rel, phase_offset, frequency_offset, n_steps,
    # p_flag.  field_data is immutable per-instance.
    _cache_keys: tuple[str, ...] = (
        "length", "scale", "phase", "phase_offset",
        "frequency", "frequency_offset",
        "ke", "kb", "ki", "ka", "voltage_rel", "n_steps", "p_flag",
        "sync_phase_pin", "sync_clock_pin",
    )

    # Frozen RF (reliability campaigns, linac_gen/reliability/pins.py): the clock
    # this map was entered at on the design pass.  With it a cavity
    # whose phase counts from the beam's arrival stays on the RF clock: a beam that
    # arrives late finds its phase off by the delay.  None: not held.  (On a map of
    # a group read from a P = 1 card: the flight to its start on that pass.)
    sync_clock_pin: float | None = None

    # Multibunch hybrid-replay channel (linac_gen/train/replay.py):
    # static transverse HOM kick [mrad] consumed once at element ENTRY
    # by the Tracker, applied to every alive particle.  Class-level
    # default 0.0 = inert (normal runs bit-identical); set only by the
    # M6 replay override transport and cleared by its teardown.
    hom_kick_x: float = 0.0
    hom_kick_y: float = 0.0

    def __init__(self, name: str, length: float, field_data: FieldMapData,
                 scale: float = 1.0,
                 kb: float = 1.0, ke: float = 1.0,
                 ki: float = 0.0, ka: int = 1,
                 phase: float = 0.0, frequency: float = 0.0,
                 aperture: float = 0.0, n_steps: int = 100,
                 p_flag: int = 0,
                 dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                 tilt_deg: float = 0.0,
                 pitch_deg: float = 0.0, yaw_deg: float = 0.0,
                 voltage_rel: float = 0.0,
                 phase_offset: float = 0.0,
                 frequency_offset: float = 0.0,
                 field_file: str | None = None, geom: int | None = None):
        super().__init__(name=name, length=length, aperture=aperture,
                         n_steps=n_steps)
        self.field_data = field_data
        self.scale = scale
        self.kb = kb
        self.ke = ke
        self.ki = ki
        self.ka = ka
        self.phase = phase
        self.frequency = frequency
        self.p_flag = p_flag
        # Provenance for round-tripping back to a FIELD_MAP .dat card: the
        # resolved field-file prefix and the raw geom code (set by the parser
        # via field_map_factory).  None for programmatically-built maps, in
        # which case the writer falls back to a comment instead of a card.
        self.field_file = field_file
        self.geom = geom
        self._z_map_start = float(field_data.z[0])
        self._z_map_end = float(field_data.z[-1])
        self._step_idx = 0
        # Scan-fit SET_SYNC_PHASE offset ψ (deg) — populated lazily at
        # first track_rk4/advance_ref call when p_flag=1.
        self._sync_offset_deg: float | None = None
        self._phi_s_at_entrance: float = 0.0
        self._init_misalignment(dx=dx, dy=dy, dz=dz, tilt_deg=tilt_deg,
                                pitch_deg=pitch_deg, yaw_deg=yaw_deg)
        # Cavity-style errors: voltage_rel multiplies ke/kb (E and B amplitudes),
        # phase_offset adds to phase, frequency_offset adds to frequency.
        # Multibunch train mode: design-pass SET_SYNC_PHASE pin (see _calibrate_sync_phase); None = normal lazy calibration.
        self.sync_phase_pin = None
        self._init_field_error(voltage_rel=voltage_rel,
                               phase_offset=phase_offset,
                               frequency_offset=frequency_offset)

    @property
    def effective_phase(self) -> float:
        return self.phase + self.phase_offset

    @property
    def effective_frequency(self) -> float:
        return self.frequency + self.frequency_offset

    @property
    def effective_ke(self) -> float:
        return self.ke * (1.0 + self.voltage_rel)

    @property
    def effective_kb(self) -> float:
        return self.kb * (1.0 + self.voltage_rel)
        # Scan-fit SET_SYNC_PHASE offset ψ (deg) — populated lazily at
        # first track_rk4/advance_ref call when p_flag=1.
        self._sync_offset_deg: float | None = None

    # ------------------------------------------------------------------ #
    #  Class method constructors
    # ------------------------------------------------------------------ #

    @classmethod
    def from_file(cls, name: str, filepath: str, length: float = None,
                  scale: float = 1.0,
                  kb: float = 1.0, ke: float = 1.0,
                  ki: float = 0.0, ka: int = 1,
                  phase: float = 0.0,
                  frequency: float = 0.0, aperture: float = 0.0,
                  n_steps: int = 100, fm_type: int = 1,
                  p_flag: int = 0) -> "FieldMap":
        """Create a FieldMap element from a field map file.

        Parameters
        ----------
        name : str
            Element name.
        filepath : str
            Path to the field map file (.edz or .csv).
        length : float, optional
            Physical length (mm).  If *None*, inferred from ``z[-1] - z[0]``
            in the field data.
        scale : float
            Field amplitude scaling factor.
        phase : float
            RF phase offset (degrees).
        frequency : float
            RF frequency (MHz).
        aperture : float
            Aperture radius (mm).
        n_steps : int
            Number of integration sub-steps.
        fm_type : int
            Field map type: 1 = 1D, 2 = 2D electric, 7 = 2D E+B.

        Returns
        -------
        FieldMap
        """
        from linac_gen.io.field_map_reader import read_field_map
        fdata = read_field_map(filepath, fm_type=fm_type)
        if length is None:
            length = float(fdata.z[-1] - fdata.z[0])
        return cls(name=name, length=length, field_data=fdata, scale=scale,
                   kb=kb, ke=ke, ki=ki, ka=ka,
                   phase=phase, frequency=frequency, aperture=aperture,
                   n_steps=n_steps, p_flag=p_flag)

    # ------------------------------------------------------------------ #
    #  Back-compat interpolation helper (used by legacy tests)
    # ------------------------------------------------------------------ #

    def _interpolate_Ez(self, z_pos: float) -> float:
        """Linearly interpolate Ez on axis at position *z_pos* (mm).

        For 1-D maps Ez is a 1-D array.  For 2-D (cylindrical) maps the
        on-axis (r=0) slice is used.  Back-compat with legacy callers.
        """
        fd = self.field_data
        ez = fd.Ez
        if ez is None:
            return 0.0
        z_arr = fd.z
        ez1d = ez if ez.ndim == 1 else ez[0, :]
        return float(np.interp(z_pos, z_arr, ez1d, left=0.0, right=0.0))

    # ------------------------------------------------------------------ #
    #  Internal helpers — channel dispatch
    # ------------------------------------------------------------------ #

    def _phi_sync_rad(self, ref, phi_s_midpoint_deg: float) -> float:
        """Synchronous phase in radians at the slice midpoint.

        * ``P_CLOCK`` (0): φ_sync = element.phase + phi_s_midpoint, the line's
          running clock -- what TraceWin does for a card with P = 1.
        * ``P_SYNC`` (1, SET_SYNC_PHASE): use the scan-fit offset ψ
          pre-computed by :meth:`_calibrate_sync_phase`.
              phi_sync_rad = (self.phase − ψ) + (phi_s_midpoint − its value at the entrance).
        * ``P_ENTRANCE`` (2): φ_sync = element.phase + (phi_s_midpoint − its value at
          the entrance), + 180° for a negative charge -- a TraceWin card with P = 0.
        """
        # SET_BEAM_PHASE_ERROR: its RF shift on the phase the beam sees; its
        # correction on the clock, read here only where the clock itself is
        shift = float(getattr(ref, "rf_shift", 0.0))
        if self.p_flag == 1:
            offset = getattr(self, "_sync_offset_deg", None) or 0.0
            internal = phi_s_midpoint_deg - self._phi_s_at_entrance
            if self.sync_clock_pin is not None:
                internal += clock_slip_deg(self.sync_clock_pin, self._phi_s_at_entrance, ref)
            return (self.effective_phase - offset + internal + shift) * (np.pi / 180.0)
        if self.p_flag == P_ENTRANCE:
            # TraceWin's P = 0: the phase is the RF phase as the reference enters the
            # map, whatever its arrival, and the RF force takes |q| -- for a negative
            # charge half a turn on the signed q(E + v x B) used everywhere here
            internal = phi_s_midpoint_deg - self._phi_s_at_entrance
            flip = 180.0 if ref.species.charge < 0 else 0.0
            slip = clock_slip_deg(self.sync_phase_pin, self._phi_s_at_entrance, ref)
            return (self.effective_phase + internal + shift + flip + slip) * (np.pi / 180.0)
        rephase = float(getattr(ref, "rf_rephase", 0.0))
        return (self.effective_phase + phi_s_midpoint_deg + rephase + shift) * (np.pi / 180.0)

    # -- Iterative self-consistent SET_SYNC_PHASE calibration ------------
    def _probe_voltage_integral(self, ref_entry,
                                 phi_input_deg: float) -> tuple[float, float]:
        """Integrate V_c = Σ q·E_z·e^{i·φ_gen(z)}·ds with self-consistent
        β-evolution of the reference.  See the matching docstring on
        ``FieldMap3D._probe_voltage_integral``.
        """
        rf = ref_entry.copy()
        rf.phi_s = 0.0
        n = self.n_steps
        ds = self.length / n
        ds_m = ds * 1e-3
        charge = rf.species.charge
        phi_input_rad = phi_input_deg * np.pi / 180.0
        Re_V = 0.0
        Im_V = 0.0
        for i in range(n):
            z_pos = self._z_map_start + (i + 0.5) * ds
            if rf.wavelength > 0:
                dphi_to_mid = 180.0 * ds / (rf.beta * rf.wavelength)
            else:
                dphi_to_mid = 0.0
            phi_s_mid_rad = (rf.phi_s + dphi_to_mid) * np.pi / 180.0
            Ez_sum = 0.0
            for ch_enum, ch in self.field_data.channels.items():
                if not ch_enum.is_electric:
                    continue
                if ch.geometry == 9:
                    continue
                Fz_ax = self._sample_Fz_on_axis(ch, z_pos)
                scale = self._scale(ch_enum, ch)
                Ez_sum += Fz_ax * scale
            dW_slice = charge * Ez_sum * np.cos(phi_input_rad + phi_s_mid_rad) * ds_m
            Re_V += charge * Ez_sum * np.cos(phi_s_mid_rad) * ds_m
            Im_V += charge * Ez_sum * np.sin(phi_s_mid_rad) * ds_m
            rf.w_kin += dW_slice
            rf.s += ds
            if rf.wavelength > 0:
                rf.phi_s += 360.0 * ds / (rf.beta * rf.wavelength)
        return Re_V, Im_V

    def _calibrate_sync_phase(self, ref_entry,
                               tol_deg: float = 0.005,
                               max_iter: int = 30) -> None:
        """Iterative self-consistent SET_SYNC_PHASE calibration, probed at
        the actual operating point.  See the matching docstring on
        ``FieldMap3D._calibrate_sync_phase``."""
        if self.p_flag != 1 or getattr(self, "_sync_offset_deg", None) is not None:
            return
        pin = getattr(self, "sync_phase_pin", None)
        if pin is not None:
            # Multibunch/train mode: the LLRF fixes the operating point
            # from the DESIGN pass; later passes must not re-fit psi
            # against a loaded (perturbed) voltage.  reset_run_state()
            # clears _sync_offset_deg but never the pin.
            self._sync_offset_deg = float(pin)
            return
        theta_s = float(self.effective_phase)
        psi = 0.0
        relax = 0.7
        for _ in range(max_iter):
            re_v, im_v = self._probe_voltage_integral(ref_entry, theta_s - psi)
            # psi and psi_new are angles: take psi_new on the branch
            # nearest psi, or near +-180 deg the relaxation below averages
            # across the wrap, never converges, and leaves a phase that
            # can be ~100 deg off (a decelerating cavity)
            psi_new = angle_nearest(
                float(np.rad2deg(np.arctan2(im_v, re_v))), psi)
            if abs(psi_new - psi) < tol_deg:
                psi = psi_new
                break
            psi = (1.0 - relax) * psi + relax * psi_new
        self._sync_offset_deg = wrap_deg(float(psi))

    def _scale(self, ch_enum: Channel, ch: FieldChannel) -> float:
        """Combined amplitude: global scale × k_e/k_b × 1/norm_factor.

        Uses ``effective_ke`` / ``effective_kb`` so the per-seed
        ``voltage_rel`` cavity-amplitude error is honoured by every
        physics path (RK4, slice fits, advance_ref).
        """
        k = self.effective_ke if ch_enum.is_electric else self.effective_kb
        return (k / ch.norm_factor) * self.scale

    def _sample_Fz_on_axis(self, ch: FieldChannel, z_pos: float) -> float:
        """On-axis longitudinal field at *z_pos* [mm] for channel *ch*."""
        g = ch.geometry
        if g == 1 or g == 9:
            # 1-D: Fz is a 1-D array
            return float(np.interp(z_pos, ch.z, ch.Fz, left=0.0, right=0.0))
        if g in (4, 5):
            # 2-D cyl: on-axis = r=0 slice.  Determine layout.
            fz_nr = _normalize_2d_grid(ch.Fz, ch.r, ch.z)
            # fz_nr[0, :] is the r=0 (on-axis) slice
            return float(np.interp(z_pos, ch.z, fz_nr[0, :],
                                   left=0.0, right=0.0))
        if g == 7:
            raise ValueError(
                "FieldMap doesn't handle geometry=7 (3-D Cartesian); "
                "use FieldMap3D."
            )
        raise ValueError(f"FieldMap doesn't handle geometry {g} on-axis")

    def _sample_cart(self, ch: FieldChannel,
                     xs: np.ndarray, ys: np.ndarray,
                     z_pos: float) -> tuple:
        """Return (Fx, Fy, Fz) arrays at each particle position.

        All arrays have shape (n_particles,).

        Geometry dispatch
        -----------------
        * 1 — on-axis Fz via np.interp; paraxial Fr = -(r/2)·dFz/dz,
              decomposed as Fx = Fr·x/r, Fy = Fr·y/r.
        * 4 or 5 — bilinear Fz(r, z) and Fr(r, z) from the (n_r, n_z)
              grid, decomposed to Cartesian.
        * 9 — 1-D quad gradient: Bx = G·y, By = G·x, Bz = 0.
        * 7 — 3-D Cartesian: raise; belongs to FieldMap3D.
        """
        g = ch.geometry
        n = len(xs)

        if g == 1:
            return self._sample_cart_1d(ch, xs, ys, z_pos)

        if g in (4, 5):
            return self._sample_cart_2d_cyl(ch, xs, ys, z_pos)

        if g == 9:
            return self._sample_cart_quad_grad(ch, xs, ys, z_pos)

        if g == 7:
            raise ValueError(
                "FieldMap._sample_cart: geometry=7 (3-D Cartesian) belongs "
                "to FieldMap3D, not FieldMap."
            )
        raise ValueError(f"FieldMap._sample_cart: unsupported geometry {g}")

    def _sample_cart_1d(self, ch: FieldChannel,
                        xs: np.ndarray, ys: np.ndarray,
                        z_pos: float) -> tuple:
        """Geometry=1: on-axis + paraxial off-axis (no *1e-3 bug)."""
        # On-axis longitudinal
        Fz_on = float(np.interp(z_pos, ch.z, ch.Fz, left=0.0, right=0.0))
        n = len(xs)
        Fz_arr = np.full(n, Fz_on)

        # Radial component from paraxial expansion: Fr = -(r/2)·dFz/dz
        # Units: r in mm, Fz in MV/m (or T), z in mm.
        # dFz/dz has units of (MV/m)/mm (or T/mm).
        # Fr = -(r_mm / 2) × dFz/dz_(MV/m/mm) has units MV/m (or T). Correct.
        dFz_dz = float(np.interp(
            z_pos, ch.z,
            np.gradient(ch.Fz, ch.z),
            left=0.0, right=0.0,
        ))
        rs = np.hypot(xs, ys)
        Fr_arr = -0.5 * rs * dFz_dz   # MV/m or T — no 1e-3 factor

        # Decompose Fr into Cartesian (avoid division by zero at r=0)
        safe_r = np.where(rs > 1e-12, rs, 1.0)
        Fx_arr = Fr_arr * (xs / safe_r)
        Fy_arr = Fr_arr * (ys / safe_r)
        # At exact r=0 the kick should be zero regardless of x/y ratio
        zero_mask = rs < 1e-12
        Fx_arr = np.where(zero_mask, 0.0, Fx_arr)
        Fy_arr = np.where(zero_mask, 0.0, Fy_arr)
        return Fx_arr, Fy_arr, Fz_arr

    def _sample_cart_exact(self, ch_enum: Channel, ch: FieldChannel, xs: np.ndarray, ys: np.ndarray, z_pos: float,
                           freq_mhz: float | None = None) -> tuple:
        """:meth:`_sample_cart` for the exact step beside a static magnetic field (:func:`exact_kick`): with the part of
        E_z off the axis of a 1-D electric map (:meth:`_ez_r2`)."""
        Fx, Fy, Fz = self._sample_cart(ch, xs, ys, z_pos)
        if ch.geometry == 1 and ch_enum.is_electric:
            rs = np.hypot(xs, ys)
            Fz = Fz + self._ez_r2(ch_enum, ch, z_pos, freq_mhz) * (rs * rs)
        return Fx, Fy, Fz

    def _ez_r2(self, ch_enum: Channel, ch: FieldChannel, z_pos: float, freq_mhz: float | None = None) -> float:
        """The factor of r^2 in E_z of a 1-D electric map (geometry 1): -(E'' + (w/c)^2 E) / 4, in the map's unit per
        mm^2 (w = 0 for a static map).

        It belongs to the radial field E_r = -(r/2) E': without it the field has a curl, and the work of E_r, which the
        exact step counts, does not add up to zero across an electrostatic lens (some 100 eV at 30 keV and 20 kV).
        With it the static field has a potential, and the RF field obeys Faraday's law together with the B_theta of
        :meth:`_paraxial_b_theta`.  It vanishes on the axis: the reference and the matrices do not see it.  The
        small-angle step of the maps without a static magnetic field leaves out both, the work and this term."""
        f = float(np.interp(z_pos, ch.z, np.gradient(np.gradient(ch.Fz, ch.z), ch.z), left=0.0, right=0.0))
        if not ch_enum.is_static:
            k = 2.0 * np.pi * self._phase_frequency(freq_mhz) / _C_LIGHT * 1e-3    # w / c, 1/mm
            f += k * k * float(np.interp(z_pos, ch.z, ch.Fz, left=0.0, right=0.0))
        return -0.25 * f

    def _sample_cart_2d_cyl(self, ch: FieldChannel,
                            xs: np.ndarray, ys: np.ndarray,
                            z_pos: float) -> tuple:
        """Geometry=4 or 5: bilinear (r, z) → Cartesian decomposition."""
        fz_nr = _normalize_2d_grid(ch.Fz, ch.r, ch.z)  # (n_r, n_z)
        fr_nr = _normalize_2d_grid(ch.Fr, ch.r, ch.z)   # may be None

        rs = np.hypot(xs, ys)
        n = len(xs)
        Fx_arr = np.zeros(n)
        Fy_arr = np.zeros(n)
        Fz_arr = np.zeros(n)

        for i in range(n):
            ri = float(rs[i])
            fz_val = _bilinear_2d(fz_nr, ch.r, ch.z, ri, z_pos)
            fr_val = _bilinear_2d(fr_nr, ch.r, ch.z, ri, z_pos) if fr_nr is not None else 0.0
            Fz_arr[i] = fz_val
            if ri > 1e-12:
                Fx_arr[i] = fr_val * (xs[i] / ri)
                Fy_arr[i] = fr_val * (ys[i] / ri)
        return Fx_arr, Fy_arr, Fz_arr

    def _sample_cart_quad_grad(self, ch: FieldChannel,
                               xs: np.ndarray, ys: np.ndarray,
                               z_pos: float) -> tuple:
        """Geometry=9: 1-D quad gradient G(z) in T/m → Bx=G·y, By=G·x."""
        G = float(np.interp(z_pos, ch.z, ch.Fz, left=0.0, right=0.0))
        # G in T/m; xs/ys in mm.  Convert to T: G[T/m] × r[mm] × 1e-3 = T.
        Bx = G * ys * 1e-3   # T
        By = G * xs * 1e-3   # T
        Bz = np.zeros(len(xs))
        return Bx, By, Bz

    def _sample_cart_cross(self, ch_enum: Channel, ch: FieldChannel,
                           xs: np.ndarray, ys: np.ndarray,
                           z_pos: float, freq_mhz: float | None = None):
        """Return the cross-field-component (Fq) in Cartesian form, or None.

        For RF_E geometry=4 (TM mode): Fq is Bθ; returns (Bx, By, Bz).
        For RF_B geometry=5 (TE mode): Fq is Eθ; returns (Ex, Ey, Ez).
        Phasor for the cross-component follows its own field type:
          - Bθ from RF_E TM → magnetic → sin phasor
          - Eθ from RF_B TE → electric → cos phasor
        The caller is responsible for routing to the correct accumulator.

        Returns None if there is no Fq component.  ``freq_mhz``: the frequency
        the particle phases run at (the reference's), for the B_theta of a
        1-D RF map (_paraxial_b_theta).
        """
        if ch.Fq is None:
            if ch.geometry == 1 and ch_enum.is_electric and not ch_enum.is_static:
                return self._paraxial_b_theta(ch, xs, ys, z_pos, freq_mhz)
            return None
        g = ch.geometry
        if g not in (4, 5):
            return None

        fq_nr = _normalize_2d_grid(ch.Fq, ch.r, ch.z)  # (n_r, n_z)
        rs = np.hypot(xs, ys)
        n = len(xs)
        Fx = np.zeros(n)
        Fy = np.zeros(n)
        Fz = np.zeros(n)

        for i in range(n):
            ri = float(rs[i])
            fq_val = _bilinear_2d(fq_nr, ch.r, ch.z, ri, z_pos)
            # Fq is a θ-component; convert to Cartesian:
            # F_x = -Fq · (y/r),  F_y = +Fq · (x/r)  (manual §18143)
            if ri > 1e-12:
                Fx[i] = -fq_val * (ys[i] / ri)
                Fy[i] = +fq_val * (xs[i] / ri)
        return Fx, Fy, Fz

    def _phase_frequency(self, freq_mhz: float | None) -> float:
        """The frequency (MHz) the particle phases run at: the caller's reference frequency, the map's own if there is
        none."""
        f_mhz = float(freq_mhz) if freq_mhz is not None and freq_mhz > 0 else 0.0
        if f_mhz <= 0.0:
            f_mhz = float(getattr(self, "frequency", 0.0) or 0.0) or float(
                getattr(self.field_data, "frequency", 0.0) or 0.0)
        return f_mhz

    def _paraxial_b_theta(self, ch: FieldChannel, xs: np.ndarray,
                          ys: np.ndarray, z_pos: float,
                          freq_mhz: float | None = None):
        """B_theta of a 1-D RF electric map (geometry 1), from Maxwell.

        curl B = (1/c^2) dE/dt gives, near the axis, B_theta = (r/2c^2) dE_z/dt.
        With E_z = E(z) cos(phi), phi = w t + const, that is
        -(w r / 2c^2) E(z) sin(phi): in the sin-phasor convention of a
        magnetic channel (the caller multiplies by scale and sin(phi))
        F_theta = -(w r / 2c^2) E(z), i.e. F_x = -F_theta y/r = +k E y and
        F_y = +F_theta x/r = -k E x with k = w / 2c^2.  Units: E in the map's
        MV/m, r in mm, B in T: k = w * 1e3 / (2 c^2) T per (mm MV/m).

        For a particle riding the wave (beta -> 1) its force, -q v_z B_theta,
        cancels the radial electric force -(r/2) dE_z/dz: the transverse RF
        force of a travelling-wave structure on an electron is only what is
        left at its ends (Chambers).  The 2-D maps carry B_theta in their
        files (Fq); a 1-D map did not get it until 2026-12-20 (TraceWin
        builds it).  At beta = 0.5 it is a quarter of the electric force.

        w is the frequency the phases run at: the caller's reference frequency
        (``freq_mhz``); a map made with frequency 0 (the GUI's inserted map,
        FieldMap.from_file's default) runs on the beam's clock, and its own 0
        would give no B_theta.  The map's own frequency is only the fallback."""
        f_mhz = self._phase_frequency(freq_mhz)
        k = (2.0 * np.pi * f_mhz * 1e6) * 1e3 / (2.0 * (_C_LIGHT * 1e6) ** 2)
        e_on = float(np.interp(z_pos, ch.z, ch.Fz, left=0.0, right=0.0))
        return k * e_on * ys, -k * e_on * xs, np.zeros_like(xs)

    # ------------------------------------------------------------------ #
    #  track_rk4
    # ------------------------------------------------------------------ #

    def track_rk4(self, beam, ds: float) -> None:
        """Track beam through one slice of length *ds* (mm).

        Step summary:
          1. Sample all channels at slice midpoint.
          2. Advance reference (on-axis Ez from electric channels).
          3. Per particle: accumulate E and B from all channels with
             correct phasor; longitudinal energy kick; transverse Lorentz
             kick; drift.
        """
        ref = beam.ref

        # Snapshot cavity entrance phase for p_flag=1 (sync-phase mode).
        if self._step_idx == 0:
            # FREQ-jump rescale of per-particle dphi.  See field_map_3d._track_kd
            # for the full rationale; mirrors envelope.py:528-537.  Without
            # this MP εnz collapses by f_old/f_new at the FREQ jump.
            eff_freq = self.effective_frequency
            if (eff_freq > 0
                    and eff_freq != ref.frequency
                    and self._has_electric_channel()):
                ratio = eff_freq / ref.frequency
                beam.particles[beam.alive_mask, 4] *= ratio
            # Propagate cavity frequency to ref BEFORE calibration (FREQ-
            # jump correctness — see field_map_3d._track_kd for rationale).
            self._propagate_frequency_to_ref(ref)
            self._mark_entrance(ref)
            if self.p_flag == 1 and self._sync_offset_deg is None:
                self._calibrate_sync_phase(ref)

        z_pos = self._z_map_start + self._advance_z_cursor(ds) + ds / 2.0

        ds_m = ds * 1e-3
        mass_MeV = ref.species.mass
        charge_num = ref.species.charge
        wavelength = ref.wavelength

        # Phase evaluated at the slice *midpoint* in phi_s, not the
        # entrance — matters through thick cavities (240 mm QWR sweeps
        # ~700° at 162.5 MHz).
        if wavelength > 0:
            dphi_to_mid = 180.0 * ds / (ref.beta * wavelength)
        else:
            dphi_to_mid = 0.0
        phi_s_mid = ref.phi_s + dphi_to_mid
        phi_sync_rad = self._phi_sync_rad(ref, phi_s_mid)

        # ---- Reference advance (on-axis electric channels only) --------
        dW_ref = 0.0
        for ch_enum, ch in self.field_data.channels.items():
            if not ch_enum.is_electric:
                continue
            scale = self._scale(ch_enum, ch)
            if ch.geometry == 9:
                continue   # quad gradient has no axial E
            Fz_ax = self._sample_Fz_on_axis(ch, z_pos)
            if ch_enum.is_static:
                phasor = 1.0
            else:
                phasor = float(np.cos(phi_sync_rad))
            dW_ref += charge_num * Fz_ax * scale * phasor * ds_m

        w_start = ref.w_kin            # the step's start, for each particle's own damping
        ref.w_kin += dW_ref
        ref.s += ds
        if wavelength > 0:
            ref.phi_s += 360.0 * ds / (ref.beta * wavelength)

        # ---- Particle loop (alive only) --------------------------------
        alive = beam.alive_mask
        if not np.any(alive):
            return
        if self._fm1d_step(beam, alive, z_pos, phi_sync_rad, charge_num,
                           ds, ds_m, dW_ref, mass_MeV, wavelength, w_start=w_start):
            return

        xs = beam.particles[alive, 0]
        ys = beam.particles[alive, 2]
        dphi_deg = beam.particles[alive, 4]
        n = int(np.sum(alive))

        Ex_tot = np.zeros(n)
        Ey_tot = np.zeros(n)
        Ez_tot = np.zeros(n)
        Bx_tot = np.zeros(n)
        By_tot = np.zeros(n)
        Bz_tot = np.zeros(n)

        phi_i = phi_sync_rad + dphi_deg * (np.pi / 180.0)  # shape (n,)
        exact = has_static_b(self.field_data.channels) and exact_static_b(beam)

        for ch_enum, ch in self.field_data.channels.items():
            scale = self._scale(ch_enum, ch)

            # Phasor for primary component
            if ch_enum.is_static:
                phasor = np.ones(n)
            elif ch_enum.is_electric:
                phasor = np.cos(phi_i)
            else:  # RF magnetic
                phasor = np.sin(phi_i)

            # Primary field components
            Fx_p, Fy_p, Fz_p = (self._sample_cart_exact(ch_enum, ch, xs, ys, z_pos, ref.frequency) if exact
                                else self._sample_cart(ch, xs, ys, z_pos))

            if ch_enum.is_electric:
                Ex_tot += scale * phasor * Fx_p
                Ey_tot += scale * phasor * Fy_p
                Ez_tot += scale * phasor * Fz_p
            else:
                Bx_tot += scale * phasor * Fx_p
                By_tot += scale * phasor * Fy_p
                Bz_tot += scale * phasor * Fz_p

            # Cross-component: Bθ on RF_E geometry=4, or Eθ on RF_B geometry=5
            cross = self._sample_cart_cross(ch_enum, ch, xs, ys, z_pos,
                                            freq_mhz=ref.frequency)
            if cross is not None:
                Fx_c, Fy_c, Fz_c = cross
                # Phasor for cross-component follows its own field type:
                # RF_E+Fq → Bθ → magnetic → sin phasor
                # RF_B+Fq → Eθ → electric → cos phasor
                if ch_enum.is_electric:
                    # Bθ component → goes to B accumulator with sin phasor
                    phasor_c = np.sin(phi_i)
                    Bx_tot += scale * phasor_c * Fx_c
                    By_tot += scale * phasor_c * Fy_c
                    Bz_tot += scale * phasor_c * Fz_c
                else:
                    # Eθ component → goes to E accumulator with cos phasor
                    phasor_c = np.cos(phi_i)
                    Ex_tot += scale * phasor_c * Fx_c
                    Ey_tot += scale * phasor_c * Fy_c
                    Ez_tot += scale * phasor_c * Fz_c

        if exact:
            exact_slice(beam, alive, (Ex_tot, Ey_tot, Ez_tot), (Bx_tot, By_tot, Bz_tot), ds, w_start, dW_ref, ref,
                        self.name)
            return

        # ---- Longitudinal energy kick (relative to reference) ----------
        dW_i = charge_num * Ez_tot * ds_m
        # Each particle's own momentum (linac_gen.core.momentum): its own beta, gamma in the damping at the step's
        # START (its energy before the kick: the first-order factor 1/(1 + dW/(b^2 g m)) is then right to the
        # second order but for eps^2/(2 gamma^2); at the end it overshoots, 0.24 % in x' over a 5 -> 35 MeV
        # electron structure), in the kick at the step's end, where the reference's are taken here; its own time of
        # flight for the phase, after the drift.
        each = momentum.enabled()
        if each:
            beta_d, gamma_d = momentum.beta_gamma_at(w_start, mass_MeV, beam.particles[alive, 5])
        beam.particles[alive, 5] += dW_i - dW_ref
        if each:
            beta_e, gamma_e = momentum.beta_gamma_at(ref.w_kin, mass_MeV, beam.particles[alive, 5])

        # ---- Adiabatic transverse damping ------------------------------
        # ΔW grows p_z, so x' = p_x/p_z shrinks.  Small-signal factor
        #     Δp_z/p_z ≈ ΔW / (β²γ·mc²)
        # Required for geometric emittance to track |p_z| through
        # acceleration — see field_map_3d.track_rk4 for the long-form
        # derivation.
        if each:
            damp = 1.0 / (1.0 + dW_i / (beta_d * beta_d * gamma_d * mass_MeV))
            beam.particles[alive, 1] *= damp
            beam.particles[alive, 3] *= damp
        elif ref.beta > 0 and ref.gamma > 0 and mass_MeV > 0:
            damp = 1.0 / (1.0 + dW_i / (ref.beta ** 2 * ref.gamma * mass_MeV))
            beam.particles[alive, 1] *= damp
            beam.particles[alive, 3] *= damp

        # ---- Longitudinal drift slip (per-particle phase vs ref) -------
        # First-order drift-in-cavity phase slip matching Drift.transfer_matrix:
        #     Δφ += -360·ds/(β³γ³·m·λ) · ΔW
        if not each and wavelength > 0 and ref.beta > 0 and ref.gamma > 0:
            slip = -360.0 * ds / (ref.beta ** 3 * ref.gamma ** 3
                                  * mass_MeV * wavelength)
            beam.particles[alive, 4] += slip * beam.particles[alive, 5]

        # ---- Transverse Lorentz kick -----------------------------------
        beta = beta_e if each else ref.beta
        gamma = gamma_e if each else ref.gamma
        if each or (beta > 0 and gamma > 0):
            # E contribution: Δx' = q·Δs·Ex / (γβ²·mc²)
            factor_E = ds_m / (gamma * beta * beta * mass_MeV)
            # B contribution: Δx' = q·Δs·(y'·Bz − By)·c / (γβ·mc²)
            factor_B = ds_m * _C_LIGHT / (gamma * beta * mass_MeV)

            if has_static_b(self.field_data.channels):
                # Static magnetic map: the B_z turn as an exact rotation of
                # the (post-damping) angles, then the E and B_perp kicks.
                c, s = bz_turn(charge_num * (factor_B * Bz_tot))
                ax = charge_num * (factor_E * Ex_tot - factor_B * By_tot)
                ay = charge_num * (factor_E * Ey_tot + factor_B * Bx_tot)
                xp = beam.particles[alive, 1]
                yp = beam.particles[alive, 3]
                beam.particles[alive, 1] = (c * xp + s * yp) + ax * 1e3
                beam.particles[alive, 3] = (-s * xp + c * yp) + ay * 1e3
            else:
                xp_rad = beam.particles[alive, 1] * 1e-3  # mrad → rad
                yp_rad = beam.particles[alive, 3] * 1e-3

                dxp_rad = charge_num * (
                    factor_E * Ex_tot
                    + factor_B * (yp_rad * Bz_tot - By_tot)
                )
                dyp_rad = charge_num * (
                    factor_E * Ey_tot
                    + factor_B * (Bx_tot - xp_rad * Bz_tot)
                )
                beam.particles[alive, 1] += dxp_rad * 1e3  # rad → mrad
                beam.particles[alive, 3] += dyp_rad * 1e3

        # ---- Drift -----------------------------------------------------
        beam.particles[alive, 0] += beam.particles[alive, 1] * ds_m
        beam.particles[alive, 2] += beam.particles[alive, 3] * ds_m
        if each and wavelength > 0:
            xp_f, yp_f = beam.particles[alive, 1], beam.particles[alive, 3]
            beam.particles[alive, 4] += momentum.phase_slip_deg(
                ref, beam.particles[alive, 5], ds, (xp_f * xp_f + yp_f * yp_f) * 1e-6)

    def _fm1d_step(self, beam, alive, z_pos, phi_sync_rad, charge_num, ds,
                   ds_m, dW_ref, mass_MeV, wavelength, w_start=None) -> bool:
        """The particle part of a track_rk4 slice (the code after this call)
        in the compiled kernel, bit for bit; False when it does not apply: no
        kernel, LINAC_GEN_FIELDMAP1D_KERNEL=0, a channel that is not 1-D
        on-axis (geometry 1), an RF electric channel (its B_theta,
        _paraxial_b_theta, is not in the kernel), a particle array that is not C-contiguous
        float64, or a lost-mask that is not one bool per particle.
        Everything numpy computes in the code below with a transcendental, a
        power or an interpolation -- the phasors, r, the on-axis samples, the
        prefactors -- is computed here the same way; the kernel does the rest
        in the same order."""
        each = momentum.enabled()
        if each and (w_start is None or not _kernel_has_each_momentum()):
            return False        # a module built before each particle's own momentum: the numpy step
        if os.environ.get("LINAC_GEN_FIELDMAP1D_KERNEL", "1") == "0":
            return False
        kernel = _fm1d_lookup()
        if kernel is None:
            return False
        P = beam.particles
        if (P.dtype != np.float64 or P.ndim != 2 or P.shape[1] != 6
                or not P.flags.c_contiguous or not P.flags.writeable):
            return False
        # a malformed lost-mask makes the numpy code raise: let it
        if (not isinstance(alive, np.ndarray) or alive.dtype != np.bool_
                or alive.shape != (P.shape[0],)):
            return False
        channels = list(self.field_data.channels.items())
        if not channels or any(ch.geometry != 1 for _, ch in channels):
            return False
        if any(c.is_electric and not c.is_static for c, _ in channels):
            return False      # the kernel has no B_theta of an RF electric map (_paraxial_b_theta)
        turn = has_static_b(self.field_data.channels)
        if turn and not _kernel_has_bz_turn():
            return False            # a module built before the exact B_z turn
        exact = turn and exact_static_b(beam)
        if exact and not _kernel_has_exact_kick():
            return False            # a module built before the exact kick (exact_kick)
        idx = np.flatnonzero(alive)
        xs = P[idx, 0]
        ys = P[idx, 2]
        dphi_deg = P[idx, 4]
        phi_i = phi_sync_rad + dphi_deg * (np.pi / 180.0)
        rs = np.hypot(xs, ys)
        chans = []
        for ch_enum, ch in channels:
            scale = self._scale(ch_enum, ch)
            if ch_enum.is_static:
                phasor = None                   # np.ones(n) below: x 1.0
            elif ch_enum.is_electric:
                phasor = np.cos(phi_i)
            else:  # RF magnetic
                phasor = np.sin(phi_i)
            Fz_on = float(np.interp(z_pos, ch.z, ch.Fz, left=0.0, right=0.0))
            dFz_dz = float(np.interp(
                z_pos, ch.z, np.gradient(ch.Fz, ch.z), left=0.0, right=0.0))
            chans.append((float(scale), bool(ch_enum.is_electric), phasor,
                          Fz_on, dFz_dz))
            if exact and ch_enum.is_electric:
                chans[-1] += (self._ez_r2(ch_enum, ch, z_pos),)         # as _sample_cart_exact
        ref = beam.ref
        if each:
            # each particle's own beta, gamma at the step's end (the kernel computes them as
            # momentum.beta_gamma_at); its own time of flight after the step, here, as the numpy step
            turned = kernel(
                   P, idx, rs, chans, float(charge_num), float(ds_m), float(dW_ref),
                   True, 1.0, False, 0.0, True, 0.0, 0.0,
                   turn=bool(turn), each=True, mass=float(mass_MeV), w_ref=float(ref.w_kin),
                   c_light=float(_C_LIGHT), w_damp=float(w_start), **({"exact": True} if exact else {}))
            if wavelength > 0:
                xp_f, yp_f = P[idx, 1], P[idx, 3]
                P[idx, 4] += momentum.phase_slip_deg(ref, P[idx, 5], ds, (xp_f * xp_f + yp_f * yp_f) * 1e-6)
            if exact and turned:
                lose_turned_back(beam, alive, self.name, ds_m)
            return True
        do_damp = ref.beta > 0 and ref.gamma > 0 and mass_MeV > 0
        do_slip = wavelength > 0 and ref.beta > 0 and ref.gamma > 0
        beta = ref.beta
        gamma = ref.gamma
        do_kick = beta > 0 and gamma > 0
        kernel(
            P, idx, rs, chans, float(charge_num), float(ds_m), float(dW_ref),
            do_damp,
            ref.beta ** 2 * ref.gamma * mass_MeV if do_damp else 1.0,
            do_slip,
            (-360.0 * ds / (ref.beta ** 3 * ref.gamma ** 3
                            * mass_MeV * wavelength)) if do_slip else 0.0,
            do_kick,
            ds_m / (gamma * beta * beta * mass_MeV) if do_kick else 0.0,
            ds_m * _C_LIGHT / (gamma * beta * mass_MeV) if do_kick else 0.0,
            **({"turn": True} if turn else {}))
        return True

    # ------------------------------------------------------------------ #
    #  Exact backward step (algebraic inverse of track_rk4)
    # ------------------------------------------------------------------ #

    def _onaxis_dW_ref(self, z_pos: float, phi_sync_rad: float,
                       ds_m: float, charge_num: float) -> float:
        """Reference-particle energy gain of one slice.

        BIT-MIRROR of the ``track_rk4`` reference-advance block (the
        ``dW_ref`` loop) — same channel iteration order, same operation
        order.  Keep in lockstep with any change there.
        """
        dW_ref = 0.0
        for ch_enum, ch in self.field_data.channels.items():
            if not ch_enum.is_electric:
                continue
            scale = self._scale(ch_enum, ch)
            if ch.geometry == 9:
                continue   # quad gradient has no axial E
            Fz_ax = self._sample_Fz_on_axis(ch, z_pos)
            if ch_enum.is_static:
                phasor = 1.0
            else:
                phasor = float(np.cos(phi_sync_rad))
            dW_ref += charge_num * Fz_ax * scale * phasor * ds_m
        return dW_ref

    def untrack_rk4(self, beam, ds: float, ref_entry, step_idx: int,
                    *, freq_ratio: float | None = None,
                    z_entry: float | None = None) -> None:
        """Exact algebraic inverse of one ``track_rk4`` slice.

        ``track_rk4`` is a first-order kick–drift step whose every
        sub-operation is closed-form invertible: positions recover by
        un-drifting (angles are unchanged after the kick), the phase
        slip used the already-updated ΔW (so it un-applies with the
        current column), and the transverse kick is a 2×2 linear system
        in (x′, y′) with det = 1 + a² ≥ 1 -- for a map with a static
        magnetic channel, a rotation (``bz_turn``) plus a shift, undone
        with the transposed rotation (the whole kick in closed form too:
        ``exact_unkick``).  Residual is float add/sub
        round-off (~1 ulp/step) — no iteration needed.

        Parameters mirror the forward call except:

        * ``ref_entry`` — the reference state at THIS slice's entrance
          (from the backtracker's zero-particle forward replay).  Never
          mutated; ``beam.ref`` is not touched either — the caller owns
          reference bookkeeping.
        * ``step_idx`` — the forward ``_step_idx`` of this slice
          (``self._step_idx`` is not consulted or advanced).
        * ``freq_ratio`` — the FREQ-jump rescale applied at slice 0 of
          the forward pass; the inverse divides it back out.  Pass only
          for step 0 (the backward walker undoes step 0 LAST, mirroring
          the forward "first op" placement).
        * ``z_entry`` — the map-local position where the forward slice
          began (the replay records it); without it the position is
          ``step_idx * ds``, right only when every slice had this ``ds``.

        Element state contract: ``_sync_offset_deg`` / ``_phi_s_at_entrance``
        must already hold the forward-run calibration (the replay
        pre-pass leaves them in place), so ``_phi_sync_rad`` reproduces
        the forward synchronous phase exactly.
        """
        ref0 = ref_entry.copy()
        if step_idx == 0:
            # Mirrors the forward step-0 order: frequency propagates to
            # the (local) ref BEFORE any phase arithmetic.
            self._propagate_frequency_to_ref(ref0)

        z_pos = (self._z_map_start + (step_idx * ds if z_entry is None else z_entry)
                 + ds / 2.0)
        ds_m = ds * 1e-3
        mass_MeV = ref0.species.mass
        charge_num = ref0.species.charge
        wavelength = ref0.wavelength

        if wavelength > 0:
            dphi_to_mid = 180.0 * ds / (ref0.beta * wavelength)
        else:
            dphi_to_mid = 0.0
        phi_s_mid = ref0.phi_s + dphi_to_mid
        phi_sync_rad = self._phi_sync_rad(ref0, phi_s_mid)

        dW_ref = self._onaxis_dW_ref(z_pos, phi_sync_rad, ds_m, charge_num)
        # Post-advance reference (β₁γ₁) — the forward damp/slip/Lorentz
        # factors all read ref AFTER the energy update.
        ref1 = ref0.copy()
        ref1.w_kin += dW_ref

        alive = beam.alive_mask
        if not np.any(alive):
            return

        # each particle's own momentum (linac_gen.core.momentum): its time of flight, applied last, comes off
        # first -- the slopes and energy it used are the current ones
        each = momentum.enabled()
        if each and wavelength > 0:
            xp_f, yp_f = beam.particles[alive, 1], beam.particles[alive, 3]
            beam.particles[alive, 4] -= momentum.phase_slip_deg(
                ref1, beam.particles[alive, 5], ds, (xp_f * xp_f + yp_f * yp_f) * 1e-6)

        # ---- a. un-drift (angles unchanged since the forward drift) ----
        beam.particles[alive, 0] -= beam.particles[alive, 1] * ds_m
        beam.particles[alive, 2] -= beam.particles[alive, 3] * ds_m

        # ---- b. un-slip (forward slip used the post-kick ΔW, which is
        #        the current column — exact) ----------------------------
        if not each and wavelength > 0 and ref1.beta > 0 and ref1.gamma > 0:
            slip = -360.0 * ds / (ref1.beta ** 3 * ref1.gamma ** 3
                                  * mass_MeV * wavelength)
            beam.particles[alive, 4] -= slip * beam.particles[alive, 5]

        # ---- c. re-sample fields at the recovered positions/phases -----
        # BIT-MIRROR of the forward accumulation loop.
        xs = beam.particles[alive, 0]
        ys = beam.particles[alive, 2]
        dphi_deg = beam.particles[alive, 4]
        n = int(np.sum(alive))

        Ex_tot = np.zeros(n)
        Ey_tot = np.zeros(n)
        Ez_tot = np.zeros(n)
        Bx_tot = np.zeros(n)
        By_tot = np.zeros(n)
        Bz_tot = np.zeros(n)

        phi_i = phi_sync_rad + dphi_deg * (np.pi / 180.0)
        exact = has_static_b(self.field_data.channels) and exact_static_b(beam)

        for ch_enum, ch in self.field_data.channels.items():
            scale = self._scale(ch_enum, ch)
            if ch_enum.is_static:
                phasor = np.ones(n)
            elif ch_enum.is_electric:
                phasor = np.cos(phi_i)
            else:
                phasor = np.sin(phi_i)
            Fx_p, Fy_p, Fz_p = (self._sample_cart_exact(ch_enum, ch, xs, ys, z_pos, ref0.frequency) if exact
                                else self._sample_cart(ch, xs, ys, z_pos))
            if ch_enum.is_electric:
                Ex_tot += scale * phasor * Fx_p
                Ey_tot += scale * phasor * Fy_p
                Ez_tot += scale * phasor * Fz_p
            else:
                Bx_tot += scale * phasor * Fx_p
                By_tot += scale * phasor * Fy_p
                Bz_tot += scale * phasor * Fz_p
            cross = self._sample_cart_cross(ch_enum, ch, xs, ys, z_pos,
                                            freq_mhz=ref0.frequency)
            if cross is not None:
                Fx_c, Fy_c, Fz_c = cross
                if ch_enum.is_electric:
                    phasor_c = np.sin(phi_i)
                    Bx_tot += scale * phasor_c * Fx_c
                    By_tot += scale * phasor_c * Fy_c
                    Bz_tot += scale * phasor_c * Fz_c
                else:
                    phasor_c = np.cos(phi_i)
                    Ex_tot += scale * phasor_c * Fx_c
                    Ey_tot += scale * phasor_c * Fy_c
                    Ez_tot += scale * phasor_c * Fz_c

        if exact:
            exact_unslice(beam, alive, (Ex_tot, Ey_tot, Ez_tot), (Bx_tot, By_tot, Bz_tot), ds, ref0, dW_ref, self.name)
            if step_idx == 0 and freq_ratio is not None and freq_ratio != 1.0:
                beam.particles[alive, 4] /= freq_ratio
            return

        dW_i = charge_num * Ez_tot * ds_m

        # ---- d/e. un-Lorentz ⊕ un-damp -----------------------------------
        # Forward: damp (post-advance β₁γ₁), then kick reading POST-damp
        # angles:  x'₊ = x'_d + Cx + a·y'_d ;  y'₊ = y'_d + Cy − a·x'_d.
        # Solve the 2×2, then divide out damp.
        if each:
            beta1, gamma1 = momentum.beta_gamma_at(ref1.w_kin, mass_MeV, beam.particles[alive, 5])
            # the damping took each particle's own beta, gamma at the step's start (its offset before the kick)
            beta0d, gamma0d = momentum.beta_gamma_at(ref0.w_kin, mass_MeV,
                                                     beam.particles[alive, 5] - (dW_i - dW_ref))
        else:
            beta1, gamma1 = ref1.beta, ref1.gamma
        if each or (beta1 > 0 and gamma1 > 0):
            factor_E = ds_m / (gamma1 * beta1 * beta1 * mass_MeV)
            factor_B = ds_m * _C_LIGHT / (gamma1 * beta1 * mass_MeV)
            if has_static_b(self.field_data.channels):
                # forward: x'+ = (c x'_d + s y'_d) + Ax, y'+ = (-s x'_d + c y'_d) + Ay
                c, s = bz_turn(charge_num * (factor_B * Bz_tot))
                u = beam.particles[alive, 1] - (charge_num * (
                    factor_E * Ex_tot - factor_B * By_tot)) * 1e3
                v = beam.particles[alive, 3] - (charge_num * (
                    factor_E * Ey_tot + factor_B * Bx_tot)) * 1e3
                xp_d = c * u - s * v
                yp_d = s * u + c * v
            else:
                a_coef = charge_num * factor_B * Bz_tot        # per particle
                Cx = 1e3 * charge_num * (factor_E * Ex_tot - factor_B * By_tot)
                Cy = 1e3 * charge_num * (factor_E * Ey_tot + factor_B * Bx_tot)
                u = beam.particles[alive, 1] - Cx
                v = beam.particles[alive, 3] - Cy
                det = 1.0 + a_coef * a_coef
                xp_d = (u - a_coef * v) / det
                yp_d = (v + a_coef * u) / det
        else:
            xp_d = beam.particles[alive, 1]
            yp_d = beam.particles[alive, 3]
        if each:
            damp = 1.0 / (1.0 + dW_i / (beta0d * beta0d * gamma0d * mass_MeV))
            xp_d = xp_d / damp
            yp_d = yp_d / damp
        elif beta1 > 0 and gamma1 > 0 and mass_MeV > 0:
            damp = 1.0 / (1.0 + dW_i / (beta1 ** 2 * gamma1 * mass_MeV))
            xp_d = xp_d / damp
            yp_d = yp_d / damp
        beam.particles[alive, 1] = xp_d
        beam.particles[alive, 3] = yp_d

        # ---- f. un-energy ----------------------------------------------
        beam.particles[alive, 5] -= dW_i - dW_ref

        # ---- g. (step 0) un-rescale the FREQ-jump dphi ------------------
        if step_idx == 0 and freq_ratio is not None and freq_ratio != 1.0:
            beam.particles[alive, 4] /= freq_ratio

    # ------------------------------------------------------------------ #
    #  advance_ref
    # ------------------------------------------------------------------ #

    def advance_ref(self, ref) -> None:
        """Step the reference particle through the full field map.

        Only electric channels contribute to the energy integral;
        magnetic fields do no work on the reference.
        """
        n = self.n_steps
        ds = self.length / n
        ds_m = ds * 1e-3

        # Propagate cavity frequency to ref BEFORE calibration so the loop
        # advances phi_s at this cavity's wavelength.  Only RF cavities
        # propagate (`_propagate_frequency_to_ref` is a no-op for static-
        # only maps, so solenoids don't clobber ref.frequency).
        self._propagate_frequency_to_ref(ref)
        # Snapshot entrance phase for p_flag=1 / SET_SYNC_PHASE mode.
        self._mark_entrance(ref)
        if self.p_flag == 1 and self._sync_offset_deg is None:
            self._calibrate_sync_phase(ref)

        for i in range(n):
            z_pos = self._z_map_start + (i + 0.5) * ds
            if ref.wavelength > 0:
                dphi_to_mid = 180.0 * ds / (ref.beta * ref.wavelength)
            else:
                dphi_to_mid = 0.0
            phi_s_mid = ref.phi_s + dphi_to_mid
            phi_rad = self._phi_sync_rad(ref, phi_s_mid)
            dW = 0.0
            for ch_enum, ch in self.field_data.channels.items():
                if not ch_enum.is_electric:
                    continue
                if ch.geometry == 9:
                    continue
                Fz_ax = self._sample_Fz_on_axis(ch, z_pos)
                if ch_enum.is_static:
                    phasor = 1.0
                else:
                    phasor = float(np.cos(phi_rad))
                scale = self._scale(ch_enum, ch)
                dW += ref.species.charge * Fz_ax * scale * phasor * ds_m
            ref.w_kin += dW
            ref.s += ds
            if ref.wavelength > 0:
                ref.phi_s += 360.0 * ds / (ref.beta * ref.wavelength)

    def _propagate_frequency_to_ref(self, ref) -> None:
        eff_freq = self.effective_frequency
        if (eff_freq > 0
                and eff_freq != ref.frequency
                and self._has_electric_channel()):
            ref.switch_clock(self.frequency if self.frequency > 0 else eff_freq, eff_freq)

    def reset_run_state(self) -> None:
        super().reset_run_state()
        # SET_SYNC_PHASE calibration is tuned to the reference β at cavity
        # entry of *this* run; clearing forces re-fit on the next pass.
        self._sync_offset_deg = None
        self._phi_s_at_entrance = 0.0

    def _has_electric_channel(self) -> bool:
        fd = getattr(self, "field_data", None)
        if fd is None:
            return False
        return any(ch_enum.is_electric for ch_enum in fd.channels)

    def advance_ref_over(self, ref, z_from_mm: float, z_to_mm: float) -> None:
        """Advance *ref* by integrating on-axis E_z over a sub-range
        [z_from_mm, z_to_mm] of the element (element-local coordinates,
        0 = entrance, self.length = exit).

        Used by the envelope solver so that sigma sub-steps inside an
        accelerating element see the locally-correct β, γ when building
        the space-charge kick matrix.  Without this, ``self._ref`` stays
        frozen at the cavity entrance across a 250 mm HWR cavity where
        β actually rises ~30 %, giving a ~40 % over-strong SC kick at
        mid-cavity and a systematic envelope-vs-TW bias.

        Uses the native grid granularity (length / n_steps).  Does NOT
        touch self._step_idx — the tracker's integration cursor is
        independent from the reference's s position.
        """
        length_slice = z_to_mm - z_from_mm
        if length_slice <= 0.0:
            return
        native_ds = self.length / max(self.n_steps, 1)
        n_sub = max(1, int(round(length_slice / native_ds)))
        ds = length_slice / n_sub
        ds_m = ds * 1e-3

        if z_from_mm <= 0.0:
            # a walk from the entrance: the clock the map is entered at
            self._mark_entrance(ref)
        # p_flag=1 lazy-calibration guard: if we're advancing without a
        # prior advance_ref/track_rk4 having triggered it, do so now.
        if self.p_flag == 1 and self._sync_offset_deg is None:
            self._calibrate_sync_phase(ref)

        for i in range(n_sub):
            z_pos = self._z_map_start + z_from_mm + (i + 0.5) * ds
            if ref.wavelength > 0:
                dphi_to_mid = 180.0 * ds / (ref.beta * ref.wavelength)
            else:
                dphi_to_mid = 0.0
            phi_s_mid = ref.phi_s + dphi_to_mid
            phi_rad = self._phi_sync_rad(ref, phi_s_mid)
            dW = 0.0
            for ch_enum, ch in self.field_data.channels.items():
                if not ch_enum.is_electric:
                    continue
                if ch.geometry == 9:
                    continue
                Fz_ax = self._sample_Fz_on_axis(ch, z_pos)
                if ch_enum.is_static:
                    phasor = 1.0
                else:
                    phasor = float(np.cos(phi_rad))
                scale = self._scale(ch_enum, ch)
                dW += ref.species.charge * Fz_ax * scale * phasor * ds_m
            ref.w_kin += dW
            ref.s += ds
            if ref.wavelength > 0:
                ref.phi_s += 360.0 * ds / (ref.beta * ref.wavelength)

    # ------------------------------------------------------------------ #
    #  fitted_matrix
    # ------------------------------------------------------------------ #

    def fitted_matrix(self, ref) -> np.ndarray:
        """Compute the linearised 6×6 transfer matrix by numerical Jacobian.

        Tracks 12 test particles (+/- epsilon in each of 6 coords) through
        the full element and builds the Jacobian from central differences.
        The reference particle is *not* modified.

        For magnetic-only 1-D field maps (solenoids) the per-sub-step
        thin-slice error is O((K·ds)²) and the default ``n_steps`` (set
        from the map's z-grid, e.g. 60 for a 300 mm / 5 mm-grid solenoid)
        leaves ~1-5 % error in the matrix at low β / strong B.  We refine
        the sub-step count locally here (ds ≲ 0.2 mm) so the matrix
        matches TraceWin.  RF cavities converge at the default rate.
        """
        from linac_gen.core.beam import Beam

        n = max(self.n_steps, 1)
        fd = getattr(self, "field_data", None)
        if fd is not None and fd.channels:
            has_E = any(ch_enum.is_electric for ch_enum in fd.channels)
            all_1d = all(getattr(ch, "geometry", None) == 1
                         for ch in fd.channels.values())
            if (not has_E) and all_1d:
                min_n = max(1, int(round(self.length / 0.2)))
                if min_n > n:
                    n = min_n
        ds = self.length / n
        # Asked at another clock: the map on its own (reached as its entry would reach
        # it, phase moved as a FREQ card moves it), the jump's factor exact.  The
        # probes would otherwise take their Δφ step in the old clock's degrees.
        clock = float(ref.frequency or 0.0)
        ref = ref.copy()
        self._propagate_frequency_to_ref(ref)
        jump = ref.frequency / clock if clock > 0.0 and ref.frequency != clock else 1.0

        def _track_batch(P):
            # one ref copy and one beam for all twelve probes — see
            # numerical_jacobian_batched for why this is bit-identical
            ref_copy = ref.copy()
            b = Beam(ref=ref_copy, n_particles=P.shape[0], current=0.0)
            b.linear_probe = True      # a linear matrix: the small-angle step (exact_static_b)
            b.particles[:, :] = P
            saved = self._z_cursor_state()
            self._step_idx = 0
            for _ in range(n):
                self.track_rk4(b, ds)
            self._restore_z_cursor_state(saved)
            return b.particles.copy()

        ref_state = np.zeros(6)
        M = numerical_jacobian_batched(_track_batch, ref_state)
        if jump != 1.0:
            M[:, 4] *= jump
        return M

    def fitted_matrix_slice(self, ref, ds_mm: float) -> np.ndarray:
        """Linearised 6×6 map for a *ds_mm* slice starting at the current
        position (``_step_idx`` and the position cursor).

        The twelve probes ride one ``Beam`` on one ``ref.copy()`` (see
        ``numerical_jacobian_batched``); the position cursor carries the
        slice's place in the map from one slice to the next, also when
        successive slices use sub-steps of different lengths.

        For magnetic-only 1-D field maps (solenoids) the per-sub-step
        thin-slice error is O((K·ds)²) and becomes significant at strong
        B and low β.  We enforce a minimum of ~5000 sub-steps/metre here
        so that the envelope solver's linearised map matches TraceWin.
        RF cavities are not refined (they converge at the default rate).
        """
        from linac_gen.core.beam import Beam

        native_ds = self.length / self.n_steps if self.n_steps > 0 else ds_mm
        n_sub = max(1, int(round(ds_mm / native_ds)))

        # Solenoid auto-refinement: bump n_sub until ds < 0.2 mm.
        fd = getattr(self, "field_data", None)
        if fd is not None and fd.channels:
            has_E = any(ch_enum.is_electric for ch_enum in fd.channels)
            all_1d = all(getattr(ch, "geometry", None) == 1
                         for ch in fd.channels.values())
            if (not has_E) and all_1d:
                min_sub = max(1, int(round(ds_mm / 0.2)))
                if min_sub > n_sub:
                    n_sub = min_sub

        sub_ds = ds_mm / n_sub

        saved = self._z_cursor_state()
        # NOTE: the envelope solver now advances ``ref.phi_s`` in step with
        # the bundle loop (via ``advance_ref_over``), so the ref passed in
        # is already at the current slice entrance — we trust its phi_s
        # directly rather than re-deriving an offset from the position,
        # which would otherwise double-count the phase advance and blow up σ_φ.

        def _track_batch(P):
            # one ref copy and one beam for all twelve probes — see
            # numerical_jacobian_batched for why this is bit-identical
            ref_copy = ref.copy()
            b = Beam(ref=ref_copy, n_particles=P.shape[0], current=0.0)
            b.linear_probe = True      # a linear matrix: the small-angle step (exact_static_b)
            b.particles[:, :] = P
            self._restore_z_cursor_state(saved)
            for _ in range(n_sub):
                self.track_rk4(b, sub_ds)
            return b.particles.copy()

        M = numerical_jacobian_batched(_track_batch, np.zeros(6))
        # the cursor stays where the walk ended: _step_idx = saved + n_sub
        return M
