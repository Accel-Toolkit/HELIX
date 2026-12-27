"""Each particle's own momentum in the multiparticle push of magnets and field maps.

With the setting on (the default) the multiparticle tracker pushes each particle through quadrupoles, dipoles,
solenoids, correctors, multipole kicks and field maps with its own momentum, as TraceWin's PARTRAN does: a quadrupole
of strength k1 focuses a particle of momentum p by k1 * p_ref / p, a dipole bends it on a circle of radius
rho * p / p_ref, a field map turns its field into an angle with the particle's own beta and gamma.  With the setting off
every particle is pushed by the one matrix (or the reference beta and gamma) of the reference particle, exactly as
HELIX did before the setting existed (it reproduces earlier results bit for bit).  In a map with a static magnetic
field the setting also chooses the equation of motion: the whole Lorentz force at any slope with it on
(``elements/field_map.py``, ``exact_kick``), the small-angle form with it off.  Analytic transfer matrices
(quadrupoles, dipoles, solenoids, drifts) do not depend on it; an envelope run follows it where it pushes particles:
the probe particles a field map's matrix is built from (the 1-D and superposed maps then damp at the step's start; the
equation of motion is the small-angle form for them, the derivative on the axis) and the centroid's corrector and
multipole kicks.

The setting is process-wide.  :func:`set_enabled` also writes it to the environment
(``LINAC_GEN_PER_PARTICLE_MOMENTUM``) so that worker processes started afterwards -- parameter scans, error studies,
batch runs -- inherit it, as the field-map numerics do (``field_map_3d.set_fieldmap_numerics``).

The particle quantities come from the same formula as the reference particle's
(``ReferenceParticle._update_derived``): a particle at the reference energy gets the reference's beta * gamma to the
last bit, so its push is the reference push.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import numpy as np

ENV_VAR = "LINAC_GEN_PER_PARTICLE_MOMENTUM"
_OFF = ("0", "false", "no", "off")


def _from_env() -> bool:
    return os.environ.get(ENV_VAR, "").strip().lower() not in _OFF


_enabled = _from_env()
_DEFAULT = _enabled


def enabled() -> bool:
    """True when magnets and field maps push each particle with its own momentum."""
    return _enabled


def default() -> bool:
    """The setting this process started with (the environment's, else on): what a project without the key gets."""
    return _DEFAULT


def set_enabled(flag: bool) -> None:
    """Switch the per-particle push on or off for this process and for workers it starts later."""
    global _enabled
    _enabled = bool(flag)
    os.environ[ENV_VAR] = "1" if _enabled else "0"


@contextmanager
def setting(flag: bool):
    """``with momentum.setting(False): ...`` -- the setting for a block; the previous value and the environment are
    restored afterwards."""
    global _enabled
    old_flag, old_env = _enabled, os.environ.get(ENV_VAR)
    set_enabled(flag)
    try:
        yield
    finally:
        _enabled = old_flag
        if old_env is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = old_env


def beta_gamma(ref, dW) -> np.ndarray:
    """beta * gamma of particles with kinetic energy ``ref.w_kin + dW`` (MeV), computed as the reference's.  A
    particle at or below zero kinetic energy gets the reference's value (such a particle is not physical; it keeps
    the reference push instead of a division by zero)."""
    m = ref.species.mass
    g1 = (ref.w_kin + np.asarray(dW, dtype=float)) / m
    gamma = 1.0 + g1
    bg = np.sqrt(np.maximum(g1, 0.0) * (gamma + 1.0))
    bad = ~(bg > 0.0)
    if bad.any():
        bg = np.where(bad, ref.bg, bg)
    return bg


def ref_over_own(ref, dW) -> np.ndarray:
    """p_ref / p of each particle (= 1 / (1 + dp/p)): the factor by which a magnet's strength, normalised to the
    reference momentum, acts on that particle."""
    bg = beta_gamma(ref, dW)
    return ref.bg / bg


def beta_gamma_at(w_ref: float, mass: float, dW):
    """(beta, gamma) arrays of particles with kinetic energy ``w_ref + dW`` (MeV), in the reference particle's own
    arithmetic: g1 = W / m, gamma = 1 + g1, beta = sqrt(g1 (gamma + 1)) / gamma -- so a particle at ``w_ref``
    gets the beta, gamma a ReferenceParticle at ``w_ref`` has, to the last bit.  (A step that takes the
    reference's beta, gamma at one energy takes each particle's at that energy plus its offset.)  A particle at
    or below zero kinetic energy gets ``w_ref``'s."""
    g1 = (w_ref + np.asarray(dW, dtype=float)) / mass
    g1 = np.where(g1 > 0.0, g1, w_ref / mass)
    gamma = 1.0 + g1
    bg = np.sqrt(g1 * (gamma + 1.0))
    return bg / gamma, gamma


def at_energy(species, w_kin: float, wavelength: float):
    """What :func:`phase_slip_deg` reads of a reference (its species, kinetic energy, clock wavelength), for a
    reference at another energy than ``beam.ref`` holds -- the start of a field-map step, a replayed entrance."""
    from types import SimpleNamespace
    return SimpleNamespace(species=species, w_kin=float(w_kin), wavelength=float(wavelength))


def beta_gamma_each(ref, dW):
    """(beta, gamma) arrays of particles with kinetic energy ``ref.w_kin + dW``, as the reference computes its own."""
    m = ref.species.mass
    g1 = (ref.w_kin + np.asarray(dW, dtype=float)) / m
    g1 = np.where(g1 > 0.0, g1, ref.w_kin / m)
    gamma = 1.0 + g1
    bg = np.sqrt(g1 * (gamma + 1.0))
    return bg / gamma, gamma


def thick_lens(u, up, k, length_m: float):
    """Hard-edge focusing over ``length_m`` metres, ``u'' = -k u`` with ``k`` (1/m^2) one value per particle, all of
    one sign; ``u`` in mm, ``up`` in mrad.  Returns the new (u, up)."""
    k = np.asarray(k, dtype=float)
    s = np.sqrt(np.abs(k))
    a = s * length_m
    if np.all(k > 0.0):
        c, sn = np.cos(a), np.sin(a)
        return c * u + (sn / s) * up, -(s * sn) * u + c * up
    if np.all(k < 0.0):
        c, sn = np.cosh(a), np.sinh(a)
        return c * u + (sn / s) * up, (s * sn) * u + c * up
    raise ValueError("thick_lens: the focusing strengths of one push must share one sign")


def thick_lens_mean_slope2(u, up, k, length_m: float):
    """The mean of u'^2 (mrad^2) along the hard-edge lens of :func:`thick_lens` from (u, up) -- the integral of
    u'(s)^2 over the lens in closed form, divided by its length.  The same along the path either way (a negative
    length from the exit state gives the same mean), so a phase built on it is undone exactly."""
    k = np.asarray(k, dtype=float)
    s = np.sqrt(np.abs(k))
    phi = s * length_m
    if np.all(k > 0.0):
        sin2, half = np.sin(2.0 * phi), 0.5 * length_m
        integral = (k * u * u * (half - sin2 / (4.0 * s)) - u * up * np.sin(phi) ** 2
             + up * up * (half + sin2 / (4.0 * s)))
    elif np.all(k < 0.0):
        sinh2, half = np.sinh(2.0 * phi), 0.5 * length_m
        integral = (s * s * u * u * (sinh2 / (4.0 * s) - half) + u * up * np.sinh(phi) ** 2
             + up * up * (sinh2 / (4.0 * s) + half))
    else:
        raise ValueError("thick_lens_mean_slope2: the focusing strengths of one push must share one sign")
    return integral / length_m


def phase_slip_deg(ref, dW, L_mm: float, a=None, extra_path_mm=None) -> np.ndarray:
    """The phase each particle moves by relative to the reference over ``L_mm``, in degrees of the reference's
    clock: 360 / lambda * (S / beta - L / beta_ref) with beta the particle's own speed and S its own path,
    L * sqrt(1 + a), ``a = x'^2 + y'^2`` (rad^2; the slice's average for a magnet, None for a straight path along
    the axis) -- the time of flight TraceWin's PARTRAN gives a drift (to 1e-11 degrees,
    TraceWin's one-element runs).  ``extra_path_mm`` instead gives S - L itself (a magnet whose slopes change
    along it: the second-order path, half the integral of x'^2 + y'^2, which adds up exactly over slices).  Written without cancellation: 1/beta - 1/beta_ref from the energy difference,
    S - L from a; zero for a particle at the reference energy moving along the axis.  To first order it is the
    linear slip of the transfer matrices, -360 L dW / (beta^3 gamma^3 m lambda)."""
    m = ref.species.mass
    w0 = ref.w_kin
    dW = np.asarray(dW, dtype=float)
    W = w0 + dW
    pc0_2 = w0 * (w0 + 2.0 * m)
    pc_2 = np.maximum(W * (W + 2.0 * m), 1e-300)
    inv_b0 = (w0 + m) / np.sqrt(pc0_2)
    inv_b = (W + m) / np.sqrt(pc_2)
    # 1/b^2 - 1/b0^2 = m^2 (1/pc^2 - 1/pc0^2) = -m^2 dW (W + w0 + 2m) / (pc^2 pc0^2)
    d_inv_b = -(m * m) * dW * (W + w0 + 2.0 * m) / (pc_2 * pc0_2 * (inv_b + inv_b0))
    slip = L_mm * d_inv_b
    if a is not None:
        a = np.asarray(a, dtype=float)
        s = np.sqrt(1.0 + a)
        # sqrt(1 + a) - 1 = a / (s + 1); for a diverged particle (a overflowing to inf) the path is s itself,
        # infinite, not inf / inf -- so it stays lost at the aperture as with the matrix push
        path = np.where(a < 1e300, a / (s + 1.0), s)
        slip = slip + L_mm * path * inv_b
    if extra_path_mm is not None:
        slip = slip + np.asarray(extra_path_mm, dtype=float) * inv_b
    deg = 360.0 / ref.wavelength * slip
    stopped = W <= 0.0                       # (a NaN particle stays NaN, as before)
    if np.any(stopped):
        # at or below zero kinetic energy there is no speed to fly with: the linear slip of the transfer matrices,
        # as the one-matrix push gives it (the reference's own beta, gamma; a reduced reference of at_energy has
        # none and gets them in the same arithmetic)
        b0, g0 = getattr(ref, "beta", None), getattr(ref, "gamma", None)
        if b0 is None or g0 is None:
            b0, g0 = (float(v) for v in beta_gamma_at(w0, m, 0.0))
        lin = -360.0 * L_mm / (b0 ** 3 * g0 ** 3 * m * ref.wavelength) * dW
        deg = np.where(stopped, lin, deg)
    return deg


def push_drift(beam, L_mm: float) -> None:
    """A field-free length with each particle's own momentum: positions along the straight path, the phase by the
    particle's own time of flight along it (:func:`phase_slip_deg`, the path from its slopes), energy unchanged.
    A negative ``L_mm`` is the exact undo (the slopes and energy it uses are not changed by it).  Term by term, so a
    diverged particle's infinite phase leaves its other coordinates alone."""
    alive = ~beam.lost
    P = beam.particles[alive]
    if P.shape[0] == 0:
        return
    L_m = L_mm * 1e-3
    out = P.copy()
    out[:, 0] = P[:, 0] + L_m * P[:, 1]
    out[:, 2] = P[:, 2] + L_m * P[:, 3]
    a = (P[:, 1] * P[:, 1] + P[:, 3] * P[:, 3]) * 1e-6
    out[:, 4] = P[:, 4] + phase_slip_deg(beam.ref, P[:, 5], L_mm, a)
    beam.particles[alive] = out


__all__ = ["ENV_VAR", "enabled", "default", "set_enabled", "setting", "beta_gamma", "ref_over_own",
           "beta_gamma_at", "at_energy", "beta_gamma_each",
           "thick_lens", "thick_lens_mean_slope2", "phase_slip_deg", "push_drift"]
