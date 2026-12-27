"""A field map with each particle's own momentum (linac_gen.core.momentum): a map holding a uniform quadrupole gradient
(geometry 9, static magnetic) focuses each particle by its own k = q G / p, as the closed-form thick lens computed
here from scratch; with the setting off every particle gets the reference's k.  The steps converge to the closed form
as the step squared, so a fine map shows the chromatic part the one-matrix push leaves out."""
import math

import numpy as np
import pytest

from linac_gen.core import momentum
from linac_gen.core.beam import Beam
from linac_gen.core.particle import ELECTRON, H_MINUS
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.field_map import FieldMap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel

C_MV = 299.792458


def _quad_map(G, L_mm, n_steps):
    z = np.linspace(0.0, L_mm, 601)
    fd = FieldMapData(z=z, frequency=0.0)
    fd.channels[Channel.STAT_B] = FieldChannel(geometry=9, z=z, Fz=np.full_like(z, G))
    return FieldMap(name="QM", length=L_mm, field_data=fd, scale=1.0, phase=0.0, frequency=0.0, n_steps=n_steps)


def _beam(species, w, seed=11):
    rng = np.random.default_rng(seed)
    n = 7
    P = np.zeros((n, 6))
    P[:, 0] = rng.normal(0.0, 1.0, n)
    P[:, 1] = rng.normal(0.0, 0.3, n)
    P[:, 2] = rng.normal(0.0, 1.0, n)
    P[:, 3] = rng.normal(0.0, 0.3, n)
    P[:, 5] = w * np.array([0.0, 0.02, -0.02, 0.01, -0.015, 0.005, -0.008])
    b = Beam(ref=ReferenceParticle(species, w, 162.5), n_particles=n, current=0.0)
    b.particles[:, :] = P
    return b


def _closed_form(species, w, P, G, L_m):
    """each particle through a hard-edge quadrupole of gradient G with its own k = q G / p (x focusing for k > 0)"""
    W = w + P[:, 5]
    k = math.copysign(1.0, species.charge) * G / (np.sqrt(W * (W + 2 * species.mass)) / C_MV)
    out = P.copy()
    for (iu, iup, sgn) in ((0, 1, 1.0), (2, 3, -1.0)):
        for i in range(len(P)):
            ki = sgn * k[i]
            s = math.sqrt(abs(ki))
            a = s * L_m
            c, sn = (math.cos(a), math.sin(a)) if ki > 0 else (math.cosh(a), math.sinh(a))
            u, up = P[i, iu], P[i, iup]
            out[i, iu] = c * u + sn / s * up
            out[i, iup] = (-s * sn if ki > 0 else s * sn) * u + c * up
    return out


def _run(fm, b, n):
    fm.reset_run_state()
    ds = fm.length / n
    for _ in range(n):
        fm.track_rk4(b, ds)


def _error(species, w, G, L_mm, n, flag):
    with momentum.setting(flag):
        b = _beam(species, w)
        b.particles[:, :4] *= 0.01          # the thick lens is the limit of small slopes: their squares are left out of it
        P0 = b.particles.copy()             # (field_map.static_b_step has them; tests/elements/test_static_map_exact_slopes.py)
        _run(_quad_map(G, L_mm, n), b, n)
    want = _closed_form(species, w, P0, G, L_mm * 1e-3)
    kick = np.abs(want[:, [1, 3]] - P0[:, [1, 3]]).max()
    return np.abs(b.particles[:, [1, 3]] - want[:, [1, 3]]).max() / kick


@pytest.mark.parametrize("species,w", [(ELECTRON, 50.0), (H_MINUS, 2.1)])
def test_gradient_map_focuses_each_particle_by_its_own_momentum(species, w):
    """The kick-drift step is first order: with each particle's own k the error halves with the step (5e-5 of the
    kick at 0.25 mm), converging to the closed form; with the reference's k for every particle it stays at the
    chromatic part (~ dp/p of the kick)."""
    G, L_mm = (6.0 if species is ELECTRON else 4.0), 150.0
    e600, e1200 = _error(species, w, G, L_mm, 600, True), _error(species, w, G, L_mm, 1200, True)
    assert e600 < 1e-4, e600
    assert 1.8 < e600 / e1200 < 2.2, (e600, e1200)
    one = _error(species, w, G, L_mm, 1200, False)
    assert one > 100 * e1200, (one, e1200)


def test_gradient_map_setting_off_is_the_old_step():
    """With the setting off a static map's step is the reference's, as before (one value of beta gamma for all, and the
    small-angle form of the equation of motion)."""
    species, w = ELECTRON, 50.0
    with momentum.setting(False):
        b = _beam(species, w)
        b2 = _beam(species, w)
        for q in (b, b2):
            q.particles[:, 5] = 0.0                   # every particle at the reference energy
            q.particles[:, :4] *= 1e-3                # and at small slopes, where the exact equation is the old one
        _run(_quad_map(6.0, 150.0, 300), b, 300)
    with momentum.setting(True):
        _run(_quad_map(6.0, 150.0, 300), b2, 300)
    # at the reference energy the two pushes agree to rounding (the phase differs by the longer path of a sloped
    # particle, which only the per-particle push counts)
    np.testing.assert_allclose(b2.particles[:, :4], b.particles[:, :4], rtol=1e-9, atol=1e-15)


# --- the damping of the slopes in an accelerating map ----------------------------------------------------------

def _accelerating(E0, L_mm, n_steps, superposed):
    """A static electric map with a uniform E_z: no transverse force anywhere (dE_z/dz = 0), so each particle's
    transverse momentum p x' is conserved and its slope falls as p_in / p_out of its own momenta."""
    z = np.linspace(0.0, L_mm, 301)
    fd = FieldMapData(z=z, frequency=0.0)
    fd.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=np.full_like(z, E0))
    fm = FieldMap(name="ACC", length=L_mm, field_data=fd, scale=1.0, phase=0.0, frequency=0.0, n_steps=n_steps)
    if superposed:
        from linac_gen.elements.superposed_field_map import SuperposedFieldMap
        return SuperposedFieldMap("SUP", [(0.0, fm)], n_steps=n_steps)
    return fm


def _damping_error(species, w, E0, n, flag, superposed):
    L_mm = 150.0
    P = np.zeros((7, 6))
    P[:, 1] = [0.5, -0.3, 0.2, 0.7, -0.6, 0.4, 0.1]
    P[:, 3] = [-0.2, 0.4, 0.6, -0.5, 0.3, 0.1, -0.7]
    P[:, 5] = w * np.array([0.0, 0.02, -0.02, 0.01, -0.015, 0.005, -0.008])
    with momentum.setting(flag):
        b = Beam(ref=ReferenceParticle(species, w, 162.5), n_particles=7, current=0.0)
        b.particles[:, :] = P
        _run(_accelerating(E0, L_mm, n, superposed), b, n)
    m = species.mass
    p_in = np.sqrt((w + P[:, 5]) * (w + P[:, 5] + 2.0 * m))
    w_out = b.ref.w_kin + b.particles[:, 5]
    p_out = np.sqrt(w_out * (w_out + 2.0 * m))
    assert b.ref.w_kin > w + 0.5                      # the map accelerates
    want = P[:, [1, 3]] * (p_in / p_out)[:, None]
    return float(np.abs(b.particles[:, [1, 3]] / want - 1.0).max())


@pytest.mark.parametrize("superposed", [False, True], ids=["1-D", "superposed"])
@pytest.mark.parametrize("species,w,E0,bound", [(ELECTRON, 5.0, -20.0, 3e-6), (H_MINUS, 2.1, -5.0, 3e-5)])
def test_accelerating_map_damps_each_slope_by_its_own_momentum(species, w, E0, bound, superposed):
    """Each particle's slope falls as its own p_in / p_out: with its own beta, gamma at the step's START the
    remaining error is the step's second order, eps^2 / (2 gamma^2) with eps = dW / (beta^2 gamma m), so it halves
    with the step (1.0e-6 for 5 -> 8 MeV electrons, 2.0e-5 for 2.1 -> 2.85 MeV H- at 0.25 mm; the end of the step,
    as the one-matrix push takes the reference's, leaves 3.3e-4 and 6.1e-5).  With the reference's for every
    particle the error is the chromatic part, 100 times larger."""
    e600 = _damping_error(species, w, E0, 600, True, superposed)
    e1200 = _damping_error(species, w, E0, 1200, True, superposed)
    assert e600 < bound, e600
    assert 1.8 < e600 / e1200 < 2.2, (e600, e1200)
    assert _damping_error(species, w, E0, 600, False, superposed) > 100 * e600
