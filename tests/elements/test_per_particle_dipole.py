"""A dipole body with each particle's own momentum (linac_gen.core.momentum): every particle on its own circle.

Checked against an independent integration of the motion in the magnet's uniform field (scipy, the unit direction
turning as dn/ds = n x y_hat / R with R = rho (p / p_ref) / (1 + field_rel), in the lab frame, from the entrance
face to the exit face), against HELIX's own linear matrix for small amplitudes (pinned to MAD-X in
tests/io/test_madx_conventions.py), and with the setting off against the old push bit for bit.
"""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from linac_gen.core import momentum
from linac_gen.core.beam import Beam
from linac_gen.core.particle import ELECTRON, H_MINUS, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.dipole import Dipole

C_MM = 299792458e3        # mm/s


def _beam(species, w, P):
    ref = ReferenceParticle(species, w, 162.5)
    b = Beam(ref=ref, n_particles=len(P), current=0.0)
    b.particles[:, :] = P
    return b


def _particles(w, n=7, seed=5, scale=1.0):
    rng = np.random.default_rng(seed)
    P = np.zeros((n, 6))
    P[:, 0] = rng.normal(0.0, 2.0, n) * scale       # mm
    P[:, 1] = rng.normal(0.0, 3.0, n) * scale       # mrad
    P[:, 2] = rng.normal(0.0, 1.5, n) * scale
    P[:, 3] = rng.normal(0.0, 2.0, n) * scale
    P[:, 4] = rng.normal(0.0, 3.0, n) * scale       # deg
    P[:, 5] = w * np.array([0.0, 0.03, -0.03, 0.012, -0.007, 0.02, -0.025])[:n] * scale
    return P


def _pc(species, W):
    return np.sqrt(W * (W + 2.0 * species.mass))


def _integrate(species, w, freq, P, rho_mm, theta_deg, field_rel=0.0):
    """Each particle through a sector bend (bending toward -x, theta > 0, horizontal) by direct integration in the
    lab frame; returns the 6 coordinates on the exit face in the magnet's exit frame."""
    rho, th = rho_mm, math.radians(theta_deg)
    C = np.array([-rho, 0.0, 0.0])                                  # the design centre, (X, Y, Z) mm
    u = np.array([math.cos(th), 0.0, math.sin(th)])                 # exit face, outwards
    m = np.array([-math.sin(th), 0.0, math.cos(th)])                # design direction at the exit
    out = np.zeros_like(P)
    pc_ref = _pc(species, w)
    beta_ref = pc_ref / (w + species.mass)
    for i, (x, xp, y, yp, ph, dw) in enumerate(P):
        W = w + dw
        pc = _pc(species, W)
        beta = pc / (W + species.mass)
        R = rho * (pc / pc_ref) / (1.0 + field_rel) if field_rel != -1.0 else np.inf
        n0 = np.array([xp * 1e-3, yp * 1e-3, 1.0])
        n0 /= np.linalg.norm(n0)

        def rhs(s, q):
            n = q[3:]
            dn = np.cross(n, [0.0, 1.0, 0.0]) / R
            return np.concatenate([n, dn])

        def ev(s, q):
            return float(np.dot(q[:3] - C, m))
        ev.terminal, ev.direction = True, 1.0
        sol = solve_ivp(rhs, (0.0, 10.0 * rho * th + 1e3), np.concatenate([[x, y, 0.0], n0]), method="DOP853",
                        rtol=1e-13, atol=1e-13, events=ev, max_step=rho * th / 50.0)
        q = sol.y_events[0][0]
        s_path = sol.t_events[0][0]
        r, n = q[:3], q[3:]
        out[i, 0] = np.dot(r - C, u) - rho
        out[i, 2] = r[1]
        out[i, 1] = np.dot(n, u) / np.dot(n, m) * 1e3
        out[i, 3] = n[1] / np.dot(n, m) * 1e3
        lam = C_MM / (freq * 1e6)
        out[i, 4] = ph + 360.0 / lam * (s_path / beta - rho * th / beta_ref)
        out[i, 5] = dw
    return out


@pytest.mark.parametrize("species,w,rho", [(PROTON, 150.0, 3000.0), (H_MINUS, 800.0, 20426.17),
                                           (ELECTRON, 183.13, 1696.04)])
@pytest.mark.parametrize("field_rel", [0.0, 0.031])
def test_each_particle_follows_its_own_circle(species, w, rho, field_rel):
    P = _particles(w)
    with momentum.setting(True):
        d = Dipole("B", angle=6.79, rho=rho, field_rel=field_rel)
        b = _beam(species, w, P)
        d.track(b)
    want = _integrate(species, w, 162.5, P, rho, 6.79, field_rel)
    np.testing.assert_allclose(b.particles[:, [0, 2]], want[:, [0, 2]], rtol=0, atol=2e-9)      # mm
    np.testing.assert_allclose(b.particles[:, [1, 3]], want[:, [1, 3]], rtol=0, atol=2e-9)      # mrad
    np.testing.assert_allclose(b.particles[:, 4], want[:, 4], rtol=0, atol=1e-8)                # deg
    np.testing.assert_array_equal(b.particles[:, 5], P[:, 5])


def test_negative_angle_and_vertical_bends_are_the_mirror_and_the_swap():
    species, w, rho = ELECTRON, 183.13, 1696.04
    P = _particles(w)
    with momentum.setting(True):
        neg = _beam(species, w, P)
        Dipole("B", angle=-6.79, rho=rho).track(neg)
        ver = _beam(species, w, P)
        Dipole("B", angle=6.79, rho=rho, hv=1).track(ver)
    S = np.diag([-1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
    want = _integrate(species, w, 162.5, P @ S, rho, 6.79) @ S
    np.testing.assert_allclose(neg.particles[:, :4], want[:, :4], rtol=0, atol=2e-9)
    np.testing.assert_allclose(neg.particles[:, 4], want[:, 4], rtol=0, atol=1e-8)
    swap = [2, 3, 0, 1, 4, 5]
    want = _integrate(species, w, 162.5, P[:, swap], rho, 6.79)[:, swap]
    np.testing.assert_allclose(ver.particles[:, :4], want[:, :4], rtol=0, atol=2e-9)
    np.testing.assert_allclose(ver.particles[:, 4], want[:, 4], rtol=0, atol=1e-8)


def test_field_off_is_a_straight_line():
    species, w, rho = PROTON, 150.0, 3000.0
    P = _particles(w)
    with momentum.setting(True):
        b = _beam(species, w, P)
        Dipole("B", angle=6.79, rho=rho, field_rel=-1.0).track(b)
    want = _integrate(species, w, 162.5, P, rho, 6.79, field_rel=-1.0)
    np.testing.assert_allclose(b.particles[:, :4], want[:, :4], rtol=0, atol=2e-9)
    np.testing.assert_allclose(b.particles[:, 4], want[:, 4], rtol=0, atol=1e-8)


@pytest.mark.parametrize("angle,hv", [(6.79, 0), (-6.79, 0), (4.1, 1), (-2.38, 1)])
def test_small_amplitudes_reduce_to_the_matrix(angle, hv):
    """The first-order part of the exact push is HELIX's matrix: what is left is second order, ~ the amplitude
    (1e-5 of the beam's) relative."""
    species, w = ELECTRON, 183.13
    P = _particles(w, scale=1e-5)
    d = Dipole("B", angle=angle, rho=1696.04, hv=hv)
    with momentum.setting(True):
        b = _beam(species, w, P)
        d.track(b)
    with momentum.setting(False):
        lin = _beam(species, w, P)
        d.track(lin)
    scale = np.abs(lin.particles - P).max(axis=0) + np.abs(P).max(axis=0)
    err = np.abs(b.particles - lin.particles).max(axis=0) / np.maximum(scale, 1e-300)
    assert err.max() < 5e-5, err


@pytest.mark.parametrize("field_rel", [1e-4, -1e-4])
def test_field_error_offset_is_the_linear_one_to_first_order(field_rel):
    """A reference particle in a magnet whose field is off by field_rel: the exact circle's exit offset agrees
    with HELIX's linear orbit offset to ~|field_rel| relative (the order the linear model keeps)."""
    species, w = ELECTRON, 183.13
    P = np.zeros((1, 6))
    d = Dipole("B", angle=6.79, rho=1696.04, field_rel=field_rel)
    with momentum.setting(True):
        b = _beam(species, w, P)
        d.track(b)
    o = d.orbit_offset(ReferenceParticle(species, w, 162.5), ds=d.length)
    for i in (0, 1, 4):
        assert abs(b.particles[0, i] - o[i]) <= 3 * abs(field_rel) * abs(o[i]), (i, b.particles[0, i], o[i])


def test_slices_compose_to_one_push():
    species, w = H_MINUS, 800.0
    P = _particles(w)
    with momentum.setting(True):
        d = Dipole("B", angle=6.5637, rho=20426.17, field_rel=0.01)
        one, four = _beam(species, w, P), _beam(species, w, P)
        d.track(one)
        for _ in range(4):
            d.track(four, ds=d.length / 4)
    np.testing.assert_allclose(four.particles, one.particles, rtol=0, atol=1e-10)


def test_setting_off_is_the_old_push_bit_for_bit():
    species, w = ELECTRON, 183.13
    P = _particles(w)
    with momentum.setting(False):
        d = Dipole("B", angle=-6.79, rho=1696.04, field_rel=0.02)
        b = _beam(species, w, P)
        d.track(b)
        M = d.transfer_matrix(b.ref, ds=d.length)
        o = d.orbit_offset(b.ref, ds=d.length)
    np.testing.assert_array_equal(b.particles, (M @ P.T).T + o)


def test_combined_function_dipole_keeps_one_matrix_with_a_warning():
    species, w = PROTON, 150.0
    P = _particles(w)
    with momentum.setting(True):
        d = Dipole("BN", angle=10.0, rho=3000.0, field_index=0.5)
        b = _beam(species, w, P)
        with pytest.warns(UserWarning, match="field index"):
            d.track(b)
        M = d.transfer_matrix(b.ref, ds=d.length)
    np.testing.assert_array_equal(b.particles, (M @ P.T).T)


def test_lost_particles_are_not_moved_and_a_particle_that_cannot_reach_the_exit_is_lost():
    species, w = PROTON, 150.0
    P = _particles(w)
    P[3, 5] = -0.99 * w                                # 1 % of the energy: a radius far below the magnet's
    with momentum.setting(True):
        b = _beam(species, w, P)
        b.lost[1] = True
        Dipole("B", angle=60.0, rho=300.0).track(b)
    np.testing.assert_array_equal(b.particles[1], P[1])
    assert b.lost[3] and np.array_equal(b.particles[3], P[3])
    assert not b.lost[[0, 2, 4, 5, 6]].any()
    # recorded like every other loss, where it entered the magnet (particle 1 was lost before: not recorded here)
    lt = b.loss_table
    assert [int(i) for i in lt["particle_id"]] == [3] and str(lt["element_name"][0]) == "B"
    assert lt["s"][0] == 0.0 and lt["energy"][0] == pytest.approx(0.01 * w)


@pytest.mark.parametrize("angle,hv,field_rel", [(6.79, 0, 0.0), (-6.79, 0, 0.02), (4.1, 1, -0.01),
                                                (-2.38, 1, 0.0), (6.79, 0, -1.0)])
def test_undo_is_exact(angle, hv, field_rel):
    species, w = ELECTRON, 183.13
    P = _particles(w)
    with momentum.setting(True):
        d = Dipole("B", angle=angle, rho=1696.04, hv=hv, field_rel=field_rel)
        b = _beam(species, w, P)
        d.track(b, ds=d.length / 4)
        assert d.untrack_each_momentum(b, b.ref.copy(), d.length / 4) is True
    np.testing.assert_allclose(b.particles, P, rtol=0, atol=1e-11)
