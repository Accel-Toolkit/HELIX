"""Each particle's own momentum in magnets (linac_gen.core.momentum): the multiparticle push against closed forms
computed here from scratch, with the particle's own momentum -- k = q G / p, the kick of a field B L / (p / q) -- and
the setting switched off giving the old one-matrix push bit for bit.

The closed forms do not use linac_gen.core.momentum: each particle's momentum comes from its kinetic energy
W = W_ref + dW as p c = sqrt(W (W + 2 m)).
"""
import math

import numpy as np
import pytest

from linac_gen.core import momentum
from linac_gen.core.beam import Beam
from linac_gen.core.particle import ELECTRON, H_MINUS, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.multipole import Multipole
from linac_gen.elements.quadrupole import Quadrupole

C_MV = 299.792458          # p [MeV/c] / Brho [T m]
CASES = [(PROTON, 150.0), (H_MINUS, 2.1), (ELECTRON, 116.88)]


def _beam(species, w, dws, seed=3):
    rng = np.random.default_rng(seed)
    ref = ReferenceParticle(species, w, 162.5)
    b = Beam(ref=ref, n_particles=len(dws), current=0.0)
    P = np.zeros((len(dws), 6))
    P[:, 0] = rng.normal(0.0, 1.0, len(dws))          # mm
    P[:, 1] = rng.normal(0.0, 0.5, len(dws))          # mrad
    P[:, 2] = rng.normal(0.0, 1.0, len(dws))
    P[:, 3] = rng.normal(0.0, 0.5, len(dws))
    P[:, 4] = rng.normal(0.0, 2.0, len(dws))          # deg
    P[:, 5] = np.asarray(dws, float)                  # MeV
    b.particles[:, :] = P
    return b


def _pc(species, W):
    return np.sqrt(W * (W + 2.0 * species.mass))


def _thick_closed(u, up, k, L):
    """u'' = -k u over L (m), u mm, up mrad, k 1/m^2 per particle"""
    out_u, out_up = np.empty_like(u), np.empty_like(up)
    for i, ki in enumerate(k):
        s = math.sqrt(abs(ki))
        if ki > 0:
            c, sn = math.cos(s * L), math.sin(s * L)
            out_u[i], out_up[i] = c * u[i] + sn / s * up[i], -s * sn * u[i] + c * up[i]
        else:
            c, sn = math.cosh(s * L), math.sinh(s * L)
            out_u[i], out_up[i] = c * u[i] + sn / s * up[i], s * sn * u[i] + c * up[i]
    return out_u, out_up


def _slip_naive(species, w, f, dW, L_mm, a, paraxial=False):
    """360 / lambda * (S / beta - L / beta_ref), straight from the definition (float64): S = L sqrt(1 + a), or
    L (1 + a / 2) for a magnet whose slopes change along it (the second-order path)"""
    lam = 299792458e3 / (f * 1e6)
    W = w + dW
    b = _pc(species, W) / (W + species.mass)
    b0 = _pc(species, w) / (w + species.mass)
    S = L_mm * (1.0 + 0.5 * a) if paraxial else L_mm * np.sqrt(1.0 + a)
    return 360.0 / lam * (S / b - L_mm / b0)


def _mean_slope2_numeric(positions_of_s, L_m, n=4001):
    """mean of x'^2 + y'^2 (rad^2) along a path whose positions (mm) at s (m) the callable returns, from the
    positions on a fine grid (central differences, Simpson): independent of the closed forms"""
    s = np.linspace(0.0, L_m, n)
    X = np.array([positions_of_s(si) for si in s])          # (n, 2, N) mm
    d = np.gradient(X, s, axis=0, edge_order=2) * 1e-3      # rad
    g = d[:, 0] ** 2 + d[:, 1] ** 2
    from scipy.integrate import simpson
    return simpson(g, x=s, axis=0) / L_m


def _dws(w):
    return w * np.array([0.0, 0.02, -0.02, 0.005, -0.011]) * 0.5     # dp/p of about -1 % .. +1 %


@pytest.mark.parametrize("species,w", CASES)
@pytest.mark.parametrize("G", [7.5, -4.2])
def test_quadrupole_focuses_each_particle_by_its_own_momentum(species, w, G):
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        q = Quadrupole("Q", length=120.0, gradient=G)
        q.track(b)
        W = w + P0[:, 5]
        k = math.copysign(1.0, species.charge) * G / (_pc(species, W) / C_MV)
        x, xp = _thick_closed(P0[:, 0], P0[:, 1], k, 0.12)
        y, yp = _thick_closed(P0[:, 2], P0[:, 3], -k, 0.12)
        for got, want in ((b.particles[:, 0], x), (b.particles[:, 1], xp), (b.particles[:, 2], y),
                          (b.particles[:, 3], yp)):
            np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(b.particles[:, 5], P0[:, 5])
        # the phase: each particle's own time of flight along its own path, the path from the positions along
        # the lens on a fine grid
        a = _mean_slope2_numeric(lambda s: (_thick_closed(P0[:, 0], P0[:, 1], k, s)[0],
                                            _thick_closed(P0[:, 2], P0[:, 3], -k, s)[0]), 0.12)
        np.testing.assert_allclose(b.particles[:, 4], P0[:, 4] + _slip_naive(species, w, 162.5, P0[:, 5], 120.0, a, paraxial=True),
                                   rtol=0, atol=1e-9)


@pytest.mark.parametrize("species,w", CASES)
def test_a_particle_at_the_reference_energy_gets_the_matrix(species, w):
    with momentum.setting(True):
        b = _beam(species, w, np.zeros(6))
        P0 = b.particles.copy()
        q = Quadrupole("Q", length=95.0, gradient=-11.0, skew_angle=17.0)
        q.track(b)
        M = q.transfer_matrix(b.ref)
        want = P0 @ M.T
        np.testing.assert_allclose(b.particles[:, :4], want[:, :4], rtol=1e-14, atol=1e-14)
        # at the reference energy the only phase change is the longer path of a particle with angles
        a = _mean_slope2_numeric(lambda s: ((P0 @ q.transfer_matrix(b.ref, ds=s * 1e3).T)[:, 0],
                                            (P0 @ q.transfer_matrix(b.ref, ds=s * 1e3).T)[:, 2]), 0.095)
        np.testing.assert_allclose(b.particles[:, 4], P0[:, 4] + _slip_naive(species, w, 162.5, 0.0, 95.0, a, paraxial=True),
                                   rtol=0, atol=1e-9)


@pytest.mark.parametrize("species,w", CASES)
def test_slices_compose_to_one_push(species, w):
    with momentum.setting(True):
        b1, b2 = _beam(species, w, _dws(w)), _beam(species, w, _dws(w))
        q = Quadrupole("Q", length=150.0, gradient=9.0, skew_angle=-8.0)
        q.track(b1)
        for _ in range(6):
            q.track(b2, ds=25.0)
        np.testing.assert_allclose(b2.particles[:, [0, 1, 2, 3, 5]], b1.particles[:, [0, 1, 2, 3, 5]],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(b2.particles[:, 4], b1.particles[:, 4], rtol=1e-12, atol=1e-12)


def test_skew_quadrupole_is_the_normal_one_in_the_turned_frame():
    species, w, th = PROTON, 150.0, math.radians(22.0)
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        Quadrupole("Q", length=110.0, gradient=6.0, skew_angle=22.0).track(b)
    c, s = math.cos(th), math.sin(th)
    # into the magnet frame (rotation by -theta), push, back (by +theta) -- as transfer_matrix's R M R^-1
    xm, xpm = c * P0[:, 0] + s * P0[:, 2], c * P0[:, 1] + s * P0[:, 3]
    ym, ypm = -s * P0[:, 0] + c * P0[:, 2], -s * P0[:, 1] + c * P0[:, 3]
    k = 6.0 / (_pc(species, w + P0[:, 5]) / C_MV)
    x, xp = _thick_closed(xm, xpm, k, 0.11)
    y, yp = _thick_closed(ym, ypm, -k, 0.11)
    np.testing.assert_allclose(b.particles[:, 0], c * x - s * y, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(b.particles[:, 1], c * xp - s * yp, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(b.particles[:, 2], s * x + c * y, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(b.particles[:, 3], s * xp + c * yp, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("species,w", CASES)
def test_setting_off_is_the_old_one_matrix_push_bit_for_bit(species, w):
    with momentum.setting(False):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        q = Quadrupole("Q", length=120.0, gradient=7.5, skew_angle=5.0)
        q.track(b)
        M = q.transfer_matrix(b.ref)
        np.testing.assert_array_equal(b.particles, (M @ P0.T).T)


def test_lost_particles_are_not_moved():
    with momentum.setting(True):
        b = _beam(PROTON, 150.0, _dws(150.0))
        b.lost[[1, 3]] = True
        P0 = b.particles.copy()
        Quadrupole("Q", length=120.0, gradient=7.5).track(b)
        np.testing.assert_array_equal(b.particles[[1, 3]], P0[[1, 3]])
        assert not np.array_equal(b.particles[[0, 2, 4]], P0[[0, 2, 4]])


@pytest.mark.parametrize("species,w", CASES)
def test_multipole_kick_scales_with_each_particles_momentum(species, w):
    k2l = 3.7                                          # 1/m^2
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        Multipole("S", knl=[0.0, 0.0, k2l]).apply_kick(b)
    x, y = P0[:, 0] * 1e-3, P0[:, 2] * 1e-3
    r = _pc(species, w) / _pc(species, w + P0[:, 5])   # p_ref / p
    np.testing.assert_allclose(b.particles[:, 1] - P0[:, 1], -k2l / 2 * (x * x - y * y) * r * 1e3, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(b.particles[:, 3] - P0[:, 3], k2l * x * y * r * 1e3, rtol=1e-12, atol=1e-15)


def test_multipole_inverse_kick_undoes_the_per_particle_kick():
    with momentum.setting(True):
        b = _beam(ELECTRON, 116.88, _dws(116.88))
        P0 = b.particles.copy()
        m = Multipole("S", knl=[0.0, 0.0, 3.7, -40.0], ksl=[0.0, 0.0, 1.5])
        m.apply_kick(b)
        m.inverse_kick(b, b.ref)
        np.testing.assert_allclose(b.particles, P0, rtol=0, atol=1e-15)


def test_quadrupole_sextupole_component_scales_with_each_particles_momentum():
    species, w = ELECTRON, 116.88
    g3 = 25.0                                          # T/m^2
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        b.particles[:, 1] = b.particles[:, 3] = 0.0
        P0 = b.particles.copy()
        Quadrupole("S", length=1e-9, gradient=0.0, g3=g3).track(b)     # a thin sextupole: drift of 1e-12 m
    x, y = P0[:, 0] * 1e-3, P0[:, 2] * 1e-3
    brho_i = _pc(species, w + P0[:, 5]) / C_MV
    k2l = -g3 * 1e-12 / brho_i                         # electron: the kick takes the sign of the charge
    np.testing.assert_allclose(b.particles[:, 1], -k2l / 2 * (x * x - y * y) * 1e3, rtol=1e-9, atol=1e-25)


@pytest.mark.parametrize("species,w", CASES)
@pytest.mark.parametrize("skew", [0.0, 23.0])
def test_quadrupole_undo_is_exact(species, w, skew):
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        q = Quadrupole("Q", length=130.0, gradient=-8.0, skew_angle=skew)
        q.track(b, ds=32.5)
        assert q.untrack_each_momentum(b, b.ref.copy(), 32.5) is True
        np.testing.assert_allclose(b.particles, P0, rtol=0, atol=1e-12)
    with momentum.setting(False):
        assert q.untrack_each_momentum(b, b.ref.copy(), 32.5) is False


# ---- solenoid and corrector ------------------------------------------------------------------------------------
from linac_gen.elements.solenoid import Solenoid  # noqa: E402
from linac_gen.elements.steerer import Steerer  # noqa: E402


@pytest.mark.parametrize("species,w", CASES)
def test_solenoid_is_its_matrix_at_each_particles_energy(species, w):
    """TraceWin's push through a solenoid equals HELIX's hard-edge matrix built at each particle's own energy
    (0.001 urad, TraceWin's one-element runs); the per-particle push is that, vectorised."""
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        s = Solenoid("S", length=200.0, field=0.4)
        s.track(b)
    for i in range(len(P0)):
        ref_i = ReferenceParticle(species, w + P0[i, 5], 162.5)
        Mi = s.transfer_matrix(ref_i)
        out = Mi[:4, :4] @ P0[i, :4]
        np.testing.assert_allclose(b.particles[i, :4], out, rtol=1e-13, atol=1e-13)
        # the phase: the particle's own speed along the axis, without its helix's longer path (as TraceWin)
        assert b.particles[i, 4] == pytest.approx(P0[i, 4] + _slip_naive(species, w, 162.5, P0[i, 5], 200.0, 0.0),
                                                  abs=1e-9)


@pytest.mark.parametrize("species,w", CASES)
def test_solenoid_setting_off_and_undo(species, w):
    s = Solenoid("S", length=200.0, field=-0.3)
    with momentum.setting(False):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        s.track(b)
        np.testing.assert_array_equal(b.particles, (s.transfer_matrix(b.ref) @ P0.T).T)
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        s.track(b, ds=50.0)
        assert s.untrack_each_momentum(b, b.ref.copy(), 50.0) is True
        np.testing.assert_allclose(b.particles, P0, rtol=0, atol=1e-12)


def test_solenoid_quarters_are_the_matrix_quarters_at_each_energy():
    """The tracker pushes a solenoid in quarters: the per-particle quarters are each particle's own matrix
    quarters (whatever the hard-edge formula does at a cut, it does it for every momentum alike)."""
    species, w = ELECTRON, 5.0
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        s = Solenoid("S", length=200.0, field=0.25)
        for _ in range(4):
            s.track(b, ds=50.0)
    for i in range(len(P0)):
        Mq = s.transfer_matrix(ReferenceParticle(species, w + P0[i, 5], 162.5), ds=50.0)[:4, :4]
        want = np.linalg.matrix_power(Mq, 4) @ P0[i, :4]
        np.testing.assert_allclose(b.particles[i, :4], want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("species,w", CASES)
@pytest.mark.parametrize("elec", [False, True])
def test_corrector_kicks_each_particle_by_its_own_rigidity(species, w, elec):
    st = Steerer("C", bx_l=3e-5 if not elec else 2.0e3, by_l=-2e-5 if not elec else -1.5e3, elec=elec)
    with momentum.setting(True):
        b = _beam(species, w, _dws(w))
        P0 = b.particles.copy()
        st.apply_kick(b)
    W = w + P0[:, 5]
    pc = _pc(species, W)
    q = math.copysign(1.0, species.charge)
    if elec:
        beta = pc / (W + species.mass)
        erho = beta * 299792458.0 * pc / C_MV                        # V
        want_x, want_y = q * st.bx_l / erho * 1e3, q * st.by_l / erho * 1e3
    else:
        brho = pc / C_MV
        want_x, want_y = q * st.by_l / brho * 1e3, q * st.bx_l / brho * 1e3
    np.testing.assert_allclose(b.particles[:, 1] - P0[:, 1], want_x, rtol=1e-12)
    np.testing.assert_allclose(b.particles[:, 3] - P0[:, 3], want_y, rtol=1e-12)
    with momentum.setting(True):
        st.inverse_kick(b, b.ref)
    np.testing.assert_allclose(b.particles, P0, rtol=0, atol=1e-14)


def test_corrector_setting_off_is_the_reference_kick_bit_for_bit():
    st = Steerer("C", bx_l=3e-5, by_l=-2e-5)
    with momentum.setting(False):
        b = _beam(PROTON, 150.0, _dws(150.0))
        P0 = b.particles.copy()
        st.apply_kick(b)
        dxp, dyp = st._kick_mrad(b.ref)
    np.testing.assert_array_equal(b.particles[:, 1], P0[:, 1] + dxp)
    np.testing.assert_array_equal(b.particles[:, 3], P0[:, 3] + dyp)


# ---- the phase slip ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("species,w", CASES + [(ELECTRON, 5.0), (PROTON, 0.035)])
def test_phase_slip_is_the_time_of_flight_to_fifty_digits(species, w):
    """momentum.phase_slip_deg against 360/lambda (L sqrt(1+a)/beta - L/beta_ref) in 50-digit decimals."""
    from decimal import Decimal, getcontext
    getcontext().prec = 50
    ref = ReferenceParticle(species, w, 162.5)
    dW = np.array([0.0, 1e-9 * w, -3e-4 * w, 0.02 * w, -0.03 * w])
    a = np.array([0.0, 1e-6, 4e-6, 0.0, 2.5e-5])
    got = momentum.phase_slip_deg(ref, dW, 250.0, a)
    m, lam = Decimal(species.mass), Decimal(299792458000) / Decimal(162.5e6)
    W0 = Decimal(w)
    b0 = (W0 * (W0 + 2 * m)).sqrt() / (W0 + m)
    for i in range(len(dW)):
        W = W0 + Decimal(float(dW[i]))
        b = (W * (W + 2 * m)).sqrt() / (W + m)
        want = Decimal(360) / lam * (Decimal(250) * (1 + Decimal(float(a[i]))).sqrt() / b - Decimal(250) / b0)
        assert abs(got[i] - float(want)) <= 1e-12 * max(abs(float(want)), 1e-3), (i, got[i], float(want))


@pytest.mark.parametrize("species,w", CASES)
def test_phase_slip_reduces_to_the_matrix_slip(species, w):
    """For a small energy offset on the axis the slip is the transfer matrices' linear one,
    -360 L dW / (beta^3 gamma^3 m lambda), to second order."""
    from linac_gen.elements.drift import Drift
    ref = ReferenceParticle(species, w, 162.5)
    M = Drift("D", length=300.0).transfer_matrix(ref)
    dW = np.array([1e-7, -1e-7]) * w
    np.testing.assert_allclose(momentum.phase_slip_deg(ref, dW, 300.0), M[4, 5] * dW, rtol=1e-5)


def test_a_particle_without_kinetic_energy_gets_the_matrix_slip():
    """At or below zero kinetic energy a particle has no speed to fly with: the linear slip of the transfer
    matrices (finite, the one-matrix push's), not 1/beta of a clamped momentum (1e154 degrees)."""
    from linac_gen.elements.drift import Drift
    ref = ReferenceParticle(PROTON, 0.035, 162.5)
    M45 = Drift("D", length=150.0).transfer_matrix(ref)[4, 5]
    dW = np.array([-0.0351, -0.035, -0.0349])
    got = momentum.phase_slip_deg(ref, dW, 150.0, a=np.full(3, 1e-6))
    np.testing.assert_allclose(got[:2], M45 * dW[:2], rtol=1e-12)
    assert np.isfinite(got[2]) and got[2] > 10 * abs(M45 * dW[2])     # 100 eV: crawling, the exact slip
    with momentum.setting(True):
        b = Beam(ref=ReferenceParticle(PROTON, 0.035, 162.5), n_particles=1, current=0.0)
        b.particles[0, 5] = -0.0351
        Drift("D", length=150.0).track(b)
    assert b.particles[0, 4] == pytest.approx(M45 * -0.0351, rel=1e-12)


def test_drift_undo_is_exact():
    from linac_gen.elements.drift import Drift
    with momentum.setting(True):
        b = _beam(H_MINUS, 2.1, _dws(2.1))
        P0 = b.particles.copy()
        d = Drift("D", length=450.0)
        d.track(b)
        d.transport_each_momentum(b, np.linalg.inv(d.transfer_matrix(b.ref)), -450.0)
    np.testing.assert_allclose(b.particles, P0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("make", [
    lambda: Quadrupole("Q0", length=180.0, gradient=0.0),
    lambda: Solenoid("S0", length=180.0, field=0.0),
])
def test_a_field_free_magnet_is_the_drift(make):
    """No gradient / no field: the per-particle push is the drift's (each particle's own time of flight), forward and
    back -- as TraceWin takes a QUAD whose G is 0 (sextupoles are written so)."""
    from linac_gen.elements.drift import Drift
    with momentum.setting(True):
        a, b = _beam(H_MINUS, 2.1, _dws(2.1)), _beam(H_MINUS, 2.1, _dws(2.1))
        P0 = a.particles.copy()
        el = make()
        el.track(a)
        Drift("D", length=180.0).track(b)
        np.testing.assert_allclose(a.particles, b.particles, rtol=1e-15, atol=1e-15)
        assert el.untrack_each_momentum(a, a.ref.copy(), 180.0) is True
        np.testing.assert_allclose(a.particles, P0, rtol=0, atol=1e-12)


def test_a_dipole_without_angle_is_the_drift():
    from linac_gen.elements.dipole import Dipole
    from linac_gen.elements.drift import Drift
    with momentum.setting(True):
        a, b = _beam(PROTON, 150.0, _dws(150.0)), _beam(PROTON, 150.0, _dws(150.0))
        P0 = a.particles.copy()
        d = Dipole("B0", angle=0.0, rho=1000.0)
        d.length = 250.0
        d.track(a)
        Drift("D", length=250.0).track(b)
        np.testing.assert_allclose(a.particles, b.particles, rtol=1e-15, atol=1e-15)
        assert d.untrack_each_momentum(a, a.ref.copy(), 250.0) is True
        np.testing.assert_allclose(a.particles, P0, rtol=0, atol=1e-12)


def test_a_reduced_reference_and_a_nan_particle_in_the_slip():
    """The start-of-step reference of a 3-D map (momentum.at_energy: species, energy, wavelength only) takes the
    stopped-particle slip in the reference's own arithmetic; a NaN particle stays NaN (no branch for it)."""
    from linac_gen.elements.drift import Drift
    full = ReferenceParticle(PROTON, 0.035, 162.5)
    reduced = momentum.at_energy(PROTON, 0.035, full.wavelength)
    dW = np.array([-0.0351, np.nan, 0.001])
    a = momentum.phase_slip_deg(full, dW, 150.0, a=np.full(3, 1e-6))
    b = momentum.phase_slip_deg(reduced, dW, 150.0, a=np.full(3, 1e-6))
    np.testing.assert_array_equal(a, b)
    assert np.isnan(a[1]) and np.isfinite(a[[0, 2]]).all()
    assert a[0] == pytest.approx(Drift("D", length=150.0).transfer_matrix(full)[4, 5] * -0.0351, rel=1e-12)
