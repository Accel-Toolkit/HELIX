"""A 1-D RF electric field map (geometry 1) carries the RF magnetic field B_theta.

Near the axis Maxwell gives E_r = -(r/2) dE_z/dz and B_theta = (r/2c^2) dE_z/dt.  Until 2026-12-20
HELIX built E_r only; for a particle riding a travelling wave (an electron at beta ~ 1) B_theta's force
cancels E_r's almost completely, so the travelling-wave structure's transverse matrix came out wrong
(defocusing instead of the Chambers end focusing).  Here the transverse matrix HELIX tracks through
(a) two superposed maps 90 deg apart -- a travelling wave -- for a 50 MeV electron and (b) one standing-wave
map for a 50 MeV proton (beta = 0.31) is compared with an RK4 of the paraxial Lorentz force on the same
on-axis field.  The maps are synthetic: N periods of cos(kz) with smooth ends.
"""
import math

import numpy as np
import pytest
from scipy.signal import hilbert

from linac_gen.core.beam import Beam
from linac_gen.core.particle import ELECTRON, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.io.tracewin_parser import parse_tracewin

C = 299792458.0
F = 2998.5e6
DZ = 0.25e-3                                     # m, map spacing


def _maps(tmp_path, periods=10, beta_g=1.0):
    lam = beta_g * C / F                         # the field's period: beta_g lambda (synchronous at beta_g)
    L = periods * lam
    z = np.arange(0.0, L + DZ / 2, DZ)
    ramp = np.clip(np.minimum(z, L - z) / (0.5 * lam), 0.0, 1.0)
    ec = np.sin(0.5 * np.pi * ramp) ** 2 * np.cos(2 * np.pi * z / lam)
    es = np.imag(hilbert(ec))
    for name, v in (("tw_c", ec), ("tw_s", es)):
        (tmp_path / f"{name}.edz").write_text(f"{len(z) - 1} {z[-1]:.10g}\n1\n" + "\n".join(f"{x:.12e}" for x in v) + "\n")
    return z, ec, es


def _rk4_matrix(z, ec, es, ke, theta_deg, w0, mass, two_maps):
    """x-x' matrix (mm, mrad) of the paraxial Lorentz force on the on-axis field (positive-charge formulas:
    HELIX's |q| phase convention makes an electron at theta behave the same)."""
    dez_c, dez_s = np.gradient(ec, z), np.gradient(es, z)
    w = 2 * np.pi * F
    th = math.radians(theta_deg)

    def at(a, zz):
        return np.interp(zz, z, a)
    a = 1e-6
    x = np.array([a, 0.0]); W = np.full(2, w0); t = np.zeros(2)
    g0 = 1 + w0 / mass
    p0 = math.sqrt(g0 * g0 - 1) * mass
    px = np.array([0.0, a * p0])

    def deriv(zz, x, px, W, t):
        g = 1 + W / mass
        p = np.sqrt(g * g - 1) * mass
        vz = C * p / (g * mass)
        cs, sn = np.cos(w * t + th), np.sin(w * t + th)
        e = at(ec, zz) * cs; de = at(dez_c, zz) * cs; dt_ = -w * at(ec, zz) * sn
        if two_maps:
            cs2, sn2 = np.cos(w * t + th - np.pi / 2), np.sin(w * t + th - np.pi / 2)
            e = e + at(es, zz) * cs2; de = de + at(dez_s, zz) * cs2; dt_ = dt_ - w * at(es, zz) * sn2
        fx = -(x / 2) * ke * (de + vz / C ** 2 * dt_)
        return px / p, fx * C / vz, ke * e, 1.0 / vz
    h = DZ / 2
    zz = 0.0
    for _ in range(int(round(z[-1] / h))):
        k1 = deriv(zz, x, px, W, t)
        k2 = deriv(zz + h / 2, *(u + h / 2 * k for u, k in zip((x, px, W, t), k1)))
        k3 = deriv(zz + h / 2, *(u + h / 2 * k for u, k in zip((x, px, W, t), k2)))
        k4 = deriv(zz + h, *(u + h * k for u, k in zip((x, px, W, t), k3)))
        x, px, W, t = (u + h / 6 * (q1 + 2 * q2 + 2 * q3 + q4) for u, q1, q2, q3, q4 in zip((x, px, W, t), k1, k2, k3, k4))
        zz += h
    g = 1 + W / mass
    xp = px / (np.sqrt(g * g - 1) * mass)
    return np.array([[x[0] / a, x[1] / a], [xp[0] / a, xp[1] / a]])   # mm/mrad = m/rad: no factor


def _helix_matrix(tmp_path, species, w0, theta, ke, length_mm, two_maps):
    cards = [f"SUPERPOSE_MAP 0 0 0 0 0 0\nFIELD_MAP 100 {length_mm:.6f} {theta} 30 0 {ke} 0 0 tw_c"]
    if two_maps:
        cards.append(f"SUPERPOSE_MAP 0 0 0 0 0 0\nFIELD_MAP 100 {length_mm:.6f} {theta - 90} 30 0 {ke} 0 0 tw_s")
    deck = tmp_path / "d.dat"
    deck.write_text(f"FREQ 2998.5\nFIELD_MAP_PATH {tmp_path}\n" + "\n".join(cards) + "\nEND\n")
    lat, _ = parse_tracewin(str(deck))
    beam = Beam(ref=ReferenceParticle(species=species, w_kin=w0, frequency=2998.5), n_particles=3, current=0.0)
    a = 1e-3                                                   # 1 um in mm, 1 urad in mrad
    beam.particles[1, 0] = a
    beam.particles[2, 1] = a
    Simulation(lat, beam).run()
    P = beam.particles
    return np.array([[(P[1, 0] - P[0, 0]) / a, (P[2, 0] - P[0, 0]) / a],
                     [(P[1, 1] - P[0, 1]) / a, (P[2, 1] - P[0, 1]) / a]])


@pytest.mark.parametrize("theta", [180.0, 150.0])
def test_travelling_wave_pair_electron_matches_the_lorentz_force(tmp_path, theta):
    z, ec, es = _maps(tmp_path)
    m_h = _helix_matrix(tmp_path, ELECTRON, 50.0, theta, 25.0, z[-1] * 1e3, two_maps=True)
    m_r = _rk4_matrix(z, ec, es, 25.0, theta, 50.0, ELECTRON.mass, two_maps=True)
    # Chambers: the ends focus a little, the body does nothing; E_r alone would defocus strongly
    np.testing.assert_allclose(m_h, m_r, rtol=0.0, atol=2e-3 * np.abs(m_r).max())
    assert m_r[1, 0] < 0.0


def test_standing_wave_map_proton_matches_the_lorentz_force(tmp_path):
    """A 50 MeV proton (beta 0.314) in a standing wave of period beta lambda: B_theta's force is beta of
    the electric one, coherently; without it the focusing term is off by about 30 %."""
    g = 1 + 50.0 / PROTON.mass
    z, ec, es = _maps(tmp_path, periods=12, beta_g=math.sqrt(1 - 1 / g ** 2))
    m_h = _helix_matrix(tmp_path, PROTON, 50.0, -30.0, 15.0, z[-1] * 1e3, two_maps=False)
    m_r = _rk4_matrix(z, ec, es, 15.0, -30.0, 50.0, PROTON.mass, two_maps=False)
    np.testing.assert_allclose(m_h, m_r, rtol=0.0, atol=2e-3 * np.abs(m_r).max())
    assert abs(m_r[1, 0]) > 0.05 * abs(m_r[0, 1])        # the RF focusing is not negligible here


def test_a_map_without_its_own_frequency_gets_the_beam_clocks_b_theta():
    """A 1-D RF map made with frequency 0 (the GUI's inserted map, FieldMap.from_file's
    default) runs on the beam's clock; its B_theta must use that clock, not its own 0:
    the same map with and without its frequency gives the same matrix.  Before the fix
    M21 was 13.5 % off (50 MeV proton, 12 periods, 352.21 MHz)."""
    from linac_gen.core.lattice import Lattice
    from linac_gen.elements.field_map import P_ENTRANCE, FieldMap
    from linac_gen.io.field_map_data import FieldMapData
    f = 352.21e6
    g = 1 + 50.0 / PROTON.mass
    lam = math.sqrt(1 - 1 / g ** 2) * C / f
    z_m = np.arange(0.0, 12 * lam + DZ / 2, DZ)
    ramp = np.clip(np.minimum(z_m, z_m[-1] - z_m) / (0.5 * lam), 0, 1)
    ez = np.sin(0.5 * np.pi * ramp) ** 2 * np.cos(2 * np.pi * z_m / lam)

    def matrix(own_freq):
        fd = FieldMapData.from_legacy_1d(z=z_m * 1e3, Ez=ez)
        fm = FieldMap("FM", length=float(z_m[-1] * 1e3), field_data=fd, ke=3.0, phase=-30.0,
                      frequency=own_freq, n_steps=len(z_m) - 1, p_flag=P_ENTRANCE)
        lat = Lattice()
        lat.add(fm)
        beam = Beam(ref=ReferenceParticle(species=PROTON, w_kin=50.0, frequency=f / 1e6),
                    n_particles=3, current=0.0)
        beam.particles[1, 0] = beam.particles[2, 1] = 1e-3
        Simulation(lat, beam).run()
        P = beam.particles
        return np.array([[P[1, 0] - P[0, 0], P[2, 0] - P[0, 0]],
                         [P[1, 1] - P[0, 1], P[2, 1] - P[0, 1]]]) / 1e-3, beam.ref.w_kin

    m0, w0 = matrix(0.0)
    m1, w1 = matrix(f / 1e6)
    assert w0 == w1
    assert np.array_equal(m0, m1)
    assert abs(m1[1, 0]) > 0.3                  # the case has real RF focusing
