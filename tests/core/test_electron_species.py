"""Electrons in HELIX: the species, and electron transport against closed forms.

The species table gained ``electron`` (0.51099895 MeV, charge −1).  What an
electron changes is its mass: at the same momentum and charge, every
transverse optics block must equal the H⁻ one; the mass enters through β and γ
(phase slip, path-length timing, the space-charge 1/(β³γ³)).  Each of those is
checked here against an independent closed form:

* rigidity and kinematics at 50 MeV;
* quadrupole, solenoid and sector-bend x/y blocks equal to H⁻'s at equal Bρ, and
  the quadrupole's focusing strength equal to cos/cosh(√(|G|/Bρ)·L);
* drift phase slip −360·L/(β³γ³·m·λ) at γ ≈ 490 (β = 1 − 2e-6);
* a four-dipole rectangular chicane: the arrival-phase change of ±δ particles
  against the exact path length and flight time of the geometry;
* a DC KV beam drifting with space charge at γ = 2 and γ = 10, multiparticle
  (uniform and 2-D PIC kernels) and envelope, against the KV envelope
  equation R'' = K/R + ε²/R³ with K = 2I/(I₀β³γ³), I₀ = mc²/(30 Ω) = 17045 A.
"""
import math

import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.core.config import BeamConfig, SpaceChargeConfig
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import (DEUTERON, ELECTRON, H_MINUS, PROTON,
                                     SPECIES_BY_NAME, SPECIES_NAMES)
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.distributions.factory import create_beam
from linac_gen.elements.dipole import Dipole
from linac_gen.elements.drift import Drift
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.elements.solenoid import Solenoid
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.tracking.matrix_tracking import compute_transfer_matrix

M_E = 0.51099895                 # MeV, CODATA 2018
C_M_S = 299792458.0
F_SBAND = 2998.5                 # MHz


def _p(w, m):
    """Momentum (MeV/c) of kinetic energy ``w`` (MeV), rest energy ``m``."""
    return math.sqrt(w * (w + 2.0 * m))


# ---------------------------------------------------------------------------
# the species
# ---------------------------------------------------------------------------
def test_electron_in_the_species_table():
    assert SPECIES_NAMES[:3] == ("proton", "deuteron", "H-")    # GUI box order kept
    assert SPECIES_BY_NAME["electron"] is ELECTRON
    assert (ELECTRON.mass, ELECTRON.charge) == (M_E, -1)
    assert [SPECIES_BY_NAME[n] for n in ("proton", "deuteron", "H-")] == [PROTON, DEUTERON, H_MINUS]


def test_a_beam_config_makes_electrons():
    cfg = BeamConfig(species="electron", energy=50.0, frequency=F_SBAND, current=0.0,
                     n_particles=100, distribution="gaussian")
    beam = create_beam(cfg, seed=1)
    assert beam.ref.species is ELECTRON


def test_rigidity_and_kinematics_at_50_MeV():
    ref = ReferenceParticle(species=ELECTRON, w_kin=50.0, frequency=F_SBAND)
    g = 1.0 + 50.0 / M_E
    assert ref.gamma == pytest.approx(g, rel=1e-14)
    assert ref.beta == pytest.approx(math.sqrt(1.0 - 1.0 / g ** 2), rel=1e-14)
    assert ref.brho == pytest.approx(_p(50.0, M_E) * 1e6 / C_M_S, rel=1e-12)    # T m


# ---------------------------------------------------------------------------
# transverse optics: only the rigidity matters
# ---------------------------------------------------------------------------
def _optics_lattice():
    lat = Lattice()
    lat.add(Drift("D0", 250.0, aperture=20.0))
    lat.add(Quadrupole("Q1", 100.0, gradient=8.0, aperture=20.0))
    lat.add(Drift("D1", 300.0, aperture=20.0))
    lat.add(Solenoid("S1", 200.0, 0.3, aperture=20.0))
    lat.add(Dipole("B1", angle=10.0, rho=1500.0, aperture=30.0))
    lat.add(Quadrupole("Q2", 100.0, gradient=-6.0, aperture=20.0))
    return lat


def test_transverse_blocks_equal_h_minus_at_equal_rigidity():
    w_e = 50.0
    p = _p(w_e, M_E)
    w_h = math.hypot(p, H_MINUS.mass) - H_MINUS.mass          # same momentum, same charge
    ref_e = ReferenceParticle(species=ELECTRON, w_kin=w_e, frequency=F_SBAND)
    ref_h = ReferenceParticle(species=H_MINUS, w_kin=w_h, frequency=F_SBAND)
    assert ref_e.brho == pytest.approx(ref_h.brho, rel=1e-12)
    m_e = np.asarray(compute_transfer_matrix(_optics_lattice(), ref_e))
    m_h = np.asarray(compute_transfer_matrix(_optics_lattice(), ref_h))
    np.testing.assert_allclose(m_e[:4, :4], m_h[:4, :4], rtol=1e-10, atol=1e-12)


def test_quadrupole_strength_against_the_closed_form():
    ref = ReferenceParticle(species=ELECTRON, w_kin=50.0, frequency=F_SBAND)
    g, length = 8.0, 100.0
    lat = Lattice()
    lat.add(Quadrupole("Q", length, gradient=g, aperture=20.0))
    m = np.asarray(compute_transfer_matrix(lat, ref))
    k = math.sqrt(g / ref.brho)                    # 1/m
    phi = k * length * 1e-3
    focus, defocus = sorted((m[0, 0], m[2, 2]))    # one plane focuses, the other defocuses
    assert focus == pytest.approx(math.cos(phi), rel=1e-9)
    assert defocus == pytest.approx(math.cosh(phi), rel=1e-9)
    # same sign convention as H⁻ (also charge −1), the opposite of the proton's
    p = _p(50.0, M_E)
    for sp, same in ((H_MINUS, True), (PROTON, False)):
        w = math.hypot(p, sp.mass) - sp.mass
        m2 = np.asarray(compute_transfer_matrix(lat, ReferenceParticle(species=sp, w_kin=w, frequency=F_SBAND)))
        assert bool(abs(m2[0, 0] - m[0, 0]) < 1e-9) == same


# ---------------------------------------------------------------------------
# longitudinal: the mass enters through beta and gamma
# ---------------------------------------------------------------------------
def test_drift_phase_slip_at_gamma_490():
    ref = ReferenceParticle(species=ELECTRON, w_kin=250.0, frequency=F_SBAND)
    length = 10000.0                                               # mm
    lat = Lattice()
    lat.add(Drift("D", length, aperture=20.0))
    m = np.asarray(compute_transfer_matrix(lat, ref))
    g = 1.0 + 250.0 / M_E
    b = math.sqrt(1.0 - 1.0 / g ** 2)
    lam = C_M_S / (F_SBAND * 1e6) * 1e3                            # mm
    assert m[4, 5] == pytest.approx(-360.0 * length / (b ** 3 * g ** 3 * M_E * lam), rel=1e-9)


# TraceWin's conventions: |rho| on every card, the bend's sign in alpha, and each face the beam crosses
# tilted rotated by +|alpha| (beta > 0 defocuses, whatever the signs -- TraceWin manual, EDGE)
CHICANE = """FREQ 2998.5
EDGE 0 2000 20 0.45 2.8 20 0
BEND 5.729577951 2000 0 20 0
EDGE 5.729577951 2000 20 0.45 2.8 20 0
DRIFT 1000 20
EDGE 5.729577951 2000 20 0.45 2.8 20 0
BEND -5.729577951 2000 0 20 0
EDGE 0 2000 20 0.45 2.8 20 0
DRIFT 500 20
EDGE 0 2000 20 0.45 2.8 20 0
BEND -5.729577951 2000 0 20 0
EDGE 5.729577951 2000 20 0.45 2.8 20 0
DRIFT 1000 20
EDGE 5.729577951 2000 20 0.45 2.8 20 0
BEND 5.729577951 2000 0 20 0
EDGE 0 2000 20 0.45 2.8 20 0
END
"""


def _chicane_time(delta, w0=50.0, rho=2.0, theta=0.1, drift=1.0, middle=0.5):
    """Flight time (s) through the rectangular chicane above for a particle of
    relative momentum offset ``delta``: four arcs of radius ρ(1+δ) that each
    cross the magnet's straight length ρ·sinθ, two tilted drifts whose length
    along z is fixed (drift·cosθ), and the middle drift."""
    p = _p(w0, M_E) * (1.0 + delta)
    e = math.hypot(p, M_E)
    beta = p / e
    rho_d = rho * (1.0 + delta)
    th = math.asin(math.sin(theta) / (1.0 + delta))
    path = 4.0 * rho_d * th + 2.0 * drift * math.cos(theta) / math.cos(th) + middle
    return path / (beta * C_M_S)


def test_chicane_arrival_phase_against_the_geometry(tmp_path):
    deck = tmp_path / "chicane.dat"
    deck.write_text(CHICANE)
    lat, _ = parse_tracewin(str(deck))
    ref = ReferenceParticle(species=ELECTRON, w_kin=50.0, frequency=F_SBAND)
    p0 = _p(50.0, M_E)
    deltas = (1e-3, -1e-3)
    beam = Beam(ref=ref, n_particles=3, current=0.0)
    for i, d in enumerate(deltas, start=1):
        beam.particles[i, 5] = math.hypot(p0 * (1 + d), M_E) - math.hypot(p0, M_E)    # dW (MeV)
    Simulation(lat, beam).run()
    phi = beam.particles[:, 4] - beam.particles[0, 4]                                  # deg
    t0 = _chicane_time(0.0)
    want = [360.0 * F_SBAND * 1e6 * (_chicane_time(d) - t0) for d in deltas]
    # the part linear in delta (half the difference) -- second-order terms cancel
    got_lin, want_lin = 0.5 * (phi[1] - phi[2]), 0.5 * (want[0] - want[1])
    assert want_lin < 0.0                          # more momentum: shorter path, earlier
    assert got_lin == pytest.approx(want_lin, rel=2e-3)
    assert not np.any(beam.lost)


# ---------------------------------------------------------------------------
# space charge: the electron's 1/(beta^3 gamma^3)
# ---------------------------------------------------------------------------
def _kv_envelope(r0, rp0, k, eps, length, n=20000):
    """Edge radius R(s) of a round KV beam (RK4 of R'' = K/R + eps^2/R^3), m."""
    h = length / n
    r, rp = r0, rp0
    f = lambda r_: k / r_ + eps * eps / r_ ** 3             # noqa: E731
    for _ in range(n):
        k1r, k1p = rp, f(r)
        k2r, k2p = rp + 0.5 * h * k1p, f(r + 0.5 * h * k1r)
        k3r, k3p = rp + 0.5 * h * k2p, f(r + 0.5 * h * k2r)
        k4r, k4p = rp + h * k3p, f(r + h * k3r)
        r += h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        rp += h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
    return r


@pytest.mark.parametrize("w_kin, current_ma, kernel, tol", [
    (M_E, 50.0, "uniform", 0.005),        # gamma = 2
    (M_E, 50.0, "pic2d", 0.02),
    (9.0 * M_E, 5000.0, "uniform", 0.005),  # gamma = 10
])
def test_dc_kv_beam_spreads_as_the_envelope_equation(w_kin, current_ma, kernel, tol):
    g = 1.0 + w_kin / M_E
    bg = math.sqrt(g * g - 1.0)
    b = bg / g
    eps_rms_n = 0.5                                     # mm mrad, normalised rms
    beta_tw = 4.0                                       # m/rad: sigma = sqrt(eps beta)
    cfg = BeamConfig(species="electron", energy=w_kin, frequency=F_SBAND, current=current_ma,
                     n_particles=20000, distribution="kv", emit_nx=eps_rms_n, emit_ny=eps_rms_n,
                     alpha_x=0.0, beta_x=beta_tw, alpha_y=0.0, beta_y=beta_tw, continuous=True)
    beam = create_beam(cfg, seed=7)
    lat = Lattice()
    length = 2000.0
    lat.add(Drift("D", length, aperture=500.0))
    sc = SpaceChargeConfig(dc_kernel=kernel)
    Simulation(lat, beam, space_charge=sc).run()
    assert beam.continuous and not np.any(beam.lost)
    sx = float(np.std(beam.particles[:, 0]))                       # mm
    # KV: edge radius 2 sigma, edge emittance 4 eps_rms (geometric)
    eps_edge = 4.0 * eps_rms_n / bg * 1e-6              # m rad
    r0 = 2.0 * math.sqrt(eps_rms_n / bg * beta_tw) * 1e-3
    i0 = M_E * 1e6 / 29.9792458                         # A, mc^2/(30 Ohm): 17045 A
    k = 2.0 * (current_ma * 1e-3) / (i0 * b ** 3 * g ** 3)
    want = 0.5 * _kv_envelope(r0, 0.0, k, eps_edge, length * 1e-3) * 1e3      # sigma, mm
    grown = want / (0.5 * r0 * 1e3)
    assert grown > 1.2                                  # space charge dominates the drift
    assert sx == pytest.approx(want, rel=tol)


@pytest.mark.parametrize("w_kin, current_ma", [(M_E, 50.0), (9.0 * M_E, 5000.0)])
def test_dc_kv_envelope_solver_spreads_as_the_envelope_equation(w_kin, current_ma):
    """The envelope solver's DC kick (uniform-cylinder field) carries the same
    1/gamma^2 of the beam's magnetic force as the multiparticle kernels."""
    from linac_gen.cli.common import run_envelope_sim
    g = 1.0 + w_kin / M_E
    bg = math.sqrt(g * g - 1.0)
    b = bg / g
    eps_rms_n, beta_tw, length = 0.5, 4.0, 2000.0
    cfg = BeamConfig(species="electron", energy=w_kin, frequency=F_SBAND, current=current_ma,
                     n_particles=1000, distribution="kv", emit_nx=eps_rms_n, emit_ny=eps_rms_n,
                     alpha_x=0.0, beta_x=beta_tw, alpha_y=0.0, beta_y=beta_tw, continuous=True)
    lat = Lattice()
    lat.add(Drift("D", length, aperture=500.0))
    res = run_envelope_sim(lat, cfg)
    sx = float(np.asarray(res.sigma_x)[-1])
    eps_edge = 4.0 * eps_rms_n / bg * 1e-6
    r0 = 2.0 * math.sqrt(eps_rms_n / bg * beta_tw) * 1e-3
    k = 2.0 * (current_ma * 1e-3) / (M_E * 1e6 / 29.9792458 * b ** 3 * g ** 3)
    want = 0.5 * _kv_envelope(r0, 0.0, k, eps_edge, length * 1e-3) * 1e3
    assert want / (0.5 * r0 * 1e3) > 1.2
    assert sx == pytest.approx(want, rel=0.005)


def test_a_foil_does_not_strip_electrons():
    """The two-step stripping model is H-'s: an electron (negative too) passes with
    scattering and energy loss only, recorded as nothing unstripped."""
    from linac_gen.elements.foil import Foil
    foil = Foil("F", material="C", thickness_ug_cm2=300.0, strip_model="two_step")
    e_ref = ReferenceParticle(species=ELECTRON, w_kin=250.0, frequency=2998.5)
    h_ref = ReferenceParticle(species=H_MINUS, w_kin=800.0, frequency=162.5)
    assert foil.stripping_fractions(e_ref) == (1.0, 0.0, 0.0)
    f_p, f_h0, f_hm = foil.stripping_fractions(h_ref)
    assert 0.0 < f_p < 1.0 and f_h0 > 0.0 and abs(f_p + f_h0 + f_hm - 1.0) < 1e-12
