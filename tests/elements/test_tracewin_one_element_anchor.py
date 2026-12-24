"""Each particle's own momentum against TraceWin (2.28, PARTRAN, 1000 steps per metre): 200 of TraceWin's own
particles before and after one element of each kind -- solenoid, THIN_STEERING, quadrupole, sector bend between
zero-angle edges, a 5 m low-energy drift -- with wide momentum spreads (fixtures/tracewin_one_element.npz, test beams
and test elements; made by a study script outside the repository).  HELIX pushes TraceWin's 'before' particles through
the same cards and must land on TraceWin's 'after' particles; the phase is compared about its mean (TraceWin's
relative phase carries a constant of its own reference).  With the one-matrix push the magnets miss by the chromatic
part.

The corrector's horizontal kick has the opposite sign in HELIX by its documented convention (steerer.py): compared
as such."""
from pathlib import Path

import numpy as np
import pytest

from linac_gen.core import momentum
from linac_gen.core.beam import Beam
from linac_gen.core.particle import ELECTRON, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.tracking.tracker import Tracker

FIX = np.load(Path(__file__).parent / "fixtures" / "tracewin_one_element.npz")
NAMES = ["e5_sol", "e5_steer", "e50_quad", "e50_bend", "p25_drift"]
SPECIES = {"electron": ELECTRON, "proton": PROTON}


def _push(name, per_particle, tmp_path):
    species, w, f, cards = FIX[f"{name}__meta"]
    deck = tmp_path / f"{name}.dat"
    deck.write_text("\n".join([f"FREQ {float(f)}", "DRIFT 0.001 100", *cards.split("|"), "END", ""]))
    lat = parse_tracewin(str(deck))
    lat = lat[0] if isinstance(lat, tuple) else lat
    P0 = FIX[f"{name}__before"]
    with momentum.setting(per_particle):
        b = Beam(ref=ReferenceParticle(SPECIES[str(species)], float(w), float(f)), n_particles=len(P0), current=0.0)
        b.particles[:, :] = P0
        Tracker(lat, b, pic_solver="off").run()
    return P0, b.particles.copy()


def _rms(d):
    return np.sqrt(np.mean(d * d, axis=0))


@pytest.mark.parametrize("name", NAMES)
def test_each_particle_lands_on_tracewins(name, tmp_path):
    P0, Q = _push(name, True, tmp_path)
    T = FIX[f"{name}__after"]
    d = Q - T
    if name == "e5_steer":                   # HELIX's documented x-kick sign: the kick itself is opposite
        d[:, 1] = (Q[:, 1] - P0[:, 1]) + (T[:, 1] - P0[:, 1])
    r = _rms(d)
    assert r[0] < 1e-6 and r[2] < 1e-6, r            # mm: 0.001 um
    assert r[1] < 1e-5 and r[3] < 1e-5, r            # mrad: 0.01 urad
    assert np.std(d[:, 4]) < 3e-4, np.std(d[:, 4])   # deg, about the mean
    np.testing.assert_array_equal(Q[:, 5], T[:, 5])


@pytest.mark.parametrize("name", ["e5_sol", "e50_quad", "e50_bend"])
def test_one_matrix_misses_by_the_chromatic_part(name, tmp_path):
    _, Q1 = _push(name, False, tmp_path)
    _, Qp = _push(name, True, tmp_path)
    T = FIX[f"{name}__after"]
    one, each = _rms(Q1 - T)[[0, 1, 2, 3]].max(), _rms(Qp - T)[[0, 1, 2, 3]].max()
    assert one > 100 * each, (one, each)


@pytest.mark.parametrize("name", ["e50_g3", "e50_g4", "e50_g5", "e50_g6"])
def test_quad_multipoles_read_from_a_tracewin_card_kick_as_tracewins(name, tmp_path):
    """A QUAD card's plain G3..G6 (no gradient, no good-field radius) read by HELIX's TraceWin reader kick each
    particle as TraceWin does: the kicks are proportional particle by particle, TraceWin's 0.38 % larger in every case
    (its own, not modelled: tracewin_parser.tracewin_multipoles_to_helix)."""
    P0, Q = _push(name, True, tmp_path)
    T = FIX[f"{name}__after"]
    kh, kt = (Q - P0)[:, [1, 3]].ravel(), (T - P0)[:, [1, 3]].ravel()
    ratio = float(np.dot(kh, kt) / np.dot(kh, kh))
    assert abs(ratio - 1.0038) < 0.0015, ratio
    assert np.sqrt(np.mean((kt - ratio * kh) ** 2)) < 2e-3 * np.sqrt(np.mean(kt * kt))


@pytest.mark.parametrize("name,n", [("e50_gfr_u3b", 3), ("e50_gfr_u4b", 4)])
def test_relative_quad_multipoles_are_tracewins(name, n, tmp_path):
    """u3, u4 with a good-field radius (QUAD 100 5 100 0 u3 u4 0 0 20): TraceWin applies a quadrupole's multipole kick
    at its middle (manual), so its kick there is recovered per particle -- the difference of TraceWin's runs with and
    without the component, through each particle's own second half-lens -- and fitted to G_n Re[(x+iy)^(n-1)] L / Brho
    at each particle's own middle position and rigidity; it must be the plain coefficient HELIX's reader makes of the
    card, G_n = g_n / (n-1)!, with TraceWin's 0.38 %."""
    import math
    species, w, f, cards = FIX[f"{name}__meta"]
    deck = tmp_path / "q.dat"
    deck.write_text("\n".join([f"FREQ {float(f)}", *cards.split("|"), "END", ""]))
    lat = parse_tracewin(str(deck))
    lat = lat[0] if isinstance(lat, tuple) else lat
    (q,) = [e for e in lat.elements if type(e).__name__ == "Quadrupole"]
    g_plain = {3: q.g3 / 2.0, 4: q.g4 / 6.0}[n]
    P0, T, Tq = FIX[f"{name}__before"], FIX[f"{name}__after"], FIX["e50_gfr_q__after"]
    np.testing.assert_array_equal(P0, FIX["e50_gfr_q__before"])
    m, L, G = ELECTRON.mass, q.length * 1e-3, q.gradient
    W = float(w) + P0[:, 5]
    brho = np.sqrt(W * (W + 2 * m)) / 299.792458
    k = -G / brho                                     # electron: G > 0 defocuses x

    def half(u, up, kk):
        s = np.sqrt(np.abs(kk))
        a = s * L / 2
        c = np.where(kk > 0, np.cos(a), np.cosh(a))
        sn = np.where(kk > 0, np.sin(a), np.sinh(a))
        return c * u + sn / s * up, c

    xm, m22x = half(P0[:, 0], P0[:, 1], k)
    ym, _ = half(P0[:, 2], P0[:, 3], -k)
    dxp = (T[:, 1] - Tq[:, 1]) / m22x * 1e-3          # rad, TraceWin's kick at the middle
    basis = ((xm + 1j * ym) * 1e-3) ** (n - 1)
    basis = basis.real * L / brho                     # electron: dx' = +G_n Re[...] L / Brho
    fit = float(np.dot(basis, dxp) / np.dot(basis, basis))
    assert abs(fit / g_plain - 1.0038) < 0.0015, (fit, g_plain)
    assert math.isclose(q.gfr, 20.0)
