"""The phase of a cavity card that SET_SYNC_PHASE does not set, against TraceWin itself.

TraceWin 2.28.0.5 (envelope, no current, 2026-12-19) ran the line below twice, with charge -1 and +1 at the H- mass.
Its energies and matrices show the rules:

* FIELD_MAP with P = 0: the phase is the RF phase as the beam enters that map (in a SUPERPOSE group: the map's own
  start), whatever came before, and both charges gain the same;
* FIELD_MAP with P = 1: the phase is added to the clock that runs from the start of the line, and the force takes the
  signed charge;
* in a SUPERPOSE group the clock at a map's start is the one at the group's plus the flight to it at the speed the beam
  enters the group with (P = 0), and P = 1 counts from the clock less that flight; the P of the group's first card, a
  solenoid map's too, holds for all its maps (2026-12-20);
* GAP: both charges gain E0TL cos(phase);
* SET_SYNC_PHASE: the synchronous phase; in a group, of the group's whole RF field.

HELIX used the P = 1 rule for P = 0, read P = 1 as a synchronous phase and slowed H- down in a GAP at -30 deg: in
one MEBT's deck the second buncher gave 41 keV where TraceWin has 0.12 keV.  The maps are synthetic: a two-gap field
f(z) = sin(2 pi z/L) sin^2(pi z/L) on the axis, as a 1-D map and as its axisymmetric 3-D expansion (E0 cos, B0 sin).
"""
import warnings
from pathlib import Path

import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.core.particle import H_MINUS, Particle
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.elements.field_map import P_CLOCK, P_ENTRANCE, P_SYNC, synchronous_phase_deg
from linac_gen.elements.lattice_commands import LatticeCommand
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.io.tracewin_writer import write_tracewin
from linac_gen.tracking.backtrack import backtrack_distribution
from linac_gen.tracking.envelope import EnvelopeSolver
from linac_gen.tracking.matrix_tracking import compute_transfer_matrix, reference_at

L_M, NZ, F_MHZ, C = 0.240, 120, 162.5, 299792458.0
MASS_TW = 939.2943081                       # TraceWin's H- mass (its header line)

LINE = """FIELD_MAP_PATH {maps}
FREQ 162.5
DRIFT 100 20 0 0 0
FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 0
DRIFT 70 20 0 0 0
FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 1
DRIFT 70 20 0 0 0
FIELD_MAP 7700 240 30 20 0.5 0.5 0 0 rf3d 0
DRIFT 70 20 0 0 0
FIELD_MAP 7700 240 30 20 0.5 0.5 0 0 rf3d 1
DRIFT 70 20 0 0 0
GAP 40000 -30 20 0
DRIFT 70 20 0 0 0
SUPERPOSE_MAP 0
FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 0
SUPERPOSE_MAP 150
FIELD_MAP 100 240 -60 20 0 0.5 0 0 rf1d 0
DRIFT 70 20 0 0 0
SET_SYNC_PHASE
FIELD_MAP 100 240 -40 20 0 0.5 0 0 rf1d 0
DRIFT 70 20 0 0 0
END
"""
# gamma - 1 after each cavity, from TraceWin's tracewin.out (1e-3): P = 0, P = 1 (1-D); P = 0, P = 1 (3-D); GAP;
# the group of two maps; SET_SYNC_PHASE.  The line starts at 2.261343.
START = 2.261343e-3
TRACEWIN = {-1: (2.267052, 2.253701, 2.259597, 2.247226, 2.284106, 2.272461, 2.286005),
            +1: (2.267052, 2.280703, 2.286086, 2.301202, 2.338082, 2.324500, 2.338470)}
CAVITIES = ("P = 0", "P = 1", "P = 0, 3-D", "P = 1, 3-D", "GAP", "group", "SET_SYNC_PHASE")
# the energies agree to this (MeV) after seven cavities that each change them by 5 to 35 keV
TOL = 2e-4
TWISS = dict(alpha_x=0.0, beta_x=1.0, emit_x=0.2, alpha_y=0.0, beta_y=1.0, emit_y=0.2, alpha_z=0.0, beta_z=1.0,
             emit_z=0.2)


def _on_axis(z):
    k = np.pi / L_M
    return np.sin(2 * k * z) * np.sin(k * z) ** 2


def write_maps(folder, half=0.020, n=8):
    """rf1d.edz and rf3d.{edx..bdz} as TraceWin ran them (MV/m, T; text, 9 digits)."""
    z = np.linspace(0.0, L_M, NZ + 1)
    f = _on_axis(z)
    (folder / "rf1d.edz").write_text(f"{NZ} {L_M}\n1\n" + "\n".join(f"{v:.9e}" for v in f) + "\n")
    g, h, w = np.linspace(-half, half, n + 1), 1e-5, 2 * np.pi * F_MHZ * 1e6
    f1 = (_on_axis(z + h) - _on_axis(z - h)) / (2 * h)
    f2 = (_on_axis(z + h) - 2 * f + _on_axis(z - h)) / h ** 2
    f1[0] = f1[-1] = 0.0
    k, y, x = np.meshgrid(np.arange(NZ + 1), g, g, indexing="ij")
    comps = {"edx": -x / 2 * f1[k], "edy": -y / 2 * f1[k],
             "edz": f[k] - (x ** 2 + y ** 2) / 4 * (f2[k] + (w / C) ** 2 * f[k]),
             "bdx": w * y / (2 * C ** 2) * f[k] * 1e6, "bdy": -w * x / (2 * C ** 2) * f[k] * 1e6, "bdz": 0.0 * x}
    for ext, a in comps.items():
        (folder / f"rf3d.{ext}").write_text(f"{NZ} {L_M}\n{n} {-half} {half}\n{n} {-half} {half}\n1\n"
                                            + "\n".join(f"{v:.9e}" for v in a.ravel()) + "\n")


@pytest.fixture(scope="module")
def deck(tmp_path_factory):
    d = tmp_path_factory.mktemp("tracewin")
    write_maps(d)
    (d / "line.dat").write_text(LINE.format(maps=d))
    return str(d / "line.dat")


def _ref(charge):
    return ReferenceParticle(Particle(H_MINUS.mass, charge, "H- mass"), START * MASS_TW, F_MHZ)


def _cavities(lat):
    return [i for i, e in enumerate(lat.elements)
            if not isinstance(e, LatticeCommand) and type(e).__name__ != "Drift"]


def _after_each_cavity(engine, lat, charge):
    """The reference energy after every cavity, from one engine."""
    cav = _cavities(lat)
    if engine == "matrix":
        return np.array([reference_at(lat, _ref(charge), i + 1).w_kin for i in cav])
    if engine == "multiparticle":
        rec = Simulation(lat, Beam(_ref(charge), 3, 0.0), space_charge=None).run()
    else:
        rec = EnvelopeSolver(lat, _ref(charge), TWISS, current=5.0 if "5 mA" in engine else 0.0,
                             record_substeps="steps" in engine).run()
    w = np.asarray(rec.ref_w_kin)
    return np.array([w[rec.element_exit_idx[i]] for i in cav])


@pytest.mark.parametrize("charge", [-1, 1])
@pytest.mark.parametrize("engine", ["multiparticle", "envelope", "envelope, steps", "envelope, 5 mA", "matrix"])
def test_every_engine_gives_tracewins_energies(deck, charge, engine):
    lat, meta = parse_tracewin(deck)
    got = _after_each_cavity(engine, lat, charge)
    want = np.array(TRACEWIN[charge]) * 1e-3 * MASS_TW
    worst = int(np.argmax(np.abs(got - want)))
    assert np.abs(got - want).max() < TOL, (CAVITIES[worst], got[worst], want[worst])


EARLY = """FIELD_MAP_PATH {maps}
FREQ 162.5
DRIFT 100 20 0 0 0
SUPERPOSE_MAP 0
FIELD_MAP 100 240 30 20 0 0.0001 0 0 rf1d 0
SUPERPOSE_MAP -60
FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 0
DRIFT 70 20 0 0 0
END
"""


@pytest.mark.parametrize("engine", ["multiparticle", "envelope", "envelope, steps", "envelope, 5 mA", "matrix"])
def test_a_map_that_starts_before_its_group(deck, engine, tmp_path):
    """SUPERPOSE_MAP -60: the beam enters that map 60 mm inside.  Its phase is still the one at its own start:
    TraceWin gains 9.36 keV (H-), where 30 deg at the group's entrance would lose 10.91 keV."""
    (tmp_path / "early.dat").write_text(EARLY.format(maps=Path(deck).parent))
    lat = parse_tracewin(str(tmp_path / "early.dat"))[0]
    assert _after_each_cavity(engine, lat, -1)[0] == pytest.approx(2.271310e-3 * MASS_TW, abs=5e-6)


# gamma - 1 after each cavity (1e-3), H-, from TraceWin's runs of more lines.  The energies agree within 10 eV; a
# SET_SYNC_PHASE given to another card than TraceWin's is 25 keV off, and so are the two groups of cavities by the rules
# of a map on its own (17 and 21 keV).
OTHER_LINES = {
    "SET_SYNC_PHASE inside a group, behind a solenoid map": ("""SUPERPOSE_MAP 0
FIELD_MAP 10 240 0 20 1 0 0 0 sol1d 0
SET_SYNC_PHASE
SUPERPOSE_MAP 60
FIELD_MAP 100 240 -40 20 0 0.5 0 0 rf1d 0
""", [2.274794]),
    "SET_SYNC_PHASE in front of that group: the solenoid map takes it": ("""SET_SYNC_PHASE
SUPERPOSE_MAP 0
FIELD_MAP 10 240 0 20 1 0 0 0 sol1d 0
SUPERPOSE_MAP 60
FIELD_MAP 100 240 -40 20 0 0.5 0 0 rf1d 0
""", [2.247819]),
    "SET_SYNC_PHASE before a GAP: the GAP takes it": ("""SET_SYNC_PHASE
GAP 40000 -30 20 0
DRIFT 70 20 0 0 0
FIELD_MAP 100 240 -40 20 0 0.5 0 0 rf1d 0
""", [2.298223, 2.283856]),
    "SET_SYNC_PHASE before a solenoid map alone": ("""SET_SYNC_PHASE
FIELD_MAP 10 240 0 20 1 0 0 0 sol1d 0
DRIFT 70 20 0 0 0
FIELD_MAP 100 240 -40 20 0 0.5 0 0 rf1d 0
""", [2.261343, 2.247819]),
    "P = 1 before and after a frequency change": ("""FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 1
DRIFT 70 20 0 0 0
FREQ 325
FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 1
DRIFT 70 20 0 0 0
FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 0
""", [2.275039, 2.274923, 2.274907]),
    "P = 1 on two cavities of a group": ("""SUPERPOSE_MAP 0
FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 1
SUPERPOSE_MAP 170
FIELD_MAP 100 240 -40 20 0 0.5 0 0 rf1d 1
""", [2.290013]),
    "SET_SYNC_PHASE on the second cavity of a group: the phase of the group's field": ("""SUPERPOSE_MAP 0
FIELD_MAP 100 240 30 20 0 0.5 0 0 rf1d 1
SET_SYNC_PHASE
SUPERPOSE_MAP 170
FIELD_MAP 100 240 -40 20 0 0.5 0 0 rf1d 0
""", [2.266011]),
    "SET_SYNC_PHASE before a GAP with P = 1, then one without it: no difference": ("""SET_SYNC_PHASE
GAP 40000 -30 20 1
DRIFT 100 20 0 0 0
GAP 40000 -30 20 1
""", [2.294274, 2.279163]),
    "GAP with P = 1 behind frequency changes: its phase counts in degrees of the beam's frequency": ("""FREQ 325
GAP 40000 -75 20 1
DRIFT 90 20 0 0 0
GAP 40000 20 20 1
DRIFT 90 20 0 0 0
FREQ 162.5
GAP 40000 -75 20 1
""", [2.303102, 2.343049, 2.302580]),
    "NCELLS with P = 1 behind frequency changes: the same": ("""FREQ 325
NCELLS 1 2 0.067 500000 -40 20 1
DRIFT 90 20 0 0 0
NCELLS 1 2 0.067 300000 25 20 1
DRIFT 90 20 0 0 0
FREQ 162.5
NCELLS 1 2 0.067 400000 -75 20 1
""", [2.289643, 2.300154, 2.282737]),
    "NCELLS with P = 0 and with SET_SYNC_PHASE behind one: in their own degrees": ("""FREQ 325
NCELLS 1 2 0.067 500000 -40 20 0
DRIFT 90 20 0 0 0
SET_SYNC_PHASE
NCELLS 1 2 0.067 300000 -25 20 1
DRIFT 90 20 0 0 0
GAP 40000 -75 20 1
""", [2.286384, 2.304273, 2.339064]),
    "GAP with P = 2, then 3: the energy of P = 0": ("""GAP 40000 -30 20 2
DRIFT 100 20 0 0 0
GAP 40000 30 20 3
""", [2.298223, 2.335103]),
}


def _group_cards(*maps):
    """The cards of a group from (z0, phase, P[, strength[, SET_SYNC_PHASE]]); phase None: a solenoid map."""
    out = ""
    for z0, phase, p, *more in maps:
        k, sync = (*more, *(0.5, False)[len(more):])
        out += "SET_SYNC_PHASE\n" * sync + f"SUPERPOSE_MAP {z0}\n" + (
            f"FIELD_MAP 10 240 0 20 0.2 0 0 0 sol1d {p}\n" if phase is None
            else f"FIELD_MAP 100 240 {phase} 20 0 {k} 0 0 rf1d {p}\n")
    return out


OTHER_LINES |= {f"group: {name}": (_group_cards(*maps), [want]) for name, maps, want in [
    ("SET_SYNC_PHASE on the second of two", [(0, 30, 0), (170, -40, 0, 0.5, True)], 2.284496),
    ("SET_SYNC_PHASE on the first of two", [(0, -40, 0, 0.5, True), (170, 30, 0)], 2.284070),
    ("SET_SYNC_PHASE on the second of three", [(0, 30, 0), (170, -40, 0, 0.3, True), (300, 100, 0, 0.4)], 2.289532),
    ("P = 0, 1", [(0, 30, 0), (170, -40, 1)], 2.253475),
    ("P = 1, 0", [(0, 30, 1), (170, -40, 0)], 2.290013),
    ("P = 1, 0, 1", [(0, 30, 1), (170, -40, 0), (300, 100, 1, 0.4)], 2.286235),
    ("P = 0, 1, 1", [(0, 30, 0), (170, -40, 1), (300, 100, 1, 0.4)], 2.267496),
    ("P = 1, 0, the second card's map first on the line", [(60, 30, 1), (0, -40, 0)], 2.290373),
    ("P = 0, 1, the second 60 mm before a weak first one", [(0, 30, 0, 1e-4), (-60, 30, 1)], 2.271310),
    ("a solenoid with P = 0, then P = 1", [(0, None, 0), (100, 30, 1)], 2.267052),
    ("a solenoid with P = 1, then P = 0", [(0, None, 1), (100, 30, 0)], 2.275039),
    ("P = 1, then a solenoid", [(0, 30, 1), (100, None, 0)], 2.275039),
    ("P = 1, then SET_SYNC_PHASE", [(0, 30, 1), (170, -40, 0, 0.5, True)], 2.266011),
    ("SET_SYNC_PHASE, then P = 1", [(0, -40, 0, 0.5, True), (170, 30, 1)], 2.284070),
    ("SET_SYNC_PHASE with P = 1, then P = 0", [(0, -40, 1, 0.5, True), (170, 30, 0)], 2.264847),
]}


@pytest.mark.parametrize("saved", [False, True], ids=["as written", "saved by HELIX"])
@pytest.mark.parametrize("line", OTHER_LINES)
def test_more_lines(line, saved, tmp_path):
    z = np.linspace(0.0, L_M, NZ + 1)
    (tmp_path / "sol1d.bsz").write_text(f"{NZ} {L_M}\n1\n" + "\n".join(
        f"{v:.9e}" for v in 0.1 * np.sin(np.pi * z / L_M) ** 2) + "\n")
    write_maps(tmp_path)
    cards, want = OTHER_LINES[line]
    (tmp_path / "a.dat").write_text(f"FREQ 162.5\nDRIFT 100 20 0 0 0\n{cards}DRIFT 70 20 0 0 0\nEND\n")
    lat = parse_tracewin(str(tmp_path / "a.dat"))[0]
    if saved:
        write_tracewin(lat, str(tmp_path / "b.dat"))
        text = (tmp_path / "b.dat").read_text(encoding="latin-1")
        assert text.count("SET_SYNC_PHASE") == cards.count("SET_SYNC_PHASE")
        for at in ("SET_SYNC_PHASE\nSUPERPOSE_MAP 60\n", "SET_SYNC_PHASE\nSUPERPOSE_MAP 170\n"):
            assert at in text or at not in cards
        lat = parse_tracewin(str(tmp_path / "b.dat"))[0]
    for engine in ("matrix", "multiparticle", "envelope"):
        got = _after_each_cavity(engine, lat, -1)
        np.testing.assert_allclose(got, np.array(want) * 1e-3 * MASS_TW, atol=3e-5 if "group" in line else 5e-6)


def test_the_reader_gives_each_card_its_rule(deck):
    lat, meta = parse_tracewin(deck)
    cav = [lat.elements[i] for i in _cavities(lat)]
    assert [c.p_flag for c in cav[:4]] == [P_ENTRANCE, P_CLOCK, P_ENTRANCE, P_CLOCK]
    assert cav[4].abs_charge
    assert [c.p_flag for _z0, c in cav[5].children] == [P_ENTRANCE, P_ENTRANCE]
    assert cav[6].p_flag == P_SYNC
    # P = 1 is said once per deck: HELIX read it as a synchronous phase before
    assert len(meta["warnings"]) == 1 and "P = 1 is an absolute phase" in meta["warnings"][0]


@pytest.mark.parametrize("engine", ["multiparticle", "matrix"])
def test_both_charges_are_identical_but_for_p_1(deck, engine, tmp_path):
    """Without the P = 1 maps TraceWin's two runs agree to the last digit; so must HELIX's, matrices included."""
    lines = [ln for ln in LINE.splitlines(keepends=True) if not ln.rstrip().endswith(("rf1d 1", "rf3d 1"))]
    p = tmp_path / "p0.dat"
    p.write_text("".join(lines).format(maps=Path(deck).parent))
    lat = parse_tracewin(str(p))[0]
    minus, plus = (_after_each_cavity(engine, lat, q) for q in (-1, 1))
    np.testing.assert_allclose(minus[:-1], plus[:-1], rtol=1e-13)
    assert minus[-1] == pytest.approx(plus[-1], abs=1e-7)          # SET_SYNC_PHASE: an iteration, stopped at 0.005 deg
    m = [compute_transfer_matrix(lat, _ref(q)) for q in (-1, 1)]
    np.testing.assert_allclose(m[0], m[1], rtol=0, atol=1e-6 * np.abs(m[0]).max())


def test_the_rf_focusing_has_tracewins_sign_and_size(deck):
    """M21 (1/m) and M65 (dp/p per m) of the first four maps for H-: the sign follows the phase."""
    lat = parse_tracewin(deck)[0]
    tracewin = [(+0.09253, -0.18504), (+0.06339, -0.12729), (+0.09239, -0.18583), (+0.06971, -0.14065)]
    for i, (m21, m65) in zip(_cavities(lat), tracewin, strict=False):       # (the first four)
        a, b = reference_at(lat, _ref(-1), i), reference_at(lat, _ref(-1), i + 1)
        m = compute_transfer_matrix(lat, _ref(-1), i, i)
        # HELIX: mm, mrad, deg (late > 0), MeV; TraceWin: m, rad, z (ahead > 0), dp/p
        dpp = 1.0 / (b.beta ** 2 * (b.w_kin + b.species.mass))
        deg_per_m = -360.0 / (a.beta * a.wavelength * 1e-3)
        assert m[1, 0] == pytest.approx(m21, abs=5e-4)
        assert m[5, 4] * dpp * deg_per_m == pytest.approx(m65, abs=2e-3)


@pytest.mark.parametrize("charge", [-1, 1])
def test_the_line_tracks_back(deck, charge):
    """Backward tracking undoes the new rules: the particles return."""
    lat = parse_tracewin(deck)[0]
    beam = Beam(_ref(charge), 40, 0.0)
    rng = np.random.default_rng(3)
    beam.particles[:, :6] = rng.normal(size=(40, 6)) * np.array([1.0, 1.5, 1.0, 1.5, 4.0, 5e-3])
    start = beam.particles[:, :6].copy()
    Simulation(lat, beam, space_charge=None).run()
    moved = np.abs(beam.particles[:, :6] - start).max(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # (commands and apertures: said by the backtracker)
        backtrack_distribution(lat, beam, _ref(charge))
    back = np.abs(beam.particles[:, :6] - start).max(0)
    assert np.all(moved > 1e-3) and np.all(back < 1e-6 * np.maximum(moved, 1.0)), (moved, back)


def test_the_synchronous_phase_of_a_bare_map_is_the_one_set_sync_phase_takes(deck, tmp_path):
    """The phase a P = 0 map works at, given to SET_SYNC_PHASE, gives the same energy for either charge."""
    lat = parse_tracewin(deck)[0]
    i = _cavities(lat)[2]
    got = []
    for charge in (-1, 1):
        a = reference_at(lat, _ref(charge), i)
        phi_s = synchronous_phase_deg(lat.elements[i], a)
        text = (f"FIELD_MAP_PATH {Path(deck).parent}\nFREQ 162.5\nSET_SYNC_PHASE\n"
                f"FIELD_MAP 7700 240 {phi_s!r} 20 0.5 0.5 0 0 rf3d 0\nEND\n")
        (tmp_path / "s.dat").write_text(text)
        sync = parse_tracewin(str(tmp_path / "s.dat"))[0]
        w = reference_at(sync, a.copy(), len(sync.elements)).w_kin
        assert w == pytest.approx(reference_at(lat, _ref(charge), i + 1).w_kin, abs=2e-6)
        assert synchronous_phase_deg(sync.elements[-1], a) == pytest.approx(phi_s)
        got.append((phi_s, w - a.w_kin))
    assert -90.0 < got[0][0] < 0.0 and got[0][1] > 0.0       # bunching and accelerating, for H- too
