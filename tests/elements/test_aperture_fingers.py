"""Finger apertures (TraceWin ``APERTURE dx dy n`` with n = 4 or 5).

For a finger ``dx`` is the centre of the plate and ``dy`` its full width:

    n = 5 (vertical finger):   lost if  dx - dy/2 <= y <= dx + dy/2   (x is not tested)
    n = 4 (horizontal finger): lost if  dx - dy/2 <= x <= dx + dy/2   (y is not tested)

The rule was checked in TraceWin 2.28 with test particles on single-card decks: for both types with a positive
and a negative centre and an edge on the axis (a particle exactly on that edge is removed; the plate is one
sided), and for the vertical finger also with a plate that contains the axis, a zero width (only a particle
exactly on the line is removed) and a negative width (nothing is removed).  The two types differ only in the
coordinate they test.  The cases below are synthetic: positions chosen on, just inside and just outside every
edge, with the expected flag written out for each.
"""
import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.aperture import Aperture
from linac_gen.io.tracewin_parser import parse_tracewin

UP = lambda v: float(np.nextafter(v, np.inf))      # noqa: E731  one representable step up (never from 0:
DN = lambda v: float(np.nextafter(v, -np.inf))     # noqa: E731  a subnormal is zero under flush-to-zero)
TINY = 1.0e-300                                    # mm: the smallest step used beside an edge at 0
FAR = 1.0e3                                        # mm: far outside any pipe, in the coordinate that is not tested

# (card, [(tested coordinate in mm, lost?), ...]) -- each position is used at three values of the other coordinate.
CASES = [
    ("7.5 3", [(6.0, True), (DN(6.0), False), (UP(6.0), True), (7.5, True), (9.0, True), (UP(9.0), False),
               (DN(9.0), True), (0.0, False), (-7.5, False), (-6.0, False), (-9.0, False), (30.0, False)]),
    ("4 8", [(0.0, True), (-0.0, True), (-TINY, False), (TINY, True), (1e-12, True), (-1e-12, False),
             (8.0, True), (UP(8.0), False), (4.0, True), (-4.0, False), (-8.0, False)]),
    ("-4 8", [(0.0, True), (TINY, False), (-TINY, True), (-8.0, True), (DN(-8.0), False), (UP(-8.0), True),
              (-4.0, True), (4.0, False), (8.0, False)]),
    ("1 8", [(0.0, True), (-3.0, True), (DN(-3.0), False), (5.0, True), (UP(5.0), False), (-5.0, False), (3.0, True)]),
    ("0 0", [(0.0, True), (-0.0, True), (TINY, False), (-TINY, False), (1.0, False), (-1.0, False)]),
    ("5 0", [(5.0, True), (UP(5.0), False), (DN(5.0), False), (0.0, False), (-5.0, False)]),
    ("5 -2", [(4.0, False), (5.0, False), (6.0, False), (0.0, False), (-5.0, False), (4.5, False)]),
]


def _beam(xs, ys):
    ref = ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21)
    beam = Beam(ref=ref, n_particles=len(xs), current=0.0)
    beam.particles[:, 0] = xs
    beam.particles[:, 2] = ys
    return beam


def _card(tmp_path, text):
    """The element HELIX builds from one APERTURE card, through the deck parser."""
    deck = tmp_path / "one_card.dat"
    deck.write_text(f"DRIFT 10 30 0 0 0\nAPERTURE {text}\nDRIFT 10 30 0 0 0\nEND\n")
    lattice, _ = parse_tracewin(str(deck))
    found = [e for e in lattice.elements if isinstance(e, Aperture)]
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize("ftype", [5, 4])
@pytest.mark.parametrize("card,cases", CASES, ids=[c[0] for c in CASES])
def test_finger_removes_the_closed_interval_in_its_own_coordinate(tmp_path, ftype, card, cases):
    ap = _card(tmp_path, f"{card} {ftype}")
    u = np.array([c[0] for c in cases] * 3)
    other = np.repeat([0.0, FAR, -FAR], len(cases))
    expect = np.array([c[1] for c in cases] * 3)
    beam = _beam(other, u) if ftype == 5 else _beam(u, other)
    ap.apply(beam)
    got = np.asarray(beam.lost, bool)
    wrong = np.flatnonzero(got != expect)
    assert len(wrong) == 0, [(float(u[i]), float(other[i]), bool(expect[i])) for i in wrong[:6]]


def test_finger_does_not_test_the_other_coordinate():
    y = np.array([7.0, 7.0, 7.0, 20.0, 20.0, -7.0])
    x = np.array([0.0, 500.0, -500.0, 0.0, 500.0, 0.0])
    beam = _beam(x, y)
    Aperture("F", dx=7.5, dy=3.0, aperture_type=5).apply(beam)
    assert list(beam.lost) == [True, True, True, False, False, False]
    beam = _beam(y, x)                                   # the same numbers with the planes swapped
    Aperture("F", dx=7.5, dy=3.0, aperture_type=4).apply(beam)
    assert list(beam.lost) == [True, True, True, False, False, False]


def test_finger_keeps_its_width_as_given():
    """For a finger ``dy`` is a width: zero and negative values are not replaced by ``dx``."""
    assert Aperture("F", dx=5.0, dy=0.0, aperture_type=5).dy == 0.0
    assert Aperture("F", dx=5.0, dy=-2.0, aperture_type=4).dy == -2.0
    assert Aperture("R", dx=5.0, dy=0.0, aperture_type=0).dy == 5.0      # rectangles keep the old default
    assert Aperture("C", dx=5.0, dy=0.0, aperture_type=1).dy == 5.0


@pytest.mark.parametrize("ftype", [0, 1, 3])
def test_other_shapes_are_unchanged(ftype):
    """Types 0, 1 and 3 give the flags of the formulas they always had, on 10,000 random particles."""
    rng = np.random.default_rng(20261223)
    x, y = rng.uniform(-25, 25, 10000), rng.uniform(-25, 25, 10000)
    beam = _beam(x, y)
    Aperture("A", dx=12.0, dy=7.0, aperture_type=ftype).apply(beam)
    old = (x * x + y * y > 144.0) if ftype == 1 else ((np.abs(x) > 12.0) | (np.abs(y) > 7.0))
    assert np.array_equal(np.asarray(beam.lost, bool), old)


def test_other_shapes_keep_their_own_edges():
    """A rectangle and a circle remove what lies outside: a particle exactly on their edge stays."""
    for ftype in (0, 3):
        beam = _beam([12.0, UP(12.0), -12.0, DN(-12.0), 0.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 0.0, 0.0, 7.0, UP(7.0), -7.0, DN(-7.0)])
        Aperture("A", dx=12.0, dy=7.0, aperture_type=ftype).apply(beam)
        assert list(beam.lost) == [False, True, False, True, False, True, False, True]
    beam = _beam([5.0, UP(5.0), 0.0, 0.0, 3.0, 3.0], [0.0, 0.0, -5.0, DN(-5.0), 4.0, UP(4.0)])
    Aperture("C", dx=5.0, dy=0.0, aperture_type=1).apply(beam)
    assert list(beam.lost) == [False, True, False, True, False, True]


def test_a_shape_changed_after_construction_keeps_the_rectangle_s_default():
    """A rectangle's dy <= 0 means "as dx".  A finger keeps a zero or negative width, so one that is turned
    into a rectangle afterwards (the inspector sets the shape on the element) must still cut dx by dx."""
    ap = Aperture("F", dx=5.0, dy=0.0, aperture_type=5)
    ap.aperture_type = 0
    beam = _beam([0.0, 0.0, 6.0, 0.0], [0.0, 4.0, 0.0, 6.0])
    ap.apply(beam)
    assert list(beam.lost) == [False, False, True, True]
    ap = Aperture("F", dx=5.0, dy=-2.0, aperture_type=4)
    ap.aperture_type = 3
    beam = _beam([0.0, 0.0, 6.0, 0.0], [0.0, 4.0, 0.0, 6.0])
    ap.apply(beam)
    assert list(beam.lost) == [False, False, True, True]


@pytest.mark.parametrize("ftype", [2, 6])
def test_pepperpot_and_ring_still_pass_everything(ftype):
    beam = _beam([0.0, 50.0, -50.0], [0.0, 50.0, -50.0])
    Aperture("A", dx=1.0, dy=1.0, aperture_type=ftype).apply(beam)
    assert not np.asarray(beam.lost, bool).any()


def test_a_lost_particle_stays_lost_and_is_counted_once():
    beam = _beam([0.0, 0.0, 0.0], [7.0, 7.0, 20.0])
    beam.record_loss(0, 0.0, "EARLIER")
    Aperture("F", dx=7.5, dy=3.0, aperture_type=5).apply(beam)
    assert list(beam.lost) == [True, True, False]
    table = beam.loss_table
    assert len(table) == 2 and sorted(int(i) for i in table["particle_id"]) == [0, 1]


@pytest.mark.parametrize("card", ["7.5 3 5", "-4 8 4", "5 0 5", "5 -2 5", "0 0 4"])
def test_finger_card_round_trip(tmp_path, card):
    from linac_gen.io.tracewin_writer import write_tracewin
    deck = tmp_path / "in.dat"
    deck.write_text(f"DRIFT 10 30 0 0 0\nAPERTURE {card}\nEND\n")
    lattice, _ = parse_tracewin(str(deck))
    ap = [e for e in lattice.elements if isinstance(e, Aperture)][0]
    dx, dy, n = card.split()
    assert (ap.dx, ap.dy, ap.aperture_type) == (float(dx), float(dy), int(n))
    out = tmp_path / "out.dat"
    write_tracewin(lattice, str(out))
    lattice2, _ = parse_tracewin(str(out))
    ap2 = [e for e in lattice2.elements if isinstance(e, Aperture)][0]
    assert (ap2.dx, ap2.dy, ap2.aperture_type) == (ap.dx, ap.dy, ap.aperture_type)
