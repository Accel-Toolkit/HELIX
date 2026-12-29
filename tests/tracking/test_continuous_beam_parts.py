"""A line in parts, each of them walked back alone.

The parts of a line (its sections, each a lattice of its own) are tracked one after
the other with one beam, and one of them is undone by itself.  Such a part may begin
between the electrostatic lens or the switched-off cavity at which the beam's treatment
as a continuous one ended and the first RF.  Its particles are one period there, often of
another frequency than the clock's, and they are tracked as a bunch: the line, which is
taken to begin with a continuous beam, does not say so.  The beam does
(``Bunching.came_as``, ``Bunching.dc_end``), and of a beam that HELIX has not seen the
reference particle of the entrance, if it is a copy from there."""
from __future__ import annotations

import copy
import functools
import pickle
import warnings

import numpy as np
import pytest

from linac_gen.core import bunching
from linac_gen.core.beam import Beam
from linac_gen.core.bunching import BEFORE
from linac_gen.core.config import BeamConfig, SpaceChargeConfig
from linac_gen.core.lattice import Lattice
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.distributions.factory import create_beam
from linac_gen.elements.drift import Drift
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.lattice_commands import Freq
from linac_gen.elements.rf_gap import RFGap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel
from linac_gen.pic.pic_solver import PicSolver
from linac_gen.tracking.backtrack import BacktrackWarning, backtrack_distribution
from linac_gen.tracking.tracker import Tracker, _is_rf_bunching_element

F0, W0 = 162.5, 0.5
UP, DOWN = 2 * F0, F0 / 2


def _d(name, length=50.0):
    return Drift(name, length=length, aperture=500.0)


def _gap(name, f, volt=0.02, **kw):
    return RFGap(name, voltage=volt, phase=-90.0, frequency=f, ttf=1.0, aperture=500.0, **kw)


def _off(name, f):
    return _gap(name, f, voltage_rel=-1.0)


def _lens(name, f):
    """An electrostatic lens that is next to nothing: the space charge in a map that changes the
    energy is undone at the energy of its exit, with a strong lens that would be all one sees."""
    x, z = np.linspace(-40.0, 40.0, 3), np.linspace(0.0, 100.0, 21)
    fd, flat = FieldMapData(z=z, frequency=f), np.zeros((3, 3, 21))
    fd.channels[Channel.STAT_E] = FieldChannel(geometry=7, x=x, y=x, z=z, Fx=flat, Fy=flat.copy(), Fz=np.full((3, 3, 21), 1e-9))
    return FieldMap3D(name=name, length=100.0, field_data=fd, scale=1.0, phase=0.0, frequency=f, aperture=500.0, n_steps=20)


def _line(elements):
    lat = Lattice()
    for e in elements:
        lat.add(e)
    return lat


def _solver(n=10, **kw):
    return PicSolver(SpaceChargeConfig(nx=n, ny=n, nz=n, **{"train_images": False, **kw}))


def _beam(f=F0, n=150, current=20.0, rate=0.0):
    return create_beam(BeamConfig(
        species="proton", energy=W0, frequency=f, current=current, n_particles=n, distribution="gaussian", cutoff=3.0,
        emit_nx=0.2, alpha_x=0.0, beta_x=0.6, emit_ny=0.2, alpha_y=0.0, beta_y=0.6, emit_z=0.3, alpha_z=0.0, beta_z=1.0,
        continuous=True, dc_energy_spread_keV=0.0, bunch_frequency_MHz=rate), seed=3)


def _new(ref):
    """The same numbers, and nothing of the beam it was in: as a script writes them, or a file."""
    one = ReferenceParticle(species=ref.species, w_kin=ref.w_kin, frequency=ref.frequency, phi_s=ref.phi_s, s=ref.s)
    one._clock = ref._clock
    return one


def _not_seen(b, rate=None):
    """The particles of ``b`` as those of a file: a new Beam; ``rate``: what the script says of its bunches."""
    one = Beam(ref=_new(b.ref), n_particles=b.n_particles, current=b.current)
    one.particles[:], one.lost[:] = b.particles, b.lost
    if rate:
        one.bunch_frequency = rate
    return one


def _with_its_reference(b):
    one = Beam(ref=b.ref.copy(), n_particles=b.n_particles, current=b.current)
    one.particles[:], one.lost[:] = b.particles, b.lost
    one.bunch_frequency, one.continuous = float(b.bunch_frequency), b.continuous
    one.bunch_train, one.bunch_train_frequency = b.bunch_train, b.bunch_train_frequency
    return one


def _track(elements, b, pic):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Tracker(_line(elements), b, pic_solver=pic).run()
    return b


def _back(elements, b, entrance, pic="off", allow=True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backtrack_distribution(_line(elements), b, entrance, pic_solver=pic, allow_dc_crossing=allow)
    return b


def _says(b):
    """The rate of its bunches, of which frequency its particles are one period, and whether it is tracked as a continuous one."""
    return float(b.bunch_frequency), b.unbunched or b.ref._clock, float(b.continuous)


def _same(b, there):
    assert _says(b) == pytest.approx(there[1])
    np.testing.assert_allclose(b.particles, there[0], rtol=1e-9, atol=1e-9)


def _here(b):
    return b.particles.copy(), _says(b)


# ------------------------------------------------------------ the second of two parts
FRONT = {"lens": lambda: _lens("FIRST", F0), "cavity off": lambda: _off("FIRST", F0), "another clock": lambda: _off("FIRST", 1.5 * F0),
         "without voltage": lambda: _gap("FIRST", UP, volt=0.0)}


def _two_parts(front, card, rf=UP):
    """A drift, what ends the treatment as a continuous beam, drifts with a FREQ card between them, the first RF, drifts."""
    return [_d("D0"), FRONT[front](), _d("D1"), *([Freq("CARD", card)] if card else [_d("D")]), _d("D2"), _gap("RF", rf), _d("D3"), _d("D4")]


@pytest.mark.parametrize("who, allow", [("the same beam", False), ("the same beam", True), ("a pickle", False), ("a new Beam with its reference", False),
                                        ("a beam that HELIX has not seen", True)])
@pytest.mark.parametrize("cut", [2, 3, 4, 5], ids=["behind the lens", "in front of the card", "behind the card", "in front of the RF"])
@pytest.mark.parametrize("card", [None, UP, DOWN], ids=["no card", "card up", "card down"])
@pytest.mark.parametrize("front", FRONT)
def test_the_part_that_begins_behind_the_lens(front, card, cut, who, allow):
    line, pic, b = _two_parts(front, card), _solver(), _beam()
    start = _here(b), b.ref.copy()
    _track(line[:cut], b, pic)
    there, entrance = _here(b), b.ref.copy()
    assert not b.continuous or front == "without voltage"
    _track(line[cut:], b, pic)
    assert b.bunch_frequency == UP and np.abs(b.particles - there[0])[:, 4].max() > 10.0
    one = {"the same beam": lambda: b, "a pickle": lambda: pickle.loads(pickle.dumps(b)), "a new Beam with its reference": lambda: _with_its_reference(b),
           "a beam that HELIX has not seen": lambda: _not_seen(b, b.bunch_frequency)}[who]()
    _back(line[cut:], one, entrance.copy(), pic, allow or there[1][2])
    _same(one, there)
    _same(_back(line[:cut], one, start[1], pic), start[0])


@pytest.mark.parametrize("name", ["RF", "FIRST"], ids=["", "one name for both"])
@pytest.mark.parametrize("between", [0.0, 50.0], ids=["right in front", "with a drift between them"])
@pytest.mark.parametrize("allow", [False, True])
def test_a_cavity_of_no_length_that_is_off_at_the_end_of_the_part_in_front(allow, between, name):
    """The next part may begin with the RF itself, at the place where the treatment as a continuous beam ended and with a
    cavity of the same name: the beam comes back to it as the bunch it was there."""
    first = [_d("D0"), _off("FIRST", 1.5 * F0)]
    second = [*([_d("D1", between)] if between else []), _gap(name, UP), _d("D2"), _d("D3")]
    if name == "FIRST" and not between:
        second.insert(0, _d("D1", 1.0))               # (the same name at the same place is the same cavity)
    pic, b = _solver(), _beam()
    start, ref = _here(b), b.ref.copy()
    _track(first, b, pic)
    there, entrance = _here(b), b.ref.copy()
    _track(second, b, pic)
    _same(_back(second, b, entrance, pic, allow), there)
    assert not b.continuous
    _same(_back(first, b, ref, pic), start)


# ---------------------------------------------------------------------- any parts
def _random_line(rng):
    """In front of the first RF drifts, lenses, cavities that are switched off, gaps without voltage and FREQ cards, each at
    the frequency of the beam or at another one; one RF or two, or none; cards, RF and lenses behind it."""
    def f(*more):
        return float(rng.choice([DOWN, F0, UP, *more]))
    fb = f()
    e = [_d("d0", 40.0)]
    for i in range(int(rng.integers(1, 5))):
        k = rng.random()
        if k < 0.3:
            e.append(_lens(f"LENS{i}", fb))
        elif k < 0.5:
            e.append(_off(f"OFF{i}", f(1.5 * fb)))
        elif k < 0.6:
            e.append(_gap(f"ZERO{i}", f(1.5 * fb), volt=0.0))
        elif k < 0.85:
            e.append(Freq(f"CARD{i}", f()))
        e.append(_d(f"a{i}"))
    if rng.random() < 0.85:
        frf = f(4 * F0)
        if rng.random() < 0.2:
            e += [_gap("HB", 2 * frf, volt=0.01), _d("hb", 40.0)]
        e += [_gap("RF", frf), _d("t0")]
        if rng.random() < 0.3:
            e.append(Freq("CARDX", f(4 * F0)))
        if rng.random() < 0.3:
            e += [_gap("RF2", 2 * frf), _d("t1", 40.0)]
        if rng.random() < 0.15:
            e.append(_lens("LENSX", fb))
    return fb, [*e, _d("t9")]


MESHES = [{}, {"kernel": "tsc"}, {"grid_mode": "adaptive"}, None]
#: (the last ones: a cavity of no length at the end of a part; a flag that a script has cleared and set again after the reference was copied)
SEEDS = [*range(40), 212, 456, 644, 682, 1830]


@pytest.mark.parametrize("seed", SEEDS)
def test_any_part_of_any_line(seed):
    """Two to four parts, some of them entered with the flag set or cleared by a script.  Each one is walked back with the
    beam as it is there, a copy from its exit, a new Beam with the reference particle of there; from an entrance that is a
    copy or new.  A part in which the first RF is, also with a beam that HELIX has not seen."""
    rng = np.random.default_rng(71000 + seed)
    fb, line = _random_line(rng)
    cuts = sorted(set(rng.integers(1, len(line), size=int(rng.integers(1, 4))).tolist()))
    parts = [line[i:k] for i, k in zip([0, *cuts], [*cuts, len(line)], strict=True)]
    mesh = MESHES[rng.integers(0, 4)]
    pic = _solver(**mesh) if mesh is not None else "off"
    rate = float(rng.choice([0.0] * 6 + [F0, UP]))
    b, at = _beam(fb, current=float(rng.choice([5.0, 20.0])), rate=rate), []
    for n, part in enumerate(parts):
        copied, by_hand = b.ref.copy(), False
        if n and rng.random() < 0.25 and b.bunching and b.bunching.first_rf is None:
            b.continuous, by_hand = not b.continuous, True
        there = _here(b), copied, _new(b.ref)
        _track(part, b, pic)
        at.append((*there, copy.deepcopy(b), by_hand))
    for n in reversed(range(len(parts))):
        there, copied, new, exit_, by_hand = at[n]
        touched = [state[4] for state in at]
        rf = [any(e.name in ("HB", "RF", "RF2") for e in part) for part in parts[:n + 1]]
        allow = bool(there[1][2]) and any(_is_rf_bunching_element(e) for e in parts[n])
        for one in (copy.deepcopy(b), copy.deepcopy(exit_), _with_its_reference(exit_)):
            for entrance in (copied, new):
                back = _back(parts[n], copy.deepcopy(one), entrance.copy(), pic, allow)
                np.testing.assert_allclose(back.particles, there[0], rtol=1e-8, atol=1e-8)
        if rf[-1] and not any(rf[:-1]) and not any(touched[:n + 1]):
            for of_file in (_not_seen(exit_, exit_.bunch_frequency), None if rate else _not_seen(exit_)):
                if of_file:
                    back = _back(parts[n], of_file, copied.copy(), pic)
                    np.testing.assert_allclose(back.particles, there[0], rtol=1e-8, atol=1e-8)
        b = _back(parts[n], b, new.copy(), pic, allow)
        if by_hand:
            b.continuous = at[n - 1][3].continuous
        if n and not any(touched[n - 1:]):
            assert _says(b)[:2] == pytest.approx(there[1][:2])


def _one_run(line, b, pic, cuts):
    """The whole line in one run; what the beam was at the cuts: ``_here``, a copy of its reference, a new one."""
    at = {0: (_here(b), b.ref.copy(), _new(b.ref))}

    def hook(element, i, beam):
        if i + 1 in cuts:
            at[i + 1] = _here(beam), beam.ref.copy(), _new(beam.ref)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Tracker(_line(line), b, pic_solver=pic, element_exit_hook=hook).run()
    return at


@pytest.mark.parametrize("seed", [*range(20), 182])
def test_one_run_and_back_in_parts(seed):
    """Each part as a line of its own, the last one first: what the run knew of the rest of the line, the beam knows."""
    rng = np.random.default_rng(71000 + seed)
    fb, line = _random_line(rng)
    cuts = sorted(set(rng.integers(1, len(line), size=int(rng.integers(1, 4))).tolist()))
    mesh = MESHES[rng.integers(0, 4)]
    pic = _solver(**mesh) if mesh is not None else "off"
    rate = float(rng.choice([0.0] * 6 + [F0, UP]))
    b = _beam(fb, current=float(rng.choice([5.0, 20.0])), rate=rate)
    at = _one_run(line, b, pic, cuts)
    for entrance in (1, 2):
        one = copy.deepcopy(b)
        for i, k in reversed(list(zip([0, *cuts], [*cuts, len(line)], strict=True))):
            there, part = at[i][0], line[i:k]
            _back(part, one, at[i][entrance].copy(), pic, bool(there[1][2]) and any(_is_rf_bunching_element(e) for e in part))
            _same(one, there)


@pytest.mark.parametrize("mesh", [{}, {"grid_mode": "adaptive"}], ids=["fixed", "adaptive"])
@pytest.mark.parametrize("rf", [F0, UP], ids=["RF at the beam's frequency", "twice that"])
@pytest.mark.parametrize("cut", [2, 3], ids=["right behind the buncher", "behind the drift after it"])
def test_a_harmonic_buncher_walked_back_without_the_main_rf(cut, rf, mesh):
    """The main RF is in another part of the line: this part alone would take the buncher for the only RF."""
    line, pic, b = [_d("D0"), _gap("HB", 2 * rf, volt=0.01), _d("D1"), _gap("RF", rf), _d("D2")], _solver(**mesh), _beam()
    at = _one_run(line, b, pic, [cut])
    assert b.bunch_frequency == rf and b.bunching.came_as == F0 and b.bunching.piece == rf
    _same(_back(line[cut:], b, at[cut][1], pic, allow=False), at[cut][0])
    _same(_back(line[:cut], b, at[0][1], pic), at[0][0])


# ------------------------------------------------- a beam that HELIX has not seen
def _with_another_clock_at_the_end(front="lens", later="RF"):
    """The first RF makes bunches of 325 MHz; at the exit the clock runs at 650 MHz."""
    return [*_two_parts(front, None)[:-1], _gap("RF2", 2 * UP, volt=0.01) if later == "RF" else Freq("CARD2", 2 * UP), _d("D4")]


@pytest.mark.parametrize("cut, entrance", [(0, "a copy"), (0, "new"), (2, "a copy"), (4, "a copy")],
                         ids=["the line", "the line, new reference", "behind the lens", "in front of the RF"])
@pytest.mark.parametrize("later", ["RF", "card"])
@pytest.mark.parametrize("given", [None, UP], ids=["no rate given", "the rate of the first RF"])
def test_the_bunches_of_a_beam_not_seen_have_the_rate_of_the_first_rf(given, later, cut, entrance):
    """Its caller says that it was injected continuous: not the clock at the exit tells the charge of a bunch then, and
    a rate given by hand holds for the bunches, not for the beam in front of the RF.  (That a line begins behind a lens
    only the reference particle of there says.)"""
    line, pic, b = _with_another_clock_at_the_end(later=later), _solver(), _beam()
    if cut:
        _track(line[:cut], b, pic)
    there, ref = _here(b), b.ref.copy()
    _track(line[cut:], b, pic)
    assert b.bunch_frequency == UP and b.ref._clock == 2 * UP
    one = _back(line[cut:], _not_seen(b, given), ref if entrance == "a copy" else _new(ref), pic)
    _same(one, there)
    assert one.bunch_frequency == F0


@pytest.mark.parametrize("start", [6, 7, 8], ids=["behind it", "from the change of the clock", "behind that"])
@pytest.mark.parametrize("later", ["RF", "card"])
@pytest.mark.parametrize("given", [None, UP], ids=["no rate given", "the rate of the first RF"])
def test_a_range_behind_the_first_rf_of_a_beam_not_seen(given, later, start):
    """The line is there from its entrance, and so is its first RF."""
    line, pic, b = _with_another_clock_at_the_end(later=later), _solver(), _beam()
    ref = b.ref.copy()
    _track(line[:start], b, pic)
    there = _here(b)
    _track(line[start:], b, pic)
    one = _not_seen(b, given)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backtrack_distribution(_line(line), one, ref, pic_solver=pic, start=start, allow_dc_crossing=True)
    assert one.bunch_frequency == UP and not one.continuous
    np.testing.assert_allclose(one.particles, there[0], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("front", ["lens", "cavity off", "another clock"])
@pytest.mark.parametrize("card", [None, UP], ids=["no card", "card"])
@pytest.mark.parametrize("given", [None, F0], ids=["no rate given", "its rate"])
def test_a_range_without_rf_behind_the_lens_of_a_beam_not_seen(given, card, front):
    """No RF tells of which frequency it is one period: the copy of the reference from the entrance does, not the clock at the exit."""
    line, pic, b = _two_parts(front, card)[:5], _solver(), _beam()
    _track(line[:2], b, pic)
    there, entrance = _here(b), b.ref.copy()
    _track(line[2:], b, pic)
    _same(_back(line[2:], _not_seen(b, given), entrance, pic), there)


@pytest.mark.parametrize("rate, how", [(F0 / 4, "stated"), (100.0, "stated"), (UP, "stated"), (F0 / 4, "written"), (100.0, "written")])
def test_the_rate_that_was_stated_for_a_beam_not_seen(rate, how):
    """It holds along the whole line.  The reference of the entrance knows it, if it was stated there; one that a script
    has only written into the beam says so itself, where it is not that of the first RF."""
    line, pic, b = _with_another_clock_at_the_end(), _solver(), _beam(rate=rate if how == "stated" else 0.0)
    if how == "written":
        b.bunch_frequency = rate
    there, ref = _here(b), b.ref.copy()
    _track(line, b, pic)
    assert b.bunch_frequency == rate
    one = _back(line, _not_seen(b, rate), ref if how == "stated" else _new(ref), pic)
    assert one.bunch_frequency == rate and one.stated_rate == rate
    _same(one, there)
    other = _beam(n=150)                              # it stays, also where this beam is used for something else then
    one.particles[:], one.ref, one.continuous = other.particles[::-1] * 0.9, _new(other.ref), True
    _track(line, one, _solver())
    assert one.bunch_frequency == rate


def _warnings_of_the_way_back(line, b, ref, pic, **kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        backtrack_distribution(_line(line), b, ref.copy(), pic_solver=pic, **kw)
    return [w for w in seen if issubclass(w.category, BacktrackWarning) and "fitted to a continuous beam" in str(w.message)]


@pytest.mark.parametrize("images", [False, None], ids=["", "with its neighbours"])
def test_a_solver_that_has_tracked_a_bunch_since(images):
    """Then nothing tells how long the mesh was for a beam that HELIX has not seen: it asks for ``allow_dc_crossing``."""
    line, pic, b = _two_parts("another clock", None, 3 * F0), _solver(train_images=images), _beam()
    there, ref = _here(b), b.ref.copy()
    _track(line[:6], b, pic)
    behind = b.ref.copy()
    _track(line[6:], b, pic)
    assert not _warnings_of_the_way_back(line, _not_seen(b), ref, pic, start=6)       # (the run just before this)
    bunch = _beam()
    bunch.continuous, bunch.particles[:, 4] = False, bunch.particles[:, 4] / 20.0
    _track([_d("D")], bunch, pic)
    says = _warnings_of_the_way_back(line, _not_seen(b), ref, pic, start=6)
    assert len(says) == 1 and all(what in str(says[0].message) for what in ("allow_dc_crossing=True", "beam.ref.copy()")) and says[0].filename == __file__
    for other, solver, kw in ((_not_seen(b), pic, {"allow_dc_crossing": True}), (copy.deepcopy(b), pic, {}), (_not_seen(b), _solver(), {}),
                              (_not_seen(b), _solver(grid_mode="adaptive"), {})):
        assert not _warnings_of_the_way_back(line, other, ref, solver, start=6, **kw)
    # (the part behind the first RF as a line of its own: only the reference that the beam had there tells)
    assert len(_warnings_of_the_way_back(line[6:7], _not_seen(b), _new(behind), pic, allow_dc_crossing=True)) == 1
    assert not _warnings_of_the_way_back(line[6:7], _not_seen(b), behind.copy(), pic, allow_dc_crossing=True)
    one = _not_seen(b)
    assert not _warnings_of_the_way_back(line, one, ref, pic, allow_dc_crossing=True)
    if images is False:                               # (a beam from a file does not say that it has neighbours)
        _same(one, there)
    own, start = _solver(), bunch.ref.copy()
    _track([_d("D"), _gap("RF", F0), _d("D")], bunch, own)
    for one in (_not_seen(bunch), bunch):             # (a mesh that was fitted to a bunch)
        assert not _warnings_of_the_way_back([_d("D"), _gap("RF", F0), _d("D")], one, start, own)


@pytest.mark.parametrize("broken_off", [False, True])
def test_the_solver_keeps_what_the_last_run_told_it(broken_off):
    """A way back in between, also one that is broken off, does not change how long the mesh is for the next beam."""
    line, pic, b = _two_parts("lens", None, 3 * F0), _solver(), _beam()
    ref = b.ref.copy()
    _track(line[:6], b, pic)
    there = b.particles.copy()
    _track(line[6:], b, pic)
    exit_ = _not_seen(b)

    def stop(done, total, *_):
        if done == 5 and broken_off:
            raise KeyboardInterrupt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            backtrack_distribution(_line(line), b, ref.copy(), pic_solver=pic, allow_dc_crossing=True, progress_callback=stop)
        except KeyboardInterrupt:
            assert broken_off
        backtrack_distribution(_line(line), exit_, ref.copy(), pic_solver=pic, start=6)
    np.testing.assert_allclose(exit_.particles, there, rtol=1e-9, atol=1e-9)


# ------------------------------------------------------------------ what the beam knows
@pytest.mark.parametrize("front", ["lens", "cavity off", "another clock"])
def test_what_the_beam_knows_of_its_way(front):
    """Of which frequency it was one period at the first RF, and where it was tracked as a continuous beam last; there and
    back."""
    line, b = _two_parts(front, None), _beam(current=0.0)
    ref, first = b.ref.copy(), _lens("X", F0).length if front == "lens" else 0.0
    _track(line, b, None)
    assert b.bunching.came_as == F0 and b.bunching.piece == UP
    assert b.bunching.dc_end == (pytest.approx(5 * 50.0 + first), "FIRST") and b.bunching.first_rf == (pytest.approx(100.0), "RF")
    _track([_d("D5", 30.0)], b, None)
    assert b.bunching.dc_end == (pytest.approx(5 * 50.0 + first + 30.0), "FIRST")
    _back([_d("D5", 30.0)], b, b.ref.copy(), allow=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(line), b, space_charge="off").run_backtrack(entrance_ref=ref.copy(), start=3)
    assert b.bunching.dc_end == (pytest.approx(50.0 + first), "FIRST") and b.bunching.first_rf is None and b.unbunched == b.bunching.piece == F0
    _back(line[1:3], b, _new(_track(line[:1], _beam(current=0.0), None).ref), allow=True)
    assert b.bunching.dc_end is None and b.continuous and not b.unbunched              # (right in front of it)
    _back(line[:1], b, ref.copy(), allow=True)
    assert b.bunching.dc_end is None and b.continuous and not b.unbunched


def test_the_way_back_along_another_line_past_the_lens():
    """Then nothing is known of where the beam was tracked as a continuous one last."""
    b = _beam(current=0.0)
    _track([_d("D0"), _off("FIRST", 1.5 * F0), _d("D1")], b, None)
    assert b.bunching.dc_end == (pytest.approx(50.0), "FIRST")
    ref = _new(b.ref)
    ref.s = 0.0
    _back([_d("LONG", 80.0)], b, ref, allow=False)
    assert b.bunching.dc_end is None and b.unbunched == F0


@pytest.mark.parametrize("allow", [False, True])
def test_a_beam_that_came_without_its_flag(allow):
    """From behind a lens that HELIX has not seen, as its maker says: it is a bunch at the entrance too."""
    line, b = _two_parts("lens", UP), _beam()
    _track(line[:2], b, _solver())
    one, pic = _not_seen(b), _solver()
    bunching.note(one, unbunched=F0)
    there, ref = _here(one), _new(b.ref)
    _track(line[2:], one, pic)
    assert one.bunching.dc_end == BEFORE and one.bunching.came_as == F0 and one.bunch_frequency == UP
    _same(_back(line[2:], one, ref, pic, allow), there)


@pytest.mark.parametrize("card", [None, UP, DOWN], ids=["no card", "card up", "card down"])
def test_a_flag_that_a_script_sets_behind_the_lens(card):
    """On the way back the script takes it away again there, and says that the beam was injected continuous."""
    line, pic, b = _two_parts("lens", card), _solver(), _beam()
    start, ref = _here(b), b.ref.copy()
    _track(line[:3], b, pic)
    there, entrance = _here(b), b.ref.copy()
    b.continuous = True
    _track(line[3:], b, pic)
    _back(line[3:], b, entrance, pic)
    assert b.continuous
    b.continuous = False
    np.testing.assert_allclose(b.particles, there[0], rtol=1e-9, atol=1e-9)
    _same(_back(line[:3], b, ref, pic), start)


@pytest.mark.parametrize("allow, entrance, twice", [(False, "a copy", False), (False, "new", False), (True, "a copy", False), (True, "new", False), (True, "a copy", True)],
                         ids=["a copy", "new reference", "allowed, a copy", "allowed, new reference", "flag set twice"])
@pytest.mark.parametrize("card", [UP, DOWN], ids=["card up", "card down"])
def test_a_flag_that_a_script_sets_in_front_of_the_rf_and_the_whole_line_back_at_once(card, allow, entrance, twice):
    """The card stands in front of the cavity that is off: the beam was a continuous one there, though HELIX does not know since when.
    ``twice``: the line begins behind another cavity that is off, and the copy is from before the flag was set there."""
    line, b = [_d("D0"), Freq("CARD", card), _d("D1"), _off("OFF", 1.5 * F0), _d("D2"), _gap("RF", UP), _d("D3")], _beam(current=0.0)
    if twice:
        _track([_d("D"), _off("ANOTHER", F0)], b, None)
    ref = b.ref.copy()
    b.continuous = True
    start = _here(b)
    _track(line[:5], b, None)
    b.continuous = True
    _track(line[5:], b, None)
    _back(line, b, ref if entrance == "a copy" else _new(ref), allow=allow)
    assert b.continuous == allow                      # (as the caller says)
    b.continuous = True
    _same(b, start)


@pytest.mark.parametrize("entrance", ["a copy", "new"])
@pytest.mark.parametrize("cut", [1, 3], ids=["from the first drift on", "from the card on"])
@pytest.mark.parametrize("card", [UP, DOWN], ids=["card up", "card down"])
@pytest.mark.parametrize("front", ["lens", "another clock"])
def test_the_rest_of_the_line_without_the_flag_and_back_and_on(front, card, cut, entrance):
    """A script tracks a continuous beam as a bunch from some place on.  Without the caller's word it is one on the way back
    too, and then through the first RF: as a beam that was not walked back."""
    line = [_d("D0"), _d("D1"), _d("D2"), Freq("CARD", card), _d("D3"), FRONT[front](), _d("D4"), _gap("RF", 3 * F0), _d("D5")]
    beams = []
    for back in (True, False):
        pic, b = _solver(), _beam()
        _track(line[:cut], b, pic)
        b.continuous = False
        if back:
            there, ref = _here(b), b.ref.copy()
            _track(line[cut:7], b, pic)
            _same(_back(line[cut:7], b, ref if entrance == "a copy" else _new(ref), pic, allow=False), there)
        beams.append(_track(line[cut:], b, pic))
    _same(beams[0], _here(beams[1]))
    assert beams[0].bunch_frequency == F0             # (no RF cuts a bunch)


# ------------------------------------------------------------ a part that begins behind the first RF
LATER = {"nothing more": lambda f: [], "a card": lambda f: [Freq("CARD", 2 * f)], "a second RF": lambda f: [_gap("RF2", 2 * f)]}


def _behind_the_first_rf(rf, later, between, lens=True):
    """The line up to a gap that bunches the beam only a little, so that it looks like a continuous one still; and the part behind that,
    which begins right there or behind a drift."""
    front = [_d("D0"), *([_lens("LENS", F0)] if lens else []), _d("D1"), _gap("RF", rf), *([_d("D2", between)] if between else [])]
    return front, [*LATER[later](rf), _d("D3", 100.0), _d("D4")]


def _is_a_bunch(b):
    return not b.continuous and (b.bunching is None or b.bunching.first_rf is not None)


def _put_back(b, there, ref):
    """What a script does that uses its Beam once more: with the reference particle it has made for that."""
    b.particles[:], b.ref, b.continuous = there, ref, False


@pytest.mark.parametrize("mesh", [None, {}, {"train_images": None}], ids=["no space charge", "space charge", "with its neighbours"])
@pytest.mark.parametrize("between", [0.0, 60.0], ids=["right behind the gap", "behind a drift"])
@pytest.mark.parametrize("later", LATER)
@pytest.mark.parametrize("rf", [UP, DOWN])
@pytest.mark.parametrize("lens", [True, False], ids=["a lens in front", "no lens"])
def test_a_part_that_begins_behind_the_first_rf(lens, rf, later, between, mesh):
    """No RF of it is the first, and no card leaves the phases as they are, whatever its caller says of the beam:
    that knows it, or the reference particle of its entrance, if it is a copy from there."""
    front, part = _behind_the_first_rf(rf, later, between, lens)
    pic, b = None if mesh is None else _solver(**mesh), _beam(current=0.0 if mesh is None else 20.0)
    _track(front, b, pic)
    there, ref = b.particles.copy(), b.ref.copy()
    _track(part, b, pic)
    assert b.bunch_train is not lens

    def not_seen(b):
        one = _not_seen(b, rf)
        one.bunch_train, one.bunch_train_frequency = b.bunch_train, b.bunch_train_frequency
        return one
    for who, make in (("the same beam", copy.deepcopy), ("a new Beam with its reference", _with_its_reference), ("not seen", not_seen)):
        for entrance, start in (("a copy", ref), ("new", _new(ref))):
            for allow in (False, True):
                if (who, entrance, allow, later) == ("not seen", "new", True, "a second RF"):
                    continue                          # (nothing says that this RF is not the first)
                one = _back(part, make(b), start.copy(), pic or "off", allow)
                np.testing.assert_allclose(one.particles, there, rtol=1e-9, atol=1e-9, err_msg=f"{who}, {entrance}, allowed: {allow}")
                assert one.bunch_frequency == rf and _is_a_bunch(one), (who, entrance, allow)


@pytest.mark.parametrize("entrance", ["a copy", "new"])
@pytest.mark.parametrize("later", ["nothing more", "a card"])
@pytest.mark.parametrize("rf", [UP, DOWN])
def test_a_part_behind_the_first_rf_once_more_and_on_from_there(rf, later, entrance):
    """What the entrance has told of a beam not seen, or the solver, holds for the next runs of that Beam: back once more, and forward again."""
    front, part = _behind_the_first_rf(rf, later, 60.0)
    pic, b = _solver(), _beam()
    _track(front, b, pic)
    there, ref = b.particles.copy(), b.ref.copy()
    _track(part, b, pic)
    end, one = b.particles.copy(), _not_seen(b, rf)
    for _ in range(3):
        _back(part, one, ref.copy() if entrance == "a copy" else _new(ref), pic)
        np.testing.assert_allclose(one.particles, there, rtol=1e-9, atol=1e-9)
        assert _is_a_bunch(one)
        on = _track(part, copy.deepcopy(one), pic)
        np.testing.assert_allclose(on.particles, end, rtol=1e-9, atol=1e-9)
        assert on.bunch_frequency == rf and _is_a_bunch(on)
        _put_back(one, end, _new(b.ref))


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize("who", ["the same beam", "a new Beam with its reference"])
@pytest.mark.parametrize("dc", [True, False], ids=["", "a bunch from the start"])
def test_a_run_on_from_the_exit_and_then_back(dc, who, allow):
    """A beam that has first gone on from the exit of a part and is put back there by hand: walked back as straight from there.
    A bunch from the start is one also where its caller says that it was injected continuous (but for its space charge in front
    of the first RF: without it here)."""
    part, rest = [Freq("CARD", DOWN), _d("D1"), _gap("RF", 4 * F0), _d("D2")], [_gap("RF2", F0), _d("D3")]
    pic, b = _solver() if dc or not allow else "off", _beam()
    if not dc:
        b.continuous, b.particles[:, 4] = False, b.particles[:, 4] / 20.0
    _track([_d("D0")], b, pic)
    there, ref, at = b.particles.copy(), b.ref.copy(), []
    lat = _line(part + rest)
    Tracker(lat, b, pic_solver=pic, element_exit_hook=lambda e, i, now: at.append(copy.deepcopy(now))).run()
    end = at[len(part) - 1]
    one = copy.deepcopy(end) if who == "the same beam" else _with_its_reference(end)
    for _ in range(3):
        again = copy.deepcopy(one)
        _back(part, again, ref.copy(), pic, allow or dc)
        np.testing.assert_allclose(again.particles, there, rtol=1e-9, atol=1e-9)
        _track(rest, one, pic)
        _put_back(one, end.particles, end.ref.copy())


@pytest.mark.parametrize("start, stop", [(2, 4), (3, 4), (2, 10), (3, 10)], ids=lambda k: str(k))
@pytest.mark.parametrize("front", ["lens", "cavity off", "another clock"])
def test_a_part_behind_a_lens_once_more(front, start, stop):
    """What the flag and the looks of a beam not seen have said the first time is a guess the second time too: its caller and the entrance count for more."""
    line, pic, b, at = _two_parts(front, None, 3 * F0), _solver(), _beam(), []
    for e in line:
        at.append((_here(b), b.ref.copy()))
        _track([e], b, pic)
    at.append((_here(b), b.ref.copy()))
    stop = min(stop, len(line))
    one = _not_seen(b)
    for _ in range(3):
        _put_back(one, at[stop][0][0], _new(at[stop][1]))
        one.bunch_frequency = at[stop][0][1][0]
        _back(line[start:stop], one, at[start][1].copy(), pic)
        np.testing.assert_allclose(one.particles, at[start][0][0], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("card", [None, F0, UP], ids=["no card", "card at its own clock", "card up"])
@pytest.mark.parametrize("cut", [2, 3, 4])
@pytest.mark.parametrize("part", [0.1, 0.5, 0.75])
def test_a_short_bunch_that_is_flagged_continuous(part, cut, card):
    """It does not fill its period, so it is the bunch that it was up to the RF; also where it is one period of another clock."""
    line, b = [_d("D0"), Freq("CARD", card or DOWN), _d("D1"), _d("D2"), _gap("RF", UP), _d("D3")], _beam(DOWN, current=0.0, n=300)
    b.particles[:, 4] *= part
    start, ref = b.particles.copy(), b.ref.copy()
    _track(line[:cut], b, None)
    there, middle = b.particles.copy(), b.ref.copy()
    _track(line[cut:], b, None)
    assert b.bunch_frequency == DOWN
    for allow in (True, False):
        for made in (lambda ref: ref.copy(), _new):
            one = copy.deepcopy(b)
            _back(line[cut:], one, made(middle), allow=allow)
            np.testing.assert_allclose(one.particles, there, rtol=1e-9, atol=1e-9)
            one.continuous = True
            _back(line[:cut], one, made(ref), allow=allow)
            np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)
            assert one.bunch_frequency == DOWN
        np.testing.assert_allclose(_back(line, copy.deepcopy(b), ref.copy(), allow=False).particles, start, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("rf", [UP, DOWN])
def test_the_charge_of_a_beam_not_seen_behind_the_first_rf(rf):
    """The card has changed the clock since: the copy of the reference knows the rate of the bunches."""
    front, part = _behind_the_first_rf(rf, "a card", 60.0)
    pic, b = _solver(), _beam()
    _track(front, b, pic)
    there, ref = _here(b), b.ref.copy()
    _track(part, b, pic)
    one = _not_seen(b)
    assert one.bunch_frequency == 2 * rf
    _same(_back(part, one, ref, pic), there)
    assert one.bunch_frequency == rf and _is_a_bunch(one)


@pytest.mark.parametrize("allow", [False, True])
def test_two_gaps_of_one_name_on_both_sides_of_the_cut(allow):
    """The first RF is the last element in front; the part begins with another gap of its name, at the same place: the copy tells which it was."""
    front, part = [_d("D0"), _d("D1"), _gap("GAP", UP)], [_gap("GAP", 2 * UP), _d("D2")]
    b = _beam(current=0.0)
    _track(front, b, None)
    there, ref = _here(b), b.ref.copy()
    _track(part, b, None)
    _same(_back(part, copy.deepcopy(b), ref, allow=allow), there)
    _same(_back(front + part, b, _beam(current=0.0).ref, allow=allow), (_beam(current=0.0).particles, (F0, F0, float(allow))))


@pytest.mark.parametrize("entrance", ["a copy", "new"])
@pytest.mark.parametrize("allow", [False, True])
def test_a_part_that_begins_with_a_cavity_of_no_length_that_is_off(allow, entrance):
    """The clock comes back to that of the entrance there: s, clock and energy are the same on both sides, the beam is not."""
    line, b, at = [_d("D0"), Freq("CARD", UP), _off("OFF", F0), _d("D1"), _gap("RF", UP), _d("D2")], _beam(current=0.0), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Tracker(_line(line), b, element_exit_hook=lambda element, i, beam: at.append((_here(beam), beam.ref.copy()))).run()
    there, ref = at[0]
    assert there[1] == (F0, F0, 1.0) and bunching._numbers(at[2][1]) == bunching._numbers(ref) and at[2][0][1] != there[1]
    _same(_back(line[1:], b, ref if entrance == "a copy" else _new(ref), allow=allow), (there[0], (F0, F0, float(allow))))


@pytest.mark.parametrize("start", [6, 7, 8], ids=["behind it", "from the change of the clock", "behind that"])
@pytest.mark.parametrize("later", ["RF", "card"])
def test_a_range_behind_the_first_rf_without_the_callers_word(later, start):
    """The mesh is as long as the last run has told the solver, not as at the entrance of the line, of which the reference knows."""
    line, pic, b = _with_another_clock_at_the_end(later=later), _solver(), _beam()
    _track(line[:1], b, pic)
    ref = b.ref.copy()
    assert ref.bunching.bunching.piece == F0
    _track(line[1:start], b, pic)
    there = b.particles.copy()
    _track(line[start:], b, pic)
    one = _not_seen(b, UP)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backtrack_distribution(_line(line[1:]), one, ref, pic_solver=pic, start=start - 1)
    np.testing.assert_allclose(one.particles, there, rtol=1e-9, atol=1e-9)


def test_a_range_behind_the_first_rf_and_on_from_there():
    """The bunches of a beam not seen are bunches there, also where they look like a continuous beam still: no RF cuts them once more."""
    front, part = _behind_the_first_rf(DOWN, "a second RF", 60.0)
    pic, b, k = _solver(), _beam(), len(front)
    ref = b.ref.copy()
    _track(front, b, pic)
    there = _here(b)
    end = _here(_track(part, b, pic))
    one = _not_seen(b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backtrack_distribution(_line(front + part), one, ref, pic_solver=pic, start=k, allow_dc_crossing=True)
    _same(one, there)
    assert _is_a_bunch(one)
    _same(_track(part, one, pic), end)


@pytest.mark.parametrize("card", [None, F0], ids=["the clock of the first RF", "the clock of the entrance"])
def test_what_the_exit_knows_is_not_taken_for_the_entrance(card):
    """A script may make the reference particle of the entrance out of that of the exit, or give that itself where the energy is the same."""
    line, b = [_d("D0"), _d("D1"), _gap("RF", UP), _d("D2"), *([Freq("CARD", card)] if card else []), _d("D3")], _beam(current=0.0)
    start, first = b.particles.copy(), b.ref.copy()
    _track(line, b, None)
    made = b.ref.copy()
    assert made.bunching.bunching.first_rf[1] == "RF"
    made.s, made.phi_s = first.s, first.phi_s
    made.switch_clock(F0)
    for ref in (made, b.ref.copy()) if card else (made,):
        one = _back(line, _not_seen(b), ref)
        np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)
        assert one.continuous and one.bunch_frequency == F0


# ------------------------------------------------------------ a script that sets the flag on its way, or takes it away
@pytest.mark.parametrize("where", [1, 2, 3], ids=["in front of the card", "right behind the card", "behind the drift after it"])
@pytest.mark.parametrize("card", [UP, DOWN], ids=["card up", "card down"])
@pytest.mark.parametrize("rf", [F0, UP, DOWN, 3 * F0])
def test_a_flag_that_is_taken_away_in_front_of_the_rf_and_the_line_back_at_once(rf, card, where):
    """The caller says that the beam was injected continuous.  The particles tell on which side of the card it was still one."""
    line, b = [_d("D0"), Freq("CARD", card), _d("D1"), _d("D2"), _gap("RF", rf), _d("D3")], _beam(current=0.0)
    start, ref = _here(b), b.ref.copy()
    _track(line[:where], b, None)
    b.continuous = False
    _track(line[where:], b, None)
    assert b.bunch_frequency == (F0 if where == 1 else card)     # (no RF cuts a bunch)
    for entrance in (ref, _new(ref)):
        _same(_back(line, copy.deepcopy(b), entrance.copy()), start)
    few = _beam(current=0.0, n=12)                    # too few to tell, if they are shorter than one period: taken for one
    start, ref = _here(few), few.ref.copy()
    _track(line[:where], few, None)
    few.continuous = False
    _track(line[where:], few, None)
    off = np.abs(_back(line, few, ref).particles - start[0]).max()
    assert (off < 1e-9) == (where > 1 or card == UP)


@pytest.mark.parametrize("entrance", ["a copy", "new"])
@pytest.mark.parametrize("card", [UP, DOWN], ids=["card up", "card down"])
@pytest.mark.parametrize("front", ["lens", "cavity off", "another clock"])
def test_a_beam_that_began_without_its_flag(front, card, entrance):
    """It is a bunch to HELIX up to where the script sets the flag.  Without the caller's word it is one at the entrance
    on the way back too, along the whole line at once as well as in the steps of the runs."""
    line, b = [_d("D0"), Freq("CARD", card), _d("D1"), FRONT[front](), _d("D2"), _gap("RF", 3 * F0), _d("D3")], _beam(current=0.0)
    made = lambda ref: ref.copy() if entrance == "a copy" else _new(ref)         # noqa: E731
    b.continuous = False
    start, ref = _here(b), b.ref.copy()
    for cut in (3, 4):                                # in front of the lens; behind it
        one = copy.deepcopy(b)
        _track(line[:cut], one, None)
        there, middle = _here(one), one.ref.copy()
        one.continuous = True
        _track(line[cut:], one, None)
        whole = _back(line, copy.deepcopy(one), made(ref), allow=False)
        np.testing.assert_allclose(whole.particles, start[0], rtol=1e-9, atol=1e-9)
        assert not whole.continuous
        _back(line[cut:], one, made(middle), allow=False)
        one.continuous = False
        np.testing.assert_allclose(one.particles, there[0], rtol=1e-9, atol=1e-9)
        _back(line[:cut], one, made(ref), allow=False)
        np.testing.assert_allclose(one.particles, start[0], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mesh", [{}, {"grid_mode": "adaptive"}], ids=["fixed", "adaptive"])
@pytest.mark.parametrize("entrance", ["a copy", "new"])
def test_a_bunch_that_is_flagged_continuous_behind_the_first_rf(entrance, mesh):
    """It has the space charge of a continuous beam up to the next cavity, and on the way back where its caller says so; its bunches stay what they are."""
    front, part = [_d("D0"), _gap("RF", UP), _d("D1")], [_d("D2"), _gap("RF2", UP), _d("D3")]
    pic, b = _solver(**mesh), _beam()
    _track(front, b, pic)
    there, ref = b.particles.copy(), b.ref.copy()
    b.continuous = True
    _track(part, b, pic)
    one = _back(part, copy.deepcopy(b), ref.copy() if entrance == "a copy" else _new(ref), pic)
    np.testing.assert_allclose(one.particles, there, rtol=1e-9, atol=1e-9)
    assert one.continuous and one.bunch_frequency == UP
    other = _back(part, b, ref.copy() if entrance == "a copy" else _new(ref), pic, allow=False)
    assert np.abs(other.particles - there).max() > 1e-3          # (without the caller's word: that of a bunch)


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize("entrance", ["its own", "that of the other turn", "new"])
@pytest.mark.parametrize("turn", [0, 1], ids=["the first turn back", "the second turn back"])
@pytest.mark.parametrize("mesh", [None, {}], ids=["no space charge", "space charge"])
@pytest.mark.parametrize("card", [UP, DOWN], ids=["card up", "card down"])
def test_two_turns_that_begin_with_the_same_numbers(card, mesh, turn, entrance, allow):
    """s begins at 0 in each turn: the second one begins with the numbers of the first, but RF has bunched the beam then.  The beam knows
    which turn it was, whichever of them was tracked or walked back last."""
    line = [_d("D0"), Freq("CARD", card), _d("D1"), _gap("RF", card), _d("D2"), Freq("BACK", F0), _d("D3")]
    pic, b, starts, ends = "off" if mesh is None else _solver(**mesh), _beam(), [], []
    for _ in range(2):
        b.ref.s = 0.0
        starts.append(copy.deepcopy(b))
        _track(line, b, pic)
        ends.append(copy.deepcopy(b))
    for k in (turn, 1 - turn, turn):
        ref = {"its own": starts[k].ref.copy(), "that of the other turn": starts[1 - k].ref.copy(), "new": _new(starts[k].ref)}[entrance]
        b.particles[:], b.ref, b.continuous = ends[k].particles, ends[k].ref.copy(), False
        _back(line, b, ref, pic, allow)
        assert _says(b)[:2] == pytest.approx(_says(starts[k])[:2]) and b.continuous == (allow and starts[k].continuous)
        if mesh is None or allow or k:                # (without the option it is a bunch in front of the first RF too)
            np.testing.assert_allclose(b.particles, starts[k].particles, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("file", [False, True], ids=["", "s is 0 at the exit too, as from a file"])
@pytest.mark.parametrize("copied", ["before the run", "in the run"])
@pytest.mark.parametrize("cut", [2, 3, 6, 7], ids=["behind the lens", "in front of the card", "behind the first RF", "behind the drift after it"])
@pytest.mark.parametrize("card", [UP, DOWN], ids=["card up", "card down"])
def test_a_part_with_its_own_s(card, cut, copied, file):
    """A script that keeps a part as a lattice of its own may let its s begin at 0.  The copy of the reference particle from there tells
    the same."""
    line = [*_two_parts("lens", card, card), _gap("RF2", card), _d("D5")]
    pic, b, at = _solver(), _beam(), []
    _track(line[:cut], b, pic)
    b.ref.s = 0.0
    ref, there, part = b.ref.copy(), b.particles.copy(), [Drift("MARK", length=0.0), *line[cut:]]
    Tracker(_line(part), b, pic_solver=pic, element_exit_hook=lambda e, i, now: at.append(now.ref.copy())).run()
    if copied == "in the run":                        # (behind the marker of no length, as a hook takes it)
        ref = at[0]
    one = _not_seen(b)
    if file:
        one.ref.s = 0.0
    _back(line[cut:], one, ref, pic)
    np.testing.assert_allclose(one.particles, there, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("s", ["0", "that of the exit"])
@pytest.mark.parametrize("file", [False, True], ids=["", "s is 0 at the exit too, as from a file"])
@pytest.mark.parametrize("cut, stop", [(0, 10), (2, 10), (3, 10), (0, 3)], ids=["all of it", "behind the lens", "farther behind it", "only the lens"])
def test_the_reference_of_the_exit_for_the_entrance(cut, stop, file, s):
    """Where clock and energy are the same at both ends, a script may take that of the exit for the entrance.  What it knows is what the
    beam is there: a bunch.  It is not taken for what it was at the entrance, only its numbers count."""
    line, pic, b = [*_two_parts("lens", None), Freq("BACK", F0), _d("D5")], _solver(), _beam()
    _track(line[:cut], b, pic)
    clock = b.ref._clock
    _track(line[cut:stop], b, pic)
    ref, both = b.ref.copy(), []
    assert ref._clock == clock
    if s == "0":
        ref.s = 0.0
    for entrance in (ref, _new(ref)):
        both.append(_not_seen(b))
        if file:
            both[-1].ref.s = 0.0
        _back(line[cut:stop], both[-1], entrance, pic)
    np.testing.assert_array_equal(both[0].particles, both[1].particles)


@pytest.mark.parametrize("s", ["0", "that of the exit"])
@pytest.mark.parametrize("who", ["the same beam", "a new Beam with its reference", "not seen"])
def test_the_first_rf_alone_with_the_reference_of_the_exit(who, s):
    """A gap of no length that leaves clock and energy as they are: the reference particle of its exit has the numbers of the entrance,
    and knows that RF has bunched the beam: this one, not another in front of it."""
    line, pic, b = _two_parts("another clock", None, 1.5 * F0), _solver(), _beam()
    _track(line[:5], b, pic)
    there, clock = b.particles.copy(), b.ref._clock
    _track(line[5:6], b, pic)
    ref = b.ref.copy()
    assert ref._clock == clock
    if s == "0":
        ref.s = 0.0
    one = {"the same beam": copy.deepcopy, "a new Beam with its reference": _with_its_reference, "not seen": _not_seen}[who](b)
    _back(line[5:6], one, ref, pic)
    if who == "not seen":                             # (the switched-off cavity in front of it is not known: as with the numbers alone)
        other = _not_seen(b)
        there = _back(line[5:6], other, _new(ref), pic).particles
    np.testing.assert_allclose(one.particles, there, rtol=1e-9, atol=1e-9)


FRONTS = {"nothing": [], "lens": [lambda: _lens("LENS", F0)], "lens, card": [lambda: _lens("LENS", F0), lambda: Freq("CARD", UP)],
          "card, lens": [lambda: Freq("CARD", UP), lambda: _lens("LENS", F0)], "cavity off, card": [lambda: _off("OFF", F0), lambda: Freq("CARD", UP)]}


def _a_few(b, few):
    """A new Beam with only these particles, and a copy of the reference particle."""
    one = Beam(ref=b.ref.copy(), n_particles=len(few), current=b.current * len(few) / b.n_particles)
    one.particles[:] = b.particles[few]
    return one


@functools.cache
def _all_the_way(front, n=3000, seed=3, dc=True):
    """A line, the beam at its exit, copies of it from every place, and the number of the first element behind ``front``."""
    line = [_d("D0"), *(make() for make in FRONTS[front]), _d("D1"), _gap("RF", UP, volt=1e-3), _d("D2")]
    b = _beam(n=n)
    if seed != 3 or not dc:
        b.particles[:] = np.random.default_rng(seed).permuted(b.particles, axis=0)
        b.particles[:, 4] *= 1.0 if dc else 0.1
        b.continuous = dc
    there = [copy.deepcopy(b)]
    Tracker(_line(line), b, pic_solver="off", element_exit_hook=lambda element, i, one: there.append(copy.deepcopy(one))).run()
    return line, b, there, len(line) - 3


def _not_kept(b):
    """The particles by which HELIX does not know the beam: it keeps the phases of 32 to 63 of them."""
    return np.flatnonzero(~np.isin(b.particles[:, 4], np.frombuffer(bunching.here(b).phases)))


@pytest.mark.parametrize("allow", [False, True], ids=["", "injected continuous"])
@pytest.mark.parametrize("entrance", ["a copy", "by hand", "that of another beam", "that of a bunch"])
@pytest.mark.parametrize("where", ["all of the line", "a range of it", "a part of its own"])
@pytest.mark.parametrize("front", FRONTS)
def test_a_few_particles_of_a_beam_walked_back(front, where, entrance, allow):
    """The halo at the exit, for example, in a new Beam with a copy of the reference particle: that is enough to know which way they came.
    They come back to where they were, also a second time, and go on to the exit from there."""
    line, b, there, k = _all_the_way(front)
    first, at, other = 0 if where == "all of the line" else k, k if where == "a part of its own" else 0, there
    if entrance.startswith("that of"):
        other = _all_the_way(front, n=200, seed=5, dc=entrance == "that of another beam")[2]
    lat, back = _line(line[at:]), {} if where != "a range of it" else {"start": k}
    for many in (1, 20, 400):
        few = _not_kept(b)[::7][:many]
        assert len(few) == many
        one = _a_few(b, few)
        exit_ = one.particles.copy(), one.ref.copy(), float(one.bunch_frequency)
        for _ in range(2):
            one.particles[:], one.ref, one.continuous = exit_[0], exit_[1].copy(), False
            one.bunch_frequency = exit_[2]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                backtrack_distribution(lat, one, _new(there[at].ref) if entrance == "by hand" else other[at].ref.copy(), pic_solver="off", allow_dc_crossing=allow, **back)
            assert not [str(w.message) for w in caught if "bunch rate" in str(w.message) or "BUNCHED upstream" in str(w.message)]
            np.testing.assert_allclose(one.particles, there[first].particles[few], rtol=1e-9, atol=1e-9)
        if allow:
            _track(line[first:], one, "off")
            np.testing.assert_allclose(one.particles, b.particles[few], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("where", ["there", "back"])
@pytest.mark.parametrize("front", FRONTS)
def test_a_few_particles_with_the_others_marked_lost(front, where):
    """A few of a beam's particles by themselves, from any place and in both directions: the whole beam with the others marked as lost."""
    line, b, there, k = _all_the_way(front)
    few = _not_kept(b)[::7][:20]
    for at in (0, k):
        one = copy.deepcopy(there[at] if where == "there" else b)
        one.lost[:] = True
        one.lost[few] = False
        if where == "there":
            _track(line[at:], one, "off")
        else:
            _back(line[at:], one, there[at].ref.copy(), allow=False)
        np.testing.assert_allclose(one.particles[few], (b if where == "there" else there[at]).particles[few], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("front", FRONTS)
def test_a_few_particles_of_a_beam_tracked_on(front):
    """The same in the other direction, from behind what stands in front of the first RF: they go the way of the whole beam, with its charge."""
    line, b, there, k = _all_the_way(front)
    for many in (1, 20, 400):
        few = _not_kept(there[k])[::7][:many]
        assert len(few) == many
        one = _a_few(there[k], few)
        one.continuous = there[k].continuous
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Tracker(_line(line[k:]), one, pic_solver="off").run()
        assert not [str(w.message) for w in caught if "bunch rate" in str(w.message)]
        np.testing.assert_allclose(one.particles, b.particles[few], rtol=1e-9, atol=1e-9)
        assert one.bunch_frequency == b.bunch_frequency == UP


@pytest.mark.parametrize("s", [0.0, 1000.0], ids=["s is 0", "s is counted from elsewhere"])
@pytest.mark.parametrize("front", FRONTS)
def test_a_few_particles_with_another_s(front, s):
    """A script has changed the s of the copy, which is only a label."""
    line, b, there, _ = _all_the_way(front)
    few = _not_kept(b)[::7][:20]
    one = _a_few(b, few)
    one.ref.s = s and one.ref.s + s
    _back(line, one, there[0].ref.copy(), allow=False)
    np.testing.assert_allclose(one.particles, there[0].particles[few], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("cut, stop", [(0, 10), (2, 10), (0, 3)], ids=["all of it", "behind the lens", "only the lens"])
def test_a_few_particles_and_the_reference_of_the_exit_for_the_entrance(cut, stop):
    """As from a file, with s 0 at both ends: the reference particle that the script gives for the entrance knows that these are particles
    of the exit, so it is not that of the entrance."""
    line, b = [*_two_parts("lens", None), Freq("BACK", F0), _d("D5")], _beam(n=3000)
    _track(line[:cut], b, "off")
    clock, few, both = b.ref._clock, None, []
    _track(line[cut:stop], b, "off")
    few, ref = _not_kept(b)[::7][:20], b.ref.copy()
    assert ref._clock == clock
    ref.s = 0.0
    for entrance in (ref, _new(ref)):
        both.append(_a_few(b, few))
        both[-1].ref = _new(ref)
        _back(line[cut:stop], both[-1], entrance)
    np.testing.assert_array_equal(both[0].particles, both[1].particles)


def test_a_few_particles_of_a_beam_that_was_walked_back():
    """To behind the card, in front of the first RF: the reference particle knows them there too, and that they are one period of the clock in
    front of the card."""
    line, b = _two_parts("lens", UP), _beam(n=3000)
    start = copy.deepcopy(b)
    _track(line[:4], b, "off")
    there = b.ref.copy()
    _track(line[4:], b, "off")
    _back(line[4:], b, there, allow=False)
    few = _not_kept(b)[::7][:20]
    one = _a_few(b, few)
    _back(line[:4], one, start.ref.copy(), allow=False)
    np.testing.assert_allclose(one.particles, start.particles[few], rtol=1e-9, atol=1e-9)
    assert one.bunch_frequency == start.bunch_frequency == F0


@pytest.mark.parametrize("its, lost, known", [(15, 0, True), (11, 0, True), (10, 0, False), (5, 0, False), (5, 11, True), (15, 11, False)],
                         ids=["15 of 20", "11 of 20", "10 of 20", "5 of 20", "5 of 9 that are left", "4 of 9 that are left"])
def test_most_of_a_few_particles_tell(its, lost, known):
    """A new Beam with 20 particles, ``its`` of them of the beam whose reference particle it has a copy of: it is what most of them
    are.  Those that are lost do not count."""
    line, b, there, _ = _all_the_way("nothing")
    few = _not_kept(b)[:20]
    one = _a_few(b, few)
    one.particles[its:, 4] *= 0.5
    one.lost[slice(20 - lost, 20) if known else slice(0, lost)] = True
    other = _not_seen(one)
    _back(line, one, there[0].ref.copy(), allow=False)
    mine = np.flatnonzero(one.alive_mask[:its])
    if known:
        np.testing.assert_allclose(one.particles[mine], there[0].particles[few[mine]], rtol=1e-9, atol=1e-9)
    else:
        _back(line, other, _new(there[0].ref), allow=False)
        np.testing.assert_allclose(one.particles[one.alive_mask], other.particles[one.alive_mask], rtol=1e-9, atol=1e-9)
        assert abs(one.particles[mine, 4] - there[0].particles[few[mine], 4]).max() > 10.0


def _wanted(b, n, seed=11):
    """Another bunch than the one that the run has brought: the one that is wanted there."""
    p = np.zeros((n, b.particles.shape[1]))
    p[:, :6] = np.clip(np.random.default_rng(seed).standard_normal((n, 6)), -3.0, 3.0) * [1.0, 1.0, 1.0, 1.0, 8.0, 0.002]
    return p


def _wanted_there(b, who):
    if who == "a new Beam":
        one = _a_few(b, np.arange(400))
    else:
        one = copy.deepcopy(b)
        one.ref = one.ref.copy() if "copy" in who else _new(one.ref) if "by hand" in who else one.ref
        if who.endswith("s 0"):
            one.ref.s = 0.0
    one.particles[:] = _wanted(b, one.n_particles)
    return one


WHO = ["a new Beam", "the beam itself", "the beam itself, with a copy", "the beam itself, with a reference made by hand",
       "the beam itself, with a reference made by hand, s 0"]


@pytest.mark.parametrize("entrance", ["a copy", "by hand"])
@pytest.mark.parametrize("who", WHO)
@pytest.mark.parametrize("front", FRONTS)
def test_the_bunch_that_is_wanted_at_the_exit(front, who, entrance):
    """Put there with the reference particle that a run has brought, a new ``Beam`` or the one of the run: it is walked back as a bunch, and
    HELIX says so.  What has to enter the line for it, tracked on in a new Beam or in this one, gives it."""
    line, b, there, _ = _all_the_way(front)
    one = _wanted_there(b, who)
    want = one.particles.copy()
    for _ in range(2):                                # (once more, with the particles and a copy of the exit's reference put back)
        exit_ = one.ref.copy()
        with pytest.warns(BacktrackWarning, match="was BUNCHED upstream too.*pass allow_dc_crossing=True"):
            backtrack_distribution(_line(line), one, there[0].ref.copy() if entrance == "a copy" else _new(there[0].ref), pic_solver="off")
        assert not one.continuous and one.bunch_frequency == UP
        found = Beam(ref=_new(there[0].ref), n_particles=one.n_particles, current=b.current)
        found.particles[:] = one.particles
        for again in (found, copy.deepcopy(one)):
            _track(line, again, "off")
            np.testing.assert_allclose(again.particles, want, rtol=1e-9, atol=1e-9)
        one.particles[:], one.ref = want, exit_


@pytest.mark.parametrize("who", WHO)
@pytest.mark.parametrize("front", FRONTS)
def test_the_wanted_bunch_of_a_beam_that_is_injected_continuous(front, who):
    """The caller says that it is: in front of the first RF it is one period of the continuous beam then."""
    line, b, there, _ = _all_the_way(front)
    one = _wanted_there(b, who)
    want, bunch = one.particles.copy(), _not_seen(one)
    _back(line, one, there[0].ref.copy(), allow=True)
    _back(line, bunch, _new(there[0].ref), allow=False)
    assert one.continuous and one.bunch_frequency == F0
    assert one.particles[:, 4].std() > 1.3 * bunch.particles[:, 4].std()
    _track(line, one, "off")
    np.testing.assert_allclose(one.particles, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("who", WHO)
def test_the_wanted_bunch_with_all_rf_at_one_frequency(who, recwarn):
    """The period of the beam is that of the bunches: nothing is cut, and there is nothing to say."""
    line, b = [_d("D1"), _gap("RF", F0, volt=1e-3), _d("D2")], _beam()
    start = b.ref.copy()
    _track(line, b, "off")
    one = _wanted_there(b, who) if who != "a new Beam" else _a_few(b, np.arange(150))
    one.particles[:] = want = _wanted(b, 150)
    recwarn.clear()
    backtrack_distribution(_line(line), one, start, pic_solver="off")
    assert not [str(w.message) for w in recwarn if "BUNCHED" in str(w.message)]
    _track(line, one, "off")
    np.testing.assert_allclose(one.particles, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("allow", [False, True], ids=["", "injected continuous"])
@pytest.mark.parametrize("who", [*WHO, "not seen"])
def test_nothing_to_say_behind_the_first_rf(who, allow, recwarn):
    """A part of the line, with RF at another clock, behind the first RF: that has bunched the beam, as the reference particle of the
    part's entrance knows.  Whatever is put in at its exit was a bunch at its entrance, also where the caller says that the beam was
    injected continuous: HELIX does not tell him to say so."""
    line = [_d("D1"), _gap("RF", F0, volt=1e-3), _d("D2"), Freq("CARD", UP), _gap("NEXT", UP, volt=1e-3), _d("D3")]
    b, there = _beam(), []
    Tracker(_line(line), b, pic_solver="off", element_exit_hook=lambda element, i, one: there.append(one.ref.copy())).run()
    one = _not_seen(b) if who == "not seen" else _wanted_there(b, who) if who != "a new Beam" else _a_few(b, np.arange(150))
    one.particles[:] = want = _wanted(b, 150)
    recwarn.clear()
    backtrack_distribution(_line(line[3:]), one, there[2], pic_solver="off", allow_dc_crossing=allow)
    assert not [str(w.message) for w in recwarn if "allow_dc_crossing" in str(w.message)]
    one = _not_seen(one)
    _track(line[3:], one, "off")
    np.testing.assert_allclose(one.particles, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("who", WHO)
@pytest.mark.parametrize("card", [UP, DOWN], ids=["card up", "card down"])
@pytest.mark.parametrize("cut", [2, 4], ids=["behind the lens", "behind the card"])
def test_the_wanted_bunch_in_a_part_behind_the_lens(cut, card, who):
    """Injected continuous, as the caller says, and walked back through a part of the line whose own first RF does not say what the beam
    was in front of it: the copy of the reference particle from the part's entrance does.  The beam of the run knows nothing of
    particles that it has not seen: they go the way that they go in a new ``Beam``."""
    line, b = _two_parts("lens", card), _beam()
    _track(line[:cut], b, "off")
    there = b.ref.copy()
    _track(line[cut:], b, "off")
    one = _wanted_there(b, who) if who != "a new Beam" else _a_few(b, np.arange(150))
    one.particles[:] = want = _wanted(b, 150)
    new = _into(b, want, _new(b.ref), new=True)
    for each in (one, new):
        _back(line[cut:], each, there.copy())
    np.testing.assert_allclose(one.particles, new.particles, rtol=1e-12, atol=1e-12)
    assert _says(one) == _says(new) and one.bunch_frequency == F0
    for each in (one, new):                           # (the piece that it was behind the lens, tracked on, gives the wanted bunch)
        _track(line[cut:], each, "off")
        np.testing.assert_allclose(each.particles, want, rtol=1e-9, atol=1e-9)


def test_another_continuous_beam_in_front_of_the_first_rf():
    """Its particles are written into the beam that has run to there: they fill the period evenly, so they are no bunch that is wanted there."""
    line, b, other = _two_parts("lens", UP)[:4], _beam(n=1000), _beam(n=1000)
    start = b.ref.copy()
    other.particles[:] = np.random.default_rng(5).permuted(other.particles, axis=0)
    first = other.particles.copy()
    for one in (b, other):
        _track(line, one, "off")
    b.particles[:] = other.particles
    _back(line, b, start, allow=False)
    np.testing.assert_allclose(b.particles, first, rtol=1e-9, atol=1e-9)
    assert b.bunch_frequency == F0


@pytest.mark.parametrize("front", FRONTS)
def test_particles_from_right_behind_the_first_rf(front):
    """Saved there by a hook, and put back with a reference particle that is made by hand: the beam knows the particles that it had
    behind its first RF."""
    line, b, there, k = _all_the_way(front)
    middle = len(line)                                # (behind the first RF, in front of the last drift)
    one = copy.deepcopy(b)
    one.particles[:], one.ref = there[middle - 1].particles, _new(there[middle - 1].ref)
    _back(line[:middle - 1], one, there[0].ref.copy(), allow=False)
    np.testing.assert_allclose(one.particles, there[0].particles, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("who", ["the beam itself", "a new Beam with its reference"])
@pytest.mark.parametrize("front", FRONTS)
def test_the_beam_with_its_phases_re_centred(front, who):
    """They are the same particles, all shifted together."""
    line, b, there, _ = _all_the_way(front)
    one = copy.deepcopy(b) if who == "the beam itself" else _with_its_reference(b)
    one.particles[:, 4] += 3.0
    _back(line, one, there[0].ref.copy(), allow=False)
    move = one.particles[:, 4] - there[0].particles[:, 4]
    assert one.bunch_frequency == F0 and 2.8 < move.min() <= move.max() < 3.2      # (not all the same: the gaps' kicks at the shifted phases)


def _kept(line, n=1000):
    """The beam at the exit of the line; and from its start and from behind every element what a hook has kept: the particles as an
    array, and a copy of the reference particle."""
    b = _beam(n=n)
    kept = [(b.particles.copy(), b.ref.copy())]
    Tracker(_line(line), b, pic_solver="off", element_exit_hook=lambda element, i, one: kept.append((one.particles.copy(), one.ref.copy()))).run()
    return b, kept


def _into(b, particles, ref, new=False):
    """The array in the beam of the run (a copy of it: with ``b.ref`` it keeps its own reference particle), or in a new ``Beam``,
    with this reference particle."""
    if new:
        one = Beam(ref=ref, n_particles=len(particles), current=b.current)
    else:
        one = copy.deepcopy(b)
        if ref is not b.ref:
            one.ref = ref
    one.particles[:] = particles
    return one


def _by_hand(ref, label):
    one = _new(ref)
    if label == "s 0":
        one.s = 0.0
    return one


SAYS_SO = "was BUNCHED upstream too.*pass allow_dc_crossing=True"


@pytest.mark.parametrize("label", ["the s of there", "s 0"])
@pytest.mark.parametrize("last", [60.0, 600.0], ids=["the exit near", "the exit far behind"])
@pytest.mark.parametrize("front", ["nothing", "lens, card"])
def test_an_array_from_the_middle_of_the_line(front, last, label):
    """A hook has kept the particles behind an element in the middle, as an array.  In the beam of the run, with a reference particle
    that is made by hand, nothing says where they are: HELIX has not seen them.  They are walked back as a bunch, with a word; as the
    continuous beam where the caller says so, however far away the exit of the run is; and with the copy of the reference particle
    from there they are known."""
    line = [_d("D0"), *(make() for make in FRONTS[front]), _d("D1"), _gap("RF", UP, volt=1e-3), _d("D2", 200.0), _d("D3", last)]
    b, kept = _kept(line)
    middle = len(line) - 1                            # behind D2
    particles, ref = kept[middle]
    start = kept[0]
    one = _into(b, particles, _by_hand(ref, label))
    _back(line[:middle], one, start[1].copy(), allow=True)
    np.testing.assert_allclose(one.particles, start[0], rtol=1e-9, atol=1e-9)
    assert one.continuous and one.bunch_frequency == F0
    one, bunch = _into(b, particles, _by_hand(ref, label)), _into(b, particles, _by_hand(ref, label), new=True)
    with pytest.warns(BacktrackWarning, match=SAYS_SO):
        backtrack_distribution(_line(line[:middle]), one, start[1].copy(), pic_solver="off")
    _back(line[:middle], bunch, _new(start[1]), allow=False)
    np.testing.assert_allclose(one.particles, bunch.particles, rtol=1e-12, atol=1e-12)
    assert abs(one.particles[:, 4] - start[0][:, 4]).max() > 10.0 and not one.continuous
    one = _into(b, particles, ref.copy())
    _back(line[:middle], one, start[1].copy(), allow=False)
    np.testing.assert_allclose(one.particles, start[0], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("label", ["the s of there", "s 0"])
@pytest.mark.parametrize("allow", [False, True], ids=["", "injected continuous"])
def test_an_array_from_behind_the_main_rf_that_sets_the_clock_back(allow, label):
    """Behind a lens the clock is the beam's, and so it is again behind the main RF, which a harmonic buncher stands in front of; at
    the exit it is another one.  An array from behind the main RF, in the beam of the run with a reference particle that is made by
    hand, is not taken for the beam behind the lens, the only place with that clock that the beam knows.  The part behind the buncher
    is walked back: the copy of the reference particle from its entrance says that RF has bunched the beam."""
    line = [_d("D0"), _lens("LENS", F0), _d("D1"), _gap("FIRST", UP, volt=5e-4), _d("D2"), _gap("MAIN", F0, volt=1e-3), _d("D3"), Freq("ON", UP), _d("D4")]
    b, kept = _kept(line)
    assert b.bunch_frequency == F0 and kept[7][1]._clock == kept[2][1]._clock == F0 != b.ref._clock
    one = _into(b, kept[7][0], _by_hand(kept[7][1], label))
    _back(line[5:7], one, kept[5][1].copy(), allow=allow)
    np.testing.assert_allclose(one.particles, kept[5][0], rtol=1e-9, atol=1e-9)
    assert not one.continuous and not one.unbunched and one.bunch_frequency == F0


@pytest.mark.parametrize("allow", [False, True], ids=["", "injected continuous"])
@pytest.mark.parametrize("rate", [1.5 * F0, 2 * UP])
def test_an_array_with_a_rate_that_the_script_writes(rate, allow):
    """In the beam of the run as in a new ``Beam``: a rate that the script writes with particles that HELIX has not seen, and that the
    beam has never had, is what it says of them."""
    line = [_d("D0"), _d("D1"), _gap("RF", UP, volt=1e-3), _d("D2", 200.0), _d("D3")]
    b, kept = _kept(line)
    both = []
    for new in (False, True):
        one = _into(b, kept[4][0], _by_hand(kept[4][1], "s 0"), new=new)
        one.bunch_frequency = rate
        both.append(_back(line[:4], one, kept[0][1].copy(), allow=allow))
    np.testing.assert_allclose(both[0].particles, both[1].particles, rtol=1e-12, atol=1e-12)
    assert _says(both[0]) == _says(both[1]) and both[0].stated_rate == both[1].stated_rate == rate


@pytest.mark.parametrize("label", ["the s of there", "s 0"])
@pytest.mark.parametrize("front", ["lens", "cavity off"])
def test_an_array_from_in_front_of_the_first_rf_has_the_rate_of_there(front, label):
    """The beam of the run has the bunch rate of its exit.  Its own particles from between the lens and the first RF, as an array with
    a reference particle that is made by hand, are one period of the beam, as in a new ``Beam``: with the charge of that.  (The clock
    tells the place; behind a card that sets the clock of the RF it cannot.)"""
    line = [_d("D0"), FRONT[front](), _d("D1"), _gap("RF", UP, volt=1e-3), _d("D2")]
    b, kept = _kept(line)
    there = len(line) - 2                             # behind D1
    assert b.bunch_frequency == UP
    for allow in (False, True):
        one = _back(line[:there], _into(b, kept[there][0], _by_hand(kept[there][1], label)), kept[0][1].copy(), allow=allow)
        np.testing.assert_allclose(one.particles, kept[0][0], rtol=1e-9, atol=1e-9)
        assert one.bunch_frequency == F0


@pytest.mark.parametrize("how", ["stated", "written"])
@pytest.mark.parametrize("ref", ["own", "copy", "by hand", "s 0"])
def test_particles_of_a_run_with_a_stated_rate(ref, how):
    """Its first RF has cut nothing out of that beam.  Its particles and its rate, written into a beam whose own run had none stated:
    HELIX has not seen them, so what this beam remembers of its own way does not count, and nothing is cut on the way back."""
    line = [_d("D0", 200.0), _gap("RF", UP, volt=1e-3), _d("D2", 200.0)]
    b, other = _beam(n=600), _beam(n=600)
    other.particles[:] = np.random.default_rng(5).permuted(other.particles, axis=0)
    start, entrance = other.particles.copy(), b.ref.copy()
    other.state_rate(DOWN)
    for each in (b, other):
        _track(line, each, "off")
    assert (b.bunch_frequency, other.bunch_frequency) == (UP, DOWN)
    one = _into(b, other.particles, {"own": lambda: b.ref, "copy": lambda: b.ref.copy(), "by hand": lambda: _new(b.ref), "s 0": lambda: _by_hand(b.ref, "s 0")}[ref]())
    if how == "stated":
        one.state_rate(DOWN)
    else:
        one.bunch_frequency = DOWN
    _back(line, one, entrance.copy(), allow=True)
    np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)
    assert one.bunch_frequency == one.stated_rate == DOWN


def test_other_particles_after_the_beam_has_run_as_a_bunch():
    """A line with a card and a lens, no RF.  The beam is walked back without the caller's word, so it is a bunch at the start, and runs
    on as that.  What it then remembers of the entrance is not what the exit particles of another continuous beam were there: they
    are walked back as in a new ``Beam``."""
    line = [_d("D0", 200.0), Freq("CARD", UP), _lens("LENS", UP), _d("D1")]
    b, other = _beam(n=600), _beam(n=600)
    other.particles[:] = np.random.default_rng(5).permuted(other.particles, axis=0)
    first, start, entrance = b.particles.copy(), other.particles.copy(), b.ref.copy()
    for each in (b, other):
        _track(line, each, "off")
    _back(line, b, entrance.copy(), allow=False)
    np.testing.assert_allclose(b.particles, first, rtol=1e-9, atol=1e-9)
    assert not b.continuous
    _track(line, b, "off")
    for new in (False, True):
        one = _back(line, _into(b, other.particles, _new(b.ref) if new else b.ref, new=new), entrance.copy(), allow=True)
        np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)
        assert one.continuous


def _two_steps(line, one, cut, entrances, how, **kw):
    """The last part of the line first, from element ``cut`` on, then the rest: as two ranges of the lattice, or as two lattices
    with these reference particles at their entrances."""
    whole = _line(line)
    for part in ((cut, None), (0, cut - 1)):
        lattice, ref, where = ((whole, entrances[0], {"start": part[0], "end": part[1]}) if how == "ranges"
                               else (_line(line[cut:] if part[0] else line[:cut]), entrances[bool(part[0])], {}))
        backtrack_distribution(lattice, one, ref.copy(), pic_solver="off", **where, **kw)
    return one


@pytest.mark.parametrize("how", ["ranges", "lattices"])
def test_other_particles_walked_back_in_two_steps(how):
    """The exit particles of another continuous beam in the beam of the run, the drift at the end walked back first and then the rest.
    After the first step HELIX knows no more of them than before it: without the caller's word they are a bunch in the second one
    too, and it says so there; with it they come back as in one walk."""
    line = [_d("D0", 200.0), _gap("RF", UP, volt=1e-3), _d("D1", 100.0), _d("D2", 200.0)]
    b, kept = _kept(line, n=600)
    other = _beam(n=600)
    other.particles[:] = np.random.default_rng(5).permuted(other.particles, axis=0)
    start = other.particles.copy()
    _track(line, other, "off")
    entrances = (kept[0][1], _new(kept[3][1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = _two_steps(line, _into(b, other.particles, b.ref), 3, entrances, how, allow_dc_crossing=True)
    np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)
    assert one.continuous and one.bunch_frequency == F0
    with pytest.warns(BacktrackWarning, match=SAYS_SO):
        one = _two_steps(line, _into(b, other.particles, b.ref), 3, entrances, how)
    single = _back(line, _into(b, other.particles, b.ref), kept[0][1], allow=False)
    np.testing.assert_allclose(one.particles, single.particles, rtol=1e-12, atol=1e-12)
    assert abs(one.particles[:, 4] - start[:, 4]).max() > 10.0 and not one.continuous


@pytest.mark.parametrize("allow", [False, True], ids=["", "injected continuous"])
def test_particles_with_a_stated_rate_walked_back_in_two_steps(allow):
    """The copy of the reference particle at the entrance of the last part notes what the first RF has cut out of the beam that it
    belongs to.  The script has stated another rate for the particles that it has put in: nothing was cut out of those."""
    line = [_d("D0", 200.0), _gap("RF", UP, volt=1e-3), _d("D1", 100.0), _d("D2", 200.0)]
    b, kept = _kept(line, n=600)
    other = _beam(n=600)
    other.particles[:] = np.random.default_rng(5).permuted(other.particles, axis=0)
    start = other.particles.copy()
    other.state_rate(DOWN)
    _track(line, other, "off")
    one = _into(b, other.particles, b.ref)
    one.state_rate(DOWN)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _two_steps(line, one, 3, (kept[0][1], kept[3][1]), "lattices", allow_dc_crossing=allow)
    np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)
    assert one.bunch_frequency == one.stated_rate == DOWN


@pytest.mark.parametrize("who", ["the beam itself", "a new Beam"])
@pytest.mark.parametrize("front", ["nothing", "lens, card"])
def test_particles_of_another_run(front, who):
    """As from a worker process.  With a copy of the reference particle that they had there HELIX knows what they are.  As an array
    alone, with the reference particle of this beam, they are other particles than its own: a bunch all the way, with a word, or the
    continuous beam that the caller says."""
    line, b, there, _ = _all_the_way(front)
    others = _all_the_way(front, seed=5)[2]
    start, theirs = others[0].particles, others[-1]
    one = _into(b, theirs.particles, theirs.ref.copy(), new=who == "a new Beam")
    _back(line, one, there[0].ref.copy(), allow=False)
    np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)
    one = _into(b, theirs.particles, b.ref.copy(), new=who == "a new Beam")
    with pytest.warns(BacktrackWarning, match=SAYS_SO):
        backtrack_distribution(_line(line), one, there[0].ref.copy(), pic_solver="off")
    assert abs(one.particles[:, 4] - start[:, 4]).max() > 10.0 and not one.continuous
    one = _into(b, theirs.particles, b.ref.copy(), new=who == "a new Beam")
    _back(line, one, there[0].ref.copy(), allow=True)
    np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("front", ["nothing", "lens, card"])
def test_the_particles_of_the_run_slightly_changed(front):
    """With the reference particle that the run has left, a copy of it, or one made by hand with the s of there, they are the beam of
    the run.  With one that says no place they are particles that HELIX has not seen."""
    line, b, there, _ = _all_the_way(front)
    noise, start = np.random.default_rng(1).normal(0.0, 1e-4, b.n_particles), there[0].particles[:, 4]

    def changed(ref):
        one = copy.deepcopy(b)
        one.particles[:, 4] += noise
        one.ref = {"own": lambda: one.ref, "copy": lambda: one.ref.copy(), "by hand": lambda: _new(one.ref), "s 0": lambda: _by_hand(one.ref, "s 0")}[ref]()
        return one

    for ref in ("own", "copy", "by hand"):
        one = _back(line, changed(ref), there[0].ref.copy(), allow=False)
        assert abs(one.particles[:, 4] - start).max() < 1e-2 and one.bunch_frequency == F0
    one = changed("s 0")
    with pytest.warns(BacktrackWarning, match=SAYS_SO):
        backtrack_distribution(_line(line), one, there[0].ref.copy(), pic_solver="off")
    assert abs(one.particles[:, 4] - start).max() > 10.0 and one.bunch_frequency == UP
    one = _back(line, changed("s 0"), there[0].ref.copy(), allow=True)
    assert abs(one.particles[:, 4] - start).max() < 1e-2 and one.continuous


WHERE_IT_MATTERS = {
    "behind a cavity that is off": (lambda: [_d("D0"), _off("OFF", UP), _d("D1"), _gap("RF", UP, volt=1e-3), _d("D2")], 2,
                                    "as one period of 162.5 MHz, and that makes bunches of 325 MHz"),
    "a card, and RF at the clock of the start": (lambda: [_d("D0"), Freq("CARD", UP), _d("D1"), _gap("RF", F0, volt=1e-3), _d("D2")], 0,
                                                 "as one period of 325 MHz, and that makes bunches of 162.5 MHz"),
    "two cards": (lambda: [_d("D0"), Freq("UP", UP), _d("D1", 500.0), Freq("BACK", F0), _gap("RF", F0, volt=1e-3), _d("D2")], 1,
                  "the RF clock changes on the way to the first RF bunching element"),
    "RF at another clock": (lambda: [_d("D0"), _d("D1"), _gap("RF", UP, volt=1e-3), _d("D2")], 0,
                            "the RF clock changes from 162.5 to 325 MHz up to the first RF bunching element"),
    "a card in front of a lens, no RF": (lambda: [_d("D0", 200.0), Freq("CARD", UP), _lens("LENS", UP), _d("D1")], 0,
                                         "the RF clock changes in front of an electrostatic lens or a cavity that is switched off"),
    "a card in front of a cavity that is off, no RF": (lambda: [_d("D0", 200.0), Freq("CARD", UP), _off("OFF", UP), _d("D1")], 0,
                                                       "the RF clock changes in front of an electrostatic lens or a cavity that is switched off"),
}


@pytest.mark.parametrize("part", [False, True], ids=["a range of the line", "a line of its own"])
@pytest.mark.parametrize("case", WHERE_IT_MATTERS)
def test_the_way_back_says_so_wherever_the_choice_matters(case, part):
    """The bunch that is wanted at the exit is walked back as a bunch.  HELIX says so wherever a continuous beam would have come
    another way: also where the clock is the same at both ends of the way to the first RF, and the beam is one period of another
    frequency, or cards have changed the clock in between.  With the caller's word the result is another one."""
    make, start, words = WHERE_IT_MATTERS[case]
    line = make()
    b, kept = _kept(line, n=300)
    want = _wanted(b, 300)
    lattice, entrance, kw = (_line(line[start:]), kept[start][1], {}) if part else (_line(line), kept[0][1], {"start": start})
    one = _into(b, want, b.ref)
    with pytest.warns(BacktrackWarning, match=words + ".*" + SAYS_SO):
        backtrack_distribution(lattice, one, entrance.copy(), pic_solver="off", **kw)
    found = _into(b, one.particles, _new(kept[start][1]), new=True)
    _track(line[start:], found, "off")
    np.testing.assert_allclose(found.particles, want, rtol=1e-9, atol=1e-9)
    other = _into(b, want, b.ref)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backtrack_distribution(lattice, other, entrance.copy(), pic_solver="off", allow_dc_crossing=True, **kw)
    assert abs(other.particles[:, 4] - one.particles[:, 4]).max() > 1e-6


NOTHING_TO_SAY = {
    "behind the card": (lambda: [_d("D0"), Freq("CARD", UP), _d("D1"), _gap("RF", UP, volt=1e-3), _d("D2")], 2),
    "a harmonic buncher in front of the main RF": (lambda: [_d("D0"), _gap("FIRST", UP, volt=5e-4), _d("D1"), _gap("MAIN", F0, volt=1e-3), _d("D2")], 0),
    "RF at the clock of the beam": (lambda: [_d("D0"), _gap("RF", F0, volt=1e-3), _d("D2")], 0),
    "a lens, no card and no RF": (lambda: [_d("D0"), _lens("LENS", F0), _d("D1")], 0),
}


@pytest.mark.parametrize("case", NOTHING_TO_SAY)
def test_nothing_to_say_where_a_continuous_beam_comes_the_same_way(case, recwarn):
    """Its particles are one period of the clock up to the first RF, which makes bunches at that rate: the wanted bunch is walked back
    in the same way with the caller's word and without it, so HELIX does not ask for it."""
    make, start = NOTHING_TO_SAY[case]
    line = make()
    b, kept = _kept(line, n=300)
    want, both = _wanted(b, 300), []
    for allow in (False, True):
        one = _into(b, want, b.ref)
        recwarn.clear()
        backtrack_distribution(_line(line), one, kept[0][1].copy(), pic_solver="off", start=start, allow_dc_crossing=allow)
        both.append(one.particles.copy())
        assert allow or not [str(w.message) for w in recwarn if "BUNCHED" in str(w.message)]
    np.testing.assert_allclose(both[1], both[0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("what", ["a few of them", "the wanted bunch"])
@pytest.mark.parametrize("source", ["the end of the run", "a hook", "a snapshot", "another process"])
def test_every_copy_of_the_reference_knows_the_particles(source, what):
    line, b, there, _ = _all_the_way("lens, card")
    few, ref = _not_kept(b)[::7][:20], b.ref
    if source == "a hook":
        ref = there[-1].ref
    elif source == "a snapshot":
        ref = Tracker(_line(line), copy.deepcopy(there[0]), pic_solver="off", snapshot_every_n=1).run().beam_at(b.ref.s)[1]
    elif source == "another process":
        ref = pickle.loads(pickle.dumps(b)).ref
    one = Beam(ref=ref.copy(), n_particles=20, current=b.current)
    one.particles[:] = b.particles[few] if what == "a few of them" else _wanted(b, 20)
    other = _not_seen(one)
    _back(line, one, there[0].ref.copy(), allow=False)
    if what == "a few of them":
        np.testing.assert_allclose(one.particles, there[0].particles[few], rtol=1e-9, atol=1e-9)
    else:
        _back(line, other, _new(there[0].ref), allow=False)
        np.testing.assert_allclose(one.particles, other.particles, rtol=1e-9, atol=1e-9)


def test_copies_of_a_beam_share_what_its_reference_knows():
    """It has as many numbers as the beam has particles."""
    b = _all_the_way("nothing")[1]
    assert copy.deepcopy(b).ref.bunching is b.ref.bunching is b.ref.copy().bunching
    assert b.ref.bunching.phases.base is None and np.array_equal(b.ref.bunching.phases, b.particles[:, 4])


@pytest.mark.parametrize("front", FRONTS)
def test_other_particles_with_the_reference_of_a_beam(front):
    """A new Beam with a copy of a beam's reference particle at the exit is walked back as that beam itself is with these particles."""
    line, b, there, _ = _all_the_way(front, n=300)
    itself = copy.deepcopy(b)
    itself.particles[:, 4] = 0.3 * b.particles[:, 4] + 11.0
    other = _a_few(itself, np.arange(300))
    for one in (itself, other):
        _back(line, one, there[0].ref.copy(), allow=False)
    np.testing.assert_allclose(other.particles, itself.particles, rtol=1e-12, atol=1e-12)
    assert abs(other.particles[:, 4]).max() > 1.0


def test_a_few_particles_with_a_reference_made_by_hand():
    """Nothing says that these are of that beam: they are walked back as another bunch, with a warning that says what to do."""
    line, b, there, _ = _all_the_way("nothing")
    one = _a_few(b, _not_kept(b)[:20])
    one.ref = _new(b.ref)
    with pytest.warns(BacktrackWarning, match="was BUNCHED upstream too.*pass allow_dc_crossing=True"):
        backtrack_distribution(_line(line), one, there[0].ref.copy(), pic_solver="off")


@pytest.mark.parametrize("front", ["lens, card", "cavity off, card"])
def test_the_run_after_a_walk_back_is_a_run(front):
    """What a walk back leaves on the reference particle is no word of a run; what the next run writes there is."""
    line, b, there, k = _all_the_way(front)
    one = _back(line, copy.deepcopy(b), there[0].ref.copy())
    again = [one]
    Tracker(_line(line), one, pic_solver="off", element_exit_hook=lambda element, i, now: again.append(copy.deepcopy(now))).run()
    other = _back(line[k:], _not_seen(one), again[k].ref.copy())
    np.testing.assert_allclose(other.particles, there[k].particles, rtol=1e-9, atol=1e-9)


def test_a_copy_with_the_s_of_another_place_says_nothing():
    """The reference particle of the exit with the s of the entrance written into it, for a few particles that HELIX has not seen: only
    its numbers count."""
    line, b, both = [_d("D1"), _gap("RF", UP, volt=1e-3), Freq("BACK", F0), _d("D2")], _beam(n=3000), []
    _track([_d("D0"), _lens("LENS", F0)], b, "off")
    start = b.ref.copy()
    _track(line, b, "off")
    ref = b.ref.copy()
    ref.s = start.s
    assert (ref._clock, ref.w_kin) == (start._clock, start.w_kin)
    for entrance in (ref, _new(ref)):
        one = _a_few(b, _not_kept(b)[:20])
        one.ref = _new(b.ref)
        both.append(_back(line, one, entrance).particles)
    np.testing.assert_array_equal(*both)
