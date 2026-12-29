"""What scripts do with a beam that was injected continuous.

They keep it at some place and put it back there, with its bunch rate; they
change the rate for a calculation and put it back, in a hook too; they save it
to a file of their own; they set its flag or its RF clock; they make a beam with
a reference particle of their own.  Its charge has to be right after each of
these: I/f of the RF that has bunched it, and up to there of the frequency of
which its particles are one period."""
from __future__ import annotations

import copy
import dataclasses
import json
import pickle
import types
import warnings
from unittest import mock

import numpy as np
import pytest

from linac_gen.core import bunching
from linac_gen.core.beam import Beam
from linac_gen.core.bunching import BEFORE
from linac_gen.core.config import BeamConfig
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.distributions.factory import create_beam
from linac_gen.elements.drift import Drift
from linac_gen.elements.lattice_commands import Freq
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.io.tracewin_dst import write_dst
from linac_gen.pic.macrocharge import macro_charge_for
from linac_gen.tracking.tracker import Tracker
from tests.tracking.test_continuous_beam_bunch_rate import (
    CURRENT,
    DOWN,
    F0,
    UP,
    W0,
    _back,
    _buncher,
    _by_hand,
    _d,
    _dc_beam,
    _lens,
    _line,
    _off,
    _pc,
    _ref,
    _rfq_cell,
    _run,
    _said,
    _sc,
    _unknown,
)


def _pc_at(f):
    """The charge of one bunch at ``f`` MHz, pC."""
    return pytest.approx(CURRENT * 1e3 / f, rel=1e-12)


def _keep(b):
    return b.particles.copy(), b.ref.copy(), b.continuous, b.bunch_frequency


def _put_back(b, kept, rate=True):
    b.particles[:], b.ref, b.continuous = kept[0], kept[1].copy(), kept[2]
    if rate:
        b.bunch_frequency = kept[3]


def _bunch(f=F0, n=300, deg=40.0, seed=7):
    """A beam that is created as a bunch."""
    b = Beam(ref=_ref(f), n_particles=n, current=CURRENT)
    b.particles[:] = np.random.default_rng(seed).normal(0.0, 1.0, (n, 6)) * [1, 1, 1, 1, deg, 1e-3]
    return b


def _for_a_calculation(b):
    """The rate changed, and put back."""
    rate = b.bunch_frequency
    b.bunch_frequency = 1300.0
    macro_charge_for(b)
    b.bunch_frequency = rate


# ------------------------------------------------- the rate, kept and put back
@pytest.mark.parametrize("where", ["nowhere", "after the run", "in a hook at the end", "in a hook in front of the buncher", "in every hook",
                                   "at the start", "all of it, at the end", "after the run and at the start"])
def test_a_scan_of_the_buncher_with_one_beam(where):
    """Its frequency, or whether it works: each point as with a new beam."""
    b = _dc_beam(F0, n=300)
    start = _keep(b)

    def hook(element, i, beam):
        if "every" in where or element.name == {"in a hook at the end": "END", "in a hook in front of the buncher": "D"}.get(where):
            _for_a_calculation(beam)
    for f in (F0, UP, 3 * F0, "failed", UP, F0, "failed", 2 * UP):
        cavity = _off("gap", UP) if f == "failed" else _buncher("gap", f)
        lat = _line(_d(50.0), cavity, _d(60.0, name="END"))
        _put_back(b, start, rate="start" in where)
        new, b.bunch_train, b.bunch_train_frequency = _dc_beam(F0, n=300), False, 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Simulation(lat, b, space_charge=_sc(), element_exit_hook=hook, element_entry_hook=hook if "every" in where else None).run()
            Simulation(lat, new, space_charge=_sc()).run()
        assert _pc(b) == _pc_at(F0 if f == "failed" else f) and b.bunch_frequency == new.bunch_frequency
        np.testing.assert_array_equal(b.particles, new.particles)
        if "after the run" in where:
            _for_a_calculation(b)
        if "all of it" in where:
            b.particles[:, 4] += 5.0                            # (a plot that shifts the phases)
            _put_back(b, (new.particles, b.ref, b.continuous, b.bunch_frequency))


@pytest.mark.parametrize("order", ["before", "after"])
def test_a_scan_in_a_scan(order):
    """The front end, and behind it a quadrupole: its entrance put back before
    each inner run, or after it, with the rate."""
    b = _dc_beam(F0, n=300)
    start = _keep(b)
    for f in (UP, "failed", UP, F0, 3 * F0):
        _put_back(b, start, rate=False)
        b.bunch_train, b.bunch_train_frequency = False, 0.0
        cavity = _off("gap", UP) if f == "failed" else _buncher("gap", f)
        _run(_line(_d(50.0), cavity, _d(60.0)), b)
        kept, runs, charge = _keep(b), [], _pc_at(F0 if f == "failed" else f)
        for gradient in (1.0, 2.0, 1.0):
            if order == "before":
                _put_back(b, kept)
            _run(_line(Quadrupole("Q", length=50.0, gradient=gradient, aperture=500.0), _d(60.0)), b)
            assert _pc(b) == charge
            runs.append(b.particles.copy())
            if order == "after":
                _put_back(b, kept)
        np.testing.assert_array_equal(runs[2], runs[0])


@pytest.mark.parametrize("rate", [True, False], ids=["with the rate", "without it"])
@pytest.mark.parametrize("where", ["the end of the LEBT", "the start of the RF section", "nowhere"])
def test_a_beam_in_files_of_a_script(where, rate, tmp_path):
    """Saved and loaded between the sections of a line, the FREQ card in one
    of them.  Where it ends the first one, the beam of the file is one period of
    325 MHz, and the number says so; loaded without it, that is what the clock says."""
    card = [Freq("CARD", UP)]
    sections = [[_d(50.0), *(card if "LEBT" in where else [])], [*(card if "RF" in where else []), _buncher("gap", UP), _d(60.0)], [_d(60.0)]]
    whole, b = _dc_beam(F0, n=300), _dc_beam(F0, n=300)
    for i, section in enumerate(sections):
        _run(_line(*section), whole)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            Simulation(_line(*section), b, space_charge=_sc()).run()
        assert not [w for w in said if "injected continuous" in str(w.message) or "reference particle" in str(w.message)]
        assert _pc(b) == _pc(whole)
        np.savez(tmp_path / "beam.npz", p=b.particles, w=b.ref.w_kin, f=b.ref.frequency, s=b.ref.s, phi=b.ref.phi_s, dc=b.continuous, rate=b.bunch_frequency)
        z = np.load(tmp_path / "beam.npz")
        b = Beam(ref=ReferenceParticle(species=PROTON, w_kin=float(z["w"]), frequency=float(z["f"]), phi_s=float(z["phi"]), s=float(z["s"])),
                 n_particles=300, current=CURRENT)
        b.particles[:], b.continuous = z["p"], bool(z["dc"])
        if rate or i == 1:
            b.bunch_frequency = float(z["rate"])
        whole.bunch_train, whole.bunch_train_frequency = False, 0.0       # (a file does not know them)
    assert _pc(b) == _pc_at(UP)
    np.testing.assert_allclose(b.particles, whole.particles, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("rate", [True, False], ids=["with the rate", "without it"])
@pytest.mark.parametrize("new", [True, False], ids=["a new beam", "the same one"])
@pytest.mark.parametrize("made", ["continuous", "created as a bunch"])
def test_the_numbers_of_a_file_as_they_come(made, new, rate, tmp_path):
    """``np.load`` gives arrays without dimension."""
    front, behind = [_d(50.0), Freq("CARD", UP)], [_d(20.0), _buncher("gap", UP), _d(60.0)]
    make = _dc_beam if made == "continuous" else lambda f, n: _bunch(f, n)
    whole, b = make(F0, n=300), make(F0, n=300)
    _run(_line(*front, *behind), whole)
    _run(_line(*front), b)
    np.savez(tmp_path / "beam.npz", p=b.particles, w=b.ref.w_kin, f=b.ref.frequency, s=b.ref.s, phi=b.ref.phi_s, dc=b.continuous, i=b.current,
             rate=b.bunch_frequency)
    z = np.load(tmp_path / "beam.npz")
    ref = ReferenceParticle(species=PROTON, w_kin=z["w"], frequency=z["f"], phi_s=z["phi"], s=float(z["s"]))        # (s has to be one)
    if new:
        b = Beam(ref=ref, n_particles=300, current=z["i"])
    b.particles[:], b.ref, b.continuous = z["p"], ref, z["dc"]
    if rate:
        b.bunch_frequency = z["rate"]
        assert type(b.bunch_frequency) is float
    _run(_line(*behind), b)
    want = _pc(whole) if rate or not new or made == "continuous" else CURRENT * 1e3 / UP     # (a new bunch, of which nothing else is said)
    assert _pc(b) == pytest.approx(want, rel=1e-12)
    if want == _pc(whole):
        np.testing.assert_allclose(b.particles, whole.particles, rtol=1e-9, atol=1e-9)


def test_a_rate_to_the_digits_of_a_text_file():
    """It says no more than the number that the beam has had by itself."""
    f = 805.0 / 3.0
    lat, b = _line(_d(50.0), _buncher("gap", 2 * f), _d(60.0)), _dc_beam(f, n=300)
    start = _keep(b)
    for _ in range(2):
        _put_back(b, start, rate=False)
        b.bunch_frequency = float(f"{start[3]:.5f}")
        _run(lat, b)
        assert _pc(b) == _pc_at(2 * f) and b.stated_rate == 0.0


@pytest.mark.parametrize("rate", [None, "81.25 MHz", [1.0, 2.0]], ids=str)
def test_a_rate_that_is_no_number(rate):
    """Nothing asks for it before the charge does."""
    b = _dc_beam(F0, n=10)
    b.bunch_frequency = rate
    assert b.bunch_frequency is rate and b.stated_rate == 0.0
    _run(_line(_d(20.0)), b, sc=False)
    b.bunch_frequency = DOWN
    _run(_line(_d(20.0)), b)
    assert _pc(b) == _pc_at(DOWN)


def test_the_rate_is_stated_as_a_frequency():
    b = _dc_beam(F0, n=10)
    for rate in (0.0, -F0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="above 0"):
            b.state_rate(rate)
    assert b.bunch_frequency == F0 and b.stated_rate == 0.0
    b.state_rate(DOWN)
    assert b.bunch_frequency == b.stated_rate == DOWN


@pytest.mark.parametrize("made", ["created as a bunch", "continuous"])
@pytest.mark.parametrize("f", [F0, UP])
def test_one_beam_takes_over_from_many(f, made):
    """The beam of the second section, filled at every point of a scan of the
    first: a bunch rate that was stated for one of the points is not that of the
    next.  Each is as with a new beam."""
    work = _dc_beam(F0, n=300) if made == "continuous" else _bunch(f)
    for rate in (None, DOWN, None, 100.0, DOWN, None):
        first = _dc_beam(F0, n=300, rate=rate)
        _run(_line(_d(50.0), _buncher("gap", f), _d(50.0)), first)
        new = Beam(ref=first.ref.copy(), n_particles=300, current=CURRENT)
        for one in (work, new):
            one.particles[:], one.ref, one.continuous = first.particles, first.ref.copy(), first.continuous
            _run(_line(_d(200.0)), one)
            assert _pc(one) == _pc_at(rate or f) and one.stated_rate == (rate or 0.0)
        np.testing.assert_array_equal(work.particles, new.particles)


def test_a_rate_that_was_stated_for_this_beam_stays():
    """Also where it takes over from others."""
    work = _dc_beam(F0, n=300, rate=100.0)
    for rate in (None, DOWN, None):
        first = _dc_beam(F0, n=300, rate=rate)
        _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), first)
        work.particles[:], work.ref, work.continuous = first.particles, first.ref.copy(), first.continuous
        _run(_line(_d(200.0)), work)
        assert _pc(work) == _pc_at(100.0) and work.stated_rate == 100.0


def test_the_number_of_the_script_and_not_the_rate_that_was_stated_for_another_beam():
    """The start of that one goes on without its flag, as a bunch with the
    number that the script writes: one that this beam has had by itself."""
    b, first = _dc_beam(F0, n=300), _dc_beam(F0, n=300, rate=DOWN, seed=8)
    _run(_line(_d(50.0), Freq("CARD", UP), _d(50.0)), b)
    assert b.bunch_frequency == UP
    b.particles[:], b.ref, b.continuous = first.particles, first.ref.copy(), False
    b.bunch_frequency = UP
    _run(_line(_d(50.0), _buncher("gap", F0), _d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_a_rate_of_the_neighbours_that_a_script_has_set_stays():
    b = _dc_beam(F0, n=300)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert b.bunch_train and b.bunch_train_frequency == UP
    b.bunch_train_frequency = F0                                 # (every second bunch)
    _run(_line(_d(100.0)), b)
    assert b.bunch_train_frequency == F0 and _pc(b) == _pc_at(UP)


def test_a_shallow_copy_of_a_beam_is_that_beam():
    """It has the reference particle of that one, wherever this has gone: with
    other particles there, and no flag, it is one of the RF's bunches."""
    b = _dc_beam(F0, n=300)
    twin = copy.copy(b)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    twin.particles, twin.lost, twin.continuous = _bunch().particles, np.zeros(300, bool), False
    _run(_line(_d(100.0)), twin)
    assert _pc(twin) == _pc_at(UP)


def _bunches_of_two_rates():
    """The references behind a 325 MHz buncher and behind a 162.5 MHz one, at
    the same place and on the same clock."""
    refs = {}
    for f in (UP, F0):
        first = _dc_beam(F0, n=300)
        _run(_line(_d(50.0), _buncher("gap", f), Freq("CARD", UP), _d(50.0)), first)
        refs[f] = first.ref
    assert bunching._numbers(refs[UP]) == bunching._numbers(refs[F0])
    return refs


@pytest.mark.parametrize("then", [300, 200], ids=["all of them", "some taken out"])
def test_particles_that_were_put_in_by_hand_twice_prove_nothing_still(then):
    """What the copy of a reference says counts, that of the one buncher twice
    and then that of the other one."""
    refs = _bunches_of_two_rates()
    b, mine = _dc_beam(F0, n=300, seed=9), _bunch(seed=3).particles
    _run(_line(_d(50.0)), b)
    for f, n in ((UP, 300), (UP, then), (F0, then), (F0, then), (UP, then)):
        b.particles, b.lost, b.ref, b.continuous = mine[:n].copy(), np.zeros(n, bool), refs[f].copy(), False
        _run(_line(_d(100.0)), b)
        assert _pc(b) == _pc_at(f)


@pytest.mark.parametrize("s, flag", [(0.0, False), (None, True)], ids=["at another s", "at that s, flagged"])
def test_particles_that_were_put_in_by_hand_tell_where_the_reference_does_not(s, flag):
    """It is made by hand."""
    refs = _bunches_of_two_rates()
    b, mine = _dc_beam(F0, n=300, seed=9), _bunch(seed=3).particles
    _run(_line(_d(50.0)), b)
    for p, f, dc in ((mine, UP, False), (_bunch(seed=4).particles, F0, flag)):
        b.particles[:], b.ref, b.continuous = p, refs[f].copy(), dc
        _run(_line(_d(100.0)), b)
        assert _pc(b) == _pc_at(f)
    b.particles[:], b.ref, b.continuous = mine, _by_hand(refs[F0], **({} if s is None else {"s": s})), flag
    assert not _said(_line(_d(100.0)), b) and _pc(b) == _pc_at(UP)


@pytest.mark.parametrize("s, f", [(None, UP), (0.0, UP), (100.0, F0)], ids=["as it was left", "s 0", "at the s of the others"])
def test_particles_that_were_put_in_by_hand_with_the_reference_of_the_last_run(s, f):
    """They tell, with that one as the run has left it, or for the next turn.
    Where a script has sent it to another place it says what is there."""
    refs = _bunches_of_two_rates()
    b, mine, elsewhere = _dc_beam(F0, n=300, seed=9), _bunch(seed=3).particles, refs[UP].copy()
    elsewhere.s = 70.0
    _run(_line(_d(50.0)), b)
    for p, ref, rate in ((mine, elsewhere, UP), (_bunch(seed=4).particles, refs[F0], F0)):
        b.particles[:], b.ref, b.continuous = p, ref.copy(), False
        _run(_line(_d(100.0)), b)
        assert _pc(b) == _pc_at(rate)
    b.particles[:] = mine
    if s is not None:
        b.ref.s = s
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(f)


# ----------------------------------- which place it is, where little tells it
def _two_bunchers(**kw):
    """A beam that has been behind a 325 MHz buncher and behind a 162.5 MHz one,
    at different s and on the same clock; its references of there.  ``kw``: of
    the second one."""
    refs, b = {}, _dc_beam(F0, n=300)
    start = _keep(b)
    for f, length in ((UP, 50.0), (F0, 70.0)):
        _put_back(b, start, rate=False)
        cavity = _buncher("gap", f)
        if f == F0:
            for k, x in kw.items():
                setattr(cavity, k, x)
        _run(_line(_d(50.0), cavity, Freq("CARD", UP), _d(length)), b)
        assert _pc(b) == _pc_at(f)
        refs[f] = b.ref.copy()
    return b, start, refs


@pytest.mark.parametrize("last", [UP, F0])
@pytest.mark.parametrize("f", [UP, F0])
def test_the_energy_tells_two_places_of_nearly_the_same(f, last):
    """The second buncher accelerates by 0.05 %: particles that are put in by
    hand with that energy are its bunch."""
    b, start, refs = _two_bunchers(phase=-89.0)
    assert 1e-4 < refs[F0].w_kin / refs[UP].w_kin - 1.0 < 1e-3
    if last == UP:                                               # (the place that was used last)
        _put_back(b, start, rate=False)
        _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", UP), _d(50.0)), b)
    b.particles[:], b.ref, b.continuous = _bunch(seed=3).particles, _by_hand(refs[f], s=0.0), False
    assert not _said(_line(_d(100.0)), b) and _pc(b) == _pc_at(f)


def test_particles_that_are_about_those_of_a_place_need_no_word():
    """They were kicked there: a reference that is made by hand, for another s,
    need not say of which buncher they are."""
    b, start, refs = _two_bunchers()
    b.particles[:, [0, 4]] += np.random.default_rng(2).normal(0.0, 0.5, (300, 2))
    b.ref = _by_hand(refs[F0], s=0.0)
    assert not _said(_line(_d(100.0)), b) and _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("last", ["the bunch", "the continuous beam"])
@pytest.mark.parametrize("dc", [False, True], ids=["a bunch", "continuous"])
def test_the_flag_tells_two_places_of_the_same_numbers(dc, last):
    """The start, and the exit behind a buncher and a FREQ card back."""
    b = _dc_beam(F0, n=300)
    start, lat = _keep(b), _line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0))
    _run(lat, b)
    assert bunching._numbers(b.ref)[:2] == (F0, W0) and _pc(b) == _pc_at(UP)
    if last != "the bunch":
        _put_back(b, start, rate=False)
        _run(_line(_d(50.0)), b)
    b.particles[:], b.ref, b.continuous = _bunch(seed=3).particles, _ref(F0), dc
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(F0 if dc else UP)


def test_the_flag_tells_the_place_where_the_beam_was_created():
    """No run has begun there: it took over from another beam first."""
    first, b = _dc_beam(F0, n=300), _dc_beam(F0, n=300, seed=8)
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), first)
    b.particles[:], b.ref, b.continuous = first.particles, first.ref.copy(), False
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(UP)
    b.particles[:], b.ref, b.continuous = _bunch(seed=3).particles, _ref(F0), True
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("left", [300, 200], ids=["all of them", "some taken out"])
@pytest.mark.parametrize("dc", [False, True], ids=["as it was left", "flagged"])
@pytest.mark.parametrize("s", [None, 0.0], ids=["as it was left", "s 0"])
def test_the_particles_of_the_start_alone_with_the_clock_of_the_exit(s, dc, left):
    """The reference stays as the run has left it, on another clock: with the
    same phases there they are one period of that, as behind a FREQ card, and no
    bunch of the RF's."""
    b = _dc_beam(F0, n=300)
    start = b.particles.copy()
    _run(_line(_d(50.0), _buncher("gap", F0), Freq("CARD", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(F0)
    b.particles, b.lost, b.continuous = start[:left].copy(), np.zeros(left, bool), dc
    if s is not None:
        b.ref.s = s
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_particles_of_another_place_with_the_reference_of_the_last_run_at_another_energy():
    """A script has set that by hand: the reference is not as it was left, and
    it says what is there, by its s."""
    b, _, refs = _two_bunchers()
    mine, elsewhere = _bunch(seed=3).particles, refs[UP].copy()
    b.particles[:], b.ref, b.continuous = mine, elsewhere, False
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(UP)
    b.particles[:], b.ref = _bunch(seed=4).particles, refs[F0].copy()
    _run(_line(_d(100.0)), b)
    b.particles[:], b.ref.w_kin = mine, 1.0005 * b.ref.w_kin
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(F0)


def test_particles_tell_more_than_an_s_whose_flag_is_another_one():
    """They were put in by hand behind one buncher, and now with the s of the
    other one: the flag is not the one it had there."""
    b, _, refs = _two_bunchers()
    mine = _bunch(seed=3).particles
    for p, f in ((mine, UP), (_bunch(seed=4).particles, F0)):
        b.particles[:], b.ref, b.continuous = p, refs[f].copy(), False
        _run(_line(_d(100.0)), b)
        assert _pc(b) == _pc_at(f)
    b.particles[:], b.ref, b.continuous = mine, _by_hand(refs[F0]), True
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_the_end_of_a_run_that_a_hook_has_broken_off_is_remembered():
    """The beam is put back there by hand, with a reference that says nothing."""
    b = _dc_beam(F0, n=300)
    start = _keep(b)

    def stop(element, i, beam):
        if i == 3:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        Simulation(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(600.0), _d(50.0)), b, space_charge="off", element_exit_hook=stop).run()
    there = b.particles.copy()
    _put_back(b, start, rate=False)
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(F0)
    b.particles[:], b.ref, b.continuous = there, _ref(F0), False
    assert not _said(_line(_d(100.0)), b) and _pc(b) == _pc_at(UP)


def test_the_neighbours_after_a_run_that_a_hook_has_broken_off():
    """Behind the buncher of the second run: with a stated rate they are its RF
    periods away, not those of the first one."""
    b = _dc_beam(F0, n=300, rate=DOWN)
    start = _keep(b)

    def stop(element, i, beam):
        if element.name == "BUNCHER":
            raise KeyboardInterrupt
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert b.bunch_train_frequency == UP
    _put_back(b, start, rate=False)
    with pytest.raises(KeyboardInterrupt):
        Simulation(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b, space_charge="off", element_exit_hook=stop).run()
    assert b.bunch_train_frequency == 3 * F0 and _pc(b) == _pc_at(DOWN)


def test_a_copy_of_the_reference_knows_the_neighbours_in_every_hook():
    """Behind the buncher too, also where a hook has set the clock there."""
    b, seen = _dc_beam(F0, n=300), []

    def behind(element, i, beam):
        if i == 1:
            seen.append(beam.ref.bunching.bunching.train_rate)
            beam.ref.frequency = F0

    def in_front(element, i, beam):
        if i == 2:
            seen.append(beam.ref.bunching.bunching.train_rate)
    Simulation(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b, space_charge="off", element_entry_hook=in_front, element_exit_hook=behind).run()
    assert seen == [UP, UP] and b.bunch_train_frequency == UP


def test_a_long_line_does_not_make_the_beam_forget_where_it_was():
    """It keeps the ends of its runs, not every element."""
    b = _dc_beam(F0, n=300)
    start = _keep(b)
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(600.0)), b, sc=False)
    there = b.particles.copy()
    _put_back(b, start, rate=False)
    _run(_line(_d(50.0), _buncher("gap", F0), *[_d(1.0) for _ in range(bunching.MEMORY + 10)]), b, sc=False)
    assert _pc(b) == _pc_at(F0)
    b.particles[:], b.ref, b.continuous = there, _ref(F0), False
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_particles_that_were_put_in_by_hand_and_cut_prove_nothing():
    """Behind the first RF, with the reference of another place, that one says
    what they are, as in front of it."""
    refs = _bunches_of_two_rates()
    first, b = _dc_beam(F0, n=300), _dc_beam(F0, n=300, seed=8)
    _run(_line(_d(50.0), _buncher("gap", UP, volt=0.0)), first)          # (one period of 162.5 MHz, on a clock of 325 MHz)
    b.particles[:, 4], b.ref = np.random.default_rng(4).permutation(np.linspace(-360.0, 360.0, 300)), first.ref.copy()
    _run(_line(_buncher("gap", UP)), b)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0)
    b.ref = refs[F0].copy()
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(F0)


def test_some_of_the_particles_that_were_put_in_by_hand_with_their_reference_again():
    """They are what it says, also where a hook has seen others of them behind
    the buncher since, on the same clock."""
    first, b, mine = _dc_beam(UP, n=300), _dc_beam(UP, n=300, seed=8), _dc_beam(UP, n=300, seed=9).particles
    _run(_line(_d(50.0)), first)

    def some_taken_out(element, i, beam):
        beam.particles, beam.lost = beam.particles[:200], beam.lost[:200]
    for n, line, hook, f in ((300, [_buncher("gap", UP)], some_taken_out, UP), (250, [_d(50.0), _buncher("gap", F0)], None, F0)):
        b.particles, b.lost, b.ref, b.continuous = mine[:n].copy(), np.zeros(n, bool), first.ref.copy(), True
        Simulation(_line(*line), b, space_charge="off", element_exit_hook=hook).run()
        assert _pc(b) == _pc_at(f)


def test_the_way_back_over_other_rf_of_the_same_name():
    """The beam came into the line behind its first buncher, and the second one
    has bunched it: the first has cut nothing that it could give back."""
    part, b = [_d(50.0), _buncher("gap", UP), _d(60.0)], _dc_beam(F0, n=300)
    _run(_line(*part), b)
    assert _pc(b) == _pc_at(UP)
    _back(_line(_d(50.0), _buncher("gap", UP), _d(70.0), *part), b, _ref(F0))
    assert _pc(b) == _pc_at(UP)


@pytest.mark.parametrize("rate, train", [(None, F0), (DOWN, UP)], ids=["its own rate", "a stated one"])
@pytest.mark.parametrize("made", ["created as a bunch", "bunched by RF"])
def test_the_neighbours_of_a_bunch_that_is_flagged_continuous(made, rate, train):
    """One of its bunches away; with a stated rate the RF's periods, as in
    1.26.4."""
    b = _bunch() if made == "created as a bunch" else _dc_beam(F0, n=300)
    if made != "created as a bunch":
        _run(_line(_d(50.0), _buncher("gap", F0), _d(50.0)), b)
    if rate:
        b.state_rate(rate)
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(rate or F0) and b.bunch_train and b.bunch_train_frequency == train


def test_a_cavity_that_is_off_makes_no_bunch_of_a_beam_without_its_flag():
    """Flagged again behind it, it is the continuous beam again."""
    b = _dc_beam(F0, n=300)
    b.continuous = False
    _run(_line(_d(50.0), _off("gap", F0), _d(50.0)), b)
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_the_way_back_of_a_bunch_that_is_flagged_continuous_with_a_stated_rate():
    """It is the bunch that the rate describes: the RF has not made it, so there
    is nothing to undo, for its neighbours either."""
    b, lat = _bunch(), _line(_d(50.0), _buncher("gap", UP), _d(50.0))
    b.continuous = True
    b.state_rate(DOWN)
    _run(lat, b)
    assert _pc(b) == _pc_at(DOWN) and b.bunching.first_rf == BEFORE and b.bunch_train_frequency == UP
    _back(lat, b, _ref(F0))
    assert _pc(b) == _pc_at(DOWN) and b.bunching.first_rf == BEFORE and b.bunch_train_frequency == UP


def test_the_way_back_to_the_exit_of_the_buncher():
    """Of its bunch, flagged continuous for a transfer line on another clock."""
    b = _dc_beam(F0, n=300)
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0)), b)
    entrance, line = b.ref.copy(), _line(_d(60.0))
    b.continuous = True
    _run(line, b)
    _back(line, b, entrance)
    assert _pc(b) == _pc_at(UP)


def test_a_rate_that_is_put_back_with_the_digits_of_a_file():
    """It states nothing: the beam has had it by itself."""
    b = _dc_beam(F0, n=300)
    start = _keep(b)
    _run(_line(_d(50.0), _buncher("gap", 1300.0 / 7.0), _d(50.0)), b)
    rate = float(f"{b.bunch_frequency:.9g}")
    assert rate != b.bunch_frequency
    _put_back(b, start, rate=False)
    b.bunch_frequency = rate
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_the_way_back_over_rf_right_behind_the_first():
    """At the same s, but with another name: it has cut nothing."""
    b = _dc_beam(F0, n=300)
    _run(_line(_d(50.0), _buncher("gap", UP, name="FIRST")), b, sc=False)
    there, entrance, line = b.particles.copy(), b.ref.copy(), _line(_buncher("gap", 2 * UP, name="SECOND"), _d(60.0))
    _run(line, b, sc=False)
    _back(line, b, entrance)
    np.testing.assert_allclose(b.particles, there, atol=1e-9)
    assert _pc(b) == _pc_at(UP)


def test_particles_that_are_lost_do_not_tell_the_place():
    """In front of the RF: they keep the phases of the start in the array."""
    b = _dc_beam(F0, n=300)
    _run(_line(Drift("PIPE", length=50.0, aperture=4.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), b, sc=False)
    assert 30 < b.lost.sum() < 200 and _pc(b) == _pc_at(UP)
    b.particles[~b.lost, 4] += np.random.default_rng(2).normal(0.0, 0.5, np.count_nonzero(~b.lost))
    b.ref = _ref(F0)
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_particles_that_are_hardly_those_of_a_place_need_a_word():
    """Blurred by three times their length there: which of two they are is a
    guess again."""
    b, start, refs = _two_bunchers()
    phi, every = b.particles[:, 4], 300 // 32
    more, there = np.random.default_rng(2).normal(0.0, 3.0 * phi.std(), 300), phi[::every] - phi[::every].mean()
    some = more[::every] - more[::every].mean()
    more[::every] = some - (some @ there) / (there @ there) * there      # (not correlated at all, also in the few that are compared)
    b.particles[:, 4] += more
    b.ref = _by_hand(refs[F0], s=0.0)
    assert len(_said(_line(_d(100.0)), b)) == 1


@pytest.mark.parametrize("rate, inside", [(None, F0), (DOWN, UP)], ids=["the clock's", "a stated one"])
def test_the_neighbours_inside_a_cavity_that_is_off(rate, inside):
    """In the second run of a beam: one period of it away.  With a stated rate
    those of the first run, as in 1.26.4."""
    seen, track, b = [], Tracker._track_element, _dc_beam(F0, n=300, rate=rate)
    start = _keep(b)

    def look(self, element):
        if element.name == "OFF":
            seen.append(self.beam.bunch_train_frequency)
        return track(self, element)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert b.bunch_train and b.bunch_train_frequency == UP
    _put_back(b, start, rate=False)
    with mock.patch.object(Tracker, "_track_element", look):
        _run(_line(_d(50.0), _off("gap", UP), _d(50.0)), b)
    assert seen == [inside]


@pytest.mark.parametrize("rate, f", [(None, UP), (DOWN, F0)], ids=["the clock's there", "a stated one there"])
def test_the_number_that_is_written_over_the_rate_of_another_beam(rate, f):
    """It is what HELIX would take for this one anyway, and states nothing; but
    over a rate that was stated for the other one it does."""
    first, b = _dc_beam(F0, n=300, rate=rate), _dc_beam(UP, n=300, seed=8)
    b.particles[:], b.ref = first.particles, first.ref.copy()
    b.bunch_frequency = F0
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(f)


def test_a_bunch_with_a_reference_from_before_the_first_run_on_another_clock():
    """Of another beam; the script sets the clock.  Flagged continuous, it keeps
    the charge of the creation."""
    first, b = _dc_beam(F0, n=300), _bunch()
    b.ref, b.continuous = first.ref.copy(), True
    b.ref.frequency = UP
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(F0)


def test_energies_that_rf_has_modulated_show_at_any_mean_energy():
    """The phases are even still, right behind the buncher: that is a bunch, by
    its looks."""
    b = _dc_beam(F0, n=600)
    b.particles[:, 5] = 0.04 + 0.01 * np.sin(np.radians(b.particles[:, 4]))
    assert len(_said(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)) == 1 and _pc(b) == _pc_at(F0)


def test_the_piece_of_a_beam_with_a_stated_rate_is_one_period_of_the_clock():
    """Also where its flag was taken away for a run in between: the RF cuts one
    of its periods out."""
    b = _dc_beam(F0, n=300, rate=UP)
    for flag in (True, False, True):
        b.continuous = flag
        _run(_line(_d(50.0)), b, sc=False)
    _run(_line(_buncher("gap", UP)), b, sc=False)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


def test_too_few_particles_to_tell_after_a_way_back_over_the_rf():
    """They stay the bunch they were created as, also when they are changed there."""
    b, lat = _bunch(n=20, deg=90.0), _line(_d(50.0), _buncher("gap", UP), _d(50.0))
    _run(lat, b)
    _back(lat, b, _ref(F0))
    b.particles[:, 4] += np.random.default_rng(2).normal(0.0, 5.0, 20)
    _run(lat, b)
    assert _pc(b) == _pc_at(F0)


def test_two_periods_of_the_clock_are_not_taken_for_one():
    """Another continuous beam behind a gap without voltage, in a beam that was
    created on that clock: the period that is as long as the particles are."""
    first, b = _dc_beam(F0, n=300), _dc_beam(UP, n=300, seed=8)
    _run(_line(_d(50.0), _buncher("gap", UP, volt=0.0)), first)
    b.particles[:, 4], b.ref = 2.0 * b.particles[:, 4], first.ref.copy()
    _run(_line(_d(50.0)), b, sc=False)
    assert _pc(b) == _pc_at(F0)
    _run(_line(_buncher("gap", UP)), b, sc=False)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


def test_a_bunch_with_the_first_reference_of_another_beam_is_flagged():
    """It was a bunch there without the flag, and stays that, without a word at
    RF of another frequency."""
    first, b = _dc_beam(F0, n=300), _bunch()
    start = b.particles.copy()
    for flag in (False, True):
        b.particles[:], b.ref, b.continuous = start, first.ref.copy(), flag
        assert not _said(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b) and _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("times", [1, 2])
def test_a_bunch_that_was_put_in_by_hand_proves_nothing_either(times):
    """In a beam that has been a bunch in every run: with the reference of
    another beam, flagged as that was, it is what that one says."""
    first, b = _dc_beam(F0, n=300), _bunch()
    start = _keep(b)
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), first)
    first.continuous = True
    _run(_line(_d(50.0)), first)
    for _ in range(times):
        _put_back(b, start, rate=False)
        _run(_line(_d(50.0)), b)
        assert _pc(b) == _pc_at(F0)
    b.particles[:], b.ref, b.continuous = start[0], first.ref.copy(), True
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_a_rate_that_was_written_for_a_run_without_the_flag():
    """It is that of the bunch, and stated.  Flagged again it is the continuous
    beam: RF of that rate cuts one of its periods out."""
    b = _dc_beam(F0, n=300)
    _run(_line(_d(50.0)), b, sc=False)
    b.continuous, b.bunch_frequency = False, UP
    _run(_line(_d(50.0)), b, sc=False)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", UP)), b, sc=False)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


def test_a_continuous_beam_that_a_script_has_modulated_a_little():
    """Its particles are about those that it has left there: no bunch."""
    b = _dc_beam(F0, n=600)
    _run(_line(_d(50.0)), b, sc=False)
    b.particles[:, 4] += 20.0 * np.sin(np.radians(2.0 * b.particles[:, 4]))
    assert bunching._one_period(b, F0, [F0]) == 0.0                      # (not even any more)
    assert not _said(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b) and _pc(b) == _pc_at(UP)


def test_the_particles_of_the_start_a_little_changed_without_their_flag():
    """The exit has the same numbers, and no flag either: they are not its."""
    b = _dc_beam(F0, n=300)
    start = b.particles.copy()
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), b)
    b.particles[:], b.ref, b.continuous = start, _ref(F0), False
    b.particles[:, 4] += np.random.default_rng(2).normal(0.0, 0.5, 300)
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(F0)


def test_the_same_bunch_with_the_reference_of_a_beam_with_a_stated_rate():
    """It is the rate that this beam has there anyway: from now on it is stated."""
    b, mine = _dc_beam(F0, n=300, seed=9), _bunch(seed=3).particles
    _run(_line(_d(50.0)), b)
    for rate in (None, UP):
        first = _dc_beam(F0, n=300, rate=rate)
        _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), first)
        b.particles[:], b.ref, b.continuous = mine, first.ref.copy(), False
        _run(_line(_d(50.0)), b)
        assert _pc(b) == _pc_at(UP) and b.stated_rate == (rate or 0.0)


def test_a_rate_that_was_written_for_a_bunch_is_stated_from_then_on():
    """Another one that is written later too, also that of the creation."""
    b = _dc_beam(F0, n=300)
    b.continuous, b.bunch_frequency = False, DOWN
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(DOWN)
    b.continuous, b.bunch_frequency = True, F0
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(F0)


def test_a_flagged_bunch_behind_a_gap_without_voltage_in_two_runs():
    """With the rate of the RF stated one of its periods is cut out, as in one."""
    front, back, runs = [_d(50.0), _buncher("gap", UP, volt=0.0), _d(50.0)], [_d(50.0), _buncher("gap", UP)], []
    for lines in ([front + back], [front, back]):
        b = _bunch()
        b.continuous = True
        b.state_rate(UP)
        for line in lines:
            _run(_line(*line), b, sc=False)
        runs.append(b.particles.copy())
        assert _pc(b) == _pc_at(UP) and b.particles[:, 4].std() == pytest.approx(_bunch().particles[:, 4].std(), rel=0.05)
    np.testing.assert_array_equal(*runs)


def test_the_lost_particles_do_not_make_a_beam_look_even():
    """They were lost in front of the RF that has made the bunch."""
    b = _dc_beam(F0, n=600)
    b.lost[60:] = True
    b.particles[:60, 4] *= 0.1
    assert len(_said(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)) == 1 and _pc(b) == _pc_at(F0)


def test_a_reference_by_hand_with_the_frequency_of_a_detuned_cavity():
    """It is half a MHz off the clock there, and nearer to no other place."""
    b, cavity = _dc_beam(F0, n=300), _buncher("gap", UP)
    start, cavity.frequency_offset = _keep(b), 0.5
    _run(_line(_d(50.0), cavity, _d(50.0)), b)
    there = _by_hand(b.ref, s=0.0)
    assert there.frequency == UP + 0.5 and _pc(b) == _pc_at(UP)
    _put_back(b, start, rate=False)
    _run(_line(_d(50.0), _buncher("gap", F0), _d(50.0)), b)
    b.particles[:], b.ref = _bunch(seed=3).particles, there
    assert not _said(_line(_d(100.0)), b) and _pc(b) == _pc_at(UP)


def test_the_way_back_of_a_flagged_bunch_behind_a_gap_without_voltage():
    """There it is one by its looks again, of its own period and not of the
    clock's: with the rate of the RF stated then, one of its periods is cut out."""
    b = _bunch()
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", UP, volt=0.0), _d(50.0)), b, sc=False)
    entrance, line = b.ref.copy(), _line(_d(50.0), _buncher("gap", UP))
    _run(line, b, sc=False)
    _back(line, b, entrance, allow_dc_crossing=True)
    assert b.continuous and _pc(b) == _pc_at(F0)
    b.state_rate(UP)
    _run(line, b, sc=False)
    assert _pc(b) == _pc_at(UP) and b.particles[:, 4].std() == pytest.approx(_bunch().particles[:, 4].std(), rel=0.05)


@pytest.mark.parametrize("rate", [None, UP, F0])
def test_the_rate_that_is_put_back_tells_which_bunch_it_is(rate):
    """At a place where the beam has been with bunches of two rates; without it
    there is a word.  (That of the creation tells nothing.)"""
    refs, b = _bunches_of_two_rates(), _dc_beam(F0, n=300, seed=9)
    _run(_line(_d(50.0)), b)
    for seed, f in ((3, UP), (4, F0)):
        b.particles[:], b.ref, b.continuous = _bunch(seed=seed).particles, refs[f].copy(), False
        _run(_line(_d(100.0)), b)
    b.particles[:], b.ref = _bunch(seed=5).particles, _by_hand(refs[UP])
    if rate:
        b.bunch_frequency = rate
    assert len(_said(_line(_d(100.0)), b)) == (rate != UP)
    assert rate != UP or _pc(b) == _pc_at(UP)


def test_a_bunch_that_is_flagged_again_where_it_was_flagged_before():
    """By its looks, as at the first time, and not what the last run has left:
    HELIX says so where the RF has another frequency."""
    b = _bunch()
    b.continuous = True
    _run(_line(_d(50.0)), b)
    kept = _keep(b)
    _run(_line(_d(50.0)), b)
    _put_back(b, kept)
    b.continuous = False
    _run(_line(Freq("CARD", F0)), b)
    b.continuous = True
    assert len(_said(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)) == 1 and _pc(b) == _pc_at(F0)


def test_two_particles_that_are_left_tell_the_place():
    """Two of those that are compared; the lost ones were taken out."""
    b = _dc_beam(F0, n=300)
    b.lost[:] = True
    b.lost[[0, 9, *range(100, 108)]] = False
    start = _keep(b)
    for f in (UP, F0):
        _put_back(b, start, rate=False)
        _run(_line(_d(50.0), _buncher("gap", f), Freq("CARD", F0), _d(50.0)), b)
        if f == UP:
            there = b.particles[~b.lost].copy()
    b.particles, b.lost, b.ref = there, np.zeros(len(there), bool), _ref(F0)
    assert not _said(_line(_d(100.0)), b) and _pc(b) == _pc_at(UP)


def test_an_old_number_for_a_bunch_that_was_flagged_states_nothing():
    """HELIX itself had given it, in an earlier run."""
    b = _dc_beam(F0, n=300)
    start = _keep(b)
    for f in (UP, 3 * F0):
        _put_back(b, start, rate=False)
        _run(_line(_d(50.0), _buncher("gap", f), _d(50.0)), b)
    b.continuous = True
    _run(_line(_d(50.0)), b)
    b.continuous, b.bunch_frequency = False, UP
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(3 * F0)


def test_a_bunch_with_the_reference_of_a_continuous_beam_needs_no_word():
    """That one was no bunch there which this one could be taken for."""
    first, b = _dc_beam(F0, n=300), _bunch()
    _run(_line(_d(50.0), Freq("CARD", UP), _d(50.0)), first)
    b.ref = first.ref.copy()
    assert not _said(_line(_d(50.0)), b) and _pc(b) == _pc_at(F0)


def test_a_rate_that_was_stated_for_another_beam_is_not_that_of_new_particles():
    """They come with a reference that is made by hand, so it is a guess that
    they are at that place."""
    first, b = _dc_beam(F0, n=300, rate=DOWN), _dc_beam(F0, n=300, seed=8)
    _run(_line(_d(50.0)), first)
    b.particles[:], b.ref = first.particles, first.ref.copy()
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(DOWN)
    b.particles[:], b.ref = _dc_beam(F0, n=300, seed=6).particles, _ref(F0)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_a_new_bunch_where_the_beam_was_created_needs_no_word():
    """Although it has been a bunch of another rate since, on the same clock."""
    first, b = _dc_beam(F0, n=300), _bunch()
    _run(_line(_d(50.0)), b)
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), first)
    b.particles[:], b.ref = first.particles, first.ref.copy()
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(UP)
    b.particles[:], b.ref, b.continuous = _bunch(seed=3).particles, _ref(F0), True
    assert not _said(_line(_d(50.0)), b) and _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("n, f", [(100, F0), (300, UP)])
def test_how_many_particles_tell_which_piece_they_are_behind_a_lens(n, f):
    """Half as long as those of there: the ends are free, so a hundred of them
    are what the beam was at that s."""
    b = _dc_beam(F0, n=n)
    _run(_line(_d(50.0), _buncher("gap", UP, volt=0.0), _d(50.0), _lens(UP), _d(50.0)), b)
    assert not b.continuous and _pc(b) == _pc_at(F0)
    b.particles[:, 4], b.ref = np.random.default_rng(4).uniform(-180.0, 180.0, n), _by_hand(b.ref)
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(f)


def test_a_continuous_beam_may_be_a_little_uneven():
    """7 % of a harmonic in its density, also where many particles show it."""
    b = _dc_beam(F0, n=20000)
    b.particles[:, 4] += np.degrees(0.14 * np.sin(np.radians(b.particles[:, 4])))
    assert 0.06 < abs(np.exp(1j * np.radians(b.particles[:, 4])).mean()) < 0.08
    assert not _said(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b) and _pc(b) == _pc_at(UP)


def test_the_place_where_the_beam_was_created_is_one_of_those_it_could_be():
    """No run has begun there; a new bunch with those numbers needs a word."""
    first, b = _dc_beam(F0, n=300), _dc_beam(F0, n=300, seed=8)
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), first)
    b.particles[:], b.ref, b.continuous = first.particles, first.ref.copy(), False
    _run(_line(_d(50.0)), b)
    b.particles[:], b.ref = _bunch(seed=3).particles, _ref(F0)
    assert len(_said(_line(_d(100.0)), b)) == 1


@pytest.mark.parametrize("n, words", [(7, 1), (8, 0)])
def test_how_many_particles_are_about_the_same_by_chance(n, words):
    b = _dc_beam(F0, n=n)
    start = _keep(b)
    for f in (UP, F0):
        _put_back(b, start, rate=False)
        _run(_line(_d(50.0), _buncher("gap", f), Freq("CARD", UP), _d(50.0)), b)
    b.particles[:, 4] += np.random.default_rng(2).normal(0.0, 0.5, n)
    b.ref = _by_hand(b.ref, s=0.0)
    assert len(_said(_line(_d(100.0)), b)) == words


def test_a_word_of_the_scripts_own_on_the_reference_is_no_note():
    """HELIX keeps its note under that name; of anything else it knows nothing."""
    b = _dc_beam(F0, n=300)
    b.ref.bunching = "strong"
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_a_new_beam_that_is_walked_back_to_in_front_of_the_buncher():
    """Its particles are those of a bunch behind it.  In front they fill one
    period of its own rate, at half the clock: flagged there it is that piece of
    the continuous beam, and RF of a higher frequency cuts one of its periods out."""
    one, line = _dc_beam(F0, n=600), _line(_d(50.0), _buncher("gap", UP))
    entrance = one.ref.copy()
    _run(line, one, sc=False)
    b = Beam(ref=_by_hand(one.ref, s=0.0), n_particles=600, current=CURRENT)
    b.particles[:] = one.particles
    _back(line, b, entrance)
    assert not b.continuous and _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(180.0, rel=0.02)
    b.continuous = True
    assert not _said(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b) and _pc(b) == _pc_at(3 * F0)


def test_an_energy_that_is_rounded_tells_the_place():
    """To 0.1 %: that of the other buncher is another one."""
    b, _, refs = _two_bunchers(phase=-60.0)
    energy = refs[UP].w_kin
    assert refs[F0].w_kin > 1.01 * energy
    b.particles[:], b.ref, b.continuous = _bunch(seed=3).particles, _by_hand(refs[UP], s=0.0, w_kin=1.0005 * energy), False
    assert not _said(_line(_d(100.0)), b) and _pc(b) == _pc_at(UP)


def test_the_particles_of_a_bunch_that_has_passed_a_card_only():
    """They were put in by hand in front of it, so they prove nothing behind it
    either: with the reference of another beam they have the rate of that one."""
    first, b, mine = _dc_beam(F0, n=300, rate=UP), _bunch(), _bunch(seed=3).particles
    _run(_line(_d(50.0)), first)
    b.particles[:] = mine
    _run(_line(Freq("CARD", F0)), b)
    np.testing.assert_array_equal(b.particles, mine)
    b.particles[:], b.ref, b.continuous = mine, first.ref.copy(), True
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_too_few_particles_with_the_first_reference_of_a_bunch():
    """They cannot tell; that the beam was created as a bunch does."""
    b = _bunch(n=20, deg=80.0)
    first = b.ref.copy()
    _run(_line(_d(50.0)), b)
    b.particles[:], b.ref, b.continuous = _bunch(n=20, deg=80.0, seed=3).particles, first, True
    assert len(_said(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)) == 1 and _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("energy", [1.0, 2.0])
def test_a_bunch_with_its_own_first_reference_again(energy):
    """Its particles were put in at another place too, with the reference of
    there: what was said of them then is no more true.  (2.0: no run has begun
    where it was created.)"""
    first, b, mine = _dc_beam(F0, n=300), _bunch(), _bunch(seed=3).particles
    own, b.ref = b.ref.copy(), _by_hand(b.ref, w_kin=energy * W0)
    _run(_line(_d(50.0)), b)
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), first)
    for particles, ref, f in ((first.particles, first.ref.copy(), UP), (mine, first.ref.copy(), UP), (mine, own, F0)):
        b.particles[:], b.ref = particles, ref
        assert not _said(_line(_d(50.0)), b) and _pc(b) == _pc_at(f)


@pytest.mark.parametrize("common", [[0], []], ids=["one", "none"])
def test_one_particle_in_common_does_not_make_them_the_same(common):
    """Of those that are compared: the others were lost.  By their times they
    could be those of any place."""
    b, _, refs = _two_bunchers()
    b.particles[:], b.ref = _bunch(seed=3).particles, _by_hand(refs[F0], s=0.0)
    b.lost[:] = True
    b.lost[[*common, *range(100, 108)]] = False
    assert len(_said(_line(_d(100.0)), b)) == 1


def test_a_particle_that_is_not_finite_gives_no_warning_of_numpys():
    b = _dc_beam(F0, n=300)
    b.particles[5, 4:6] = np.inf, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert bunching._one_period(b, F0, [F0]) == 0.0


def test_the_way_back_of_two_bunches_that_were_one_period():
    """The beam was tracked without its flag: behind the buncher it is two bunches
    of 325 MHz, and a new ``Beam`` with them has the rate of that clock.  In front
    they are one period of 162.5 MHz, with the charge of that where the caller
    says that the beam was continuous."""
    one, line = _dc_beam(F0, n=600), _line(_d(50.0), _buncher("gap", UP), _d(50.0))
    entrance, one.continuous = one.ref.copy(), False
    _run(_line(_d(50.0), _buncher("gap", UP)), one, sc=False)
    b = Beam(ref=_by_hand(one.ref, s=0.0), n_particles=600, current=CURRENT)
    b.particles[:] = one.particles
    _run(_line(_d(50.0)), b, sc=False)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) > 700.0
    _back(line, b, entrance, allow_dc_crossing=True)
    assert b.continuous and _pc(b) == _pc_at(F0) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


def test_a_continuous_beam_without_its_flag_that_is_walked_back_over_rf():
    """It was put in behind the buncher, and has the energies of that in front of
    it.  It is what it was: flagged there, RF cuts one of its periods out."""
    line = _line(_d(50.0), _buncher("gap", UP), _d(50.0))
    entrance, b = _ref(F0), _dc_beam(UP, n=600)
    b.continuous = False
    _back(line, b, entrance)
    assert _pc(b) == _pc_at(UP) and bunching._one_period(b, F0, [UP]) == 0.0
    b.continuous = True
    assert not _said(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b) and _pc(b) == _pc_at(3 * F0)


def test_a_new_bunch_where_a_flagged_one_was_a_bunch_by_its_looks():
    """It has no flag, and by its energy it is no more than a guess that it is at
    that place: RF of another frequency is no reason for a word."""
    b = _bunch()
    b.continuous = True
    _run(_line(_d(50.0), _lens(UP), _d(50.0)), b)
    assert not b.continuous and b.bunching.by_looks
    b.particles[:], b.ref = _bunch(seed=3).particles, _by_hand(b.ref, s=0.0, w_kin=2.0 * W0)
    assert not _said(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b) and _pc(b) == _pc_at(F0)


def test_an_unknown_bunch_is_not_the_piece_behind_a_lens():
    """The beam was there last; but no RF has made a bunch of it there."""
    b = _dc_beam(F0, n=300)
    start = _keep(b)
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), b)
    _put_back(b, start, rate=False)
    _run(_line(_d(50.0), _lens(F0), _d(50.0)), b)
    assert not b.continuous and _pc(b) == _pc_at(F0)
    b.particles[:], b.ref = _bunch(seed=3).particles, _by_hand(b.ref, s=0.0, w_kin=2.0 * W0)
    assert len(_said(_line(_d(100.0)), b)) == 1 and _pc(b) == _pc_at(UP)


def test_particles_in_single_precision_are_about_those_of_the_place():
    """As a file has kept them: a reference that is made by hand need not say of
    which buncher they are."""
    b, _, refs = _two_bunchers()
    b.particles, b.ref = b.particles.astype(np.float32), _by_hand(refs[F0], s=0.0)
    assert not _said(_line(_d(100.0)), b) and _pc(b) == _pc_at(F0)


def test_a_beam_without_its_flag_that_is_one_period_of_the_rate_of_its_creation():
    """On a slower clock, and with another rate written for it.  Flagged again,
    RF of the written rate makes one of its periods of it."""
    b = _dc_beam(3 * F0, n=300)
    b.particles[:, 4] /= 3.0
    b.ref, b.continuous, b.bunch_frequency = _ref(F0), False, DOWN
    _run(_line(_d(50.0)), b, sc=False)
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", DOWN)), b, sc=False)
    assert _pc(b) == _pc_at(DOWN) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


def test_the_way_back_of_a_beam_without_its_flag_that_was_continuous():
    """So the caller says: in front of the buncher it is the continuous beam, and
    no more a bunch by its flag."""
    line, b = _line(_d(50.0), _buncher("gap", UP), _d(50.0)), _dc_beam(UP, n=600)
    b.continuous = False
    _back(line, b, _ref(F0), allow_dc_crossing=True)
    assert b.continuous and _pc(b) == _pc_at(F0)
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(F0)


def test_a_bunch_of_weak_rf_that_a_script_has_changed_a_little():
    """It fills the period still; but RF has made a bunch of it, and a bunch it
    stays, with its charge, when it is flagged after another run."""
    b = _dc_beam(F0, n=600)
    b.particles[:, 5] = np.random.default_rng(1).normal(0.0, 1e-3, 600)
    _run(_line(_d(50.0), _buncher("gap", UP, volt=1e-6), _d(50.0)), b, sc=False)
    assert bunching._one_period(b, UP, [UP]) == UP
    b.particles[:, 4] += np.random.default_rng(2).normal(0.0, 0.5, 600)
    _run(_line(_d(50.0)), b, sc=False)
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", 3 * F0)), b, sc=False)
    assert _pc(b) == _pc_at(UP)


def test_a_bunch_of_weak_rf_that_is_walked_back_over_other_rf():
    """In front of that it fills the period still: no bunch by its flag only."""
    b = _dc_beam(F0, n=600)
    b.particles[:, 5] = np.random.default_rng(1).normal(0.0, 1e-3, 600)
    _run(_line(_d(50.0), _buncher("gap", UP, volt=1e-6, name="WEAK"), _d(50.0)), b, sc=False)
    entrance, line = b.ref.copy(), _line(_d(50.0), _buncher("gap", UP), _d(50.0))
    _run(line, b, sc=False)
    _back(line, b, entrance)
    assert bunching._one_period(b, UP, [UP]) == UP
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", 3 * F0)), b, sc=False)
    assert _pc(b) == _pc_at(UP)


def test_a_hook_that_sets_the_flag_again_with_a_new_reference():
    """In the first run of a continuous beam whose flag was taken away."""
    b = _dc_beam(F0, n=300)
    b.continuous = False

    def hook(element, i, beam):
        if i == 0:
            beam.ref, beam.continuous = _by_hand(beam.ref), True
    Simulation(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b, space_charge=_sc(), element_exit_hook=hook).run()
    assert _pc(b) == _pc_at(UP)


def test_new_particles_that_are_one_period_of_the_rate_of_the_creation():
    """On another clock, of a beam that RF of a third frequency has bunched; and
    without the flag in their first run."""
    b = _dc_beam(F0, n=600)
    _run(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b)
    b.particles[:], b.ref = _dc_beam(F0, n=600, seed=3).particles, _ref(UP)
    b.particles[:, 4] *= 2.0
    _run(_line(_d(50.0)), b)
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", UP)), b, sc=False)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


def test_a_flagged_bunch_that_is_put_on_another_clock_behind_a_gap_without_voltage():
    """With the same phases: it was one by its looks there, of one period of
    162.5 MHz at 325 MHz, and is one of two periods of the new clock now.  With
    the rate of the RF stated then, one of its periods is cut out."""
    b = _bunch()
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", UP, volt=0.0), _d(50.0)), b, sc=False)
    b.ref = _ref(3 * F0)
    b.state_rate(3 * F0)
    _run(_line(_buncher("gap", 3 * F0)), b, sc=False)
    assert _pc(b) == _pc_at(3 * F0) and b.particles[:, 4].std() == pytest.approx(_bunch().particles[:, 4].std(), rel=0.05)


def test_one_particle_that_was_moved_by_a_period_makes_no_folded_beam():
    """The others that were far out have been taken away.  So it is the bunch that
    RF has made, although it fills the period (weak RF)."""
    b, out = _dc_beam(F0, n=600), 18 * np.arange(10)             # (of those that are compared)
    b.particles[:, 5] = np.random.default_rng(1).normal(0.0, 1e-3, 600)
    _run(_line(_d(50.0), _buncher("gap", UP, volt=1e-6), _d(50.0)), b, sc=False)
    b.particles[out, 4] = 200.0 + 5.0 * np.arange(10)
    _run(_line(_d(50.0)), b, sc=False)
    b.particles[0, 4] -= 360.0
    b.lost[out[1:]], b.continuous = True, True
    assert bunching._one_period(b, UP, [UP]) == UP
    _run(_line(_d(50.0), _buncher("gap", 3 * F0)), b, sc=False)
    assert _pc(b) == _pc_at(UP)


def test_too_few_new_particles_without_the_flag_are_a_bunch():
    """Also where it is a guess at which place they are; and that they stay when
    they are flagged after a run."""
    b = _dc_beam(F0, n=20)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    b.particles[:], b.ref = _bunch(n=20, deg=80.0, seed=3).particles, _by_hand(b.ref, s=0.0, w_kin=2.0 * W0)
    _run(_line(_d(50.0)), b, sc=False)
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", 3 * F0)), b, sc=False)
    assert _pc(b) == _pc_at(UP)


def test_a_few_particles_in_a_new_beam_behind_a_detuned_cavity():
    """The rate of a new beam is the frequency of its reference particle, as up to
    1.26.4: that of the cavity."""
    first, cavity = _dc_beam(F0, n=300), _buncher("gap", UP)
    cavity.frequency_offset = 0.5
    _run(_line(_d(50.0), cavity), first)
    b = Beam(ref=_unknown(first.ref), n_particles=20, current=CURRENT)
    b.particles[:, 4], b.continuous = np.random.default_rng(3).uniform(-180.0, 180.0, 20), True
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(UP + 0.5)


def test_a_beam_that_goes_on_for_one_whose_flag_was_taken_away():
    """It was one period of 487.5 MHz, on the clock of 162.5 MHz: flagged in the
    new beam it is that piece again, and RF makes one of its own periods of it."""
    first, b = _dc_beam(3 * F0, n=300), _dc_beam(F0, n=300, seed=8)
    first.particles[:, 4] /= 3.0
    first.ref, first.continuous, first.bunch_frequency = _ref(F0), False, DOWN
    _run(_line(_d(50.0)), first, sc=False)
    b.particles[:], b.ref, b.continuous = first.particles, first.ref.copy(), False
    _run(_line(_d(50.0)), b, sc=False)
    b.continuous = True
    _run(_line(_d(50.0), _buncher("gap", UP)), b, sc=False)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


@pytest.mark.parametrize("rate, words", [(None, 1), (3 * F0, 0), (UP, 0), (F0, 0)])
def test_a_rate_that_is_written_for_a_new_bunch_needs_no_word(rate, words):
    """It could be the bunch of either buncher; the rate says what it is."""
    b, _, refs = _two_bunchers()
    b.particles[:], b.ref, b.continuous = _bunch(seed=3).particles, _by_hand(refs[F0], s=0.0, w_kin=2.0 * W0), False
    if rate:
        b.bunch_frequency = rate
    assert len(_said(_line(_d(100.0)), b)) == words and _pc(b) == _pc_at(rate or F0)


def test_a_hook_that_flags_a_few_changed_particles():
    """A bunch they stay: the run knows where they are."""
    b = _dc_beam(F0, n=20)

    def hook(element, i, beam):
        if i == 2:
            beam.continuous = True
            beam.particles[:, 4] += np.random.default_rng(2).normal(0.0, 5.0, 20)
    Simulation(_line(_d(50.0), _buncher("gap", UP), _d(50.0), _d(50.0), _buncher("gap", 3 * F0)), b, space_charge="off", element_exit_hook=hook).run()
    assert _pc(b) == _pc_at(UP)


def test_the_rate_of_the_new_clock_that_is_written_with_it_states_nothing():
    """The continuous beam has it there anyway: the next RF sets its own."""
    b = _dc_beam(F0, n=300)
    _run(_line(_d(50.0)), b)
    b.ref, b.bunch_frequency = _ref(UP), UP
    _run(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b)
    assert _pc(b) == _pc_at(3 * F0)


def test_a_stated_rate_that_is_taken_over_with_the_beam_is_that_of_there():
    """Also when the script writes it: put back to its own start, the new beam
    follows the RF."""
    first, b = _dc_beam(F0, n=300, rate=UP), _dc_beam(F0, n=300, seed=8)
    start = _keep(b)
    _run(_line(_d(50.0)), first)
    b.particles[:], b.ref, b.bunch_frequency = first.particles, first.ref.copy(), first.bunch_frequency
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(UP)
    _put_back(b, start, rate=False)
    _run(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b)
    assert _pc(b) == _pc_at(3 * F0)


def test_other_particles_in_a_copy_that_was_made_before_the_run():
    """With the reference of the end of the run: they are the bunch of there."""
    b = _dc_beam(F0, n=300)
    kept = copy.deepcopy(b)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    kept.particles[:], kept.ref, kept.continuous = _bunch(seed=3).particles, b.ref.copy(), False
    assert not _said(_line(_d(50.0)), kept) and _pc(kept) == _pc_at(UP)


def test_a_bunch_with_a_written_rate_in_another_beam():
    """Its reference knows the rate, also behind another run."""
    first, b = _bunch(), _dc_beam(F0, n=300)
    first.bunch_frequency = UP
    for one in (first, b):
        _run(_line(_d(50.0)), one)
    b.particles[:], b.ref, b.continuous = first.particles, first.ref.copy(), False
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_the_end_of_a_run_of_a_bunch_is_known_again():
    """By its particles, after the beam has been the bunch of a buncher; with a
    reference that is made by hand.  Also from where the bunch went on, at an s
    where that other one was."""
    first, b = _dc_beam(F0, n=300), _bunch()
    _run(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(100.0)), first)
    _run(_line(_d(50.0)), b)
    middle = b.particles.copy()
    _run(_line(_d(30.0)), b)
    end = b.particles.copy()
    for particles, s in ((end, 0.0), (middle, first.ref.s)):
        b.particles[:], b.ref = first.particles, first.ref.copy()
        _run(_line(_d(50.0)), b)
        assert _pc(b) == _pc_at(UP)
        b.particles[:], b.ref = particles, _by_hand(first.ref, s=s)
        assert not _said(_line(_d(50.0)), b) and _pc(b) == _pc_at(F0)


def test_too_few_flagged_particles_in_a_beam_that_was_created_as_a_bunch():
    """At another energy, so it is a guess where they are: a bunch as well."""
    b = _bunch(n=20, deg=80.0)
    _run(_line(_d(50.0)), b)
    b.particles[:], b.ref, b.continuous = _bunch(n=20, deg=80.0, seed=3).particles, _by_hand(b.ref, s=0.0, w_kin=2.0 * W0), True
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(F0)


def test_new_particles_of_the_same_period_on_another_clock():
    """Two periods of that: its RF cuts one out."""
    b = _dc_beam(F0, n=600)
    _run(_line(_d(50.0)), b)
    b.particles[:], b.ref = _dc_beam(F0, n=600, seed=3).particles, _ref(UP)
    b.particles[:, 4] *= 2.0
    _run(_line(_d(50.0), _buncher("gap", UP)), b, sc=False)
    assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


def test_a_rate_that_is_stated_before_the_first_run_in_a_copy():
    """The copy was made before; it goes on with a copy of the reference."""
    b = _dc_beam(F0, n=300)
    kept = copy.deepcopy(b)
    b.state_rate(UP)
    kept.ref = b.ref.copy()
    _run(_line(_d(50.0)), kept)
    assert _pc(kept) == _pc_at(UP)


def test_a_written_rate_half_a_percent_off_is_another_one():
    b = _dc_beam(F0, n=300)
    b.bunch_frequency = 1.005 * F0
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    assert _pc(b) == _pc_at(1.005 * F0)


@pytest.mark.parametrize("where", ["a guess", "flagged at a known place", "its creation"])
def test_a_hundred_even_particles_are_one_period(where):
    """Fewer than 200: only where the beam is known to have been a bunch in a run,
    and without the flag, they could be a long bunch."""
    b = _bunch(n=100) if where == "its creation" else _dc_beam(F0, n=100)
    own = b.ref.copy()
    _run(_line(_d(50.0), *([] if where == "its creation" else [_buncher("gap", UP)]), Freq("CARD", F0), _d(50.0)), b)
    b.particles[:] = _dc_beam(F0, n=100, seed=3).particles
    b.ref = {"a guess": _by_hand(b.ref, s=0.0, w_kin=2.0 * W0), "its creation": own}.get(where, b.ref.copy())
    b.continuous = where == "flagged at a known place"
    _run(_line(_d(50.0)), b)
    b.continuous = True
    assert not _said(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b) and _pc(b) == _pc_at(3 * F0)


def test_a_flagged_bunch_behind_a_lens_and_a_buncher_in_another_run():
    """The lens takes the flag away; that only its looks have told is kept."""
    b = _bunch()
    b.continuous = True
    _run(_line(_d(50.0), _lens(F0), _d(50.0)), b)
    assert not b.continuous
    assert len(_said(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)) == 1 and _pc(b) == _pc_at(F0)


def test_a_beam_that_is_lost_as_a_whole():
    b = _dc_beam(F0, n=300)
    _run(_line(_d(50.0)), b)
    b.lost[:], b.continuous = True, False
    for _ in range(2):
        _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
        b.particles[:, 4] += 1.0
        b.continuous = True


def test_sixty_particles_tell_six_tenths_of_a_period_from_a_whole_one():
    b = _dc_beam(F0, n=60)
    b.particles[:, 4] *= 0.6
    assert bunching._one_period(b, F0, [F0]) == 0.0


def test_the_way_back_of_a_bunch_after_another_one_that_was_flagged():
    """What the looks of that one had told is not true of this one, which was
    tracked as a bunch: flagged there, it needs no word."""
    b, line = _bunch(), _line(_d(50.0), _buncher("gap", UP), _d(50.0))
    own, b.continuous = b.ref.copy(), True
    _run(_line(_d(50.0)), b)
    b.particles[:], b.ref, b.continuous = _bunch(seed=3).particles, own.copy(), False
    _run(line, b, sc=False)
    _back(line, b, own, allow_dc_crossing=True)
    assert b.continuous
    assert not _said(line, b) and _pc(b) == _pc_at(F0)


def test_particles_that_a_hook_has_changed_prove_what_they_are():
    """RF has bunched them in this run; also with the s of another place where the
    beam was the bunch of another buncher."""
    b = _dc_beam(F0, n=300)
    start = _keep(b)
    _run(_line(_d(50.0), _buncher("gap", F0), _d(70.0)), b)
    there = b.ref.copy()
    _put_back(b, start, rate=False)

    def hook(element, i, beam):
        if i == 3:
            beam.particles[:, 4] += np.random.default_rng(2).normal(0.0, 0.5, 300)
            beam.continuous = True
    Simulation(_line(_d(50.0), _buncher("gap", UP), Freq("CARD", F0), _d(50.0)), b, space_charge="off", element_exit_hook=hook).run()
    b.ref, b.continuous = _by_hand(there), False
    _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(UP)


def test_a_place_is_told_by_the_clock_and_not_by_a_detuned_cavity():
    """In whose degrees the phases are."""
    b, cavity = _dc_beam(F0, n=300), _off("gap", F0)
    cavity.frequency_offset = 0.5                                # MHz
    _run(_line(_d(50.0), cavity, _d(50.0)), b)
    assert b.ref.frequency == F0 + 0.5 and bunching.here(b).clock == F0


@pytest.mark.parametrize("when", ["before the first run", "in front of the first element", "behind it", "at the end"])
@pytest.mark.parametrize("how", ["stated", "in its settings", "written after a run"])
@pytest.mark.parametrize("made", ["with it", "without it"])
def test_a_copy_of_the_reference_knows_a_stated_rate(made, how, when):
    """A new beam that is made with it, or gets it afterwards, has that rate too."""
    if how == "in its settings":
        b = create_beam(BeamConfig(species="proton", energy=W0, frequency=F0, current=CURRENT, n_particles=300, distribution="gaussian", continuous=True,
                                   bunch_frequency_MHz=DOWN), seed=3)
    else:
        b = _dc_beam(F0, n=300, rate=DOWN if how == "stated" else None)
    lat, kept, where = _line(_d(50.0), _buncher("gap", UP), _d(60.0)), [_keep(b)], 0
    if how == "written after a run":
        _run(_line(_d(50.0)), b)
        b.bunch_frequency = DOWN
        if when == "before the first run":
            _run(_line(_d(50.0)), b)                             # (it is stated when the next run begins)
        kept = [_keep(b)]

    def keep(element, i, beam):
        if i == 0:
            kept.append(_keep(beam))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge=_sc(), element_entry_hook=keep if "front" in when else None, element_exit_hook=keep if "behind" in when else None).run()
    if when == "at the end":
        kept, where = [_keep(b)], 3
    elif when == "behind it":
        where = 1
    p, ref, flag, _ = kept[-1]
    new = Beam(ref=ref.copy() if made == "with it" else _ref(F0), n_particles=300, current=CURRENT)
    new.particles[:], new.continuous = p, flag
    if made != "with it":
        new.ref = ref.copy()
    _run(_line(*(lat.elements[where:] or [_d(60.0)])), new)
    assert _pc(new) == _pc_at(DOWN)
    if where < 3:
        np.testing.assert_array_equal(new.particles, b.particles)


# ------------------------------------------ the number is that of the particles
@pytest.mark.parametrize("current", [CURRENT, 0.0], ids=["space charge", "no current"])
def test_the_rate_is_that_of_the_particles_at_every_place(current):
    """Up to the first RF the beam is one period of its rate long, wherever it is
    and whatever the clock is; on the way back too."""
    front = [_d(20.0), Freq("CARD", UP), _d(20.0), _buncher("gap", F0, volt=0.0, name="NONE"), _d(20.0), Freq("CARD", F0 / 4), _d(20.0),
             _off("gap", UP), _d(20.0), _lens(F0), _d(20.0), Freq("CARD", 3 * F0), _d(20.0)]
    lat, n, rates, clocks = _line(*front, _buncher("gap", UP), _d(60.0)), len(front), [], []
    b = _dc_beam(F0, n=400, current=current)
    b.particles[:, 1:4:2], b.particles[:2, 4] = 0.0, [-180.0, 180.0]

    def look(beam):
        clocks.append(beam.ref._clock or beam.ref.frequency)
        rates.append(beam.bunch_frequency)
        assert np.ptp(beam.particles[:, 4]) / 360.0 * rates[-1] / clocks[-1] == pytest.approx(1.0, abs=5e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = _sc() if current else "off"
        Simulation(lat, b, space_charge=sc, element_exit_hook=lambda e, i, beam: i < n and look(beam)).run()
        assert b.bunch_frequency == UP and rates == [F0] + [UP] * 4 + [DOWN] * 8 and len(set(clocks)) == 4
        for i in reversed(range(n)):
            one = copy.deepcopy(b)
            Simulation(lat, one, space_charge=sc).run_backtrack(entrance_ref=_ref(F0), start=i + 1, allow_dc_crossing=True)
            look(one)
    assert rates[n:] == rates[:n][::-1] and clocks[n:] == clocks[:n][::-1]


@pytest.mark.parametrize("who", ["the beam", "a new one with a copy of its reference", "a new one"])
@pytest.mark.parametrize("how", ["ref.frequency", "and the phases", "switch_clock", "and the rate", "and the phases and the rate", "and the phases, the rate put back", "and the rate put back"])
def test_the_clock_is_changed_by_hand_between_two_lines(how, who):
    """As a FREQ card does it, or with the phases scaled along: the first is
    another piece of the beam, with another charge, up to the RF; there it is
    one period of that, as behind the card."""
    line = [_d(50.0), _buncher("gap", UP), _d(60.0)]
    want, b = _dc_beam(F0, n=300), _dc_beam(F0, n=300)
    for one in (want, b):
        _run(_line(_d(50.0)), one)
    _run(_line(Freq("CARD", UP), *line), want)
    rate = b.bunch_frequency
    if who != "the beam":
        old, b = b, Beam(ref=b.ref.copy() if "copy" in who else _unknown(b.ref), n_particles=300, current=CURRENT)
        b.particles[:], b.continuous = old.particles, True
    if how == "switch_clock":
        b.particles[:, 4] *= b.ref.switch_clock(UP)
    else:
        b.ref.frequency = UP
        if "phases" in how:
            b.particles[:, 4] *= 2.0
    if "rate" in how:
        b.bunch_frequency = rate if "put back" in how else UP
    _run(_line(*line), b)
    assert _pc(b) == _pc_at(UP)
    scaled = "phases" in how or how == "switch_clock"
    np.testing.assert_allclose(b.particles[:, 4].std(), want.particles[:, 4].std(), rtol=0.02 if scaled else 1e-12)
    np.testing.assert_allclose(b.particles[:, 0].std(), want.particles[:, 0].std(), rtol=1e-3 if scaled else 1e-12)


def _set_clock(b):
    b.ref.frequency, b.ref.phi_s = UP, 2 * b.ref.phi_s


_BY_HAND = {"ref.frequency": _set_clock, "switch_clock": lambda b: b.ref.switch_clock(UP),
            "a new reference": lambda b: setattr(b, "ref", ReferenceParticle(species=PROTON, w_kin=b.ref.w_kin, frequency=UP, phi_s=2 * b.ref.phi_s, s=b.ref.s)),
            "and the phases": lambda b: b.particles.__setitem__((slice(None), 4), b.particles[:, 4] * b.ref.switch_clock(UP))}


@pytest.mark.parametrize("where", ["at the exit of the drift", "at the entry of the drift", "at the entry of the RF"])
@pytest.mark.parametrize("how", _BY_HAND)
@pytest.mark.parametrize("rf", ["gap", "field map", "RFQ cell"])
def test_the_clock_is_changed_in_a_hook(rf, how, where):
    """In front of the first RF, or in its own entry: as a FREQ card there does it."""
    def line(*card):
        first = [_d(50.0), *card] if "exit" in where else [*card, _d(50.0)] if "drift" in where else [_d(50.0), *card]
        return _line(*first, _rfq_cell() if rf == "RFQ cell" else _buncher(rf, UP), _d(60.0, name="END"))

    def hook(element, i, beam):
        if i == ("entry of the RF" in where):
            _BY_HAND[how](beam)
    want, b = _dc_beam(F0, n=1000), _dc_beam(F0, n=1000)
    _run(line(Freq("CARD", UP)), want)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(line(), b, space_charge=_sc(), **{f"element_{'exit' if 'exit' in where else 'entry'}_hook": hook}).run()
    assert _pc(b) == _pc(want) == _pc_at(UP) and b.bunch_train_frequency == want.bunch_train_frequency == UP
    if how == "and the phases":                                  # (another piece of the beam, two periods of the clock long, up to the RF)
        np.testing.assert_allclose(b.particles[:, [0, 4, 5]].std(axis=0), want.particles[:, [0, 4, 5]].std(axis=0), rtol=2e-2)
    else:
        np.testing.assert_allclose(b.particles, want.particles, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("f", [F0, UP])
@pytest.mark.parametrize("on", [True, False], ids=["switched off", "switched on"])
def test_a_cavity_that_a_hook_switches_in_its_own_entry(on, f):
    """What it does to the beam is what it is then."""
    ran = []
    for by_hook in (True, False):
        cavity, b = _buncher("gap", f) if on == by_hook else _off("gap", f), _dc_beam(F0, n=300)

        def switch(element, i, beam, cavity=cavity):
            if element is cavity:
                cavity.voltage_rel = -1.0 if on else 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Simulation(_line(_d(50.0), cavity, _d(60.0)), b, space_charge=_sc(), element_entry_hook=switch if by_hook else None).run()
        ran.append(b)
    np.testing.assert_array_equal(ran[0].particles, ran[1].particles)
    assert _pc(ran[0]) == _pc(ran[1]) == _pc_at(F0 if on else f)


@pytest.mark.parametrize("back", ["the same beam", "the same beam, by hand", "a new beam"])
@pytest.mark.parametrize("card", [True, False], ids=["card", "no card"])
def test_what_a_hook_in_front_of_the_first_rf_sees(card, back):
    """The flag is off there already, as up to 1.26.4, and the beam is a piece of
    the continuous one still, with the charge of that.  Put back there later it
    goes on as the one that went through."""
    front, behind = [_d(50.0), *([Freq("CARD", UP)] if card else [])], [_buncher("gap", UP), _d(60.0)]
    b, kept = _dc_beam(F0, n=300), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(*front, *behind), b, space_charge=_sc(), element_entry_hook=lambda e, i, beam: i == len(front) and kept.append(_keep(beam))).run()
    p, ref, flag, rate = kept[0]
    assert not flag and rate == (UP if card else F0) and np.ptp(p[:, 4]) == pytest.approx(360.0, rel=0.02)
    want = b.particles.copy()
    if back == "a new beam":
        b = Beam(ref=ref.copy(), n_particles=300, current=CURRENT)
        b.particles[:] = p
    else:
        _put_back(b, (p, _unknown(ref) if "hand" in back else ref, flag), rate=False)
    b.bunch_train, b.bunch_train_frequency = True, rate          # (the train begins behind the buncher in the whole line)
    _run(_line(*behind), b)
    assert _pc(b) == _pc_at(UP)
    np.testing.assert_array_equal(b.particles, want)


def test_the_neighbours_go_along_in_the_continuous_part():
    """From the second run on, and on a walk back through that part: one piece of
    the beam away."""
    line = [_d(20.0), Freq("CARD", UP), _d(20.0), _off("gap", UP), _d(20.0), Freq("DOWN", DOWN), _d(20.0), _buncher("gap", DOWN), _d(60.0)]
    lat, b, seen = _line(*line), _dc_beam(F0, n=300), []
    start = _keep(b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(2):
            _put_back(b, start, rate=False)
            seen.append([])
            Simulation(lat, b, space_charge=_sc(), element_exit_hook=lambda e, i, beam: seen[-1].append((beam.bunch_train, beam.bunch_frequency, beam.bunch_train_frequency))).run()
        assert [train for train, *_ in seen[0]] == [False] * 4 + [True] * 5              # (as in 1.26.4: behind a cavity that is off, too)
        assert seen[1] == [(True, f, f) for f in (F0, UP, UP, UP, UP, UP, UP, DOWN, DOWN)] and seen[0][4:] == seen[1][4:]
        def walk(first, last):
            for i in reversed(range(first, last + 1)):
                Simulation(lat, b, space_charge=_sc()).run_backtrack(entrance_ref=start[1].copy(), start=i, end=i, allow_dc_crossing=i > 2)
                seen[2].append((b.bunch_train, b.bunch_frequency, b.bunch_train_frequency))
        seen.append([])
        walk(4, 8)
        assert seen[2] == seen[1][7:2:-1]
        walk(0, 3)
        assert seen[2][5:] == [(False, f, 0.0) for f in (UP, UP, F0, F0)]          # (it is continuous again: as in 1.26.4)
        Simulation(_line(*line[:3]), b, space_charge=_sc()).run()
        b.bunch_train, b.bunch_train_frequency, seen[2] = True, UP, []
        walk(0, 2)
        assert b.continuous and seen[2] == [(True, UP, UP), (True, F0, F0), (True, F0, F0)]


# --------------------------------------------- a bunch that is flagged continuous
@pytest.mark.parametrize("how", ["never", "between two runs", "in an entry hook", "in an exit hook"])
@pytest.mark.parametrize("clock", [F0, UP, 2 * UP])
@pytest.mark.parametrize("made", ["created as a bunch", "bunched by RF"])
def test_a_bunch_that_is_flagged_continuous_keeps_its_charge(made, clock, how):
    """In a transfer line behind a FREQ card, where the bunch has grown as long
    as the distance to the next: the space charge of a continuous beam there, up
    to the next cavity.  It is no other bunch then; its neighbours are where they were."""
    b = _bunch() if made == "created as a bunch" else _dc_beam(F0, n=300)
    _run(_line(_d(50.0), *([_buncher("gap", F0)] if made == "bunched by RF" else []), _d(50.0), Freq("CARD", clock), _d(50.0)), b)
    k, far, energy = clock / F0, _line(_d(5000.0)), np.random.default_rng(8).uniform(-1.0, 1.0, 300)
    one = _bunch(n=1)
    one.particles[:], one.ref = [0.0, 0.0, 0.0, 0.0, 0.0, 1e-3], b.ref.copy()
    _run(far, one, sc=False)
    b.particles[:, 4], b.particles[:, 5] = 0.0, 1e-3 * 180.0 * k / abs(one.particles[0, 4]) * energy
    _run(far, b, sc=False)
    long = np.ptp(b.particles[:, 4])
    assert long == pytest.approx(360.0 * k, rel=0.05) and bunching._one_period(b, clock, [F0]) == F0     # (it looks like a continuous beam)

    def flag(element, i, beam):
        beam.continuous |= i == 0
    b.continuous = how == "between two runs"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(_d(50.0, name="T1"), _d(50.0, name="T2"), _buncher("gap", clock), _d(50.0)), b, space_charge=_sc(),
                   **{f"element_{kind}_hook": flag for kind in ("entry", "exit") if kind in how}).run()
    assert not b.continuous and _pc(b) == _pc_at(F0) and b.bunch_frequency == F0
    assert np.ptp(b.particles[:, 4]) == pytest.approx(long, rel=0.1)                    # (nothing was cut out of it)
    assert b.bunch_train_frequency == (F0 if b.bunch_train else 0.0) and b.bunch_train == (made != "created as a bunch" or how != "never")


@pytest.mark.parametrize("how", ["between two runs", "in an entry hook", "in an exit hook"])
@pytest.mark.parametrize("clock", [UP, 2 * UP])
@pytest.mark.parametrize("made", ["created as a bunch", "bunched by RF"])
def test_a_beam_that_is_folded_into_one_period_and_flagged(made, clock, how):
    """All the bunches of the train together, in one period of the clock: that is
    what the particles are then."""
    b = _bunch() if made == "created as a bunch" else _dc_beam(F0, n=300)
    _run(_line(_d(50.0), *([_buncher("gap", F0)] if made == "bunched by RF" else []), _d(50.0), Freq("CARD", clock), _d(50.0)), b)
    k = clock / F0
    b.particles[:, 4] = np.random.default_rng(8).uniform(-180.0 * k, 180.0 * k, 300)
    b.particles[:, 5] = 0.0

    def fold(element=None, i=0, beam=b):
        if i == 0 and not beam.continuous:
            beam.particles[:, 4] = (beam.particles[:, 4] + 180.0) % 360.0 - 180.0
            beam.continuous = True
    if how == "between two runs":
        fold()
    rates = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(_d(50.0, name="T1"), _d(50.0, name="T2"), _buncher("gap", clock), _d(50.0)), b, space_charge=_sc(),
                   element_entry_hook=fold if "entry" in how else None,
                   element_exit_hook=lambda e, i, beam: (fold(e, i, beam) if "exit" in how else None, i and rates.append(beam.bunch_frequency))).run()
    assert rates == [clock] * 3 and _pc(b) == _pc_at(clock) and b.bunch_train_frequency == clock
    assert np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.02)


@pytest.mark.parametrize("deg", [60.0, 90.0, 120.0])
@pytest.mark.parametrize("clock", [UP, 4 * F0])
@pytest.mark.parametrize("how", ["the others marked lost", "the others taken out", "marked in a hook"])
@pytest.mark.parametrize("made", ["created as a bunch", "bunched by RF"])
def test_a_long_bunch_is_cut_to_one_period_of_the_clock_and_flagged(made, how, clock, deg):
    """``deg``: its rms length, at the clock.  What is left has not grown denser by that."""
    n = 1000                                                     # (fewer do not tell that they do not fill it evenly)
    b = _bunch(n=n) if made == "created as a bunch" else _dc_beam(F0, n=n)
    _run(_line(_d(50.0), *([_buncher("gap", F0)] if made == "bunched by RF" else []), _d(50.0), Freq("CARD", clock), _d(50.0)), b)
    b.particles[:, 4], b.particles[:, 5] = np.random.default_rng(8).normal(0.0, deg, n), 0.0

    def cut(element=None, i=0, beam=b):
        out = abs(beam.particles[:, 4]) > 180.0
        if i:
            return
        if "taken out" in how:
            beam.current *= 1.0 - out.mean()
            beam.particles, beam.lost = beam.particles[~out], np.zeros(n - out.sum(), dtype=bool)
        else:
            beam.lost[out] = True
        beam.continuous = True
    if "hook" not in how:
        cut()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(_d(50.0), _d(50.0), _buncher("gap", clock), _d(50.0)), b, space_charge=_sc(), element_exit_hook=cut if "hook" in how else None).run()
    assert b.bunch_frequency == F0 and macro_charge_for(b) * n * 1e12 == _pc_at(F0)


@pytest.mark.parametrize("made", ["created as a bunch", "bunched by RF"])
def test_a_card_in_front_of_a_bunch_that_is_flagged_continuous(made):
    """It is a bunch: as long in time behind the card as in front of it, with its
    charge, and its neighbours where they were; so also on the way back."""
    b = _bunch() if made == "created as a bunch" else _dc_beam(F0, n=300)
    _run(_line(_d(50.0), *([_buncher("gap", F0)] if made == "bunched by RF" else []), _d(50.0)), b)
    b.particles[:, 1:4:2], b.particles[:, 5] = 0.0, 0.0
    never = copy.deepcopy(b)
    b.continuous, entrance, phases, train = True, b.ref.copy(), b.particles[:, 4].copy(), b.bunch_train
    lat, seen = _line(_d(50.0), Freq("CARD", UP), _d(50.0), Freq("CARD", 3 * F0), _d(50.0)), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Simulation(lat, b, space_charge=_sc(), element_exit_hook=lambda e, i, beam: seen.append((beam.continuous, beam.bunch_frequency, beam.bunch_train_frequency)))
        sim.run()
        assert seen == [(True, F0, F0 * train)] * 5 and _pc(b) == _pc_at(F0)
        np.testing.assert_allclose(b.particles[:, 4], 3.0 * phases, atol=0.06)
        for start, end, k in ((3, 4, 2.0), (1, 2, 1.0), (0, 0, 1.0)):
            sim.run_backtrack(entrance_ref=entrance.copy(), start=start, end=end)
            assert b.continuous and b.bunch_frequency == F0 and b.bunch_train_frequency == F0 * train
            np.testing.assert_allclose(b.particles[:, 4], k * phases, atol=0.04)
    np.testing.assert_allclose(b.particles[:, 4], phases, atol=1e-6)
    for one in (never, b):
        _run(lat, one, sc=False)
    np.testing.assert_allclose(b.particles[:, 4], never.particles[:, 4], rtol=1e-6)


@pytest.mark.parametrize("deg", [40.0, 104.0, None], ids=["short", "as long as the period", "it fills the period"])
@pytest.mark.parametrize("ref", ["a copy", "by hand"])
def test_a_bunch_is_put_back_to_its_start_and_flagged(ref, deg):
    """It is that bunch there, whatever it has been in between: RF of another
    frequency cuts nothing out of it.  But particles that fill the period evenly
    are a continuous beam."""
    lat, b = _line(_d(50.0), _buncher("gap", UP), _d(60.0)), _bunch(n=3000, deg=deg or 1.0)
    if deg is None:
        b.particles[:, 4] = np.random.default_rng(9).uniform(-180.0, 180.0, 3000)
    start, ran = _keep(b), {True: [], False: []}
    for flag in (False, True, True, False, False, True):
        _put_back(b, (start[0], start[1] if ref == "a copy" else _unknown(start[1]), flag), rate=False)
        b.bunch_train, b.bunch_train_frequency = False, 0.0
        _run(lat, b)
        assert _pc(b) == _pc_at(UP if flag and deg is None else F0)
        ran[flag].append(b.particles.copy())
    for runs in ran.values():
        for p in runs[1:]:
            np.testing.assert_array_equal(p, runs[0])


@pytest.mark.parametrize("known", ["by its reference", "by s"])
def test_a_flagged_bunch_that_was_changed_is_known_by_its_place(known):
    """Kicked, or spread by a model of the script; it is about as long as one
    period of the clock then."""
    b = _dc_beam(F0, n=300)
    _run(_line(_d(50.0), _buncher("gap", F0), _d(50.0), Freq("CARD", 3 * F0), _d(50.0)), b)
    p, s = b.particles.copy(), b.ref.s
    p[:, 4] = np.random.default_rng(8).normal(0.0, 100.0, 300)
    _run(_line(_d(50.0)), b)
    b.particles[:], b.continuous = p, True
    if known == "by s":
        b.ref = _unknown(b.ref)
        b.ref.s = s
    _run(_line(_d(50.0), _buncher("gap", 3 * F0), _d(50.0)), b)
    assert _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("allow", [True, False])
def test_the_way_back_of_a_bunch_that_was_flagged_continuous(allow):
    """Through the cavity that ended this: it is that bunch all the way, with its
    charge; a continuous beam in front of the cavity only if the caller says so."""
    b, lat = _bunch(), _line(_d(50.0), _buncher("gap", UP), _d(60.0))
    _run(_line(_d(20.0)), b)
    b.continuous, entrance, before = True, b.ref.copy(), b.particles.copy()
    _run(lat, b)
    assert _pc(b) == _pc_at(F0) and np.ptp(b.particles[:, 4]) > 1.9 * np.ptp(before[:, 4])
    _back(lat, b, entrance, sc=True, allow_dc_crossing=allow)
    assert b.continuous == allow and _pc(b) == _pc_at(F0)
    np.testing.assert_allclose(b.particles[:, 4], before[:, 4], atol=0.5)


def test_the_word_of_the_caller_counts_for_a_beam_that_is_not_known():
    """An exit beam of a file, with the reference of the run, or a new one: a
    bunch by its looks, and the caller says that it was continuous up to the RF."""
    lat = _line(_d(50.0), Freq("CARD", UP), _buncher("gap", UP), _d(60.0))
    b = _dc_beam(F0, n=300)
    before = b.particles.copy()
    _run(lat, b)
    for known in (True, False):
        one = Beam(ref=b.ref.copy() if known else _unknown(b.ref), n_particles=300, current=CURRENT)
        one.particles[:] = b.particles
        _back(lat, one, _ref(F0), sc=True, allow_dc_crossing=True)
        assert one.continuous and _pc(one) == _pc_at(F0)
        np.testing.assert_allclose(one.particles[:, 4], before[:, 4], atol=0.5)


@pytest.mark.parametrize("how", ["by a hook", "by its flag", "in a new beam"])
def test_behind_a_lens_the_beam_is_kept_continuous(how):
    """The lens bunches nothing: it is the same piece of the beam, and behind the
    card one period of the new clock."""
    front, behind = [_d(50.0), _lens(F0)], [_d(50.0), Freq("CARD", UP), _d(20.0), _buncher("gap", UP), _d(60.0)]
    b, rates = _dc_beam(F0, n=300), []

    def hook(element, i, beam):
        beam.continuous |= how == "by a hook" and i == 1
        rates.append(beam.bunch_frequency)

    def run(elements):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Simulation(_line(*elements), b, space_charge=_sc(), element_exit_hook=hook).run()
    if how == "by a hook":
        run(front + behind)
    else:
        run(front)
        if how == "in a new beam":
            old, b = b, Beam(ref=b.ref.copy(), n_particles=300, current=CURRENT)
            b.particles[:] = old.particles
        b.continuous = True
        run(behind)
    assert rates == [F0] * 3 + [UP] * 4 and _pc(b) == _pc_at(UP)
    assert np.ptp(b.particles[:, 4]) < 380.0


# ------------------------------------------------------- one beam, several stories
def test_one_beam_is_a_bunch_first_and_a_continuous_beam_later():
    """And then at the exit of the first run again."""
    lat = _line(_d(50.0), _buncher("gap", UP), _d(60.0))
    b = _bunch()
    _run(lat, b)
    first, runs = _keep(b), []
    for turn in range(3):
        dc = _dc_beam(F0, n=300, seed=turn)
        b.particles[:], b.ref, b.continuous = dc.particles, _ref(F0), True
        _run(lat, b)
        assert _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) < 380.0
        _put_back(b, first, rate=turn == 1)
        b.bunch_train, b.bunch_train_frequency = False, 0.0
        _run(_line(_d(60.0)), b)
        assert _pc(b) == _pc_at(F0) and b.bunching.first_rf == BEFORE
        runs.append(b.particles.copy())
    np.testing.assert_array_equal(runs[1], runs[0])
    np.testing.assert_array_equal(runs[2], runs[0])


@pytest.mark.parametrize("ref", ["a copy", "by hand", "left there"])
@pytest.mark.parametrize("who", ["the beam", "another one", "another one, made with the reference"])
@pytest.mark.parametrize("n", [300, 20])
def test_the_same_particles_as_a_bunch_and_as_a_continuous_beam(n, who, ref):
    """To compare the two, in any order, with one object: each time as with a new
    one.  Flagged by a hook on the way to the first RF it is the continuous beam
    too.  (Few particles cannot show that they fill the period: then the beam has
    to know that this is the start of a continuous one.)"""
    lat, first, hooked = _line(_d(50.0), _buncher("gap", UP), _d(60.0)), _dc_beam(F0, n=n), False
    start = _keep(first)
    elsewhere = ReferenceParticle(species=PROTON, w_kin=5.0, frequency=F0)
    b = first if who == "the beam" else Beam(ref=elsewhere if who == "another one" else start[1].copy(), n_particles=n, current=CURRENT)

    def flag(element, i, beam):
        beam.continuous |= hooked and i == 0
    runs = ["a bunch", "continuous", "flagged in a hook", "continuous", "a bunch", "a bunch", "continuous", "continuous"]
    if n < 32:
        runs = ["continuous", *(what for what in runs if "hook" not in what)]
    for what in runs:
        new = Beam(ref=_ref(F0), n_particles=n, current=CURRENT)
        if ref == "left there" and b.tracked:
            b.ref.switch_clock(F0)
            b.ref.phi_s, b.ref.s = 0.0, 0.0
        else:
            b.ref = _ref(F0) if ref == "by hand" else start[1].copy()
        b.bunch_train, b.bunch_train_frequency, hooked = False, 0.0, "hook" in what
        for one in (b, new):
            one.particles[:], one.lost[:], one.continuous = start[0], False, what == "continuous"
            Simulation(lat, one, space_charge=_sc(), element_entry_hook=flag).run()
        assert (_pc(b), _pc(new)) == (_pc_at(F0 if what == "a bunch" else UP),) * 2, what
        np.testing.assert_array_equal(b.particles, new.particles, err_msg=what)


@pytest.mark.parametrize("off", [True, False], ids=["a cavity that is off", "a buncher"])
def test_the_neighbours_of_a_stated_rate_do_not_stay(off):
    """A beam that has taken over another one, with a stated rate and with
    neighbours at another one, goes to its own start again: there they are one
    period of the beam away."""
    first = _dc_beam(F0, n=300, rate=F0)
    _run(_line(_d(50.0), _buncher("gap", DOWN), _d(50.0)), first)
    assert first.bunch_train_frequency == DOWN and first.bunch_frequency == F0
    b, new = _dc_beam(F0, n=300), _dc_beam(F0, n=300)
    start = _keep(b)
    b.particles[:], b.ref, b.continuous = first.particles, first.ref.copy(), False
    b.bunch_train, b.bunch_train_frequency = True, DOWN
    _run(_line(_d(50.0)), b)
    assert b.bunch_train_frequency == DOWN and b.stated_rate == F0
    _put_back(b, start, rate=False)
    new.bunch_train, new.bunch_train_frequency = True, F0
    for one in (b, new):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _run(_line(_d(50.0), _off("gap", UP) if off else _buncher("gap", F0), _d(60.0)), one)
        assert one.bunch_train_frequency == F0 and _pc(one) == _pc_at(F0) and not one.stated_rate
    np.testing.assert_array_equal(b.particles, new.particles)


def test_the_bunch_of_another_machine_in_the_same_beam():
    """After a run as a continuous beam, with particles and a reference of its
    own: the rate that the script writes for it is its rate, also where that is
    the number the beam was created with."""
    b = _dc_beam(F0, n=300)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(60.0)), b)
    b.particles[:] = _bunch(seed=2).particles
    b.ref, b.continuous, b.bunch_frequency = ReferenceParticle(species=PROTON, w_kin=2.1, frequency=UP), False, F0
    _run(_line(_d(100.0)), b)
    assert _pc(b) == _pc_at(F0)


def test_two_beams_with_one_reference_particle():
    """Set back by hand between the runs."""
    ref = _ref(F0)
    beams = []
    for seed in (5, 6):
        b = Beam(ref=ref, n_particles=300, current=CURRENT)
        b.particles[:], b.continuous = _dc_beam(F0, n=300, seed=seed).particles, True
        beams.append(b)
    for b, seed in zip(beams, (5, 6), strict=True):
        ref.frequency, ref.w_kin, ref.phi_s, ref.s = F0, W0, 0.0, 0.0
        new = _dc_beam(F0, n=300, seed=seed)
        for one in (b, new):
            _run(_line(_d(50.0), _buncher("gap", UP), _d(60.0)), one)
            assert _pc(one) == _pc_at(UP)
        np.testing.assert_array_equal(b.particles, new.particles)


def test_a_new_bunch_with_the_reference_of_a_continuous_beam_says_nothing():
    """Its particles are its own, its reference is the end of the LEBT: a bunch
    at the clock of there.  Nothing to ask about."""
    for front in ([_d(50.0)], [_d(50.0), Freq("CARD", UP)]):
        dc = _dc_beam(F0, n=300)
        _run(_line(*front), dc)
        b = Beam(ref=dc.ref.copy(), n_particles=300, current=CURRENT)
        b.particles[:] = _bunch(deg=20.0).particles
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            Simulation(_line(_buncher("gap", UP), _d(60.0)), b, space_charge=_sc()).run()
        assert not [w for w in said if "reference particle" in str(w.message)]
        assert _pc(b) == _pc_at(dc.ref.frequency)


@pytest.mark.parametrize("how", ["with a copy", "by hand", "in a new beam"])
@pytest.mark.parametrize("n", [1, 2, 5, 40])
@pytest.mark.parametrize("phases", ["at random", "evenly spaced", "all 0"])
def test_a_beam_of_few_particles(phases, n, how):
    """From which nobody can tell how long it is; put back to the start of a line
    in two parts, by hand too, or handed over in between."""
    def make():
        b = _dc_beam(F0, n=n)
        b.particles[:, 4] = {"at random": b.particles[:, 4], "evenly spaced": np.linspace(-180.0, 180.0, n), "all 0": 0.0}[phases]
        return b
    for first in (_buncher("gap", UP, volt=0.0, name="NONE"), _lens(F0), _d(20.0)):
        lines = _line(_d(50.0), first, _d(50.0)), _line(_d(20.0), _buncher("gap", UP), _d(100.0))
        new, want = make(), []
        for lat in lines:
            _run(lat, new)
            want.append((new.particles.copy(), new.bunch_frequency))
        b = make()
        start = _keep(b)
        for turn in range(3):
            if turn:
                _put_back(b, (start[0], start[1] if how == "with a copy" else _unknown(start[1]), True), rate=False)
                b.bunch_train = False
            for k, lat in enumerate(lines):
                if how == "in a new beam" and k:
                    old, b = b, Beam(ref=b.ref.copy(), n_particles=n, current=CURRENT)
                    b.particles[:], b.continuous = old.particles, old.continuous
                _run(lat, b)
                assert b.bunch_frequency == want[k][1]
                np.testing.assert_array_equal(b.particles, want[k][0])


# ---------------------------------------- the first run is one as a bunch
def _as_a_new_one(b, start, lat, what=""):
    """``b``, put to ``start`` by the caller, is a continuous beam there: as a new one."""
    new = Beam(ref=_by_hand(start[1]), n_particles=len(start[0]), current=CURRENT)
    new.particles[:], new.continuous = start[0], True
    assert not _said(lat, b), what
    _said(lat, new)
    assert _pc(b) == _pc(new) == _pc_at(new.bunching.rate) and b.bunching == dataclasses.replace(new.bunching, told=b.bunching.told), what
    np.testing.assert_array_equal(b.particles, new.particles, err_msg=str(what))
    np.testing.assert_array_equal(b.lost, new.lost, err_msg=str(what))


@pytest.mark.parametrize("ref", ["a copy", "by hand"])
@pytest.mark.parametrize("deg", [0.0, 2.0, 6.0, 12.0])
@pytest.mark.parametrize("f", [UP, DOWN])
def test_a_continuous_beam_that_is_longer_than_a_period(f, deg, ref):
    """By its energy spread, behind an LEBT: a run as a bunch, then one as the
    continuous beam that it is, from the same start."""
    b, lat = _dc_beam(F0, n=1000), _line(_d(50.0), _buncher("gap", f), _d(60.0))
    b.particles[:, 4] += np.random.default_rng(6).normal(0.0, deg, 1000)
    start = _keep(b)
    assert (np.ptp(start[0][:, 4]) > 360.0) == (deg > 0.0)
    for _ in range(2):
        b.particles[:], b.ref, b.continuous = start[0], start[1].copy() if ref == "a copy" else _by_hand(start[1]), False
        _run(lat, b, sc=False)
        assert _pc(b) == _pc_at(F0)
        b.particles[:], b.ref, b.continuous = start[0], start[1].copy() if ref == "a copy" else _by_hand(start[1]), True
        _as_a_new_one(b, start, lat, deg)


@pytest.mark.parametrize("f", [F0, UP, DOWN])
@pytest.mark.parametrize("radius", [500.0, 6.0, 4.0])
@pytest.mark.parametrize("where", ["this one", "a worker process"])
def test_particles_lost_in_front_of_the_first_rf_tell_nothing(where, radius, f):
    """They stay in the array as they were at the start, but the exit is not the
    start."""
    def lat(rf):
        return _line(Drift("LEBT", length=150.0, aperture=radius), _buncher("gap", rf), _d(50.0))
    b = _dc_beam(F0, n=1000)
    b.particles[:, [1, 3]] = 0.0                                 # (at an angle Δφ changes a little on the way)
    start = _keep(b)
    first = b if where == "this one" else pickle.loads(pickle.dumps(b))
    first.continuous = where != "this one"                       # (as a bunch, and its exit flagged for a transfer line)
    _run(lat(F0), first, sc=False)
    assert (0.02 < first.lost.mean() < 0.8) == (radius < 100.0) and (first.particles[first.lost, 4] == start[0][first.lost, 4]).all()
    b.particles, b.ref, b.lost, b.continuous = first.particles.copy(), first.ref.copy(), first.lost.copy(), where == "this one"
    _run(_line(_d(100.0)), b, sc=False)
    b.particles, b.ref, b.lost, b.continuous = start[0].copy(), start[1].copy(), np.zeros(1000, dtype=bool), True
    _as_a_new_one(b, start, lat(f), radius)


@pytest.mark.parametrize("ref", ["left there", "a copy", "by hand", "by hand, s 0", "with s 0"])
@pytest.mark.parametrize("clock", [F0, UP, 4 * F0])
@pytest.mark.parametrize("particles", ["as they were", "others"])
def test_a_bunch_with_a_new_reference_particle(particles, clock, ref):
    """Section by section, a beam that was created as a bunch: behind a FREQ card
    it is flagged continuous for a transfer line, with a reference of its own.
    It is the bunch that it was created as, with the charge of that."""
    b = _bunch(deg=20.0)
    _run(_line(_d(50.0), _buncher("gap", F0), _d(50.0), Freq("F", clock), _d(20.0)), b)
    if ref in ("a copy", "by hand", "by hand, s 0"):
        b.ref = b.ref.copy() if ref == "a copy" else _by_hand(b.ref) if ref == "by hand" else _by_hand(b.ref, s=0.0)
    elif ref == "with s 0":
        b.ref.s = 0.0
    if particles == "others":
        b.particles[:] = _bunch(deg=20.0, seed=8).particles
    b.continuous = True
    assert not _said(_line(_d(300.0)), b) and _pc(b) == _pc_at(F0)
    b.continuous = False
    assert not _said(_line(_buncher("gap", clock, name="NEXT"), _d(50.0)), b) and _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("ref", ["a copy", "by hand", "by hand, s 0"])
@pytest.mark.parametrize("f", [UP, DOWN, 4 * F0])
@pytest.mark.parametrize("order", [(False, True), (True, False)], ids=["as a bunch first", "continuous first"])
def test_the_exits_of_the_two_runs_are_known_later(order, f, ref):
    """The same start as a bunch and as a continuous beam, and then both exits
    tracked on, with a reference made from numbers in a file, too."""
    b, exits = _dc_beam(F0), {}
    start = _keep(b)
    for flag in order:
        b.particles[:], b.ref, b.continuous = start[0], start[1].copy(), flag
        _run(_line(_d(80.0), _buncher("gap", f), _d(150.0)), b)
        exits[flag] = _keep(b)
    for flag in (False, True, False):
        p, r, _, rate = exits[flag]
        b.particles[:], b.continuous = p, False
        b.ref = r.copy() if ref == "a copy" else _by_hand(r) if ref == "by hand" else _by_hand(r, s=0.0)
        assert not _said(_line(_d(100.0)), b) and b.bunch_frequency == rate == (f if flag else F0)


@pytest.mark.parametrize("who", ["the beam", "another one", "another one, made with the reference"])
@pytest.mark.parametrize("flag", [False, True])
def test_a_place_that_a_hook_has_kept_of_a_bunch(flag, who):
    """In a run of the continuous beam as a bunch; and that is what it is there,
    also flagged, and in another beam that has been bunched by RF."""
    b, kept, lat = _dc_beam(F0), [], _line(_d(50.0), _buncher("gap", UP), _d(60.0), _d(40.0, name="LAST"))
    start = _keep(b)

    def hook(element, i, beam):
        if i == 2:
            kept.append(_keep(beam))
    b.continuous = False
    _said(lat, b)
    b.particles[:], b.ref = start[0], start[1].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge="off", element_exit_hook=hook).run()
    if who != "the beam":
        b = Beam(ref=kept[0][1].copy() if "made" in who else _ref(F0), n_particles=len(start[0]), current=CURRENT)
    b.particles[:], b.ref, b.continuous = start[0], start[1].copy(), True
    _said(lat, b)
    assert _pc(b) == _pc_at(UP)
    b.particles[:], b.ref, b.continuous = kept[0][0], kept[0][1].copy(), flag
    assert not _said(_line(_d(40.0), _buncher("gap", 4 * F0, name="NEXT"), _d(40.0)), b) and _pc(b) == _pc_at(F0)


# ------------------------------------ flagged continuous: what the beam is then
@pytest.mark.parametrize("who", ["flagged before its first run", "flagged later", "a new beam with a copy", "a new beam, by hand",
                                 "a new beam that gets a copy", "a new beam, and its rate", "a new beam, and its rate is stated"])
@pytest.mark.parametrize("card", [True, False], ids=["a card", "no card"])
@pytest.mark.parametrize("f", [4 * F0, UP, DOWN])
def test_a_bunch_that_is_flagged_is_the_bunch_that_it_is(f, card, who):
    """Also before HELIX has seen it in a run, and where the exit of a linac goes
    on in a beam of its own: RF of another frequency cuts nothing out of it, and
    a FREQ card leaves it as long as it is.  Where only its looks have told that
    it is a bunch, HELIX says so at that RF."""
    lat = _line(_d(50.0), *([Freq("CARD", f)] if card else []), _d(50.0), _buncher("gap", f), _d(20.0))
    plain = _bunch(deg=15.0)
    if who != "flagged before its first run":
        _run(_line(_d(50.0)), plain)
    b, ref = copy.deepcopy(plain), plain.ref
    if "a new beam" in who:
        b = Beam(ref=_by_hand(ref) if "copy" not in who or "gets" in who else ref.copy(), n_particles=300, current=CURRENT)
        b.particles[:] = plain.particles
        if "gets" in who:
            b.ref = ref.copy()
        if who.endswith("its rate"):
            b.bunch_frequency = plain.bunch_frequency
        elif "stated" in who:
            b.state_rate(plain.bunch_frequency)
    b.continuous = True
    asked = _said(lat, b)
    assert len(asked) == (who in ("flagged before its first run", "a new beam, by hand", "a new beam, and its rate"))
    assert all(f"for one bunch of 162.5 MHz, with the charge of that, not of {f:g} MHz" in one for one in asked)
    _said(lat, plain)
    assert _pc(b) == _pc(plain) == _pc_at(F0)
    np.testing.assert_allclose(b.particles, plain.particles, atol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _run(_line(_d(50.0)), b)
    assert _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("what", ["at the same frequency", "its rate is stated", "behind a lens", "in the next run", "an RFQ"])
def test_a_flagged_beam_that_does_not_fill_a_period(what):
    """Its charge stays that of the frequency it was created with, as up to
    1.26.4; HELIX says so if the RF has another one: once, and how to say what it is."""
    f = F0 if what == "at the same frequency" else UP
    rf = [Freq("CARD", f), _rfq_cell()] if what == "an RFQ" else [_buncher("gap", f)]
    lat = _line(_d(50.0), *([_lens(F0), _d(20.0)] if "lens" in what else []), *rf, _d(20.0), _buncher("NEXT", f), _d(20.0))
    b = _bunch(deg=15.0)
    if "stated" in what:
        b.state_rate(UP)
    b.continuous = True
    asked = _said(lat, b)
    assert len(asked) == (f != F0 and "stated" not in what) and _pc(b) == _pc_at(UP if "stated" in what else F0)
    assert all("flagged continuous" in one and "bunch_frequency_MHz" in one for one in asked)
    if what == "in the next run":
        assert not _said(_line(_d(50.0), _buncher("gap", 4 * F0), _d(20.0)), b)


def _goes_on(how, lebt, rf, b):
    """The LEBT and the RF, put together in the way that ``how`` says: the beam behind them, and what HELIX has said."""
    if how in ("at once", "a hook sets the clock", "a hook sets the clock at the RF"):
        def hook(element, i, beam):
            if i == {"a hook sets the clock": 1, "a hook sets the clock at the RF": len(lebt)}.get(how):
                beam.ref.switch_clock(UP)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            Simulation(_line(*lebt, *rf), b, space_charge="off", element_entry_hook=hook).run()
        return b, [str(w.message) for w in said if "they are taken for" in str(w.message)]
    if how == "the second time":
        start = _keep(b)
        said = _said(_line(*lebt, *rf), b)
        _put_back(b, start, rate=False)
        assert len(_said(_line(*lebt, *rf), b)) == len(said)
        _put_back(b, start, rate=False)
    said = _said(_line(*lebt), b)
    if how == "a deep copy goes on":
        b = copy.deepcopy(b)
    elif how == "a pickled one goes on":
        b = pickle.loads(pickle.dumps(b))
    elif how == "put back with a new reference":
        b.ref = _by_hand(b.ref)
    elif "another beam" in how:
        old, b = b, Beam(ref=b.ref.copy() if "made" in how else _ref(F0), n_particles=b.n_particles, current=CURRENT)
        b.particles[:], b.ref, b.continuous = old.particles, old.ref.copy(), old.continuous
    elif "flag" in how:
        b.continuous = False
        said += _said(_line(_d(1e-9)), b) if "again" in how else []
        b.continuous = "again" in how
    return b, said + _said(_line(*rf), b)


GOES_ON = ["at once", "in two runs", "the second time", "a deep copy goes on", "a pickled one goes on", "put back with a new reference",
           "another beam goes on", "another beam goes on, made with the reference", "a hook sets the clock", "a hook sets the clock at the RF",
           "the flag is taken away", "the flag is taken away, and set again"]


@pytest.mark.parametrize("stated", [0.0, F0, UP, DOWN], ids=lambda f: f"{f:g} MHz stated" if f else "nothing stated")
@pytest.mark.parametrize("lens", [False, True], ids=["", "behind a lens"])
@pytest.mark.parametrize("card", [True, False], ids=["a card", "no card"])
@pytest.mark.parametrize("how", GOES_ON)
def test_what_the_looks_of_a_beam_have_told_goes_along(how, card, lens, stated):
    """It is flagged continuous, and does not fill its period.  However the LEBT
    and the RF are put together, HELIX says once at the RF that it takes it for a
    bunch; not if the script has said what it is: a bunch, by taking the flag
    away, or by the rate.  Stated as that of the RF, that makes it the continuous
    beam that the flag says: one period of the RF."""
    b = _bunch(n=400, deg=15.0)
    long = np.ptp(b.particles[:, 4])
    if stated:
        b.state_rate(stated)
    b.continuous = True
    hook = "hook" in how
    lebt = [_d(50.0), _d(10.0), *([_lens(F0), _d(20.0)] if lens else [])]
    b, said = _goes_on(how, lebt, [*([Freq("CARD", UP)] if card and not hook else []), _buncher("gap", UP, volt=1e-9), _d(1.0)], b)
    a_bunch = "flag" in how and not lens                     # (behind a lens the flag is off anyway)
    assert len(said) == (not stated and not a_bunch) and _pc(b) == _pc_at(stated or F0)
    as_it_is = hook or stated == UP and not a_bunch          # (the hook has left the phases as they were at the other clock)
    assert np.ptp(b.particles[:, 4]) == pytest.approx(long * (1.0 if as_it_is else 2.0), rel=0.02)
    assert not _said(_line(_d(10.0), _buncher("gap", 4 * F0), _d(20.0)), b)


@pytest.mark.parametrize("phases", ["even", "all 0"])
@pytest.mark.parametrize("f", [F0, UP])
def test_a_continuous_beam_from_a_file(f, phases, tmp_path):
    """A project with ``continuous``: also a file without phases, which cannot
    tell what it is."""
    first, path = _dc_beam(F0, n=500), str(tmp_path / "dc.dst")
    if phases == "all 0":
        first.particles[:, 4] = 0.0
    write_dst(path, first.particles, current_mA=CURRENT, frequency_MHz=F0, mass_MeV=PROTON.mass, w_kin_ref=W0)
    for stated in (0.0, UP):
        b = create_beam(BeamConfig(source="file", distribution_file=path, energy=W0, frequency=F0, current=CURRENT, continuous=True,
                                   bunch_frequency_MHz=stated))
        assert b.continuous
        assert not _said(_line(_d(50.0), _buncher("gap", f), _d(20.0)), b)
        assert _pc(b) == _pc_at(stated or f)


@pytest.mark.parametrize("card", [True, False], ids=["a card", "no card"])
@pytest.mark.parametrize("where", ["at the exit", "in front of the RF", "half-way"])
@pytest.mark.parametrize("who", ["the beam", "the beam, by hand", "another one", "another one, by hand"])
def test_a_transfer_line_as_a_bunch_and_then_as_a_continuous_beam(who, where, card):
    """The flag is off up to there, for the 3-D space charge: no RF has made a
    bunch of the beam, so flagged again it is the continuous beam, also at a place
    that a hook has kept; and its free ends have grown."""
    lebt, rf = [_d(1500.0), _d(100.0, name="HALF")], [*([Freq("CARD", UP)] if card else []), _buncher("gap", UP), _d(50.0)]
    b, kept, lines = _dc_beam(F0, n=1000), [], {"at the exit": (lebt, rf), "in front of the RF": (lebt + rf, rf[-2:]), "half-way": (lebt + rf, lebt[1:] + rf)}

    def hook(element, i, beam):
        if element.name == {"in front of the RF": "BUNCHER", "half-way": "HALF"}.get(where):
            kept.append(_keep(beam))
    b.continuous = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(*lines[where][0]), b, space_charge=_sc(), element_entry_hook=hook).run()
    p, ref, *_ = kept[0] if kept else _keep(b)
    assert np.ptp(p[:, 4]) * F0 / ref._clock > 380.0
    if who.startswith("another"):
        b = Beam(ref=_ref(F0) if "by hand" in who else ref.copy(), n_particles=1000, current=CURRENT)
    b.particles[:], b.ref, b.continuous = p, _by_hand(ref) if "by hand" in who else ref.copy(), True
    b.bunch_train = False
    assert not _said(_line(*lines[where][1]), b)
    assert _pc(b) == _pc_at(UP) and 380.0 < np.ptp(b.particles[:, 4]) < 450.0 and b.bunch_train_frequency == UP


@pytest.mark.parametrize("volt", [0.0, 0.0005, 0.02])
@pytest.mark.parametrize("n", [20, 1000])
def test_a_buncher_that_is_passed_as_a_bunch(n, volt):
    """Right behind it the particles are still spread evenly, but they are a
    bunch from there on, also flagged; behind one that is off they are not."""
    b = _dc_beam(F0, n=n)
    b.particles[:, 5] = np.random.default_rng(4).normal(0.0, 1e-3, n)
    _run(_line(_d(20.0)), b)                                     # (a continuous beam, as HELIX knows)
    b.continuous = False
    _run(_line(_d(20.0), _buncher("gap", F0, volt=volt), _d(1.0)), b)
    b.continuous = True
    _run(_line(_d(20.0), _buncher("gap", UP), _d(20.0)), b)
    assert _pc(b) == _pc_at(F0 if volt else UP)


@pytest.mark.parametrize("n", [40, 1000])
@pytest.mark.parametrize("first", ["continuous", "as a bunch"])
@pytest.mark.parametrize("deg, flag", [(30.0, False), (104.0, False), (104.0, True)])
def test_other_particles_behind_the_rf_that_has_bunched_the_beam(n, deg, flag, first):
    """An even piece of 162.5 MHz, a third or all of its period long.  Without the
    flag they are a bunch of that RF, and few of them stay it when a hook sets the
    flag; many are a continuous beam then, and so are both with the flag at once."""
    b, seen, rate = _dc_beam(F0, n=n), [], UP if first == "continuous" else F0
    b.continuous = first == "continuous"
    _run(_line(_d(50.0), _buncher("gap", UP), _d(60.0), Freq("BACK", F0), _d(10.0)), b)
    assert _pc(b) == _pc_at(rate) and b.ref._clock == F0
    b.particles[:, 4], b.continuous = np.linspace(-1.0, 1.0, n) * deg * np.sqrt(3.0), flag

    def hook(element, i, beam):
        beam.continuous |= i == 0
        seen.append((_pc(beam), beam.unbunched, (beam.bunching or bunching._a_bunch(beam)).first_rf))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(_d(10.0), _d(10.0)), b, space_charge="off", element_exit_hook=hook).run()
    even = deg > 100.0 and (flag or n > 200)
    assert seen[-1][0] == _pc_at(F0 if even else rate) and (seen[-1][2] is None) == even


@pytest.mark.parametrize("who", ["the beam", "a new one"])
def test_a_piece_of_a_faster_rate_is_handed_over_at_a_slower_clock(who):
    """One period of 487.5 MHz is a third of one of the clock then: it is no short
    bunch, but one by its flag only."""
    b, rate = _dc_beam(3.0 * F0, n=1000), 3.0 * F0
    b.continuous = False
    _run(_line(_d(20.0), Freq("CARD", F0), _d(10.0)), b)
    assert np.ptp(b.particles[:, 4]) < 121.0 and _pc(b) == _pc_at(rate)
    if who == "a new one":                                   # (a new bunch has the rate that it was created with)
        old, b, rate = b, Beam(ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0), 1000, CURRENT), F0
        b.particles[:], b.ref = old.particles, old.ref.copy()
    _run(_line(_d(10.0)), b)
    assert _pc(b) == _pc_at(rate)
    b.continuous = True
    _run(_line(_d(10.0)), b)
    assert _pc(b) == _pc_at(3.0 * F0) and b.bunching.first_rf is None
    _run(_line(_buncher("gap", UP), _d(10.0)), b)
    assert _pc(b) == _pc_at(UP)


@pytest.mark.parametrize("said", [False, True])
@pytest.mark.parametrize("who", ["the beam", "a new one"])
def test_a_walk_back_in_front_of_the_rf_that_a_bunch_has_passed(who, said):
    """There it is what it was: the continuous beam, if it is flagged again, or if
    the caller of the walk has said that it was one there."""
    b, lat = _dc_beam(F0, n=1000), _line(_d(50.0), _buncher("gap", UP), _d(60.0))
    b.continuous, entrance, rate = False, b.ref.copy(), F0
    _run(lat, b)
    assert _pc(b) == _pc_at(F0)
    if who == "a new one":                                   # (a new bunch has the rate of its clock)
        old, b, rate = b, Beam(ref=b.ref.copy(), n_particles=1000, current=CURRENT), UP
        b.particles[:] = old.particles
    assert _pc(b) == _pc_at(rate)
    _back(lat, b, entrance, sc=True, allow_dc_crossing=said)
    assert b.continuous == said and _pc(b) == _pc_at(F0 if said else rate) and (not said or b.bunching.first_rf is None)
    b.continuous = True
    _run(lat, b)
    assert _pc(b) == _pc_at(UP) and b.bunching.first_rf == (60.0, "BUNCHER")


@pytest.mark.parametrize("flag", [False, True])
def test_a_walk_back_that_undoes_no_rf_tells_nothing_new(flag):
    """Right behind a weak buncher the particles still fill the period evenly: a
    bunch it is all the same."""
    b, behind = _dc_beam(F0, n=1000), _line(_d(10.0))
    b.continuous = False
    _run(_line(_d(20.0), _buncher("gap", F0, volt=1e-5), _d(1.0)), b)
    entrance = b.ref.copy()
    _run(behind, b)
    _back(behind, b, entrance)
    b.continuous = flag
    _run(_line(_d(20.0), _buncher("gap", UP), _d(20.0)), b)
    assert _pc(b) == _pc_at(F0)


def _profile(what, n=4000):
    """Phases [periods] and energies of a beam, from an even sequence."""
    u, v = (np.arange(n) + 0.5) / n - 0.5, np.random.default_rng(3).normal(0.0, 1.0, n)
    w = np.sin(2.0 * np.pi * u)
    return {"even": (u, v), "even, no spread": (u, 0.0 * v), "with the spread of an LEBT": (u + 0.2 * v, v),
            "free ends": (1.05 * u, u / (0.27 - u**2)), "drifted ends": (u, u), "weak RF": (u, w + v),
            "a bunch": (0.2 * v, v), "short of a period": (0.8 * u, v), "a gap in it": (np.where(abs(u) < 0.1, 0.3, u), v),
            "two bunches": (np.round(2.0 * u + 0.5) / 2.0 - 0.25 + 0.05 * v, v), "eight bunches": (np.round(8.0 * u + 0.5) / 8.0 + 0.01 * v, v),
            "RF": (u, w), "RF and a spread": (u, 3.0 * w + v), "RF at any phase": (u, np.cos(2.0 * np.pi * u + 1.0)),
            "a harmonic": (u, np.sin(12.0 * np.pi * u)), "all at once": (0.0 * u, v)}[what]


@pytest.mark.parametrize("what, even", [
    ("even", True), ("even, no spread", True), ("with the spread of an LEBT", True), ("free ends", True), ("drifted ends", True), ("weak RF", True),
    ("a bunch", False), ("short of a period", False), ("a gap in it", False), ("two bunches", False), ("eight bunches", False), ("RF", False),
    ("RF and a spread", False), ("RF at any phase", False), ("a harmonic", False), ("all at once", True)])
def test_new_particles_tell_whether_they_are_a_continuous_beam(what, even):
    """Flagged, they are one if they fill the period evenly, and no RF has
    modulated their energies; else the bunch that they would be without the flag.
    Without phases they tell nothing, and the flag counts."""
    (phi, w), b = _profile(what), Beam(ref=_ref(F0), n_particles=4000, current=CURRENT)
    b.particles[:, 4], b.particles[:, 5], b.continuous = 360.0 * phi, 1e-6 * w, True
    _run(_line(_d(1.0), _buncher("gap", UP), _d(1.0)), b, sc=False)
    assert _pc(b) == _pc_at(UP if even else F0)
    assert np.ptp(b.particles[:, 4]) == pytest.approx(360.0 * np.ptp(phi) * (1.0 if even else 2.0), rel=1e-3, abs=1e-3)


@pytest.mark.parametrize("f, long, period", [
    (F0, 1.0, F0), (UP, 1.0, UP), (UP, 1.4, UP), (UP, 2.0, F0), (4 * F0, 4.0, F0), (4 * F0, 2.0, 0.0), (DOWN, 0.5, F0), (DOWN, 1.0, DOWN)])
def test_of_which_frequency_new_particles_are_one_period(f, long, period):
    """``long``: in periods of the clock ``f``; the beam has the rate 162.5 MHz."""
    b = Beam(ref=_ref(f), n_particles=1000, current=CURRENT)
    b.particles[:, 4] = 360.0 * long * ((np.arange(1000) + 0.5) / 1000 - 0.5)
    if long == 1.4:
        b.particles[:, 4] = 360.0 * ((np.arange(1000) + 0.5) / 1000 - 0.5 + 0.03 * np.random.default_rng(3).normal(0.0, 1.0, 1000))
    assert bunching._one_period(b, f, [F0]) == period


@pytest.mark.parametrize("what", ["parabolic", "cut at two sigma"])
@pytest.mark.parametrize("long", [1.0, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0])
def test_a_bunch_that_is_about_as_long_as_the_period_of_a_faster_clock(what, long):
    """Many particles tell; it has the charge of its own rate."""
    n, r = 50000, np.random.default_rng(8)
    u = r.normal(0.0, 0.25, 2 * n) if what != "parabolic" else r.beta(2.0, 2.0, n) - 0.5
    b = Beam(ref=_ref(4 * F0), n_particles=n, current=CURRENT)
    b.particles[:, 4] = 360.0 * long * u[abs(u) < 0.5][:n]
    assert bunching._one_period(b, 4 * F0, [F0]) == 0.0


@pytest.mark.parametrize("small, times", [(1, 500), (4, 100), (8, 125), (40, 25), (100, 10), (100, 100), (400, 20), (1000, 10), (1000, 50)])
def test_a_continuous_beam_from_a_small_file_that_is_repeated(small, times):
    """Its phases count, not how often each is there: from one that is evenly
    spread, no number of copies makes a bunch.  Too few cannot tell, and the flag
    counts."""
    b = Beam(ref=_ref(F0), n_particles=small * times, current=CURRENT)
    for seed in range(100 if small * times < 9000 else 20):
        r = np.random.default_rng(seed)
        phi = r.uniform(-180.0, 180.0, small) if small > 8 else -180.0 + 360.0 / small * np.arange(small)
        b.particles[:, 4], b.particles[:, 5] = np.tile(phi, times), np.tile(r.normal(0.0, 1e-3, small), times)
        assert bunching._one_period(b, F0, [F0]) == (F0 if small > 8 else None), seed
    for flag, stated in ((True, 0.0), (True, UP), (False, 0.0)):
        one = Beam(ref=_ref(F0), n_particles=small * times, current=CURRENT)
        one.particles[:], one.continuous = b.particles, flag
        if stated:
            one.state_rate(stated)
        assert not _said(_line(_d(20.0), Freq("CARD", UP), _buncher("gap", UP, volt=1e-9), _d(1.0)), one)
        assert _pc(one) == _pc_at(UP if flag else F0)
        assert np.ptp(one.particles[:, 4]) == pytest.approx(np.ptp(phi) * (1.0 if flag else 2.0), rel=0.02, abs=0.5)


@pytest.mark.parametrize("n, slices, deg, even", [
    (1000, 10, 20.0, 0.0), (1000, 20, 60.0, 0.0), (1000, 40, 60.0, 0.0), (20, 20, 40.0, 0.0), (10, 10, 20.0, 0.0),        # (too short, how few they are)
    (1000, 8, 180.0, None), (20, 20, 180.0, None), (6, 6, 1.0, None), (1000, 10, 180.0, F0), (1000, 40, 180.0, F0)])
def test_few_different_phases(n, slices, deg, even):
    """Slices of a bunch, or few particles: they can still tell that they are far
    from filling the period."""
    b = Beam(ref=_ref(F0), n_particles=n, current=CURRENT)
    b.particles[:, 4] = np.linspace(-deg, deg, slices, endpoint=deg < 180.0)[np.arange(n) % slices]
    b.continuous = True
    assert bunching._one_period(b, F0, [F0]) == even
    asked = _said(_line(_d(1.0), _buncher("gap", UP, volt=1e-9), _d(1.0)), b)
    assert len(asked) == (even == 0.0) and _pc(b) == _pc_at(F0 if even == 0.0 else UP)


def test_an_even_beam_gets_particles_that_are_not():
    """Tracked without its flag so far: flagged now, they are a bunch by their
    looks, and HELIX says so."""
    b, lat = _dc_beam(F0, n=500), _line(_d(50.0), _buncher("gap", UP), _d(20.0))
    b.continuous = False
    _run(_line(_d(20.0)), b)
    assert b._by_flag == F0
    b.particles[:, 4], b.continuous = np.random.default_rng(3).normal(0.0, 20.0, 500), True
    assert len(_said(lat, b)) == 1 and _pc(b) == _pc_at(F0)


@pytest.mark.parametrize("stated", [0.0, UP, DOWN])
@pytest.mark.parametrize("made", ["flagged", "flagged, some lost", "created as a bunch"])
def test_a_walk_back_to_where_only_the_looks_had_told(made, stated):
    """The caller says that the beam was continuous there: it is again what it was
    there, a bunch by its looks only, so HELIX says so at the RF once more, and the
    rate of that makes the continuous beam of it; not so one created as a bunch."""
    b, lat = _bunch(n=400, deg=15.0), _line(_d(50.0), _buncher("gap", UP, volt=1e-9), _d(20.0))
    b.continuous, b.lost[:40] = "flagged" in made, "lost" in made
    entrance, long = b.ref.copy(), np.ptp(b.particles[~b.lost, 4])
    assert len(_said(lat, b)) == ("flagged" in made) and _pc(b) == _pc_at(F0)
    _back(lat, b, entrance, allow_dc_crossing=True)
    assert b.continuous and _pc(b) == _pc_at(F0)
    if stated:
        b.state_rate(stated)
    assert len(_said(lat, b)) == ("flagged" in made and not stated) and _pc(b) == _pc_at(stated or F0)
    cut = "flagged" in made and stated == UP
    assert np.ptp(b.particles[~b.lost, 4]) == pytest.approx(long * (1.0 if cut else 2.0), rel=0.02)


@pytest.mark.parametrize("ref", ["a copy", "by hand", "by turns"])
def test_a_beam_that_was_tracked_as_a_bunch_gets_the_flag(ref):
    """With other particles it is as a new beam that is flagged: HELIX says that
    they do not look like it, each time.  With those that were a bunch here without
    the flag it does not: the script has said what they are."""
    b, lat = _bunch(n=400, deg=15.0), _line(_d(50.0), _buncher("gap", UP), _d(20.0))
    start, first = b.ref.copy(), b.particles.copy()
    assert not _said(lat, b)
    for seed in (1, 2, 3, None):
        b.particles[:] = first if seed is None else _bunch(n=400, deg=15.0, seed=seed).particles
        b.ref, b.continuous = start.copy() if ref == "a copy" or ref == "by turns" and seed != 2 else _by_hand(start), True
        assert len(_said(lat, b)) == (seed is not None) and _pc(b) == _pc_at(F0)


def test_the_rate_of_flagged_particles_that_a_beam_has_not_seen():
    """Stated as that of the RF it makes the continuous beam of them, one period
    of the clock that they have now, not of the one that the beam had before."""
    b = _dc_beam(UP, n=400)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(20.0)), b)
    b.particles[:], b.ref, b.continuous = _bunch(n=400, deg=15.0).particles, _by_hand(_ref(F0), w_kin=1.3), True
    b.state_rate(UP)
    long, lat = np.ptp(b.particles[:, 4]), _line(_d(20.0), _buncher("gap", UP, volt=1e-9), _d(1.0))
    assert not _said(lat, b) and _pc(b) == _pc_at(UP) and np.ptp(b.particles[:, 4]) == pytest.approx(long, rel=0.02)


@pytest.mark.parametrize("ref", ["a copy", "by hand"])
def test_a_beam_made_where_another_one_was_a_bunch_by_its_looks(ref):
    """Behind a FREQ card, with the reference of there: it is one of 162.5 MHz from
    its first run on, also with other particles at that place."""
    first = _bunch(n=400, deg=8.0)
    first.continuous = True
    assert not _said(_line(_d(50.0), Freq("CARD", UP), _d(10.0)), first)
    b, lat = Beam(ref=first.ref.copy(), n_particles=400, current=CURRENT), _line(_d(10.0), _buncher("gap", UP), _d(20.0))
    b.particles[:], b.continuous, kept = first.particles, True, first.ref.copy()
    for seed in (None, 1, 2):
        if seed:
            b.particles[:], b.continuous = _bunch(n=400, deg=8.0, seed=seed).particles, True
            b.ref = kept.copy() if ref == "a copy" else _by_hand(kept)
        said = _said(lat, b)
        assert len(said) == 1 and "flagged continuous" in said[0] and _pc(b) == _pc_at(F0)


def test_a_continuous_beam_with_a_random_start_is_seldom_taken_for_a_bunch():
    """In none of many draws, with few particles and with many."""
    r = np.random.default_rng(12)
    for n in (32, 40, 60, 100, 300, 1000, 10000):
        b = Beam(ref=_ref(F0), n_particles=n, current=CURRENT)
        for _ in range(1000 if n < 5000 else 50):
            b.particles[:, 4], b.particles[:, 5] = r.uniform(-180.0, 180.0, n), r.normal(0.0, 1.0, n)
            assert bunching._one_period(b, F0, [F0]) == F0, n


@pytest.mark.parametrize("dtype", [np.float32, ">f8"])
@pytest.mark.parametrize("made", ["created as a bunch", "continuous"])
def test_a_beam_with_numbers_of_another_kind(made, dtype):
    """Single precision, as from a file: as up to 1.26.4, in every run."""
    b, lat = _bunch(n=500) if made == "created as a bunch" else _dc_beam(F0, n=500), _line(_d(50.0), _buncher("gap", UP), _d(60.0))
    b.particles = b.particles.astype(dtype)
    start = _keep(b)
    for turn in range(3):
        _run(lat, b)
        assert _pc(b) == _pc_at(UP if made == "continuous" else F0)
        b.particles, b.ref, b.continuous = start[0].copy(), start[1].copy() if turn else _by_hand(start[1]), start[2]


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("made", ["created as a bunch", "continuous"])
def test_a_beam_is_pickled_with_any_protocol(made, protocol):
    b = _bunch() if made == "created as a bunch" else _dc_beam(F0, n=300)
    for _ in range(2):
        again = pickle.loads(pickle.dumps(b, protocol))
        assert again._places.of == b._places.of and again.ref.bunching == b.ref.bunching
        for one in (b, again):
            _run(_line(_d(50.0), _buncher("gap", UP), _d(60.0)), one)
        np.testing.assert_array_equal(again.particles, b.particles)
        assert _pc(again) == _pc(b) == _pc_at(F0 if made == "created as a bunch" else UP)


@pytest.mark.parametrize("writes", ["nothing", "the number it has", "another, and that again"])
def test_a_hook_writes_the_rate_that_was_stated_for_another_beam(writes):
    first = _dc_beam(F0, n=300, rate=DOWN)
    b = Beam(ref=first.ref.copy(), n_particles=300, current=CURRENT)
    b.particles[:], b.continuous = first.particles, True

    def hook(element, i, beam):
        rate = beam.bunch_frequency
        if writes == "another, and that again":
            beam.bunch_frequency = 1.0
        if writes != "nothing":
            beam.bunch_frequency = rate
    for _ in range(2):                                           # (it goes on from there)
        Simulation(_line(_d(50.0), _buncher("gap", F0), _d(50.0)), b, space_charge="off", element_exit_hook=hook).run()
        assert _pc(b) == _pc_at(DOWN) and b.bunching.stated


def test_the_warning_is_at_the_line_of_the_script():
    b, lat = _dc_beam(F0, n=300), _line(_d(50.0), _buncher("gap", UP), _d(50.0))
    _run(lat, b)
    for k, run in ((4, lambda: Simulation(lat, b, space_charge="off").run()), (8, lambda: Tracker(lat, b).run())):
        b.particles[:], b.ref, b.continuous = _bunch(seed=k).particles, _by_hand(b.ref, w_kin=0.7, frequency=k * F0, s=0.0), False
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            run()
        assert [w.filename for w in said if "they are taken for" in str(w.message)] == [__file__]


# ------------------------------------------------------ what else a script may do
class _Mine:
    def __init__(self, **k):
        self.__dict__.update(k)


class _Slots:
    __slots__ = ("frequency", "w_kin", "s")

    def __init__(self, **k):
        self.frequency, self.w_kin, self.s = F0, W0, 0.0


@dataclasses.dataclass(frozen=True)
class _Frozen:
    frequency: float = F0
    w_kin: float = W0
    s: float = 0.0


@pytest.mark.parametrize("make", [types.SimpleNamespace, lambda **k: types.SimpleNamespace(frequency=F0), _Mine, mock.Mock, mock.MagicMock,
                                  _Slots, lambda **k: _Frozen()],
                         ids=["a namespace", "with a frequency only", "an own class", "a Mock", "a MagicMock", "with slots", "a frozen one"])
def test_a_beam_with_a_stand_in_for_its_reference(make):
    """As up to 1.26.4 it needs a frequency only; a run needs a real one."""
    real = _ref(F0)
    b = Beam(make(**{k: getattr(real, k) for k in ("species", "w_kin", "frequency", "phi_s", "s", "gamma", "beta", "_clock")}), 300, CURRENT)
    assert b.bunch_frequency == F0 and _pc(b) == _pc_at(F0)
    for continuous, f in ((False, F0), (True, UP)):
        b.particles[:], b.ref, b.continuous = (_dc_beam(F0, n=300) if continuous else _bunch()).particles, real.copy(), continuous
        _run(_line(_d(50.0), _buncher("gap", UP), _d(60.0)), b)
        assert _pc(b) == _pc_at(f)


@pytest.mark.parametrize("continuous", [True, False], ids=["continuous", "a bunch"])
def test_all_attributes_of_a_beam_written_to_a_file(continuous, tmp_path):
    b = _dc_beam(F0, n=100)
    b.continuous = continuous
    for _ in range(2):
        np.savez(tmp_path / "all.npz", **vars(b))
        assert json.dumps(vars(b), default=str) and json.dumps(vars(b.ref), default=str)
        assert float(np.load(tmp_path / "all.npz", allow_pickle=True)["bunch_frequency"]) == b.bunch_frequency
        _run(_line(_d(50.0), _buncher("gap", UP), _d(60.0)), b)
