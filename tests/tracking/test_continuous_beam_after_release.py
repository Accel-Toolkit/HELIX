"""Tests written after the release of 1.26.5, for deliberate errors that its tests did not notice (edits/way_back_mutations6.py,
way_back_judge.py, checks/fp_run.sh): what HELIX does in these cases is what it should do, and now a test says so."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from linac_gen.core import bunching
from linac_gen.core.bunching import BEFORE
from linac_gen.elements.lattice_commands import Freq
from linac_gen.tracking.backtrack import BacktrackWarning, backtrack_distribution
from tests.tracking import test_continuous_beam_parts as P
from tests.tracking.test_continuous_beam_parts import DOWN, F0, UP, Tracker


def _said(line, one, entrance, **kw):
    """What a walk back says of the choice between a bunch and the continuous beam."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        backtrack_distribution(P._line(line), one, entrance, pic_solver="off", **kw)
    return [str(w.message) for w in said if issubclass(w.category, BacktrackWarning) and "BUNCHED upstream" in str(w.message)]


def test_a_card_behind_a_lens_no_word():
    """Behind an electrostatic lens the beam is tracked as a bunch, whatever it was: a FREQ card there scales its phases either way.
    The bunch that is wanted at the exit comes back the same way as the continuous beam would: HELIX has nothing to say."""
    line = [P._d("D0", 200.0), P._lens("LENS", F0), Freq("CARD", UP), P._d("D1")]
    b, kept = P._kept(line, n=300)
    want = P._wanted(b, 300)
    one = P._into(b, want, b.ref)
    assert not _said(line, one, kept[0][1].copy())
    other = P._back(line, P._into(b, want, b.ref), kept[0][1].copy(), allow=True)
    np.testing.assert_allclose(one.particles, other.particles, rtol=1e-12, atol=1e-12)


def test_the_continuous_beam_itself_no_word():
    """A new Beam with the particles of the exit and a copy of the reference particle from there is known: the continuous beam,
    behind a lens.  It is walked back as that, to where it started: there is no choice, and no word about one."""
    line = [P._d("D0", 200.0), Freq("CARD", UP), P._lens("LENS", UP), P._d("D1")]
    b, kept = P._kept(line, n=300)
    one = P._with_its_reference(b)
    assert not _said(line, one, kept[0][1].copy())
    np.testing.assert_allclose(one.particles, kept[0][0], rtol=1e-9, atol=1e-9)
    assert one.bunch_frequency == one.unbunched == F0 and not one.continuous      # (its flag only with the caller's word)


def test_a_bunch_by_its_flag_that_a_run_has_brought_no_word():
    """A script has taken the flag away in front of this line: the run has tracked a bunch through it, and HELIX knows that.
    Walked back it is that bunch again: no word, though the clock changes up to the first RF."""
    first, line = [P._d("D0")], [P._d("D1"), P._gap("RF", UP, volt=1e-3), P._d("D2")]
    b = P._track(first, P._beam(n=300), "off")
    b.continuous = False
    start, entrance = b.particles.copy(), b.ref.copy()
    P._track(line, b, "off")
    assert not _said(line, b, entrance)
    np.testing.assert_allclose(b.particles, start, rtol=1e-9, atol=1e-9)


def _two_lines():
    return [P._d("D0"), P._gap("RF0", F0, volt=1e-3), P._d("D1")], [P._d("D2"), P._gap("RF1", UP, volt=1e-3), P._d("D3")]


def test_put_in_by_hand_behind_the_rf_that_has_bunched_it_no_word():
    """A new Beam with a copy of the exit's reference particle and about its particles: put in by hand, and known to have been bunched
    by RF in front of this line.  It was a bunch in all of it: no word, though nothing is known at the entrance."""
    first, line = _two_lines()
    b = P._track(first, P._beam(n=300), "off")
    entrance, there = b.ref.copy(), b.particles.copy()
    P._track(line, b, "off")
    one = P._with_its_reference(b)
    one.particles[:, 4] *= 1.01
    assert not _said(line, one, P._new(entrance))
    assert abs(one.particles[:, 4] - 1.01 * there[:, 4]).max() < 0.1 and one.bunch_frequency == F0


def test_behind_rf_in_front_that_the_entrance_knows_no_word():
    """The reference particle of the entrance is a copy from a beam that RF in front of this line has bunched: a walk back takes it
    at its word.  A new Beam, of which the exit's reference particle knows nothing of that kind, was a bunch in all of the line."""
    first, line = _two_lines()
    entrance = P._track(first, P._beam(n=300), "off").ref.copy()
    c = P._beam(n=300)
    c.continuous = False
    there = P._track(first, c, "off").particles.copy()
    P._track(line, c, "off")
    one = P._a_few(c, np.arange(300))                  # (all of them, and no rate written: that would be a stated one)
    assert not _said(line, one, entrance)
    np.testing.assert_allclose(one.particles, there, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("flag", [True, False], ids=["flagged continuous", "not flagged"])
@pytest.mark.parametrize("clock, rate", [(F0, F0), (UP, UP), (1.005 * F0, F0)], ids=["the same clock", "another clock", "a clock detuned by 0.5 %"])
def test_a_few_particles_of_the_continuous_beam_at_another_clock(clock, rate, flag):
    """A few of its particles, with a copy of its reference particle on which the script has switched the clock: with the same phases
    they are as many periods of that clock, as behind a FREQ card.  Within 1 % it is the same clock (a detuned cavity's)."""
    b = P._track([P._d("D0")], P._beam(n=3000), "off")
    one = P._a_few(b, P._not_kept(b)[::7][:400])
    one.continuous = flag
    if clock != F0:
        one.ref.switch_clock(clock, quiet=True)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        Tracker(P._line([P._d("D1")]), one, pic_solver="off").run()
    assert not [str(w.message) for w in said if "bunch" in str(w.message)]
    assert one.bunch_frequency == rate and one.continuous == flag and one._by_flag == (0.0 if flag else rate)


@pytest.mark.parametrize("entrance", ["by hand", "a copy", "that of a bunch"])
def test_the_callers_word_counts_for_more_than_the_reference_of_the_entrance(entrance):
    """Particles that HELIX has not seen, of which the caller says that they were injected continuous: they are walked back as that
    beam, also where the reference particle that the script gives for the entrance is a copy from a bunch that a run has brought
    there."""
    first, line = [P._d("D0")], [P._d("D1"), P._gap("RF", UP, volt=1e-3), P._d("D2")]
    b = P._track(first, P._beam(n=300), "off")
    start, there = b.particles.copy(), b.ref.copy()
    P._track(line, b, "off")
    c = P._beam(n=300)
    c.continuous = False
    its = {"by hand": P._new(there), "a copy": there.copy(), "that of a bunch": P._track(first, c, "off").ref.copy()}
    assert (bunching._noted(its["that of a bunch"]).bunch.first_rf, bunching._noted(its["a copy"]).bunching.first_rf) == (BEFORE, None)
    one = P._back(line, P._not_seen(b), its[entrance], allow=True)
    np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)
    assert one.continuous and one.bunch_frequency == F0


@pytest.mark.parametrize("again", [False, True], ids=["", "with the caller's word again"])
def test_walked_back_in_two_steps_behind_and_through_the_first_rf(again):
    """Particles that HELIX has not seen, first through the range behind the first RF, with the caller's word that they were injected
    continuous: from there on the beam knows which RF has bunched it, and how far back.  The rest of the way is that of the continuous
    beam, with or without the word again; its flag comes back only with it."""
    line = [P._d("D0"), P._d("D1"), P._gap("RF", UP, volt=1e-3), P._d("D2", 200.0), P._d("D3", 60.0)]
    b, kept = P._kept(line, n=300)
    one = P._not_seen(b)
    assert not _said(line, one, kept[0][1].copy(), start=3, allow_dc_crossing=True)
    np.testing.assert_allclose(one.particles, kept[3][0], rtol=1e-9, atol=1e-9)
    assert one.bunch_frequency == UP and one.bunching.first_rf == (0.0, "RF")
    assert not _said(line, one, kept[0][1].copy(), end=2, allow_dc_crossing=again)
    np.testing.assert_allclose(one.particles, kept[0][0], rtol=1e-9, atol=1e-9)
    assert one.bunch_frequency == F0 and one.continuous == again


@pytest.mark.parametrize("said", ["nothing", "a rate written", "a rate stated"])
@pytest.mark.parametrize("who", ["the beam of the run", "a new Beam"])
def test_flagged_continuous_it_is_the_same_thing_in_both_directions(who, said):
    """Particles that fill half a period of the clock, flagged continuous: what a walk back takes them for is what a run takes them
    for.  A bunch by their looks; or a piece of the continuous beam, where that rate was stated for a new one."""
    line = [P._d("D0"), P._d("D1")]
    b = P._beam(n=600)
    start = b.ref.copy()
    P._track(line, b, "off")
    one = copy.deepcopy(b) if who == "the beam of the run" else P._not_seen(b)
    one.particles[:, 4] *= 0.5
    one.continuous = True
    if said == "a rate written":
        one.bunch_frequency = UP
    elif said == "a rate stated":
        one.state_rate(UP)
    on, back = copy.deepcopy(one), copy.deepcopy(one)
    P._track([P._d("D2")], on, "off")
    P._back(line, back, P._new(start), allow=False)
    for what in ("first_rf", "by_looks", "piece", "rate", "stated"):
        assert getattr(back.bunching, what) == getattr(on.bunching, what), what
    assert back.bunching.by_looks == (0.0 if who == "a new Beam" and said == "a rate stated" else F0)


@pytest.mark.parametrize("who", ["the beam of the run", "a new Beam"])
def test_walked_back_with_a_written_rate_of_which_they_are_one_period(who):
    """Particles that HELIX has not seen, evenly over one period of 325 MHz, and the script has written that rate with them (of a new
    Beam its caller says that it was injected continuous).  Walked back they are the piece of one period, by their flag a bunch:
    flagged continuous and tracked on, they are the continuous beam again, and the first RF bunches them."""
    line = [P._d("D0"), P._d("D1")]
    b = P._beam(n=600)
    start = b.ref.copy()
    P._track(line, b, "off")
    one = copy.deepcopy(b) if who == "the beam of the run" else P._not_seen(b)
    one.continuous = False
    one.particles[:, 4] *= 0.5
    one.bunch_frequency = UP
    P._back(line, one, P._new(start), allow=who == "a new Beam")
    assert one.bunch_frequency == one._by_flag == UP and not one.continuous
    one.continuous = True
    P._track([*line, P._gap("RF", UP, volt=1e-3), P._d("D2")], one, "off")
    assert one.bunching.first_rf == (50.0, "RF") and one.bunch_frequency == UP and not one.continuous


def test_a_walk_back_keeps_where_it_began():
    """A new Beam with a copy of the exit's reference particle is known by that, and walked back as the continuous beam.  The same
    particles put back at the exit, now with a reference particle that is made by hand: it knows them from the first walk."""
    line = [P._d("D0"), P._d("D1"), P._gap("RF", UP, volt=1e-3), P._d("D2")]
    b, kept = P._kept(line, n=300)
    one = P._a_few(b, np.arange(300))
    particles, ref = one.particles.copy(), one.ref.copy()
    for its in (ref.copy(), P._new(ref)):
        one.particles[:], one.ref = particles, its
        assert not _said(line, one, P._new(kept[0][1]))
        np.testing.assert_allclose(one.particles, kept[0][0], rtol=1e-9, atol=1e-9)
        assert one.bunch_frequency == F0


@pytest.mark.parametrize("allow, part", [(False, 0), (True, 0), (True, 5)], ids=["all of the line", "all of it, injected continuous", "its end, injected continuous"])
@pytest.mark.parametrize("who", ["the beam of the run", "a new Beam"])
@pytest.mark.parametrize("first", ["others, evenly", "about the same", "a short bunch"])
def test_a_guess_is_not_kept(first, who, allow, part):
    """A walk back with particles that HELIX has not seen, and with a reference particle that is made by hand, is only a guess.  It
    leaves nothing behind: the next one, with a copy of the reference particle from there, gives what it gives without the first."""
    line = [P._d("D0"), P._gap("RF", DOWN, volt=1e-3), P._d("D1"), Freq("CARD", UP), P._d("D2"), P._gap("RF2", 3 * F0, volt=1e-3), P._d("D3")]
    b, kept = P._kept(line, n=300)
    about = b.particles * np.where(np.arange(b.particles.shape[1]) == 4, 1.02, 1.0)
    anew = np.column_stack([b.particles[:, :4], np.random.default_rng(4).uniform(-180.0, 180.0, 300), b.particles[:, 5:]])
    both = []
    for guess in (True, False):
        one = copy.deepcopy(b) if who == "the beam of the run" else P._not_seen(b)
        if guess:
            one.particles[:], one.ref = {"others, evenly": anew, "about the same": about, "a short bunch": P._wanted(b, 300)}[first], P._new(b.ref)
            P._back(line, one, kept[0][1].copy(), allow=True)
        one.particles[:], one.ref, one.continuous = about, b.ref.copy(), False
        P._back(line[part:], one, P._new(kept[part][1]), allow=allow)
        both.append(one)
    np.testing.assert_array_equal(both[0].particles, both[1].particles)
    assert P._says(both[0]) == P._says(both[1])


def test_the_start_of_the_first_run_is_one_that_no_run_has_brought():
    """The beam keeps for its places whether a run has brought it there.  Its start is none of these: walked back from a place that
    looks like it, it is a beam that HELIX has not seen."""
    b = P._beam(n=300)
    start = bunching.here(b)
    P._track([P._d("D0"), P._gap("RF", UP, volt=1e-3), P._d("D1")], b, "off")
    its = b._places.of
    assert its[start].unseen and its[start].told
    assert not its[bunching.here(b)].unseen and not its[bunching.here(b)].told


def test_the_neighbours_that_a_script_has_set_for_particles_not_seen_stay():
    """The bunch that is wanted in front of the first RF, in the beam of the run, and the script says how far away its neighbours are:
    HELIX can only guess the bunch rate of particles that it has not seen, so a walk back leaves the neighbours as they are."""
    line = [P._d("D0"), P._gap("RF", DOWN, volt=1e-3), P._d("D1")]
    b, kept = P._kept(line, n=300)
    one = P._into(b, P._wanted(b, 300), kept[1][1].copy())
    one.continuous, one.bunch_train, one.bunch_train_frequency = False, True, 3 * F0
    P._back(line[:1], one, kept[0][1].copy(), allow=False)
    assert one.bunch_frequency == F0 and one.bunch_train and one.bunch_train_frequency == 3 * F0


@pytest.mark.parametrize("rate", [DOWN, F0, UP], ids=["a new one", "that of the start", "that of the exit"])
def test_the_rate_that_a_script_writes_with_particles_not_seen_is_theirs(rate):
    """The bunch that is wanted at the exit, in the beam of the run, and its bunch rate: also one that the beam has had before, which
    says nothing where the beam itself is put back.  Its charge is that of this rate, all the way."""
    line = [P._d("D0"), P._d("D1"), P._gap("RF", UP, volt=1e-3), P._d("D2")]
    b, kept = P._kept(line, n=300)
    one = P._into(b, P._wanted(b, 300), b.ref)
    one.bunch_frequency = rate
    P._back(line, one, kept[0][1].copy(), allow=False)
    assert one.bunch_frequency == rate and not one.continuous


def test_walked_back_in_two_steps_the_second_a_part_of_its_own():
    """In front of the first RF a cavity that is switched off and a FREQ card: the beam comes to the RF as one period of 162.5 MHz, on
    a clock of 325 MHz.  Particles that HELIX has not seen are walked back behind that RF, in the whole line and with the caller's
    word: from there on the beam knows as what it came.  The second step is a line of its own that has neither the cavity nor the card,
    and a reference particle that is made by hand: only the beam can tell."""
    line = [P._d("D0"), P._off("OFF", F0), Freq("CARD", UP), P._d("D1"), P._gap("RF", UP, volt=1e-3), P._d("D2", 200.0)]
    b, kept = P._kept(line, n=300)
    one = P._not_seen(b)
    assert not _said(line, one, kept[0][1].copy(), start=5, allow_dc_crossing=True)
    np.testing.assert_allclose(one.particles, kept[5][0], rtol=1e-9, atol=1e-9)
    assert (one.bunching.first_rf, one.bunching.came_as, one.bunch_frequency) == ((0.0, "RF"), F0, UP)
    P._back(line[3:5], one, P._new(kept[3][1]), allow=False)
    np.testing.assert_allclose(one.particles, kept[3][0], rtol=1e-9, atol=1e-9)
    assert one.bunch_frequency == one.unbunched == F0


@pytest.mark.parametrize("who", ["the beam of the run", "a copy of it"])
@pytest.mark.parametrize("ref", ["its own", "by hand", "by hand, at s = 0"])
@pytest.mark.parametrize("clock", [DOWN, UP, 3 * F0])
def test_the_bunch_that_is_wanted_no_word_about_which_one_it_is(clock, ref, who):
    """The bunch that is wanted at the exit, put into the beam of the run.  A FREQ card brings the clock of the start back there, so by
    clock and energy it could be at either end, with two bunch rates.  It is a bunch in all of the line, of the rate that the exit has:
    a walk back does not ask which one, so nothing is said about that.  About the continuous beam that it could be there is a word of
    its own, and it comes once."""
    line = [P._d("D0", 200.0), P._gap("RF", clock, volt=1e-3), P._d("D1"), Freq("CARD", F0), P._d("D2")]
    b, kept = P._kept(line, n=300)
    one = P._into(b, P._wanted(b, 300), {"its own": b.ref, "by hand": P._new(b.ref), "by hand, at s = 0": P._new(b.ref)}[ref])
    if ref.endswith("0"):
        one.ref.s = 0.0
    if who == "a copy of it":
        one = copy.deepcopy(one)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        backtrack_distribution(P._line(line), one, kept[0][1].copy(), pic_solver="off")
    said = [str(w.message) for w in said]
    assert not [w for w in said if "HELIX has not seen" in w]
    assert len([w for w in said if "BUNCHED upstream" in w]) == 1
    assert one.bunch_frequency == clock and not one.continuous


@pytest.mark.parametrize("who", ["the beam of the run", "a new Beam"])
@pytest.mark.parametrize("about", [False, True], ids=["its particles", "about its particles"])
@pytest.mark.parametrize("allow", [False, True], ids=["", "injected continuous"])
def test_a_flag_that_a_script_clears_on_a_line_without_rf(allow, about, who):
    """A drift.  A run has tracked the continuous beam through it, and a script clears its flag at the end, or makes a new Beam of these
    particles, without the flag, with a copy of the reference particle.  Walked back with an entrance reference that is made by hand
    only the exit can tell that a run has brought it.  With the caller's word that it was injected continuous it is the piece of the
    continuous beam that it was, one period of 162.5 MHz; without, the bunch that the script has made of it."""
    b = P._beam(n=300)
    start, entrance = b.particles.copy(), P._new(b.ref)
    P._track([P._d("D0")], b, "off")
    one = b if who == "the beam of the run" else P._with_its_reference(b)
    one.continuous = False
    if about:
        one.particles[:, 4] *= 1.02
    P._back([P._d("D0")], one, entrance, allow=allow)
    assert (one.unbunched, one.bunch_frequency, one.continuous) == (F0 if allow else 0.0, F0, False)
    if not about:
        np.testing.assert_allclose(one.particles, start, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("front", ["a cavity that is off", "a FREQ card"])
@pytest.mark.parametrize("ref", ["its own", "a copy"])
def test_about_its_particles_with_a_stated_rate_through_the_first_rf(ref, front):
    """In front of the first RF the clock changes, and the RF cuts nothing out of the continuous beam.  A script makes the bunch at the exit
    2 % longer and states a rate for it.  Walked back through all of the line, with the caller's word, that is a continuous beam
    2 % longer than one period again: what the line tells of the first RF counts for a range that begins behind it, not here."""
    line = [P._d("D0"), P._off("OFF", 3 * F0) if front == "a cavity that is off" else Freq("CARD", 3 * F0), P._gap("RF", 3 * F0, volt=1e-3), P._d("D1")]
    b, kept = P._kept(line, n=300)
    one = P._into(b, b.particles * np.where(np.arange(b.particles.shape[1]) == 4, 1.02, 1.0), b.ref if ref == "its own" else b.ref.copy())
    one.state_rate(F0)
    P._back(line, one, kept[0][1].copy(), allow=True)
    np.testing.assert_allclose(one.particles[:, 4], 1.02 * kept[0][0][:, 4], atol=0.5)
    assert one.continuous and one.bunch_frequency == F0


@pytest.mark.parametrize("rate", [DOWN, F0, UP], ids=["a new one", "that of the start", "that of the exit"])
def test_the_rate_that_a_script_writes_stays_behind_the_first_rf(rate):
    """The bunch that is wanted at the exit and its bunch rate, back to a place behind the first RF, with a copy of the reference particle
    from there: that knows which RF has bunched the beam, but its rate is that of these particles only with the caller's word."""
    line = [P._d("D0"), P._gap("RF", UP, volt=1e-3), P._d("D1"), P._d("D2")]
    b, kept = P._kept(line, n=300)
    one = P._into(b, P._wanted(b, 300), P._new(b.ref))
    one.bunch_frequency = rate
    P._back(line[3:], one, kept[3][1].copy(), allow=False)
    assert one.bunch_frequency == rate and not one.continuous


def _evenly(b, seed):
    """Other particles of the continuous beam: with phases that are drawn anew, evenly over one period."""
    p = b.particles.copy()
    p[:, 4] = np.random.default_rng(seed).uniform(-180.0, 180.0, len(p))
    return p


def _walked_back(line, one, particles, ref, entrance, flag, rate, allow):
    """Particles that HELIX has not seen, put into the Beam ``one`` with a reference particle that is made by hand, and walked back."""
    one.particles[:], one.ref, one.continuous = particles, P._new(ref), flag
    if rate:
        one.state_rate(rate)
    try:
        P._back(line, one, P._new(entrance), allow=allow)
    except ValueError as refused:
        return str(refused)[:60], None
    return (one.unbunched, one.bunch_frequency, one.continuous), one.particles.copy()


def _the_same(used, new):
    assert used[0] == new[0]
    if new[1] is not None:
        np.testing.assert_allclose(used[1], new[1], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("rate", [0.0, DOWN, UP], ids=["no rate stated", "81.25 MHz stated", "325 MHz stated"])
def test_a_walk_back_makes_no_particles_known(rate):
    """The same Beam for three walks back through a drift, each time with particles that HELIX has not seen: a short bunch and particles
    of a continuous beam, both flagged continuous, then others of the continuous beam without the flag, with the caller's word that they
    were injected continuous.  The walks before make nothing known of them: they are walked back like those of a new Beam, as a bunch."""
    line = [P._d("D0", 200.0)]
    b, kept = P._kept(line, n=300)
    used = P._into(b, P._wanted(b, 300), P._new(b.ref), new=True)
    for particles, flag, allow in ((P._wanted(b, 300), True, False), (_evenly(b, 1), True, False), (_evenly(b, 2), False, True)):
        new = P._into(b, particles, P._new(b.ref), new=True)
        its, those = (_walked_back(line, one, particles, b.ref, kept[0][1], flag, rate, allow) for one in (used, new))
        _the_same(its, those)
    assert those[0] == (0.0, rate or F0, False)


LINES = {"a lens": lambda: [P._d("D0"), P._lens("LENS", F0), P._d("D1")],
         "a lens and a card": lambda: [P._d("D0"), P._lens("LENS", F0), Freq("CARD", UP), P._d("D1")],
         "a cavity that is off": lambda: [P._d("D0"), P._off("OFF", UP), P._d("D1")],
         "RF": lambda: [P._d("D0"), P._gap("RF", UP, volt=1e-3), P._d("D1")],
         "cards and RF": lambda: [P._d("D0"), Freq("CARD", UP), P._gap("RF", UP, volt=1e-3), P._d("D1"), Freq("CARD2", F0), P._d("D2")]}


@pytest.mark.parametrize("stated", [False, True], ids=["no rate stated", "a rate stated"])
@pytest.mark.parametrize("name", LINES)
def test_one_beam_for_many_walks_back_as_a_new_one_each_time(name, stated):
    """A script that uses one Beam for all its walks back gets the same as one that makes a new Beam for each, as long as the particles are
    others each time: 12 random sequences of five walks, short bunches and continuous beams, with and without the flag."""
    line, r = LINES[name](), np.random.default_rng(20261229)
    b, kept = P._kept(line, n=100)
    for _sequence in range(12):
        used = P._into(b, b.particles, P._new(b.ref), new=True)
        for _walk in range(5):
            seed, short, flag, allow = int(r.integers(1 << 30)), r.random() < 0.5, bool(r.random() < 0.4), bool(r.random() < 0.5)
            particles = P._wanted(b, 100, seed=seed) if short else _evenly(b, seed)
            new = P._into(b, particles, P._new(b.ref), new=True)
            rate = float(r.choice([DOWN, F0, UP])) if stated else 0.0
            its, those = (_walked_back(line, one, particles, b.ref, kept[0][1], flag, rate, allow) for one in (used, new))
            _the_same(its, those)


# ------------------------------------------------ found by long random stories (checks/long_stories.py, shrink_stories.py)
def _longer(p, factor):
    return p * np.where(np.arange(p.shape[1]) == 4, factor, 1.0)


@pytest.mark.parametrize("ref", ["its own", "by hand"])
def test_half_as_long_behind_a_lens_has_twice_the_rate(ref):
    """Behind the lens the beam is one period of 162.5 MHz, 720 deg at 325 MHz.  A script puts particles there that are half as long, and
    writes no rate: they fill one period of 325 MHz, so that is their rate, with the charge per length of the continuous beam."""
    line = [P._d("D0", 200.0), P._lens("LENS", UP), P._d("D1")]
    b, kept = P._kept(line, n=300)
    assert np.ptp(b.particles[:, 4]) == pytest.approx(720.0, abs=3.0) and b.bunch_frequency == F0
    one = P._into(b, _longer(b.particles, 0.5), b.ref if ref == "its own" else P._new(b.ref))
    P._back(line, one, kept[0][1].copy(), allow=False)
    assert one.bunch_frequency == UP and not one.continuous


def test_injected_continuous_with_a_stated_rate_behind_a_cavity_that_is_off():
    """No RF in this part of the line, and in front of it a cavity that is off.  The caller says that the particles at the exit, which HELIX
    has not seen, were injected continuous, and states a rate: they are the piece of that beam, with the charge of the stated rate."""
    line = [P._d("D0"), P._off("OFF", UP), P._d("D1"), Freq("CARD", F0), P._d("D2")]
    b, kept = P._kept(line, n=300)
    one = P._into(b, _longer(b.particles, 0.5), P._new(b.ref))
    one.state_rate(3 * F0)
    P._back(line[2:], one, kept[2][1].copy(), allow=True)
    assert (one.unbunched, one.bunch_frequency, one.continuous) == (F0, 3 * F0, False)


@pytest.mark.parametrize("continuous", [False, True], ids=["a bunch from the start", "injected continuous"])
@pytest.mark.parametrize("ref", ["its own", "by hand"])
def test_about_its_particles_behind_rf_of_another_rate(ref, continuous):
    """A cavity of 81.25 MHz and one of 487.5 MHz behind it.  Particles of the place between them, 2 % longer, are put into the beam of the
    run and walked back to right behind the first cavity, with the caller's word that they were injected continuous.  Behind RF they are
    a bunch, no piece of a continuous beam: of 162.5 MHz where the beam was created as one, else of 81.25 MHz."""
    line = [P._d("D0", 200.0), P._gap("RF", DOWN, volt=1e-3), P._d("D1"), P._gap("RF2", 3 * F0, volt=1e-3), P._d("D2")]
    b = P._beam(n=300)
    if not continuous:
        b.particles[:, 4] *= 0.1
        b.continuous = False
    P._track(line[:2], b, "off")
    behind = b.ref.copy()
    P._track(line[2:3], b, "off")
    there, at = _longer(b.particles, 1.02), b.ref.copy()
    if ref == "by hand":                             # (the beam goes on, and is put back by hand)
        P._track(line[3:], b, "off")
        b.ref, b.bunch_frequency = P._new(at), float(b.bunch_frequency)
    b.particles[:] = there
    P._back(line[2:3], b, behind, allow=True)
    assert (b.unbunched, b.bunch_frequency, b.continuous) == (0.0, DOWN if continuous else F0, False)


def test_a_reference_at_s_0_does_not_say_that_it_is_the_start():
    """The beam has been walked back to the start of the line, s = 0.  Then a script puts other particles into it, for the exit behind the
    RF, with a reference particle that is made by hand: its s is 0 as well, as that of any new one.  They are a bunch of the RF's rate."""
    line = [P._d("D0", 200.0), P._gap("RF", DOWN, volt=1e-3), P._d("D1")]
    b, kept = P._kept(line, n=300)
    there, end = b.particles.copy(), b.ref.copy()
    P._back(line, b, kept[0][1].copy(), allow=False)
    b.particles[:], b.ref, b.continuous = _longer(there, 0.5), P._new(end), False
    b.ref.s = 0.0
    b.bunch_frequency = DOWN
    P._back(line[2:], b, kept[2][1].copy(), allow=True)
    assert (b.unbunched, b.bunch_frequency, b.continuous) == (0.0, DOWN, False)


def test_run_on_from_the_middle_and_back_through_the_whole_line():
    """A few particles of the continuous beam from behind a FREQ card, with a reference particle that is made by hand, tracked on through
    the first RF.  Then back through the whole line, the card too, with the caller's word: the card leaves the phases of a continuous
    beam alone, so they come to the start as they were behind the card."""
    line = [P._d("D0"), Freq("CARD", UP), P._d("D1"), P._gap("RF", DOWN, volt=1e-3)]
    b, kept = P._kept(line, n=300)
    few = kept[2][0][::3]
    one = P._into(b, few, P._new(kept[2][1]), new=True)
    one.continuous, one.ref.s = True, 0.0
    P._track(line[2:], one, "off")
    one.ref = P._new(one.ref)
    one.ref.s = 0.0
    one.state_rate(UP)
    P._back(line, one, P._new(kept[0][1]), allow=True)
    np.testing.assert_allclose(one.particles[:, 4], few[:, 4], atol=1.0)
    assert one.continuous and one.bunch_frequency == UP


@pytest.mark.parametrize("who", ["the beam of the run", "a new Beam"])
def test_flagged_continuous_but_a_bunch_by_its_looks_and_the_flag_cleared(who):
    """A short bunch that is flagged continuous, tracked through a drift; a script clears the flag at the exit and takes a few of the
    particles.  That they were never a continuous beam is what they look like: also with the caller's word they are no piece of one."""
    b = P._beam(n=300)
    b.particles[:, 4] *= 0.1
    entrance = b.ref.copy()
    P._track([P._d("D0", 200.0)], b, "off")
    one = b if who == "the beam of the run" else P._a_few(b, np.arange(0, 300, 3))
    if one is b:
        one.particles, one.lost = b.particles[::3].copy(), b.lost[::3].copy()
        one.bunch_frequency = F0
    one.ref, one.continuous = b.ref.copy(), False
    P._back([P._d("D0", 200.0)], one, entrance, allow=True)
    assert (one.unbunched, one.continuous) == (0.0, False)


@pytest.mark.parametrize("walked", [False, True], ids=["put there", "walked back to there first"])
@pytest.mark.parametrize("rate", [0.0, 3 * F0], ids=["no rate written", "a rate written"])
def test_injected_continuous_in_front_of_the_rf_that_has_bunched_the_beam(rate, walked):
    """The beam has run through the whole line.  A script puts particles into it that are half as long, for a place in front of the RF, behind
    a cavity that is off, and says that they were injected continuous: the RF that has bunched the beam before says nothing of them."""
    line = [P._d("D0", 200.0), P._off("OFF", F0), P._d("D1"), P._gap("RF", UP, volt=1e-3), P._d("D2")]
    b, kept = P._kept(line, n=300)
    if walked:
        P._back(line[3:], b, kept[3][1].copy(), allow=False)
    one = P._into(b, _longer(kept[3][0], 0.5), b.ref if walked else P._new(kept[3][1]))
    one.continuous = False
    if rate:
        one.bunch_frequency = rate
    P._back(line[:3], one, kept[0][1].copy(), allow=True)
    assert one.continuous
