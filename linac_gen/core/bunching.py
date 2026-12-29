"""What RF has done to a beam that was injected continuous, and where.

Such a beam has no bunches up to the first RF, which makes them at its own rate
(``tracking.tracker.first_rf_step``): from there on its particles are one of
them, with the charge of one.  At any place they have the charge I/f of
``Beam.bunch_frequency``: up to the first RF that is the frequency of which they
are one period.

A script may use one ``Beam`` for many runs and put it back by hand in between:
to its start, to an exit, to a snapshot, or to what another ``Beam`` has brought
from a worker process, with a copy of the reference particle of there.  What RF
has done to it is then what it had done there.
So the beam keeps that for the places where its runs began and ended, and its
reference particle has it, for its copies; :func:`take_up` finds it again at the
start of the next run.  A beam that is a bunch in every run keeps its places too:
a script may flag it continuous later, and then it is what it was there: a bunch,
or the continuous beam without its flag (``Bunching.by_flag``)."""
from __future__ import annotations

import math
import sys
import warnings
from contextlib import suppress
from dataclasses import dataclass, field, replace

import numpy as np

#: So many places a beam remembers; the one not used for the longest time goes first.
MEMORY = 300


@dataclass(frozen=True, slots=True)
class Bunching:
    """What RF has done to a beam that was injected continuous, up to one place."""
    #: No RF has bunched it yet: the frequency [MHz] of which its particles are
    #: one period, where that may be another one than the RF clock's: behind an
    #: electrostatic lens (einzel lens, extraction column), where the beam is
    #: tracked as a bunch, and behind a cavity that is switched off.
    unbunched: float = 0.0
    #: The RF that bunched it: how far back its entrance is [mm], and its name;
    #: ``BEFORE``: it was created as a bunch, or a script has made it one.
    first_rf: tuple[float, str] | None = None
    #: The bunch rate [MHz]; of a beam that no RF has bunched: of which its
    #: particles are one period.
    rate: float = 0.0
    #: The rate of its neighbouring bunches [MHz]; 0.0: it has none.
    train_rate: float = 0.0
    #: The particles were put in by hand here, and this is what their reference
    #: or the flag said: put in somewhere else, they do not bring it along.
    told: bool = False
    #: No run has brought them here, of this beam or of the one whose reference it
    #: has: this is only what the flag and their looks say.
    unseen: bool = False
    #: A walk back has left them here, not a run: with the flag that its caller has
    #: asked for.
    echo: bool = False
    #: The bunch rate was stated: another beam that goes on from here has it too.
    stated: bool = False
    #: It is a bunch by its flag only, which a script has taken away or not set:
    #: no RF has bunched it, and its particles are one period of this frequency
    #: [MHz].  Flagged continuous, they are that piece of the continuous beam.
    by_flag: float = 0.0
    #: It is a bunch by the looks of its particles only: flagged continuous, they do
    #: not fill the period of this frequency [MHz] of which they would be one.  The
    #: first RF decides (:func:`at_first_rf`).
    by_looks: float = 0.0
    #: Of which frequency [MHz] its particles are one period, in front of the
    #: first RF and behind it; 0.0: not known, or a bunch.  (Behind the RF also of
    #: a bunch that is flagged continuous: ``by_looks``.)
    piece: float = 0.0
    #: The same at the entrance of the first RF; 0.0: not known.
    came_as: float = 0.0
    #: Where its treatment as a continuous beam ended: at the first RF, or in front
    #: of it at an electrostatic lens or a cavity that is switched off; as
    #: ``first_rf``.  ``BEFORE``: it came without its flag, as from behind a lens;
    #: None: it is one here, or that is not known.
    dc_end: tuple[float, str] | None = None

    @property
    def rf(self) -> tuple:
        """What RF has done: all but what belongs to this beam alone."""
        return self.unbunched, self.first_rf, self.rate


#: The first RF of a beam that is a bunch without any that HELIX knows.
BEFORE = math.inf, ""


@dataclass(frozen=True, slots=True)
class Place:
    """What tells one place from another."""
    phases: bytes               # Δφ [deg] of 32 to 63 of the particles; NaN: it is lost
    clock: float                # the RF clock [MHz]
    energy: float               # of the reference particle [MeV]
    s: float                    # [mm]
    continuous: bool | None     # the beam's flag; None: where the beam was created

    @property
    def numbers(self) -> tuple[float, float, float]:
        return self.clock, self.energy, self.s


@dataclass(frozen=True, slots=True)
class Note:
    """What a reference particle knows (``ReferenceParticle.bunching``), and its copies too."""
    beam: tuple[int, int]       # whose it is: Beam._number
    place: Place
    bunching: Bunching | None   # None: the beam was created here, or has been a bunch in every run up to here
    bunch: Bunching | None = None                    # that bunch; None: the beam was created here
    stated: float = 0.0         # the bunch rate that was stated for the beam created here [MHz]
    phases: np.ndarray | None = field(default=None, compare=False, repr=False)   # Δφ [deg] of every particle, with a ``bunching``

    def __deepcopy__(self, memo) -> Note:            # (it never changes: copies share it)
        return self


class Places:
    """``Bunching`` by ``Place``, the last used last.  It never changes, a beam
    gets a new one instead: copies of the beam share it, also in other threads."""
    __slots__ = ("of",)

    def __init__(self, of: dict | None = None) -> None:
        self.of: dict[Place, Bunching] = of or {}

    def __deepcopy__(self, memo) -> Places:
        return self

    def __reduce__(self):                # (the first protocols of pickle know no __slots__)
        return Places, (self.of,)

    def and_(self, place: Place, what: Bunching) -> Places:
        of = {**self.of}
        of.pop(place, None)
        of[place] = what
        if len(of) > MEMORY:
            del of[next(iter(of))]
        return Places(of)


def number(x) -> float:
    """A number, also from an array without dimension; 0.0: it is none."""
    try:
        return float(x)
    except (TypeError, ValueError):      # (of a stand-in for a reference particle; None)
        return 0.0


def same_rate(a: float, b: float) -> bool:
    """To the digits that a file has kept."""
    return abs(a - b) <= 1e-6 * abs(b)


def _numbers(ref) -> tuple[float, float, float]:
    return (number(getattr(ref, "_clock", 0.0)) or number(getattr(ref, "frequency", 0.0)),
            number(getattr(ref, "w_kin", 0.0)), number(getattr(ref, "s", 0.0)))


def _noted(ref) -> Note | None:
    note = getattr(ref, "bunching", None)
    return note if isinstance(note, Note) else None


def _note_on(ref, note: Note) -> None:
    with suppress(AttributeError):       # (of a stand-in that takes no attributes)
        ref.bunching = note


def _mark(beam) -> None:
    """Note on the reference particle what the beam is, at the place that was
    noted last, and which particles it has."""
    _note_on(beam.ref, Note(beam._number, beam._place, beam.bunching, phases=np.array(beam.particles[:, 4], float)))


def here(beam) -> Place:
    """The place where the beam is now."""
    every = max(1, len(beam.particles) // 32)
    phases = np.where(beam.lost[::every], np.nan, np.asarray(beam.particles[::every, 4], float))
    return Place(phases.tobytes(), *_numbers(beam.ref), bool(beam.continuous))


def created(beam) -> None:
    """Note that a new beam was made here; on its reference particle too, unless
    that is a copy from a beam that has run, or has a stated rate: then it knows
    more."""
    place, noted = Place(b"", *_numbers(beam.ref), None), _noted(beam.ref)
    beam._created = place, Bunching(rate=float(beam.ref.frequency))
    if not (noted and (noted.bunching or noted.bunch or noted.stated)):
        _note_on(beam.ref, Note(beam._number, place, None))


def note(beam, moved: float = 0.0, **what) -> None:
    """Note what RF has done to the beam up to here: ``what`` has changed
    (fields of :class:`Bunching`), ``moved`` along the line [mm] since the last
    note.  With the rates that the beam has now; here and on its reference."""
    done = beam.bunching or Bunching()
    if moved and done.dc_end and "dc_end" not in what:
        back = done.dc_end[0] + moved
        what["dc_end"] = (back, done.dc_end[1]) if back > -1e-3 else None
    if moved and done.first_rf and "first_rf" not in what:
        back = done.first_rf[0] + moved              # (< 0: a walk back that took it for a bunch in front of that RF too)
        what["first_rf"] = (back, done.first_rf[1]) if back > -1e-3 else BEFORE
    if what.get("first_rf", done.first_rf) is None:
        beam._by_flag = 0.0
    place, noted = here(beam), _noted(beam.ref)
    beam.bunching = replace(done, **{"rate": number(beam.bunch_frequency), "stated": bool(beam.stated_rate),
                                     "train_rate": beam.bunch_train_frequency if beam.bunch_train else 0.0,
                                     "by_flag": beam._by_flag,
                                     "told": done.told and noted is not None and _same(place, [noted.place]),
                                     "unseen": False, "echo": False, **what})
    beam._place = place
    _mark(beam)


def stated(beam) -> None:
    """Note a rate that was stated: another beam that goes on with a copy of
    the reference particle has it too."""
    noted, rate = _noted(beam.ref), number(beam.bunch_frequency)
    if noted and noted.bunching:
        _note_on(beam.ref, replace(noted, bunching=replace(noted.bunching, rate=rate, stated=True)))
    elif noted:
        _note_on(beam.ref, replace(noted, stated=rate))


def at_entrance(beam, ref, length: float, first: set, ran: bool) -> tuple[Place | None, Bunching | None]:
    """What the beam was at the entrance of the line that it has come through, where
    the reference particle is ``ref``: that knows it, if it is a copy from there, but
    for the flag that a script has set or cleared since; or the beam itself, if a run
    of it began or ended there with the particles that it has now (``ran``).  What a
    walk back has left there counts only if RF in front of it had bunched the beam.

    With the same clock and energy it may be another place, though:

    * the exit, whose reference particle a script has taken for that of the entrance:
      that has the particles of the exit (the s of a beam from a file is 0; a line
      without ``length`` has the same ones at both ends);
    * behind an RF gap of no length, one of those that this line begins with
      (``first``: their names): the entrance is in front of it;
    * the entrance of another turn, if s begins at 0 in each: the RF that has bunched
      a beam that ``ran`` tells which one it was."""
    noted, numbers, now = _noted(ref), _numbers(ref), _numbers(beam.ref)
    rf = bunched_in_front(beam.bunching) if ran else None

    def counts(what: Bunching) -> bool:
        there = bunched_in_front(what)
        if rf and (rf[0] > length + 1e-3 or there and there[1] == rf[1]):
            return bool(there) and there[1] == rf[1] and abs(there[0] + length - rf[0]) < 1e-3
        return bool(there) or not what.echo

    def behind_a_gap(what: Bunching) -> bool:
        return any(one and one[0] < 1e-3 and one[1] in first for one in (what.first_rf, what.dc_end))

    copied, its = None, noted and (noted.bunching or noted.bunch)
    if its and noted.place.numbers[:2] == numbers[:2] and numbers[2] in (noted.place.s, 0.0) and counts(its) and (
            not behind_a_gap(its) if length == 0.0
            else now[2] and noted.place.numbers == numbers != now or _as_noted(beam, here(beam), noted) < 2):
        copied = noted.place
    for place, what in reversed(beam._places.of.items()) if ran else ():      # (of particles that it has not seen it knows nothing)
        if not place.numbers == numbers != now or not counts(what):
            continue
        if not copied:
            if not behind_a_gap(what):
                return place, what
        elif bunched_in_front(what) == bunched_in_front(its):
            if place.continuous == copied.continuous:
                break
            if place.continuous or what.by_flag:
                return place, what
    return copied, its if copied else None


def bunched_in_front(what: Bunching | None) -> tuple[float, str] | None:
    """The RF that has bunched the beam, ``what`` is noted of (``Bunching.first_rf``);
    None: none that HELIX knows."""
    return what.first_rf if what and what.first_rf != BEFORE else None


def may_be_one_period(beam, clock: float) -> bool:
    """Whether the particles may be one period of ``clock`` [MHz] of a continuous
    beam (too few of them cannot tell)."""
    return _one_period(beam, clock, []) != 0.0


def bunched_by(beam, what: Bunching, moved: float = 0.0) -> None:
    """Of a beam that HELIX has not seen: RF has bunched it, as ``what`` says of a
    place ``moved`` [mm] in front of here.  Where the script has written another
    rate for these particles than that RF gave, it has cut nothing out of them."""
    if beam._rate_is in ("given", "stated") and not (what.stated or same_rate(number(beam.bunch_frequency), what.rate)):
        what = replace(what, piece=what.came_as)
    beam._by_flag, beam.bunching = 0.0, replace(what, told=True)
    note(beam, moved)


def behind_the_first_rf(beam, rate: float, given: bool, ref) -> None:
    """Of a beam that HELIX has not seen its caller says that it was injected
    continuous, and it is behind the first RF of the line, which makes bunches of
    ``rate`` [MHz]: they have that one here, and in front of that RF the charge of
    one period.  Also if a script has ``given`` them this rate; another one stays, for
    good.  So does the rate that was stated for the beam at the entrance, whose
    reference particle is ``ref``."""
    noted, stated = _noted(ref), 0.0
    if noted:
        stated = noted.stated or (noted.bunching.rate if noted.bunching and noted.bunching.stated else 0.0)
    if given and same_rate(number(beam.bunch_frequency), stated or rate):
        beam._rate_is = "stated" if stated else "clock"
    beam.follow_clock(stated or rate, stated=stated > 0.0)


def remember(beam) -> None:
    """Keep what RF has done to the beam for this place, as last noted; but not
    what a walk back has left (``Bunching.echo``) in place of what a run has."""
    place, what = beam._place, beam.bunching
    if what.echo and place in beam._places.of:
        return
    if not what.told and _put_in(beam, place):
        what = beam.bunching = replace(what, told=True)          # (behind a thin element, after a walk back: still those put in by hand)
        _mark(beam)
    beam._places = beam._places.and_(place, what)


def _put_in(beam, place: Place) -> bool:
    """Whether the particles are some that were put in by hand."""
    return _same(place, [p for p, w in beam._places.of.items() if w.told])


def _a_bunch(beam, told: bool = False, **what) -> Bunching:
    """What a beam is that has been a bunch in every run so far."""
    return Bunching(first_rf=BEFORE, rate=number(beam.bunch_frequency), told=told, by_flag=beam._by_flag, **what)


def leave(beam, undone: bool = False, echo: bool = False, unseen: bool = False) -> None:
    """At the end of a run, or of a walk back (``echo``).  In front of the first RF of the
    line, which that has ``undone``, the particles of a bunch tell whether it is
    one by its flag only; and the continuous beam where the caller says so.  If
    only its looks had told here that it is a bunch, they do again.  Of particles
    that HELIX had not seen (``unseen``) and that were walked back as a bunch, the
    next walk knows no more than this one did."""
    if undone and not beam._by_flag and (not beam.bunching or beam.bunching.first_rf == BEFORE):
        now = here(beam)
        whole = _one_period(beam, now.clock, [number(beam.bunch_frequency)])
        looks = [what.by_looks for place, what in beam._places.of.items() if what.by_looks and _same(now, [place])]
        if not beam.continuous:
            beam._by_flag = 0.0 if looks else whole or 0.0
        elif looks:
            beam.bunching = replace(beam.bunching or _a_bunch(beam), by_looks=looks[-1])
        elif whole:
            beam.follow_clock(whole)
            beam.bunching = _piece(whole, now.clock)
    if beam.bunching:
        still = dict(told=True, unseen=True) if unseen and beam.bunching.first_rf == BEFORE else {}
        note(beam, echo=echo, **still)               # (it may have a new reference particle)
        remember(beam)
    else:
        place = look(beam)
        if not (echo and place in beam._places.of):
            beam._places = beam._places.and_(place, _a_bunch(beam, told=_put_in(beam, place), echo=echo))
    beam._left = beam.ref


def look(beam) -> Place:
    """The place where the beam is now; of one that has been a bunch in every run
    so far also noted on its reference particle: a hook may keep a copy."""
    place = here(beam)
    if not beam.bunching:
        _note_on(beam.ref, Note(beam._number, place, None, _a_bunch(beam)))
    return place


def look_again(beam, before: Place) -> None:
    """After a hook on the way through a line: it may have set the flag, or the
    RF clock.  ``before``: where the beam was in front of the hook."""
    changed = (bool(beam.continuous), _numbers(beam.ref)[0]) != (before.continuous, before.clock)
    if changed and (beam.continuous or beam.bunching):
        take_up(beam, before=before)


def take_up(beam, injected_dc: bool = False, before: Place | None = None, back: bool = False) -> bool:
    """At the start of a run, or of a walk back (``back``; ``injected_dc``: of a
    beam that is said to have been continuous): what has RF done to this beam?
    Returns whether that is only a guess: no run has brought it here, of this beam
    or of the one whose reference particle it has.  A walk back does not keep a
    guess: with the same particles the next one begins like this one.

    What the last run left, unless the beam was put somewhere else since.  Where,
    these tell, the first of them first:

    * its particles, if a run began or ended with them, or passed the first RF;
      of particles that were put in by hand RF has done what was said of them
      then, so with another reference particle they tell nothing;
    * its reference particle, the one from there or a copy of it, also that of
      another ``Beam``; or one that was made by hand for the s of there;
    * its particles, if they are about those of there;
    * clock and energy.

    Walked back (``back``), the beam is known by its particles only.  Other ones
    than those that a run has brought to a place (the bunch that is wanted there,
    an array from another run), and such that are only about those of a place
    where neither a copy of the reference particle nor its s says that they are
    there (an array from the middle of the line), are particles that HELIX has
    not seen, in this beam as in a new one (:func:`_a_guess`).  Nothing counts of
    what the beam knows of any place but the bunch rate of the one that fits
    best, where the script has written none; and this returns True.  They are a
    bunch in all of the line, unless the caller says ``injected_dc``.

    Of particles that it has not seen, and that by these numbers may be
    different bunches, HELIX says for which it takes them.

    What a script has changed by hand there comes on top (:func:`_as_it_is`);
    also what a hook has changed on the way (``before``: :func:`look_again`).

    A rate that was set by hand stays, for good; not so one that the beam has had
    before or has here anyway: a script that saves it and puts it back states
    nothing, unless it was a stated one.  But where a script has made a bunch of
    the continuous beam, by taking the flag away, or HELIX can only guess which
    bunch it is, the rate that was written is that of the bunch.  The rate that
    was stated for another beam holds for this one where it goes on from there."""
    noted = _noted(beam.ref)
    done, dc = noted and noted.bunching, beam.continuous or beam.bunching or injected_dc
    now = here(beam)
    if not dc and (not done or noted.beam != beam._number and _as_noted(beam, now, noted) == 0):
        # a bunch from the start (it may have the reference of another beam)
        if done and beam._rate_is == "clock" and not noted.place.continuous and noted.place.numbers == now.numbers:
            _say("the reference particle of this beam is that of another one, its particles are not", beam, {round(done.rate, 6)})
        if beam._rate_is == "given":
            beam._rate_is = "stated"
        beam._created = beam._created[0], replace(beam._created[1], first_rf=BEFORE)
        here_before = noted is not None and _same(now, [noted.place])                # (a copy from the middle of a run)
        told = _put_in(beam, now) or not (here_before or _same(now, list(beam._places.of)))
        if noted and noted.bunch and noted.beam == beam._number and noted.place == now:           # (it goes on from there)
            beam._by_flag = noted.bunch.by_flag
        else:
            beam._by_flag = 0.0 if _short(beam, now, noted) else _as_it_is(beam, now, *_look_up(beam, now, noted, False)[:4]).by_flag
        unseen = told and not here_before
        if not (back and unseen):
            beam._places = beam._places.and_(now, _a_bunch(beam, told, unseen=unseen))
        return unseen
    written, others = number(beam.bunch_frequency), set()
    by_hand = beam._rate_is in ("put back", "given") and written > 0.0
    if before:
        place, was = before, beam.bunching or noted and noted.bunch or replace(beam._created[1], first_rf=BEFORE, by_flag=beam._by_flag)
        alike, known = _alike(beam, now, [before])[0], CERTAIN
    else:
        place, was, alike, known, others = _look_up(beam, now, noted, by_hand)
        if back and not now.continuous and _a_guess(place, now, alike, known):
            # (particles that HELIX has not seen: as in a new beam; with the rate that the script has written, or that of this place)
            rate = written if by_hand or beam._rate_is == "stated" else _as_it_is(beam, now, place, was, alike, known).rate
            place, was, alike, known, others = beam._created[0], Bunching(rate=rate), 0, 0, set()
            if beam._rate_is == "given":
                beam._rate_is = "stated"             # (a rate that the script has written with them is what it says of them)
    there, sure = _as_it_is(beam, now, place, was, alike, known), alike > 1 or known > 0
    unseen = place.continuous is None or was.unseen
    new = by_hand and beam._rate_is == "given" and not same_rate(written, was.rate)
    anew = by_hand and not now.continuous and not same_rate(written, there.rate) and (
        not sure or was.first_rf is None and place.continuous is not False and not same_rate(written, beam._created[1].rate))
    taken = was.stated and sure and not (new or anew)            # (it was stated for another beam)
    if beam._rate_is != "stated":
        beam._rate_is = "stated" if new and (was.stated or not same_rate(written, there.rate)) else "clock"
    if anew:
        there = Bunching(first_rf=BEFORE, rate=written, by_flag=there.by_flag)
    if beam._rate_is != "stated":
        left = beam.bunching or Bunching(rate=written)
        if beam.bunch_train and not (back and unseen) and (there.rf, there.train_rate) != (left.rf, left.train_rate) and (
                there.train_rate or left.stated or there.rate != left.rate):
            beam.bunch_train_frequency = there.train_rate or there.rate
        beam.follow_clock(was.rate if taken else there.rate, stated=taken)
    beam.bunching, beam._by_flag = there, there.by_flag
    note(beam, told=was.told or not (alike > 1 or before), unseen=unseen)
    if not (back and unseen):
        remember(beam)
    _say("this beam was injected continuous, and is used again with particles that HELIX has not seen", beam, others if there.first_rf else set())
    return unseen


def at_first_rf(beam, rate: float) -> Bunching:
    """A beam that is flagged continuous, and a bunch by the looks of its particles
    only, meets RF that would make bunches of ``rate`` [MHz] of a continuous one
    (0.0: another rate was stated for it).  Where that rate was stated it is the
    continuous beam that the flag says.  Else it is a bunch from here on, and if
    it would have another charge as a continuous beam, say so."""
    what = dict(by_looks=0.0, piece=beam.bunching.by_looks)
    if not beam.stated_rate:
        _say("this beam is flagged continuous, but its particles do not fill one RF period evenly", beam, {round(rate, 6)},
             "If the beam is a continuous one, give it particles that do, or")
    elif rate:
        what.update(first_rf=None, unbunched=_piece(beam.bunching.by_looks, _numbers(beam.ref)[0]).unbunched)
    note(beam, **what)
    return beam.bunching


def tell(beam, solver, period: float = 0.0) -> None:
    """In front of an element: tell the space-charge solver of which frequency
    [MHz] the particles are one period (``PicSolver.period_of``): of ``period``, or
    what is noted of the beam."""
    if hasattr(solver, "period_of"):
        its = getattr(beam, "bunching", None)
        solver.period_of = float(period or its and (its.by_looks or its.piece) or 0.0)


#: How well a place is known for the one where the beam is: by its particles or its reference; or by the s that a script has
#: given it, or by about the same particles; 0: by clock and energy only.
CERTAIN, LIKELY = 2, 1


def _as_it_is(beam, now: Place, place: Place, was: Bunching, alike: int, known: int) -> Bunching:
    """What RF has done to the beam that was at ``place``, where it had done
    ``was``, and is as it is ``now``: a script may have set the flag or the clock
    there, or changed the particles.  ``alike``: how well they agree with those
    of there (:func:`_alike`); ``known``: how well the place is.

    * What RF has bunched, or was created as a bunch, stays the bunch it was, with
      its charge.  Flagged continuous, it only gets the space charge of a
      continuous beam up to the next cavity.
    * What no RF has bunched stays the same piece of the continuous beam, with the
      charge of that.  Where the flag was taken away it is tracked as a bunch, also
      by RF, until it is set again (``Bunching.by_flag``).  With the same Δφ at
      another clock it is as many periods of that, as behind a FREQ card.
    * Other particles tell themselves which of the two they are
      (:func:`_one_period`), also those of a new beam.  So do particles that were
      changed or folded there, and now are one period.  A beam that is flagged
      continuous, and of which nothing else is known, is a bunch by their looks
      only then (``Bunching.by_looks``), until the flag is taken away.
    * Too few cannot tell: they are what is ``known`` of the place, or what the
      flag says.  Fewer than 200 cannot tell a long bunch from one period of the
      continuous beam: without the flag they are what the beam was there, if that
      is known to have been a bunch, or behind a lens."""
    lens, bunch = was.first_rf is None and place.continuous is False, was.first_rf is not None and not was.by_flag
    other = was.by_flag or was.by_looks or was.unbunched                         # (another period than the clock's)
    piece = other or (was.rate if was.first_rf or place.continuous is None else place.clock)
    times = now.clock / place.clock if alike == 2 and (was.by_looks or not bunch) else 1.0
    period = piece * times
    whole = 0.0 if bunch else period                 # MHz: the particles are one period of it; 0.0: they are a bunch
    behind = known and not now.continuous and (lens or bunch and place.continuous is not None)
    if (alike < 2 or _folded(beam, place)) and (now.continuous or whole or not alike):
        its = _one_period(beam, now.clock, [period, beam._created[1].rate], 200 if behind else 32)
        if its:
            whole = its
        elif its is None or lens and not now.continuous:                         # (behind a lens its ends are free)
            if (now.continuous or lens) and not (known or alike > 1 or bunch and beam._created[1].first_rf):
                whole = now.clock
        elif not alike:
            whole = 0.0
    if now.continuous and whole:
        if not (was.first_rf or lens) and whole == piece and _same_clock(now, place):
            return replace(was, rate=whole)
        return _piece(whole, now.clock)
    if lens and not now.continuous:
        return replace(was, unbunched=whole, rate=whole)
    looks, sure = 0.0, known or alike > 1            # (else the place is a guess)
    new = not (bunch and sure) or place.continuous is None                       # (no run has begun with them where the beam was created)
    if now.continuous and (new or was.by_looks) or was.by_looks and place.continuous is False and sure:
        looks = (other or place.clock) * times if sure else now.clock
    return replace(was if was.first_rf else Bunching(first_rf=BEFORE, rate=period), by_flag=whole, by_looks=looks)


def _piece(period: float, clock: float) -> Bunching:
    """A piece of the continuous beam, one period of a frequency [MHz] long."""
    return Bunching(unbunched=0.0 if abs(period - clock) <= 1e-9 * clock else period, rate=period)


def _look_up(beam, now: Place, noted: Note | None, by_hand: bool) -> tuple[Place, Bunching, int, int, set]:
    """The place that fits ``now`` best, of those the beam remembers and the one
    noted on its reference particle; what RF had done there; how well the
    particles agree; how well this place is known; and, where it is not, for what
    else they could be taken: the other bunch rates [MHz]."""
    at, done = (noted.place, noted.bunching) if noted else (None, None)
    if at and not done:
        done = noted.bunch or Bunching(rate=noted.stated or at.clock, stated=noted.stated > 0.0)
        if noted.beam == beam._number and not (noted.bunch or noted.stated):
            done = beam._created[1]                  # (what it was created as, if it has been a bunch since)
    given = beam.bunch_frequency if by_hand and not same_rate(beam.bunch_frequency, beam._created[1].rate) else -1.0
    says = at is not None and at.numbers == now.numbers                          # the reference is as it was there ...
    left = (at is not None and beam.ref is beam._left                            # ... or as the last run left it: only the
            and at.numbers[:2] == now.numbers[:2] and now.s in (at.s, 0.0))      # particles were put somewhere else
    places = [*([(at, done)] if at else []), *reversed(beam._places.of.items()), beam._created]

    def fit(alike: int, place: Place, what: Bunching) -> tuple:
        start = says and at.continuous is None and what.told and what.first_rf in (None, BEFORE)      # (its start, flagged or not)
        same = replace(done, first_rf=what.first_rf) if start else done
        reference = says and place.numbers == at.numbers and (what.rf, what.stated) == (same.rf, same.stated)
        numbers, flag = _as_far(now, place), (place.continuous is not False) == now.continuous or (
            place.continuous is None and what.first_rf is not None)              # (a bunch from the start, flagged or not)
        at_s = numbers > 0 and now.s != 0.0 and abs(place.s - now.s) < 1e-3      # (0: every new one has that)
        said = 2 * reference or int(at_s)
        agree = flag or reference and alike > 2 and beam.ref is not beam._left   # (a copy made after a hook had set the flag)
        particles, again = alike if alike > 2 - left else 0, 0                   # (2: a cavity that sets the clock leaves the phases)
        if what.told and not (left or reference and flag) and (says or place.numbers != now.numbers):
            particles, again = 0, particles
        similar = alike == 1 and flag                                            # (a bunch may be about as long as the continuous beam was)
        return (bool(particles or again or said * agree or reference or similar  # an unknown bunch is not taken for a piece of
                     or not what.unbunched),                                     # a continuous beam
                particles, said * agree, again, said, similar, numbers, alike, same_rate(what.rate, given), flag)

    alike = _alike(beam, now, [place for place, _ in places])
    if at and not alike[0]:
        alike[0] = _taken_out(beam, now, noted)
    fits = [fit(a, *k) for a, k in zip(alike, places, strict=True)]
    i = fits.index(max(fits))                        # of equals the reference's own, then the last used
    _, particles, _, again, said, similar, numbers, _, rate, _ = fits[i]
    place, what = places[i]
    home = place.continuous is None and what.first_rf is not None and place.numbers == now.numbers     # (a bunch from the start, there)
    known = CERTAIN if particles or again or said == 2 or home else LIKELY * bool(said or similar)
    if known == CERTAIN or similar or rate or beam.stated_rate or by_hand and not known:
        return place, what, alike[i], known, set()
    rivals = [what for (place, what), f in zip(places, fits, strict=True)
              if (f[1:] == fits[i][1:] if said else numbers < 2 or f[6] == numbers)
              and not (place.continuous is None and any(p.numbers == place.numbers for p in beam._places.of))]      # (a run began there)
    return place, what, alike[i], known, {round(k.rate, 6) for k in rivals} - {round(what.rate, 6)}


def _same_clock(a: Place, b: Place) -> bool:
    return abs(a.clock - b.clock) <= 0.01 * b.clock      # (a detuned cavity's reference has its own frequency)


def _as_far(a: Place, b: Place) -> int:
    """How well RF clock and energy agree.  0: another clock; 1: the same; 2: the
    energy too, to 0.1 %; 3: exactly."""
    if not _same_clock(a, b):
        return 0
    off = abs(a.energy - b.energy)
    return 1 + (off <= 1e-3 * abs(b.energy)) + (off <= 1e-9 * abs(b.energy))


def _alike(beam, now: Place, places: list[Place]) -> list[int]:
    """How well the particles agree with those at each of the places.  4: they are
    the same, also if some were taken out; 3: the same, all shifted together; 2:
    they have the same phases, at another clock; 1: they arrive at about the same
    times; 0: they are others."""
    alike = [4 * (place.phases == now.phases and _same_clock(now, place)) for place in places]
    if not any(alike):
        alike = [2 * (place.phases == now.phases) or times for place, times in zip(places, _same_times(now, places), strict=True)]
    if max(alike) < 2:
        then = np.frombuffer(b"".join(place.phases for place in places))
        found, alive, i = np.isin(then, beam.particles[beam.alive_mask, 4]), np.isfinite(then), 0
        for k, place in enumerate(places):
            its = slice(i, i := i + len(place.phases) // 8)
            if 0 < min(np.count_nonzero(alive[its]), 3) <= np.count_nonzero(found[its]):
                alike[k] = 4 if _same_clock(now, place) else 2
    return alike


def _a_guess(place: Place, now: Place, alike: int, known: int) -> bool:
    """Whether the particles are none that the beam knows: others than those of any
    place; or only about those of ``place``, where neither a copy of the reference
    particle nor its s says that they are there."""
    return alike < 1 or alike < 2 and not (known == CERTAIN or bool(known) and now.s != 0.0 and abs(place.s - now.s) < 1e-3)


def _as_noted(beam, now: Place, noted: Note) -> int:
    """How well the particles agree with those of the place that is noted on a reference particle."""
    return _alike(beam, now, [noted.place])[0] or _taken_out(beam, now, noted)


def _taken_out(beam, now: Place, noted: Note) -> int:
    """The same where they are a few of those: the reference particle knows all of
    them.  Most have the phase of one of those, to the last digit; not so another
    bunch that a script has given a copy of it."""
    its = beam.particles[beam.alive_mask, 4]
    if noted.phases is None or 2 * np.count_nonzero(np.isin(its, noted.phases)) <= len(its):
        return 0
    return 4 if _same_clock(now, noted.place) else 2


def _same(now: Place, places: list[Place]) -> bool:
    """Whether they are the particles of one of the places (after a walk back they are to rounding)."""
    return any(place.phases == now.phases for place in places) or 3 in _same_times(now, places)


def _same_times(now: Place, places: list[Place]) -> list[int]:
    """How well the arrival times agree with those at each of the places.  3: all
    are shifted together; 1: they are about the same; 0: they are others."""
    times, n = [0] * len(places), len(now.phases) // 8
    same = [k for k, place in enumerate(places) if len(place.phases) == 8 * n]
    if n > 1 and same:
        x = np.frombuffer(now.phases) / now.clock
        y = np.frombuffer(b"".join(places[k].phases for k in same)).reshape(-1, n) / np.array([[places[k].clock] for k in same])
        alive = np.isfinite(x) & np.isfinite(y)                  # here and there
        n = np.count_nonzero(alive, axis=1)
        x, y = (np.where(alive, a, 0.0) for a in (x, y))
        x, y = (np.where(alive, a - a.sum(axis=1, keepdims=True) / np.maximum(n, 1)[:, None], 0.0) for a in (x, y))
        together = (n > 1) & (abs(x - y).max(axis=1) <= 1e-9 * abs(y).max(axis=1))
        xx, xy, yy = ((a * b).sum(axis=1) for a, b in ((x, x), (x, y), (y, y)))
        about = (n > 7) & (0.9 * yy < xy) & (xy < 1.1 * yy) & (xy * xy > 0.9 * xx * yy)          # (fewer are alike by chance)
        for k, t in zip(same, np.where(together, 3, about), strict=True):
            times[k] = int(t)
    return times


def _one_period(beam, clock: float, its: list[float], least: int = 32) -> float | None:
    """Of which frequency [MHz] the particles are one period of a continuous
    beam: one of ``its`` rates, or the clock if they are not much longer than one
    period of that; 0.0: of none, they are a bunch; None: fewer than ``least``
    different ones cannot tell, unless they are too short for all of these.

    They fill the period evenly, or more than it by their energy spread: none of
    its first harmonics is in their density, to 10 % and as well as so many
    different phases can tell (20 / n: once in 10^8 beams by chance; a small file
    may have been repeated).  Nor has RF modulated their energies: that would be
    one harmonic in them, with half of their variance, where the space charge of
    free ends has at most 0.31 of it."""
    phi, dw = np.asarray(beam.particles[beam.alive_mask, 4:6], float).T
    if len(phi) == 0:
        return None
    with np.errstate(all="ignore"):                  # (of particles that are not finite)
        long, dw = math.sqrt(12.0) * phi.std() / 360.0 / clock, dw - dw.mean()   # (of what is filled evenly, in 1/MHz)
        rates = [f for f in dict.fromkeys([clock, *its]) if f in its or np.ptp(phi) < 450.0]

        def filled(n: int) -> float | None:
            fits = [f for f in rates if long * f > 1.0 - 2.5 / math.sqrt(n)]
            if n < least and fits:
                return None
            for f in sorted(fits, key=lambda f: abs(math.log(long * f))):
                wave = turn = np.exp(1j * np.radians(phi * (f / clock)))
                for _ in range(8):
                    if not (abs(wave.mean()) ** 2 < 0.01 + 20.0 / n
                            and abs(wave @ dw) ** 2 <= (1.0 / 3.0 + 20.0 / n) * len(phi) * (dw @ dw)):
                        break
                    wave = wave * turn
                else:
                    return f
            return 0.0

        found = filled(len(phi))
        different = len(np.unique(phi)) if found == 0.0 else len(phi)
        return filled(different) if different < len(phi) else found


def _short(beam, now: Place, noted: Note | None) -> bool:
    """Whether the particles are far from filling a period of any of the rates
    that the beam may have here, as most bunches are: at a glance."""
    phi, what = np.frombuffer(now.phases), noted and (noted.bunching or noted.bunch) or Bunching()
    phi = phi[np.isfinite(phi)]                      # (32 of an even beam within half a period: once in 10^8)
    top = max(now.clock, number(beam.bunch_frequency), what.rate, what.unbunched, what.by_flag, *beam._its_rates)
    return len(phi) >= 32 and np.ptp(phi) * top < 180.0 * now.clock


def _folded(beam, place: Place) -> bool:
    """Whether particles that were farther out at ``place`` than any is now are
    in the beam still, whole periods of the clock nearer."""
    now, was = beam.particles[beam.alive_mask, 4], np.frombuffer(place.phases)
    if len(now) == 0:
        return False
    out, now = np.mod(was[(was < now.min()) | (was > now.max())], 360.0), np.sort(np.mod(now, 360.0))
    i = np.searchsorted(now, out)
    off = np.minimum(abs(now[i % len(now)] - out), abs(now[i - 1] - out))
    return len(out) > 0 and np.count_nonzero(np.minimum(off, 360.0 - off) < 1e-6) >= min(len(out), 3)


def _say(why: str, beam, others: set, how: str = "To say what they are, put the beam back with a copy of the reference particle it had "
         "there (beam.ref.copy()), or") -> None:
    """Warn that this bunch could also be one of ``others`` [MHz]; at the line of
    the script that has started the run."""
    others = others - {round(number(beam.bunch_frequency), 6)}
    if others:
        level, frame = 1, sys._getframe()
        while frame.f_back and frame.f_globals.get("__name__", "").startswith("linac_gen."):
            level, frame = level + 1, frame.f_back
        warnings.warn(
            f"{why}: they are taken for one bunch of {beam.bunch_frequency:g} MHz, with the charge of that, not of "
            f"{' or '.join(f'{f:g}' for f in sorted(others))} MHz.  {how} state its bunch rate (beam.state_rate(MHz), or "
            "bunch_frequency_MHz in the beam's settings).", stacklevel=level)
