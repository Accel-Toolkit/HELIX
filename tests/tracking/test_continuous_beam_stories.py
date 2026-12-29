"""One Beam object that is used again and again.

What RF has done to a beam that was injected continuous (its charge, which
piece of the beam its particles are, how far back the RF is that bunched it)
has to be that of the place where the beam is; also where a script puts it back
to its start, to an exit or to a place in between, with a copy of its reference
particle or by hand, in any order.

A random story of one beam, therefore: a line in one to three pieces (lenses,
FREQ cards, cavities that are off and on, field maps, a harmonic buncher);
tracked on, in turns, back, stopped or broken off and gone on with; the
particles kicked, some of them taken out, put back, drawn anew, or replaced by
others; the flag
``continuous`` as it was there, forgotten, or set by force, also by a hook; a
rate stated, or put back with the rest, or in the wrong place, as a number or as
an array without dimension; the beam copied, pickled, or taken over by another
Beam object, a new one or one that has had others in it, also some with a stated
rate.  Some of the beams are created as a bunch: RF does not change their charge,
nor does the flag.  In a part of the stories the RF of the line has another
frequency from run to run and accelerates, particles are lost and stay in the
array, the beam is longer than a period by its energy spread, and its first run
is one as a bunch.  In others the beam is flagged continuous and does not fill
its period: a bunch by the looks of its particles only, about which HELIX has to
say the same at the same RF however the beam has come there.  At every step a
new beam that is told what it is runs along with it: bit for bit the same, and
without another warning; and the beam remembers every place where one of its
runs began or ended."""
from __future__ import annotations

import collections
import copy
import itertools
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pytest

from linac_gen.core import bunching
from linac_gen.core.beam import Beam
from linac_gen.core.bunching import BEFORE, Bunching
from linac_gen.core.config import SpaceChargeConfig
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.elements.drift import Drift
from linac_gen.elements.field_map import FieldMap
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.lattice_commands import Freq
from linac_gen.elements.rf_gap import RFGap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel

F0, W0 = 162.5, 2.1
#: A beam at one place, as a script keeps it (its particles, a copy of its reference, its flag, its rate); then what is true
#: there: whether it was tracked as a continuous one, what RF had done to it, and what of the line comes next (piece, element);
#: and which particles are lost.
State = collections.namedtuple("State", "p ref flag rate dc bunching next lost")


def _lens(name, f):
    x, z = np.linspace(-30.0, 30.0, 3), np.linspace(0.0, 20.0, 21)
    fd, flat = FieldMapData(z=z, frequency=f), np.zeros((3, 3, 21))
    fd.channels[Channel.STAT_E] = FieldChannel(geometry=7, x=x, y=x, z=z, Fx=flat, Fy=flat.copy(), Fz=np.full((3, 3, 21), 1e-9))
    return FieldMap3D(name=name, length=20.0, field_data=fd, scale=1.0, phase=-90.0, frequency=f, aperture=500.0, n_steps=20)


def _cavity(name, f, volt, how):
    if "map" in how:
        z = np.linspace(0.0, 20.0, 41)
        ez = volt * 1e3 * np.pi / 40.0 * np.sin(np.pi * z / 20.0)
        return FieldMap(name, length=20.0, field_data=FieldMapData(z=z, Ez=ez, symmetry="1d"), scale=0.0 if "off" in how else 1.0,
                        phase=-90.0, frequency=f, aperture=500.0, n_steps=20)
    gap = RFGap(name=name, voltage=0.0 if how == "0 V" else volt, phase=-90.0, frequency=f, aperture=1e3)
    gap.voltage_rel = -1.0 if how == "failed" else 0.0
    return gap


def _elements(r, f=None):
    f, clock, out = f or float(r.choice([325.0, 162.5, 81.25, 487.5])), F0, []

    def add(kind, *a):
        name = f"{kind}{len(out)}"
        out.append({"D": lambda: Drift(name=name, length=float(r.uniform(5, 60)), aperture=1e3), "F": lambda: Freq(name, *a),
                    "L": lambda: _lens(name, *a), "C": lambda: _cavity(name, *a)}[kind]())
        if kind != "D":
            add("D")
    add("D")
    for _ in range(int(r.integers(0, 4))):
        what = str(r.choice(["card", "lens", "0 V", "failed", "map off", "card back"]))
        clock = {"card back": F0, "lens": clock}.get(what, f)
        add(*{"card": ("F", f), "card back": ("F", F0), "lens": ("L", clock)}.get(what, ("C", f, 0.004, what)))
    if r.random() < 0.15:
        add("C", 2 * f, 0.002, "gap")                    # a harmonic buncher in front of the main RF
    add("C", f, float(r.uniform(0.002, 0.012)), str(r.choice(["gap", "gap", "map"])))
    if r.random() < 0.3:
        add("C", f, 0.004, "gap")
    if r.random() < 0.6:
        add("F", F0)
    return out


def _wide_elements(seed, f):
    """The same line at another frequency; some of its gaps accelerate, and some of its drifts are narrow."""
    out, r = _elements(np.random.default_rng([seed, 5]), f), np.random.default_rng([seed, 6])
    for e in out:
        if type(e) is RFGap and r.random() < 0.4:
            e.phase = -30.0
        if type(e) is Drift and r.random() < 0.25:
            e.aperture = 2.2
    return out


def _particles(r, n, blurred=0.0):
    p = r.normal(0.0, 1.0, (n, 6))
    p[:, 4], p[:, 5] = r.uniform(-180.0, 180.0, n), 1e-3 * p[:, 5]
    if blurred:
        p[:, 4] += r.normal(0.0, blurred, n)
    return p


def _phases(p, lost):
    every = max(1, len(p) // 32)
    return np.where(lost[::every], np.nan, p[::every, 4])


def _is(b):
    """What the beam is: its flag and its rate; of a beam that no RF has bunched the frequency of which it is one period; the RF that has;
    whether only its looks have told that it is a bunch."""
    what = b.bunching or Bunching()
    piece = what.unbunched or b.continuous and not what.first_rf and b.ref._clock
    return b.continuous, b.bunch_frequency, piece, what.first_rf if what.first_rf != BEFORE else None, what.by_looks


def _what(b):
    """What RF has done to a beam that has run: nothing, if it was created as a bunch."""
    return b.bunching or Bunching(rate=float(b.bunch_frequency), first_rf=BEFORE, train_rate=b.bunch_train * b.bunch_train_frequency,
                                  stated=b.stated_rate > 0.0, by_flag=b._by_flag)


def _by_hand(ref, s):
    return ReferenceParticle(species=PROTON, w_kin=ref.w_kin, frequency=ref.frequency, phi_s=ref.phi_s, s=s)


_BUNCH = np.array([1.0, 1.0, 1.0, 1.0, 8.0, 1e-3])         # (short at every clock and rate: so few particles cannot tell a long one)


class _BrokenOff(Exception):
    pass


class _Story:
    short = 0.05                                         # (so few cannot tell 0.6 periods from a full one, of a harmonic)

    def __init__(self, seed, wide=False, uneven=False):
        self.uneven, self.r5 = uneven, np.random.default_rng([seed, 7])
        r, self.r2, self.r3 = np.random.default_rng(seed), np.random.default_rng([seed, 2]), np.random.default_rng([seed, 3])
        self.r4, self.wide, self.few = np.random.default_rng([seed, 4]), wide, 50 if wide else 30     # (no fewer than 32 stay: those can
        # tell whether they fill a period)
        self.r, self.born, self.written = r, seed % 7 == 3 and not uneven, 0.0        # (born: created as a bunch)
        self.blurred = float(self.r4.choice([0.0, 4.0, 12.0])) if wide else 0.0
        lines = [_wide_elements(seed, f) for f in self.r4.choice([325.0, 162.5, 81.25, 487.5], 3, replace=False)] if wide else [_elements(r)]
        self.current, self.stated, self.log = float(r.choice([0.0, 0.0, 20.0])), 0.0, []
        drifts = [i + 1 for i, e in enumerate(lines[0][:-1]) if type(e) is Drift]
        cuts = sorted({int(c) for c in r.choice(drifts, min(len(drifts), int(r.integers(0, 3))), replace=False)}) if drifts else []
        self.lines = [(line, [line[a:b] for a, b in zip([0] + cuts, cuts + [len(line)], strict=True)]) for line in lines]
        self.elements, self.pieces = self.lines[0]
        self.start = None
        b = self.beam = self.injected()
        self.start = self.here = State(b.particles.copy(), b.ref.copy(), b.continuous, F0, b.continuous,
                                       Bunching(rate=F0, first_rf=BEFORE, by_looks=F0) if uneven else Bunching(rate=F0), (0, 0), b.lost.copy())
        self.states, self.others, self.last = [self.start], [], None
        self.foreign, self.foreign_start = {
            True: _particles(r, b.n_particles, self.blurred), False: r.normal(0.0, 1.0, (b.n_particles, 6)) * _BUNCH}, None
        self.foreign[True][:2, 4] = -179.9, 179.9            # (they fill the period)
        if wide and not self.born and self.r4.random() < 0.3:            # (the first run is one as a bunch)
            b.continuous, self.here = False, self.start._replace(flag=False)

    def injected(self):
        b = Beam(ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0), 100 if self.current else 60 if self.wide else 40, self.current)
        b.particles[:], b.continuous = _particles(self.r, b.n_particles, self.blurred), not self.born
        b.particles[:, 4] *= 0.2 if self.born else self.short if self.uneven else 1.0
        return b

    def lattice(self, elements, whole_line=None):
        lat, whole = Lattice(), Lattice()
        for e in elements:
            lat.add(e)
        for e in whole_line or self.elements:
            whole.add(e)
        lat.part_of = whole
        return lat

    def new_beam(self, st, back=False):
        """A new beam that is told what the state ``st`` is.  A script makes a bunch of the continuous beam by taking the flag away,
        and as long as no RF has acted on that the flag makes the continuous beam of it again; by setting it for another bunch it
        makes nothing else of that.  (On the way back this one has to know that it is a bunch, and where it does not look like one.)"""
        b, is_, clock = self.beam, st.bunching, float(st.ref._clock or st.ref.frequency)
        if st.ref.bunching and not st.ref.bunching.bunching and st.ref.bunching.beam != b._number:
            is_ = replace(is_, stated=False)             # (the rate that was stated for a bunch from the start: another beam does not have it)
        if not (st.dc or is_.unbunched or is_.first_rf):
            is_ = replace(is_, first_rf=BEFORE, rate=b._number != st.ref.bunching.beam and self.written or is_.rate)         # (another
            # beam does not know that this one was created as a bunch: what is written may be its rate)
        elif st.dc and not st.flag and not is_.first_rf:
            is_ = Bunching(rate=self.written or is_.rate, first_rf=BEFORE, by_flag=is_.unbunched or clock,
                           train_rate=self.written or is_.unbunched or clock)              # (with a stated rate at whole RF periods)
        elif st.flag and is_.by_flag:
            is_ = Bunching(unbunched=is_.by_flag * (is_.by_flag != clock), rate=is_.rate if is_.stated else is_.by_flag, stated=is_.stated)
        elif st.dc and (not st.flag or self.has_told_a_bunch(st, b.ref) is True):
            is_ = replace(is_, by_looks=0.0)             # (the script says that it is a bunch, or has said so before; not its looks)
        w = Beam(ReferenceParticle(species=PROTON, w_kin=W0, frequency=float(is_.rate or F0)), len(st.p), self.current)
        w.particles[:], w.lost[:], w.continuous, w.ref = st.p, st.lost, st.flag, b.ref.copy()
        w.ref.bunching = None                            # (what ``b`` knows)
        if self.stated or is_.stated:                    # (for this beam; or for another one, there)
            w.state_rate(self.stated or is_.rate)
        w.bunch_train, w.bunch_train_frequency = b.bunch_train, b.bunch_train_frequency
        if b.bunch_train and not self.stated:
            w.bunch_train_frequency = float(is_.train_rate or is_.rate)
        if (st.flag or back or is_.unbunched or is_.first_rf != BEFORE or is_.by_flag or is_.by_looks
                or bunching._one_period(w, clock, [w.bunch_frequency, float(w._created[1].rate)])):
            bunching.note(w, unbunched=is_.unbunched, first_rf=is_.first_rf, by_flag=is_.by_flag, by_looks=is_.by_looks,
                          piece=is_.piece, came_as=is_.came_as, dc_end=is_.dc_end)
        return w

    def has_told_a_bunch(self, st, ref):
        """Whether this beam has been here as a bunch with these particles, without its flag, and its reference does not tell more: that
        only its looks had said so, or a rate that was stated; None: both have been."""
        b, places, noted = self.beam, self.beam._places.of, ref.bunching
        if not (places and st.bunching.by_looks) or noted and (noted.bunching or noted.stated):
            return False
        alike = bunching._alike(b, bunching.here(b), [*places])
        looks = {what.by_looks > 0.0 for what, a in zip(places.values(), alike, strict=True) if a > 1}
        return None if len(looks) > 1 else looks == {False}

    # What a script does to the beam between two runs: each returns the state that it is in then.
    def on(self):
        return self.here

    def kick(self):
        b = self.beam
        b.particles[:, 1] += 0.05
        b.particles[:, 4] += float(self.r.uniform(0.05, 0.2)) * (not b.continuous)
        return self.here._replace(p=b.particles.copy())

    def some_taken_out(self):
        b = self.beam
        if b.n_alive < self.few:
            return self.here
        left = self.r.random(b.n_particles) < 0.8
        if b.lost.any() and self.r4.random() < 0.5:
            left = ~b.lost                               # (the lost ones)
        b.particles, b.lost = b.particles[left], b.lost[left]
        return self.here._replace(p=b.particles.copy(), lost=b.lost.copy())

    def turn(self):
        self.beam.ref.s = 0.0
        return self.here._replace(next=(0, 0))

    def rate(self):
        """It is stated; by hand that is no statement where the beam has it anyway."""
        b, self.stated = self.beam, float(self.r.choice([162.5, 325.0, 81.25]))
        if self.stated in (F0, self.here.bunching.rate, b.bunch_frequency) or self.r.random() < 0.5 or self.stated in b._its_rates:
            b.state_rate(self.stated)
        else:
            b.bunch_frequency = self.stated
        return self.here

    def copy(self):
        self.beam = copy.deepcopy(self.beam) if self.r.random() < 0.5 else pickle.loads(pickle.dumps(self.beam))
        return self.here

    def taken_over(self):
        """By another Beam object, one that never ran or one of before: its particles, its reference, its flag.  A new one may be made
        with the reference, and it has the rate that was stated for this one, too, as long as it goes on from there; or it is stated
        for that one as well."""
        r, b = self.r, self.beam
        o, its = self.others.pop(int(r.integers(len(self.others)))) if self.others and r.random() < 0.5 else (None, 0.0)
        self.others.append((b, self.stated))
        if r.random() < 0.5:                             # it comes from a worker process
            b = pickle.loads(pickle.dumps(b))
        ref = b.ref if r.random() < 0.5 else b.ref.copy()
        if o is None and r.random() < 0.5:
            o = Beam(ref=ref, n_particles=len(b.particles), current=self.current)
        o = o or self.injected()
        o.particles, o.lost, o.ref, o.continuous = b.particles.copy(), b.lost.copy(), ref, b.continuous
        st = self.here
        if self.stated or st.bunching.stated:            # (its neighbours are at whole RF periods, which nobody but that beam knows)
            o.bunch_train, o.bunch_train_frequency = b.bunch_train, b.bunch_train_frequency
            if its or r.random() < 0.5:
                its = self.stated or st.bunching.rate
                o.state_rate(its)
        self.beam, self.stated = o, its
        return self.some_taken_out() if r.random() < 0.3 else st

    def drawn_anew(self):
        r, b = self.r, self.beam
        b.particles, b.continuous = _particles(r, len(self.start.p), self.blurred), True
        b.lost = np.zeros(len(b.particles), dtype=bool)
        b.ref = self.start.ref.copy() if r.random() < 0.5 else _by_hand(self.start.ref, 0.0)
        is_ = replace(self.start.bunching)               # (as those of the start are, but not these: nothing was said of them)
        if self.uneven and self.r5.random() < 0.7:       # (which bunch of several they are, only a copy tells)
            b.particles[:, 4] *= self.short
            if any(what.rate != F0 or what.first_rf not in (None, BEFORE) for what in [*b._places.of.values(), b._created[1]]):
                b.ref = self.start.ref.copy()
        elif self.uneven:                                # (now they do fill the period)
            is_ = Bunching(rate=F0)
        return self.start._replace(p=b.particles.copy(), flag=True, dc=True, bunching=is_)

    def particles_alone(self):
        """Those of the start, if nothing on the way has accelerated."""
        b = self.beam
        if b.ref.frequency != F0 or b.ref.w_kin != W0 or self.unclear(self.start):
            return self.here
        b.particles, b.lost, b.ref.s = self.start.p.copy(), np.zeros(len(self.start.p), dtype=bool), 0.0
        b.continuous = bool(self.r.random() < 0.7) or b.continuous
        return self.start._replace(flag=b.continuous)

    def foreign_ones(self):
        """Particles from elsewhere, always the same (new ones where the beam has got to know them as its own, or as a bunch and they are
        continuous now): at one of its places, with a copy of the reference of there.  They are the piece or the bunch that the beam was
        there, with the rate that was stated there.  But those that fill one period of the clock are a piece of the continuous beam, and
        those of a bunch are none that lacks its flag only."""
        b, st = self.beam, self.states[int(self.r.integers(len(self.states)))]
        b.particles, b.lost, b.ref, b.continuous = self.foreign[st.flag].copy(), np.zeros(len(self.start.p), dtype=bool), st.ref.copy(), st.flag
        phases, is_, clock = bunching.here(b).phases, st.bunching, float(st.ref._clock or st.ref.frequency)
        st = st._replace(lost=b.lost.copy())
        if any(o.phases == phases and (not what.told or st.flag and what.first_rf or what.by_looks != is_.by_looks)
               for o, what in b._places.of.items()):
            b.particles[2:, 4] = self.r3.uniform(-180.0, 180.0, len(b.particles) - 2) if st.flag else self.r3.normal(0.0, 8.0, len(b.particles) - 2)
        if st.flag and (is_.first_rf or is_.unbunched not in (0.0, b.ref.frequency)):
            is_ = Bunching(rate=is_.rate, train_rate=clock, stated=True) if is_.stated else Bunching(rate=clock)
        elif is_.by_flag:
            is_ = replace(is_, by_flag=0.0)
        return st._replace(p=b.particles.copy(), bunching=is_)

    def foreign_ones_alone(self):
        """Put back once more where they were at the last time, but nothing else is."""
        b, st = self.beam, self.foreign_start
        if st is None or b.ref.frequency != st.ref.frequency or b.ref.w_kin != st.ref.w_kin or b.continuous != st.flag or self.unclear(st):
            return self.here
        b.particles, b.lost = st.p.copy(), np.zeros(len(st.p), dtype=bool)
        if self.r.random() < 0.5:
            b.ref.s = 0.0
        return st

    def known(self, st, p=None, lost=None):
        """What the beam remembers of the places that look like this one: the flag it had there, and what RF had done to it.  (With
        particles ``p`` that are not quite those of there, s may have to tell.)"""
        exact, p, lost = p is None, st.p if p is None else p, st.lost if p is None else lost
        q = bunching.Place(_phases(p, lost).tobytes(), st.ref._clock, st.ref.w_kin, st.ref.s, st.dc)

        def looks_like_it(o):
            return o.phases == q.phases or not exact and (
                abs(o.s - q.s) < 1e-3 or bunching._same_times(q, [o])[0] or np.isin(np.frombuffer(o.phases), p[~lost, 4]).sum() > 2)
        return {(o.continuous, what) for o, what in self.beam._places.of.items()
                if abs(o.clock - q.clock) < 0.01 * q.clock and looks_like_it(o)}

    def unclear(self, st, p=None, lost=None):
        """The beam does not remember this place, or another that looks the same and where RF had not done the same; or the particles were
        put in there by hand, and are no new ones of the start: only a copy of the reference tells which it is."""
        known, exact, stated = self.known(st, p, lost), p is None, not self.stated
        q = bunching.Place(_phases(st.p if exact else p, st.lost if exact else lost).tobytes(), st.ref._clock, st.ref.w_kin, st.ref.s, st.dc)
        return ({(flag, what.rf, what.by_looks, what.by_flag, stated and what.stated) for flag, what in known}
                != {(st.dc, st.bunching.rf, st.bunching.by_looks, st.bunching.by_flag, stated and st.bunching.stated)}
                or len(known) > 1 or not (exact or st.ref.s)
                or self.uneven and any((o.continuous, what.by_looks) != (st.dc, st.bunching.by_looks) and bunching._same_times(q, [o])[0]
                                       for o, what in self.beam._places.of.items())                  # (in front of a gap they are the same)
                or any(what.told for _, what in known) and st.bunching.rf != self.start.bunching.rf)

    def put_back(self):
        """To one of its states, with a copy of the reference of there or by hand."""
        r, b = self.r, self.beam
        st = self.states[int(r.integers(len(self.states)))]
        p, lost, exact = st.p.copy(), st.lost.copy(), r.random() < 0.6
        if not exact and r.random() < 0.5 and np.count_nonzero(~lost) >= self.few:
            left = r.random(len(p)) < 0.8
            p, lost = p[left], lost[left]
        elif not exact:
            p[:, 1] += 0.05
            p[:, 4] += float(r.uniform(0.05, 0.2)) * (not st.dc)
        before, b.particles, b.lost = (b.particles, b.lost), p, lost.copy()
        if self.has_told_a_bunch(st, st.ref) is None:    # (not even a copy tells)
            b.particles, b.lost = before
            return self.here
        new_ones = not exact and st.flag and st.bunching.first_rf and bunching._one_period(b, st.ref._clock, [F0, st.bunching.rate])      # (so they look)
        how = "a copy" if new_ones or self.unclear(st, *(() if exact else (p, lost))) else str(r.choice(["a copy", "a new one", "in place", "the start's, changed"]))
        s = st.ref.s if not exact or r.random() < 0.5 else 0.0
        if how == "a copy":
            b.ref = st.ref.copy()
        elif how == "a new one":
            b.ref = _by_hand(st.ref, s)
        else:
            if how == "the start's, changed":
                b.ref = self.start.ref.copy()
            b.ref.frequency, b.ref.w_kin, b.ref.phi_s, b.ref.s = st.ref.frequency, st.ref.w_kin, st.ref.phi_s, s
        # (the flag may be another one, unless it has been here with that too, also in front of the hook that took the snapshot; or this is
        # the start of another Beam object, or one that no run has begun at with this flag: neither its particles nor its reference tell
        # more than the flag does)
        flag = str(r.choice(["as there", "as there", "forgotten", "set"])) if exact or how == "a copy" else "as there"
        new, known = {"as there": st.flag, "forgotten": b.continuous, "set": True}[flag], self.known(st, *(() if exact else (p, lost)))
        if new != st.flag and (any(there == new for there, _ in known) or how == "a copy" and st.ref.bunching.place.continuous is new
                               or st is self.start and not self.known(st) and not (self.born and b._number == st.ref.bunching.beam)):
            flag, new = "as there", st.flag
        b.continuous = new
        if flag == "as there" and r.random() < 0.3:      # (where one was stated, this is stated then)
            b.bunch_frequency = self.a_number(st.rate)
            self.stated, self.written = self.stated and st.rate, st.rate * (self.written > 0.0 and st.rate != b._created[1].rate)
        return st._replace(p=p.copy(), lost=lost, flag=b.continuous)

    def a_number(self, f):
        """As the script has it, or as it comes from a file."""
        return np.array(f) if self.r3.random() < 0.3 else f

    # ------------------------------------------------------------------
    def step(self, what):
        self.log.append(what)
        if (what == "back" and (self.last is None or self.beam.continuous)
                or what == "taken over" and not self.beam.bunching):      # (one that was a bunch in every run hands nothing over)
            what = "on"
        self.written = 0.0
        if self.wide and self.r4.random() < 0.4:
            self.elements, self.pieces = self.lines[int(self.r4.integers(len(self.lines)))]
        if what not in ("rate", "taken over") and not self.stated and self.r2.random() < 0.2:
            # a number that the beam has had by itself, somewhere: that says nothing here, nor where the script puts the beam then;
            # but where it makes a bunch of the continuous beam this is the rate of that, if not the one that every start has
            f = float(self.r2.choice(sorted(self.beam._its_rates)))
            self.beam.bunch_frequency = self.a_number(f)
            self.written = f * (f != self.beam._created[1].rate)
        st = getattr(self, what.replace(" ", "_"))() if what not in ("back", "stopped", "broken off") else self.here
        if what == "foreign ones":
            self.foreign_start = st
        b, w, r = self.beam, self.new_beam(st, what == "back"), self.r
        begins = bunching.here(b)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            if what == "back":
                next_ = self.back(b, w)
                if self.uneven and b.continuous and b.bunching.first_rf == BEFORE:         # (it knows whether its looks had told so there)
                    bunching.note(w, by_looks=b.bunching.by_looks)
            else:
                piece, first = st.next
                elements = self.pieces[piece][first:]
                stop = int(r.integers(1, len(elements))) if what in ("stopped", "broken off") and len(elements) > 1 else 0
                snap = int(r.integers(len(elements))) if r.random() < 0.3 and not self.born else -1
                self.last, next_ = None if stop else (elements, b.ref.copy(), st.next, self.elements), ((piece + 1) % len(self.pieces), 0)
                self.run(elements, b, w, stop, snap, st.next, what)
        story = " > ".join(self.log)
        assert not [m for m in said if "put the beam back with a copy" in str(m.message)], story
        looks = [str(m.message) for m in said if "flagged continuous" in str(m.message)]
        assert self.uneven or not looks, story
        assert all(n % 2 == 0 for n in collections.Counter(looks).values()), story             # (of both beams)
        np.testing.assert_array_equal(b.particles, w.particles, err_msg=story)
        np.testing.assert_array_equal(b.lost, w.lost, err_msg=story)
        assert _is(b) == _is(w), story
        assert {begins, bunching.here(b)} <= set(b._places.of), story
        self.here = self.keep(b, w, next_)

    def keep(self, b, w, next_):
        st = State(b.particles.copy(), b.ref.copy(), b.continuous, b.bunch_frequency, w.continuous,
                   _what(w), next_, b.lost.copy())
        self.states.append(st)
        return st

    def run(self, elements, b, w, stop, snap, next_, what):
        """Both beams; stopped in front of element ``stop`` and on with the rest; a snapshot behind element ``snap``; and a hook may set
        the flag somewhere."""
        kept, flag = [], int(self.r2.integers(len(elements))) if self.r2.random() < 0.15 else -1

        def set_flag(element, i, beam):
            beam.continuous |= i == flag
        early, in_front = self.r2.random() < 0.5, self.r3.random() < 0.4

        def snapshot(beam):
            kept.append((copy.copy(beam), beam.particles.copy(), beam.ref.copy(), beam.lost.copy()) if beam is b else copy.copy(beam))

        def entry(element, i, beam):
            if early:
                set_flag(element, i, beam)
            if i == snap and in_front:
                snapshot(beam)

        def hook(element, i, beam):
            if not early:
                set_flag(element, i, beam)
            if i == snap and not in_front:
                snapshot(beam)
            if what == "broken off" and i == stop - 1:
                raise _BrokenOff
        for one in (b, w):
            sim = Simulation(self.lattice(elements), one, space_charge=_sc(), element_exit_hook=hook,
                             element_entry_hook=entry if early or in_front else None,
                             should_abort=_stop_in_front_of(0 if what == "broken off" else stop))
            if what == "broken off" and stop:
                with pytest.raises(_BrokenOff):
                    sim.run()
            else:
                sim.run()
        if len(kept) == 2:
            (at, p, ref, lost), true = kept
            self.states.append(State(p, ref, at.continuous, at.bunch_frequency, true.continuous, _what(true),
                                     self.behind(next_, snap - in_front), lost))
        if stop:
            self.keep(b, w, self.behind(next_, stop - 1))
            for one in (b, w):
                Simulation(self.lattice(elements[stop:]), one, space_charge=_sc()).run()

    def behind(self, next_, i):
        piece, first = next_
        return (piece, first + i + 1) if first + i + 1 < len(self.pieces[piece]) else ((piece + 1) % len(self.pieces), 0)

    def back(self, b, w):
        (elements, entrance, next_, whole), self.last, allow = self.last, None, bool(self.r.random() < 0.6)
        entrance = entrance.copy()
        if self.r.random() < 0.3:
            entrance.s += float(self.r.uniform(-50.0, 50.0))
        for one in (b, w):
            Simulation(self.lattice(elements, whole), one, space_charge=_sc()).run_backtrack(entrance_ref=entrance.copy(), allow_dc_crossing=allow)
        return next_


def _stop_in_front_of(n):
    """Of element ``n``, counted from 0; 0: never."""
    calls = itertools.count(1)
    return lambda: 0 < n < next(calls)


def _sc():
    return SpaceChargeConfig(nx=16, ny=16, nz=16, grid_mode="adaptive")


STEPS = ["on", "turn", "kick", "some taken out", "put back", "put back", "put back", "put back", "particles alone", "drawn anew",
         "foreign ones", "foreign ones", "foreign ones alone", "back", "back", "rate or on", "copy", "taken over", "taken over",
         "stopped", "broken off"]
#: The later ones have found errors that no other test had.
SEEDS = [*range(60), 50113, 50497, 60867, 100009, 100041, 100079, 100081, 100363, 200470, 203891, 231135, 232691, 253286, 253295, 500102,
         500131, 500140, 520243, 520740, 560199, 560360]
WIDE = [*range(60), 510024, 510052, 510093, 530162, 530364, 530568, 791093, 791311]
#: Of beams that do not fill their period; every third is one of the wide stories too.
UNEVEN = [*range(60), 700009, 700112, 700131, 700155, 700260, 700621, 700858, 710001, 710097, 710349, 750569, 751039, 761235]


@pytest.mark.parametrize("seed, wide, uneven", [*((seed, False, False) for seed in SEEDS), *((seed, True, False) for seed in WIDE),
                                                *((seed, seed % 3 == 0, True) for seed in UNEVEN)])
def test_a_beam_with_a_story_is_as_a_new_one(seed, wide, uneven):
    story = _Story(seed, wide, uneven)
    story.step("on")
    for what in story.r.choice(STEPS, 10):
        story.step({"rate or on": "on" if seed % 5 else "rate"}.get(str(what), str(what)))
