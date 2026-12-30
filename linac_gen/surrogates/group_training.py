"""Training of the networks for groups of superposed field maps (``surrogates.groups``).

A group is cut where the run puts its space-charge kicks and where it ends its space-charge steps.  For every slice the
network learns the 62 numbers of ``groups`` from HELIX's own push through the field maps
(``SuperposedFieldMap.track_rk4``, each particle with its own momentum): a sample is one random choice of the group's
settings, of a particle's energy and of its RF phase, and 41 particles go through every slice with it -- one on the
axis, eight close to it for the linear map, 16 up to the trained distance from the axis for the kicks beyond it, and 16
with a slope for the turn by the longitudinal magnetic field.  All samples go through together, each particle with
settings of its own (``_ManySettings``).

What is varied follows from the maps (``settings_of``, ``Ranges``): every cavity's amplitude and phase, every
quadrupole and solenoid around the lattice's value, every corrector from minus to plus, also when it stands at zero.
The pieces of one corrector's map are one setting, in all the groups the magnet reaches into; every range can be set.

The slices are short, so the numbers are nearly linear in the network's inputs: the answer is a linear layer (least
squares) plus a network that learns what it leaves.  Afterwards each network is tested on settings it has not seen
(``GroupTraining.test``): the maps of the slices multiplied, and a beam of the size it has at the group in this
lattice, through the network as a run uses it and through the field maps.

``train_groups`` does all of it for the groups of a lattice, in processes of its own, and saves the networks under
``networks_root``; ``find_network`` finds the one that stands for a group in a run.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from linac_gen.core import momentum
from linac_gen.core.beam import Beam
from linac_gen.elements.field_map import P_CLOCK
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.surrogates import groups as G

__all__ = ["GroupPlace", "GroupState", "GroupTraining", "Ranges", "add_beam", "corrector_magnets", "find_network",
           "kept_networks", "kind_of", "loose_ties", "networks_root", "places_of", "settings_of", "stands_for", "states_of",
           "train_groups", "unknown_maps", "why_not"]

#: where the particles of a sample start, at a trained distance of 10 mm from the axis (mm): without a slope, and with
#: one of +-``SLOPE`` (mrad) in y, passing there in the middle of the slice
AWAY = np.array([(4, 0), (-4, 0), (0, 4), (0, -4), (8, 0), (-8, 0), (0, 8), (0, -8), (4, 4), (4, -4), (-4, 4), (-4, -4),
                 (7, 7), (7, -7), (-7, 7), (-7, -7)], dtype=float)
SLOPED = AWAY[[0, 1, 2, 3, 8, 9, 10, 11]]
SLOPE = 5.0
#: how far from the axis the particles of the linear map start (mm, mrad)
EPS = 0.05
#: the particles of one sample
PER_SAMPLE = 9 + len(AWAY) + 2 * len(SLOPED)
#: the push of the samples: the run's own half steps; in a group of magnets, where those are shorter than this (mm), steps
#: of at most this
TRUTH_STEP = 0.2
#: the least settings the test of a network needs, of those it draws, inside the trained energies
FEWEST = 8
#: how often a training says how far it is and asks whether to stop (s)
OFTEN = 0.2


@dataclass(frozen=True)
class Ranges:
    """How far the settings of a group are varied in its training.

    ``magnets``, ``cavities``: quadrupoles and solenoids, amplitudes of cavities, as a part of the lattice's value.
    ``phase_deg``: the RF phase of a particle against the lattice's reference; ``between_deg``: the phase of a further
    cavity against the group's first.  ``corrector_mrad``: every corrector magnet from minus to plus this kick at the
    group's energy, or twice its factor in the lattice where that is more; ``corrector_factor``: to this factor
    instead.  ``energy_MeV``: a particle's energy against the reference's; default: 7 % of it, or 0.3 of what the
    group's electric fields can change it by where that is more.  ``radius_mm``: the distance from the axis; default:
    two thirds of the pipe's radius, not more than five sixths of the maps' half width.

    ``limits``: ``{map's name: (low, high)}``, the range of one setting, in the units of ``groups.Setting``.
    ``tied``: names of maps on one supply, set together: ``(("FMAP_002", "FMAP_004"), ...)``.  ValueError for a range
    that cannot be."""
    magnets: float = 0.20
    cavities: float = 0.20
    phase_deg: float = 80.0
    between_deg: float = 40.0
    corrector_mrad: float = 4.0
    corrector_factor: float | None = None
    energy_MeV: float | None = None
    radius_mm: float | None = None
    limits: dict = field(default_factory=dict)
    tied: tuple = ()

    def __post_init__(self):
        def within(what, v, low, high, unit=""):
            if not low <= v <= high:                                  # (not-a-number is not)
                raise ValueError(f"{what}: {v:g}{unit}; it can be from {low:g} to {high:g}{unit}")

        within("the range of the magnets, as a part of the lattice's value", self.magnets, 0.001, 0.999)
        within("the range of the cavities' amplitudes, as a part of the lattice's value", self.cavities, 0.001, 0.999)
        within("the range of the RF phase", self.phase_deg, 1.0, 180.0, " deg")
        within("the range of the phase between two cavities", self.between_deg, 1.0, 180.0, " deg")
        for what, v in (("the correctors' kick", self.corrector_mrad), ("the correctors' factor", self.corrector_factor),
                        ("the energy range", self.energy_MeV), ("the distance from the axis", self.radius_mm)):
            if v is not None and not 0.0 < v < math.inf:
                raise ValueError(f"{what}: {v:g}; it has to be more than zero")
        for name, (low, high) in self.limits.items():
            if not -math.inf < low < high < math.inf:
                raise ValueError(f"{name}: a range from {low:g} to {high:g}")
        names = [name for tie in self.tied for name in dict.fromkeys(tie)]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"{', '.join(twice)}: tied twice; maps that are set together stand in one tie")
        if any(len(dict.fromkeys(tie)) < 2 for tie in self.tied):
            raise ValueError("a tie is of two maps or more")


@dataclass
class GroupPlace:
    """A group as a run meets it: the reference particle at its entrance, the integration steps of its space-charge
    steps, ``ds`` (mm); ``correctors``: of the corrector maps in it which magnet each belongs to and what that kicks
    (``corrector_magnets``); ``sigma``: the beam's second moments at its entrance, if known."""
    index: int
    group: SuperposedFieldMap
    ref: object
    steps: list
    ds: float
    correctors: dict = field(default_factory=dict)
    sigma: np.ndarray | None = None

    @property
    def edges(self) -> np.ndarray:
        return G.slice_edges(self.steps, self.ds)

    def stem(self) -> str:
        """What the folder of a network for this group is called: the maps, and the slices and the particle."""
        sp = self.ref.species
        h = hashlib.sha256(repr(([round(float(z), 3) for z in self.edges], int(sum(self.steps)), round(sp.mass, 6),
                                 sp.charge)).encode()).hexdigest()
        return f"{G.identity(self.group)[:16]}-{h[:8]}"


# ---- what is in a group, and how far it is varied -----------------------------------------------------------------------------
def kind_of(child) -> str:
    """What a map of a group is to its training: ``"cavity"``, ``"corrector"``, ``"solenoid"``, ``"quadrupole"`` (any
    magnet without a field on the axis), ``"electrostatic"``; ``"mixed"``, RF and static fields in one map; ``""``, no
    field at all."""
    from linac_gen.io.field_map_data import on_axis_field_kind
    channels = child.field_data.channels
    if G._is_rf(child):
        return "mixed" if any(ch.is_static for ch in channels) else "cavity"
    if G._is_electric(child):
        return "electrostatic"
    kinds = {on_axis_field_kind(ch) for ch in channels.values()} - {"none"}
    if not kinds:
        return ""
    return "corrector" if "transverse" in kinds else "solenoid" if "longitudinal" in kinds else "quadrupole"


def why_not(element) -> str:
    """Why no network can be trained for ``element``, in words; "": one can."""
    if not G.is_group(element):
        return "not a group of superposed maps on a straight axis"
    mixed = [c.name for _z, c in element.children if kind_of(c) == "mixed"]
    if mixed:
        return f"{mixed[0]} has RF and static fields in one map"
    if all(kind_of(c) == "" for _z, c in element.children):
        return "its maps have no field"
    return ""


def _label(children) -> str:
    """The maps of a setting in words: their names, and the file of a single one."""
    names = "+".join(c.name for c in children)
    file = getattr(children[0], "field_file", None) if len(children) == 1 else None
    return f"{names} ({Path(str(file)).name})" if file else names


def _axis_field(child, z_from: float, z_to: float):
    """B_x and B_y on the axis of a corrector's map between two places of it, at factor 1: the places (mm) and the field
    there (T), (n, 2)."""
    channels = [(np.asarray(ch.z, float), ch) for ch in child.field_data.channels.values() if ch.geometry == 7]
    at = np.unique(np.concatenate([[z_from, z_to], *(z[(z > z_from) & (z < z_to)] for z, _ch in channels)]))
    b = np.zeros((len(at), 2))
    for z, ch in channels:
        ix, iy = int(np.abs(np.asarray(ch.x)).argmin()), int(np.abs(np.asarray(ch.y)).argmin())
        for j, f in enumerate((ch.Fx, ch.Fy)):
            if f is not None:
                b[:, j] += np.interp(at, z, np.asarray(f)[ix, iy, :]) / ch.norm_factor
    return at, b


def _goes_on(one, two) -> bool:
    """Whether the corrector map ``two`` begins where ``one`` ends as the next piece of the same magnet's: the field where
    they meet is the same, not zero, and it changes there as it did (two like magnets one behind the other have the same
    field at their ends too, but it rises where the other's falls)."""
    if abs(two.start - one.end) >= 1.0 or abs(two.factor - one.factor) > G.SAME * max(1.0, abs(one.factor)):
        return False
    b0, b1 = one.b[-1], two.b[0]
    there = max(np.abs(b0).max(), np.abs(b1).max())
    if there <= 1e-3 * max(np.abs(one.b).max(), np.abs(two.b).max()) or np.abs(b1 - b0).max() > 0.1 * there:
        return False
    s0, s1 = ((q.b[k + 1] - q.b[k]) / (q.z[k + 1] - q.z[k]) for q, k in ((one, len(one.z) - 2), (two, 0)))
    return np.abs(s1 - s0).max() <= 0.5 * max(np.abs(s0).max(), np.abs(s1).max()) + 0.02 * there


def _up(v: float) -> float:
    """``v`` rounded up to two significant digits."""
    if not v > 0.0:
        return 0.0
    unit = 10.0 ** (math.floor(math.log10(v)) - 1)
    return round(math.ceil(v / unit - 1e-9) * unit, 12)


def corrector_magnets(places) -> None:
    """Fill ``GroupPlace.correctors``: ``{place of the map in the group: (number of its magnet, kick of that magnet at
    factor 1, mrad)}``.  A corrector's map can be cut in pieces, in one group and over neighbouring ones: maps with the
    same factor that follow each other within 1 mm and go on where the other ends (``_goes_on``) are one magnet.  Its
    kick: the largest slope it gives the reference anywhere along it (behind a chicane there is none)."""
    maps = []
    for place in places:
        place.correctors = {}
        sp = place.ref.species
        w = float(place.ref.w_kin)
        rigidity = math.sqrt(w * (w + 2.0 * sp.mass)) / 299.792458 / max(abs(sp.charge), 1)            # T m
        now = G.settings_record(place.group)
        for i, (z0, child) in enumerate(place.group.children):
            if kind_of(child) == "corrector":
                z, b = _axis_field(child, child._z_map_start + max(0.0, -z0), child._z_map_start + child.length)
                maps.append(SimpleNamespace(start=place.ref.s + max(z0, 0.0), end=place.ref.s + z0 + child.length,
                                            factor=now[i][1], z=z, b=b, rigidity=rigidity, place=place, i=i))
    maps.sort(key=lambda m: m.start)
    magnets = []
    for m in maps:
        magnet = next((q for q in reversed(magnets) if _goes_on(q[-1], m)), None)
        if magnet is None:
            magnets.append([m])
        else:
            magnet.append(m)
    for n, magnet in enumerate(magnets):
        slope, kick = np.zeros(2), 0.0                                    # (mm times T over T m: mrad)
        for m in magnet:
            way = slope + np.cumsum(0.5 * (m.b[1:] + m.b[:-1]) * np.diff(m.z)[:, None], axis=0) / m.rigidity
            slope, kick = way[-1], max(kick, float(np.hypot(*way.T).max()))
        for m in magnet:
            m.place.correctors[m.i] = (n, kick)


def settings_of(place: GroupPlace, ranges: Ranges) -> list:
    """The settings a network of the group takes as inputs (``groups.Setting``), the cavities first, the correctors last.
    A cavity or a magnet that is not a corrector and stands at zero in the lattice is held there.  ValueError for a
    range or a tie that cannot be."""
    group, now = place.group, G.settings_record(place.group)
    children = [c for _z, c in group.children]
    kinds = [kind_of(c) for c in children]
    tied = {}
    for names in ranges.tied:
        maps = [i for i, c in enumerate(children) if c.name in names]
        if len(maps) > 1:
            if any(kinds[i] in ("cavity", "corrector") for i in maps) or any(not any(now[i]) for i in maps):
                raise ValueError(f"{group.name}: {' and '.join(names)} cannot be tied: only magnets that are not "
                                 "correctors and do not stand at zero can")
            tied.update({i: tuple(maps) for i in maps})
    made, done = {"cavity": [], "magnet": [], "corrector": []}, set()
    for i, kind in enumerate(kinds):
        if i in done or kind in ("", "mixed"):
            continue
        maps = tied.get(i, (i,))
        if kind == "corrector":
            magnet, kick = place.correctors[i]
            maps = tuple(j for j, (m, _kick) in sorted(place.correctors.items()) if m == magnet)
            most = ranges.corrector_factor
            if most is None:
                most = _up(max(2.0 * abs(now[i][1]), ranges.corrector_mrad / kick if kick > 0.0 else 0.0))
            low, high = -most, most
        elif not any(now[i]):
            continue
        else:
            part = ranges.cavities if kind == "cavity" else ranges.magnets
            low, high = 1.0 - part, 1.0 + part
        done.update(maps)
        given = sorted({tuple(ranges.limits[children[j].name]) for j in maps if children[j].name in ranges.limits})
        if len(given) > 1:
            raise ValueError(f"{' and '.join(children[j].name for j in maps)} are set together: one range for them, not "
                             f"{' and '.join(f'{a:g} to {b:g}' for a, b in given)}")
        if given:
            low, high = given[0]
        if not low < high:
            raise ValueError(f"{children[i].name}: a range from {low:g} to {high:g}")
        out = made["cavity" if kind == "cavity" else "corrector" if kind == "corrector" else "magnet"]
        out.append(G.Setting(name=_label([children[j] for j in maps]),
                             kind="rf" if kind == "cavity" else "factor" if kind == "corrector" else "relative",
                             maps=maps, low=float(low), high=float(high),
                             phase=float(ranges.between_deg) if kind == "cavity" and made["cavity"] else 0.0))
    held = [c.name for i, c in enumerate(children) if c.name in ranges.limits and i not in done]
    if held:
        raise ValueError(f"{group.name}: no range can be set for {' and '.join(held)}: it stands at zero in the lattice "
                         "and is held there")
    return made["cavity"] + made["magnet"] + made["corrector"]


def unknown_maps(places, ranges: Ranges) -> list:
    """The names in ``ranges.limits`` and ``ranges.tied`` that no map of the groups at ``places`` has."""
    there = {c.name for p in places for _z, c in p.group.children}
    return sorted({*ranges.limits, *(name for names in ranges.tied for name in names)} - there)


def loose_ties(places, ranges: Ranges) -> list:
    """The ties of ``ranges`` whose maps are in different groups: every network has its own settings, so they are varied
    each by itself, which covers what they do together."""
    groups = [{c.name for _z, c in p.group.children} for p in places]
    return [tie for tie in ranges.tied if sum(1 for g in groups if g.intersection(tie)) > 1]


def _swing(place: GroupPlace) -> float:
    """By how much the group's electric fields can change the reference's energy, anywhere in it and at any phase
    (MeV); all of it where they can stop it."""
    maps, whole, most = [c for _z, c in place.group.children], float(place.ref.w_kin), 0.0
    if not any(G._is_electric(c) for c in maps):
        return 0.0
    for turn in range(0, 360, 15) if any(G._is_rf(c) for c in maps) else (0,):
        g = G.copy_group(place.group)
        g.phase_offset = g.phase_offset + turn
        try:
            with np.errstate(all="ignore"):
                w = G.reference_states(g, place.ref, 2 * int(sum(place.steps)), 0.5 * place.ds)[:, 0]
        except (ArithmeticError, ValueError):                           # (the root of an energy below zero)
            w = np.zeros(1)
        gone = ~(w > 0.0)
        if gone.any():                                                    # as far as it comes; and it loses all it has
            w = np.append(w[:int(gone.argmax())], 0.0)
        most = max(most, float(np.abs(w - whole).max()))
    return most


def _map_edge(group) -> float:
    """How far from the axis the group's maps reach (mm); infinity for maps on the axis only."""
    r = []
    for _z, child in group.children:
        for ch in child.field_data.channels.values():
            if ch.geometry == 7:
                r.append(min(-float(ch.x[0]), float(ch.x[-1]), -float(ch.y[0]), float(ch.y[-1])))
            elif ch.geometry in (4, 5) and ch.r is not None:
                r.append(float(ch.r[-1]))
    return min(r, default=math.inf)


def _trained_radius(group) -> float:
    """``Ranges.radius_mm``'s default (mm)."""
    r = min(2.0 / 3.0 * group.aperture if group.aperture > 0.0 else math.inf, 5.0 / 6.0 * _map_edge(group))
    return round(r, 9) if r < math.inf else 10.0


class _ManySettings(SuperposedFieldMap):
    """A group in which every particle has settings of its own: its maps' factors are arrays over the particles, and
    ``_own_phase`` holds, per cavity, what its phase has beyond the lattice's (rad).  The reference keeps the lattice's
    settings, ``_cards``."""
    _cards: list = []
    _own_phase: dict = {}
    _for_reference = False

    def _onaxis_dW(self, *args):
        held = [(c, c.ke, c.kb) for _z, c in self.children]
        for (c, _ke, _kb), (ke, kb) in zip(held, self._cards, strict=True):
            c.ke, c.kb = ke, kb
        self._for_reference = True
        try:
            return super()._onaxis_dW(*args)
        finally:
            self._for_reference = False
            for c, ke, kb in held:
                c.ke, c.kb = ke, kb

    def _child_phase_rad(self, child, ref, phi_s_mid):
        phi = super()._child_phase_rad(child, ref, phi_s_mid)
        own = None if self._for_reference else self._own_phase.get(id(child))
        return phi if own is None else phi + own


def _many(group, settings, values, between) -> _ManySettings:
    """``group`` (a copy whose reference has been through: its cavities' phases are set) with the settings ``values``
    (n, settings) and ``between`` (n, cavities; deg), one row per particle."""
    nominal = G.settings_record(group)
    amp = float(group._child_amp())
    group.__class__ = _ManySettings
    group._cards = [(c.ke, c.kb) for _z, c in group.children]
    group._own_phase = {}
    cavity = 0
    for j, s in enumerate(settings):
        for i in s.maps:
            c = group.children[i][1]
            for name, f0, per_factor in (("ke", nominal[i][0], c.ke), ("kb", nominal[i][1], c.kb)):
                if f0 is None:
                    continue
                v = values[:, j]
                if s.kind != "factor":
                    setattr(c, name, v * per_factor)
                else:                                              # the factor itself, whatever stands on the card
                    setattr(c, name, v / (float(c.scale) * (1.0 + float(c.voltage_rel)) * amp))
            if s.kind == "rf":
                if cavity:
                    group._own_phase[id(c)] = np.radians(between[:, cavity])
                cavity += 1
    return group


# ---- one group ---------------------------------------------------------------------------------------------------------------------
def _monomials(x, y, order: int = 3):
    out = [x, y, x * x, x * y, y * y]
    if order == 3:
        out += [x ** 3, x * x * y, x * y * y, y ** 3]
    return np.stack(out, -1)


def _fits(place: GroupPlace, energy=None, radius=None) -> None:
    """ValueError when a network of the group at ``place`` cannot be trained over the range ``energy`` (MeV) of a particle's
    energy, or to ``radius`` (mm) from the axis; None: not asked."""
    w = float(place.ref.w_kin)
    if energy is not None and not 0.0 < energy < w:
        raise ValueError(f"{place.group.name}: an energy range of {energy:g} MeV at {w:g} MeV")
    if radius is not None and radius > _map_edge(place.group) * (1.0 + 1e-9):
        raise ValueError(f"{place.group.name}: trained to {radius:g} mm from the axis, but its field maps end at "
                         f"{_map_edge(place.group):g} mm")


def check_ranges(place: GroupPlace, ranges: Ranges) -> list:
    """The settings ``ranges`` give the group at ``place`` (``settings_of``).  ValueError for what a training of it would
    refuse: said before one starts."""
    found = settings_of(place, ranges)
    _fits(place, ranges.energy_MeV, ranges.radius_mm)
    return found


#: seeds are below this (numpy's and torch's generators)
SEEDS = 2 ** 32


class GroupTraining:
    """The training of one group's network: ``data``, ``fit`` and ``test``; ``run`` does the three.

    ``samples``: how many random settings (default: 1,000, and 1,500 more per cavity); ``test_samples`` more are kept for
    the test.  ``progress(part)`` is told how far it is (0..1); ``should_stop()`` is asked in between."""

    def __init__(self, place: GroupPlace, ranges: Ranges | None = None, *, samples: int | None = None,
                 test_samples: int = 500, epochs: int = 500, hidden=(128, 128), seed: int = 0, progress=None,
                 should_stop=None):
        why = why_not(place.group)
        if why:
            raise ValueError(f"{getattr(place.group, 'name', place.group)}: no network can be trained: {why}")
        if not momentum.enabled():
            raise ValueError("a network is trained with each particle's own momentum, which this session has switched "
                             "off (--one-matrix)")
        self.place, self.ranges = place, ranges or Ranges()
        if not place.correctors:
            corrector_magnets([place])
        self.settings = settings_of(place, self.ranges)
        if not self.settings:
            raise ValueError(f"{place.group.name}: no network can be trained: every map of it stands at zero")
        self.cavities = [i for s in self.settings if s.kind == "rf" for i in s.maps]
        self.samples = 1000 + 1500 * len(self.cavities) if samples is None else int(samples)
        self.test_samples, self.epochs, self.hidden, self.seed = int(test_samples), int(epochs), tuple(hidden), int(seed)
        for what, v, least in (("samples", self.samples, 1), ("samples for the test", self.test_samples, 0),
                               ("epochs", self.epochs, 1), ("as the seed", self.seed, 0)):
            if v < least:
                raise ValueError(f"{v} {what}: at least {least}")
        if self.seed >= SEEDS:
            raise ValueError(f"{self.seed} as the seed: below {SEEDS}")
        w, given = float(place.ref.w_kin), self.ranges
        self.energy_range = float(_up(max(0.07 * w, 0.3 * _swing(place))) if given.energy_MeV is None else given.energy_MeV)
        self.phase_range = float(given.phase_deg)
        self.radius = float(_trained_radius(place.group) if given.radius_mm is None else given.radius_mm)
        _fits(place, self.energy_range, self.radius)
        self.exact = bool(place.group._static_b)
        self.edges = place.edges
        self.rf = np.array([any(z0 < b - 1e-9 and z0 + c.length > a + 1e-9 for i in self.cavities
                                for z0, c in (place.group.children[i],))
                            for a, b in zip(self.edges[:-1], self.edges[1:], strict=True)], dtype=bool)
        self._progress, self._should_stop = progress or (lambda part: None), should_stop or (lambda: False)
        self._told = 0.0
        self.times = {}

    def _tell(self, part: float, often: float = 0.0) -> None:
        """Say how far it is, and stop here if asked to; not again before ``often`` seconds are over."""
        now = time.monotonic()
        if now - self._told < often:
            return
        self._told = now
        if self._should_stop():
            from linac_gen.core.cancelled import OperationCancelled
            raise OperationCancelled(f"the training of {self.place.group.name} was stopped")
        self._progress(part)

    # -- the samples ------------------------------------------------------------------------------------------------------------------
    def draw(self, n: int, seed: int) -> np.ndarray:
        """``n`` random choices, spread evenly over every range (Latin hypercube): RF phase of the particle (deg),
        energy against the reference (MeV), the settings, the phase of every further cavity against the first."""
        from scipy.stats import qmc
        extra = [s.phase for s in self.settings if s.kind == "rf"][1:]
        phase = self.phase_range if self.cavities else 0.0
        low = [-phase, -self.energy_range] + [s.low for s in self.settings] + [-q for q in extra]
        high = [phase or 1e-9, self.energy_range] + [s.high for s in self.settings] + extra
        return qmc.scale(qmc.LatinHypercube(d=len(low), seed=seed).random(n), low, high)

    def _between(self, X) -> np.ndarray:
        """The columns of the further cavities' phases, with the first cavity's zeros in front."""
        n = len(self.settings)
        return np.column_stack([np.zeros(len(X)), X[:, 2 + n:]]) if self.cavities else np.zeros((len(X), 0))

    def features(self, X) -> np.ndarray:
        """The network's inputs for the samples ``X``."""
        return G.features(self.settings, X[:, 1] / self.energy_range, X[:, 0], X[:, 2:2 + len(self.settings)],
                          self._between(X))

    # -- the truth --------------------------------------------------------------------------------------------------------------------
    def _walker(self, X, per_sample: int):
        """``(group, beam, states)``: a copy of the group in which the particles of sample i, ``per_sample`` of them one
        after the other, have its settings; a beam for them; the reference's walk with the lattice's settings."""
        g = G.copy_group(self.place.group)
        states = G.reference_states(g, self.place.ref, 2 * int(sum(self.place.steps)), 0.5 * self.place.ds)
        ref = self.place.ref.copy()
        g._propagate_frequency_to_ref(ref)
        end = ref.copy()
        end.w_kin, end.phi_s, end.s = (float(q) for q in states[-1])
        self.ref_phase = G.cavity_phases(g, self.cavities, end, float(states[0, 1]))
        who = np.repeat(np.arange(len(X)), per_sample)
        n = len(self.settings)
        many = _many(g, self.settings, X[who, 2:2 + n], self._between(X)[who])
        return many, Beam(ref=ref, n_particles=len(who), current=0.0), states

    def _slice(self, g, beam, states, k: int, tell, gone=None) -> None:
        """HELIX's push of ``beam`` through slice ``k``; ``tell(part)`` hears after every step how far through the group it
        is.  A particle that is turned back is marked in ``gone`` and put on the axis (the maps' factors are arrays over
        all of them); without ``gone``: ValueError."""
        j = np.concatenate([[0], np.cumsum(np.repeat(self.place.steps, 2))])
        j0, j1 = int(j[k]), int(j[k + 1])
        m, step, early = j1 - j0, 0.5 * self.place.ds, 0.0
        if step < TRUTH_STEP and G.magnets_only(g):
            m, step, early = G.longer_steps(m, step, TRUTH_STEP)
        ref = beam.ref
        ref.w_kin, ref.phi_s, ref.s = (float(q) for q in states[j0])
        g._z_cursor, g._step_idx = j0 * 0.5 * self.place.ds, max(j0, 1)            # (0 would do the entrance again)
        if early:
            momentum.push_drift(beam, early)
        for i in range(m):
            g.track_rk4(beam, step)
            if beam.lost.any():
                if gone is None:
                    raise ValueError(f"{self.place.group.name}: a particle of the training was turned back in the group; "
                                     "smaller ranges are needed")
                gone |= beam.lost
                beam.particles[beam.lost], beam.lost[:] = 0.0, False
            tell((k + (i + 1) / m) / (len(self.edges) - 1))
        if early:
            momentum.push_drift(beam, -early)
        g._z_history.clear()

    def numbers(self, X, tell=lambda part: None) -> np.ndarray:
        """The 62 numbers of every slice for the samples ``X``: (samples, slices, 62)."""
        n, scale = len(X), self.radius / 10.0
        away, sloped = AWAY * scale, SLOPED * scale
        fit, fit_turn = np.linalg.pinv(_monomials(*away.T)), np.linalg.pinv(_monomials(*sloped.T, order=2))
        g, beam, states = self._walker(X, PER_SAMPLE)
        self.states = states
        P = beam.particles.reshape(n, PER_SAMPLE, 6)
        start = np.zeros((PER_SAMPLE, 6))
        for i in range(4):
            start[1 + 2 * i, i], start[2 + 2 * i, i] = EPS, -EPS
        first, last = 9 + len(away), PER_SAMPLE
        start[9:first, [0, 2]] = away
        start[first:last:2, 0], start[first + 1:last:2, 0] = sloped[:, 0], sloped[:, 0]
        start[first:last:2, 3], start[first + 1:last:2, 3] = SLOPE, -SLOPE
        clock = SimpleNamespace(w_kin=0.0, wavelength=beam.ref.wavelength, species=beam.ref.species)
        out = np.empty((n, len(self.edges) - 1, G.N_OUT))
        for k in range(len(self.edges) - 1):
            length = float(self.edges[k + 1] - self.edges[k])
            h = 0.5e-3 * length
            start[first:last:2, 2], start[first + 1:last:2, 2] = sloped[:, 1] - h * SLOPE, sloped[:, 1] + h * SLOPE
            P[:] = start
            P[:, :, 4] = X[:, :1]
            P[:, :, 5] = X[:, 1:2]
            clock.w_kin = float(states[int(2 * np.sum(self.place.steps[:k // 2]) + (k % 2) * self.place.steps[k // 2]), 0])
            self._slice(g, beam, states, k, tell)
            out[:, k] = self._numbers_of(P, start, X, clock, length, away, sloped, fit, fit_turn)
        return out

    def _numbers_of(self, P, start, X, clock, length, away, sloped, fit, fit_turn) -> np.ndarray:
        """The numbers of one slice from where its particles are behind it, ``P``: what ``groups._push_numpy`` undoes."""
        h, n = 0.5e-3 * length, len(P)
        first = 9 + len(away)
        slopes2 = lambda q: (q[..., 1] * q[..., 1] + q[..., 3] * q[..., 3]) * 1e-6             # noqa: E731
        out, went_in = P.copy(), slopes2(start)
        a = 0.5 * (went_in + slopes2(P))
        out[:, :, 4] -= momentum.phase_slip_deg(clock, P[:, :, 5] * 0.0 + X[:, 1:2], length, a)
        w = np.sqrt(1.0 + went_in) if self.exact else np.ones(PER_SAMPLE)
        if self.exact:                                                    # p_x/p, p_y/p
            out[:, :, [1, 3]] /= np.sqrt(1.0 + slopes2(P))[:, :, None]
        u = start[:, [1, 3]] / w[:, None]
        y = np.empty((n, G.N_OUT))
        axis = out[:, 0]
        y[:, :6] = axis
        y[:, 4] -= X[:, 0]
        y[:, 5] -= X[:, 1]
        for i in range(4):
            d = 2.0 * (EPS if i % 2 == 0 else u[1 + 2 * i, i // 2])
            y[:, 6 + i:30:4] = (out[:, 1 + 2 * i] - out[:, 2 + 2 * i]) / d
        for m, i in enumerate((1, 3, 5)):                                 # what the kicks and the energy have beyond it
            left = (out[:, 9:first, i] - axis[:, None, i] - y[:, 6 + 4 * i, None] * away[:, 0]
                    - y[:, 8 + 4 * i, None] * away[:, 1])
            y[:, 30 + 9 * m:39 + 9 * m] = left @ fit.T
        # the turn: how the slope in y drives the one in x beyond the linear map
        v, wi = u[first, 1], w[first]
        both = out[:, first::2] - out[:, first + 1::2]                    # +slope minus -slope
        kick = both[:, :, 1] - 2.0 * v * (y[:, 13, None] - h * y[:, 12, None])
        mean = v * (1.0 + y[:, 21, None] - h * y[:, 20, None])            # half of what the mean slope differs by, times 2
        turn = (kick / mean - 0.5 * (y[:, 13, None] - y[:, 19, None]) * (wi - 1.0)) / wi
        y[:, 57:62] = turn @ fit_turn.T
        return y

    # -- the three parts --------------------------------------------------------------------------------------------------------------
    def data(self) -> None:
        """The samples and their numbers: ``X``, ``Y``; the last ``test_samples`` + 1 are for the test (the lattice's own
        settings the very last)."""
        t = time.time()
        i = self.place.index
        now = G.settings_record(self.place.group)
        lattice = [1.0 if s.kind != "factor" else float(now[s.maps[0]][1]) for s in self.settings]
        self.X = np.vstack([self.draw(self.samples, 1000 + i + 100000 * self.seed),
                            self.draw(max(self.test_samples, 1), 2000 + i + 100000 * self.seed)[:self.test_samples],
                            [[0.0, 0.0, *lattice] + [0.0] * max(0, len(self.cavities) - 1)]])
        self.Y = self.numbers(self.X, lambda part: self._tell(0.55 * part, OFTEN))
        self.times["data_s"] = round(time.time() - t, 1)

    def fit(self) -> G.GroupNetwork:
        """The network for ``X``, ``Y``."""
        import torch

        from linac_gen.surrogates.training import train_surrogate
        t, n = time.time(), self.samples
        F, Y = self.features(self.X[:n]), self.Y[:n].reshape(n, -1)
        ones = np.column_stack([np.ones(n), F])
        linear = np.linalg.lstsq(ones, Y, rcond=None)[0]
        self.recipe, self.history = {}, []

        def told(q):
            self.history.append((q["train_loss"], q["val_mse"]))
            self._tell(0.55 + 0.35 * q["epoch"] / q["total"])

        with torch.random.fork_rng(devices=[]):                         # (it sets torch's seed)
            mlp, norm, _ = train_surrogate(F, Y - ones @ linear, hidden_dims=self.hidden, epochs=self.epochs,
                                           batch_size=256, seed=42 + self.seed, report=self.recipe,
                                           progress_callback=told, should_stop=self._should_stop)
        j = np.concatenate([[0], np.cumsum(np.repeat(self.place.steps, 2))])
        at = self.states[j]
        arrays = {"in_mean": norm["input_mean"], "in_std": norm["input_std"], "out_mean": norm["output_mean"],
                  "out_std": norm["output_std"], "linear": linear, "edges": self.edges, "rf": self.rf,
                  "radius": np.full(len(self.edges) - 1, self.radius), "ref_w": at[:, 0], "ref_clock": at[:, 1] - at[0, 1],
                  "ref_phase": self.ref_phase, **{f"w{i}": p.detach().numpy() for i, p in enumerate(mlp.parameters())}}
        self.times["training_s"] = round(time.time() - t, 1)
        return G.GroupNetwork(self._meta(), arrays)

    def _meta(self) -> dict:
        from linac_gen import __version__
        from linac_gen.surrogates.training import _git_head_sha
        place, sp = self.place, self.place.ref.species
        ref = place.ref.copy()
        place.group._propagate_frequency_to_ref(ref)
        now = G.settings_record(place.group)
        used = {i for s in self.settings for i in s.maps}
        return {
            "name": place.group.name, "index": place.index, "identity": G.identity(place.group),
            "maps": [{"name": c.name, "kind": kind_of(c) or "no field", "start_mm": z0, "length_mm": float(c.length),
                      "file": Path(str(c.field_file)).name if c.field_file else "", "held": i not in used}
                     for i, (z0, c) in enumerate(place.group.children)],
            "settings": self.settings, "nominal": now, "species": sp.name, "mass_MeV": float(sp.mass),
            "charge": sp.charge, "wavelength_mm": float(ref.wavelength), "frequency_MHz": float(ref.frequency),
            "energy_MeV": float(place.ref.w_kin), "energy_range_MeV": self.energy_range,
            "radius_mm": float(self.radius), "phase_range_deg": self.phase_range, "integration_steps": int(sum(place.steps)),
            "ranges": asdict(self.ranges), "samples": self.samples, "seed": self.seed, "epochs": self.epochs,
            "hidden": list(self.hidden), "recipe": self.recipe, "times": self.times, "helix_version": __version__,
            "helix_commit": _git_head_sha(), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    def test(self, network: G.GroupNetwork, *, beams: int = 32, particles: int = 400) -> dict:
        """What the network makes of settings it has not seen, kept in its metadata (``test``).

        ``slices``: the ``test_samples`` settings, their slices' maps one after the other: the transverse map of the
        group (``block_error``, ``determinant_error``, as for a single map), the rms sizes of the beam behind it and its
        centre.  ``beam``: ``beams`` settings, each with a beam of ``particles`` as large as the lattice's at the group,
        through the network as a run uses it and through the field maps, without space charge: rms sizes, bunch length,
        energy spread, centre (``groups.beam_errors``).  ``errors``: the largest of both; ``largest_size_error``: of a
        transverse size.  A network that is not good enough (``groups.failure``) is marked as failed, and one whose
        settings mostly take the reference out of the trained energies, where a run does not use it."""
        t = time.time()
        sigma = self._beam_sigma()
        out = {"beam_rms": [round(float(math.sqrt(q)), 6) for q in np.diag(sigma)]}
        n = self.samples
        if self.test_samples:
            out["slices"] = self._test_slices(network, self.X[n:n + self.test_samples], self.Y[n:n + self.test_samples],
                                              sigma[:4, :4])
        self._tell(0.92)
        if beams:
            out["beam"] = self._test_beam(network, sigma, beams, particles)
        parts = [part for part in (out.get("slices"), out.get("beam")) if part]
        found = {k: G.worst(part.get(k) for part in parts) for k in (*G.WIDTHS, "centre")}
        out["errors"], out["largest_size_error"] = found, G.worst((found["size_x"], found["size_y"]))
        self.times["test_s"] = round(time.time() - t, 1)
        network.meta["test"] = out
        network.meta.pop("failed", None)
        why, tried = G.failure(network, found), out.get("beam")
        if tried and tried["settings"] < min(beams, FEWEST):
            network.meta["failed"] = (f"only {tried['settings']} of {tried['settings'] + tried['refused']} settings of its "
                                      f"test keep the reference within the trained {self.energy_range:g} MeV and "
                                      f"{self.phase_range:g} deg: train it with larger ranges")
        elif why:
            network.meta["failed"] = f"its test after the training gave {why}"
        self._tell(1.0)
        return out

    def _beam_sigma(self) -> np.ndarray:
        """The second moments of the test's beam at the group's entrance: the lattice's, or, where none is known or it does
        not fit in, a round one of a quarter of the trained distance."""
        s = self.place.sigma
        if s is not None and np.isfinite(s).all() and math.sqrt(max(s[0, 0], s[2, 2])) < self.radius and s[0, 0] * s[2, 2] > 0:
            return np.asarray(s, float)
        r = 0.25 * self.radius
        slope = 1e3 * r / max(float(self.edges[-1]), 1.0)
        return np.diag([r * r, slope * slope, r * r, slope * slope, 100.0, (0.02 * self.energy_range) ** 2])

    def _test_slices(self, network, X, T, sigma) -> dict:
        from linac_gen.surrogates.base import block_error, determinant_error
        A = network.ask(self.features(X))
        if not np.isfinite(A).all():                              # (a slice whose numbers are none would go through the maps)
            A = np.full_like(A, np.nan)
        maps, sizes, centres = [], [], []
        for Y in (T, A):
            M, c = np.tile(np.eye(4), (len(X), 1, 1)), np.zeros((len(X), 4, 1))
            for k in range(Y.shape[1]):
                one = Y[:, k, 6:22].reshape(-1, 4, 4)
                M, c = one @ M, one @ c + Y[:, k, :4, None]
            maps.append(M)
            centres.append(c[:, [0, 2], 0])
            sizes.append(np.sqrt(np.einsum("nij,jk,nik->ni", M, sigma, M)[:, [0, 2]]))
        whole = lambda M: np.block([[M, np.zeros((4, 2))], [np.zeros((2, 4)), np.eye(2)]])        # noqa: E731
        rel = np.abs(sizes[1] / sizes[0] - 1.0)
        off = np.abs(centres[1] - centres[0]) / np.maximum(sizes[0], G.NARROW * self.radius)
        return {"settings": len(X), "size_x": float(rel[:, 0].max()), "size_y": float(rel[:, 1].max()),
                "centre": float(off.max()),
                "block_error": max(block_error(whole(a), whole(b), 1.0) for a, b in zip(*maps, strict=True)),
                "determinant_error": max(determinant_error(whole(a), whole(b)) for a, b in zip(*maps, strict=True)),
                "energy_MeV": float(np.abs((A - T)[:, :, 5].sum(1)).max()),
                "phase_deg": float(np.abs((A - T)[:, :, 4].sum(1)).max())}

    def _test_beam(self, network, sigma, beams: int, particles: int) -> dict:
        rng = np.random.default_rng(3000 + self.place.index)
        seed = 3000 + self.place.index + 100000 * self.seed
        X = np.vstack([self.draw(beams, seed), self.draw(3 * beams, seed + 1000)])
        X[:, 0] *= 0.5                                                # the beam as a whole: its particles reach further
        X[:, 1] *= 0.5
        X[0] = self.X[-1]                                             # the lattice's own settings among them
        values, vectors = np.linalg.eigh(sigma)
        unit = rng.standard_normal((particles, 6))
        unit = (unit - unit.mean(0)) @ np.linalg.inv(np.linalg.cholesky(np.cov(unit.T, bias=True))).T
        start = unit @ (vectors * np.sqrt(np.maximum(values, 0.0))).T
        if self.place.ref.wavelength > 0.0 and math.sqrt(sigma[4, 4]) > 60.0:       # a continuous beam: any phase
            start[:, 4] = rng.uniform(-self.phase_range, self.phase_range, particles) * 0.5
        # the network, as a run uses it: the group with these settings, the reference with this energy.  Settings that take
        # the reference out of the trained energies or phases go through the field maps in a run: others for them
        n, walks, refused = len(self.settings), {}, 0
        for i in range(len(X)):
            if len(walks) == beams:
                break
            self._tell(0.92, OFTEN)
            one = G.copy_group(self.place.group)
            ref = self.place.ref.copy()
            ref.w_kin += float(X[i, 1])
            self._set(one, X[i, 2:2 + n], float(X[i, 0]), self._between(X)[i], ref)
            beam = Beam(ref=ref, n_particles=particles, current=0.0)
            beam.particles[:] = start
            try:
                walks[i] = G.GroupWalk(network, one, beam, self.place.steps, self.place.ds, outside="maps")
            except G.NotTrained as why:
                if why.kind != G.OUTSIDE:
                    raise
                refused += 1
        out = {"settings": len(walks), "refused": refused, "particles": particles, "through_maps": 0}
        if not walks:
            return out
        X = X[list(walks)]
        # the field maps: all beams at once, every particle with its beam's settings, phase and energy
        g, b, states = self._walker(X, particles)
        P, gone = b.particles.reshape(len(X), particles, 6), np.zeros(b.n_particles, dtype=bool)
        P[:] = start
        P[:, :, 4] *= b.ref.frequency / self.place.ref.frequency      # (as the entrance does where a cavity sets the clock)
        P[:, :, 4] += X[:, :1]
        P[:, :, 5] += X[:, 1:2]
        for k in range(len(self.edges) - 1):
            self._slice(g, b, states, k, lambda part: self._tell(0.92 + 0.05 * part, OFTEN), gone)
        truth, ok, found = P.copy(), ~gone.reshape(len(X), particles), []
        for i, walk in enumerate(walks.values()):
            beam = walk.beam
            for k in range(len(self.edges) - 1):
                walk.half(k)
                self._tell(0.97 + 0.03 * i / len(X), OFTEN)
            out["through_maps"] += int(np.count_nonzero(walk.through))
            both = ok[i] & ~beam.lost
            if np.count_nonzero(both) > 1:
                P = beam.particles[both]                              # against the training's reference, as the truth
                P[:, 4] += beam.ref.phi_s - states[-1, 1] + X[i, 0]
                P[:, 5] += beam.ref.w_kin - states[-1, 0]
                found.append(G.beam_errors(network, P, truth[i][both]))
        return {**out, **{k: G.worst(q[k] for q in found) for k in (*G.WIDTHS, "centre")}}

    def _set(self, group, values, phase: float, between, ref) -> None:
        """Set a copy of the group to ``values``: every cavity ``phase`` + its ``between`` (deg) off the lattice's."""
        nominal, amp = G.settings_record(group), float(group._child_amp())
        for s, v in zip(self.settings, values, strict=True):
            for i in s.maps:
                c = group.children[i][1]
                for name, f0 in (("ke", nominal[i][0]), ("kb", nominal[i][1])):
                    if f0 is not None:
                        setattr(c, name, float(v) * getattr(c, name) if s.kind != "factor" else
                                float(v) / (float(c.scale) * (1.0 + float(c.voltage_rel)) * amp))
        if not self.cavities:
            return
        # the phases: from the line's clock in every cavity, whatever rule the lattice has (a synchronous phase answers
        # to the other cavities of the group), turned until the reference meets the ones asked for
        for i in self.cavities:
            group.children[i][1].p_flag = P_CLOCK
        for _ in range(5):
            probe = G.copy_group(group)
            states = G.reference_states(probe, ref, 2 * int(sum(self.place.steps)), 0.5 * self.place.ds)
            end = ref.copy()
            probe._propagate_frequency_to_ref(end)
            end.w_kin, end.phi_s, end.s = (float(q) for q in states[-1])
            off = G.wrap(self.ref_phase + phase + between - G.cavity_phases(probe, self.cavities, end, float(states[0, 1])))
            if np.abs(off).max() < 1e-7:
                break
            for i, q in zip(self.cavities, off, strict=True):
                c = group.children[i][1]
                c.phase_offset = c.phase_offset + float(q)

    def run(self) -> G.GroupNetwork:
        if self.samples < 10:
            raise ValueError(f"{self.samples} samples: a training takes 10 at the very least")
        self.data()
        network = self.fit()
        self.test(network)
        network.meta["times"] = dict(self.times)
        return network


# ---- the groups of a lattice ---------------------------------------------------------------------------------------------------------
def places_of(lattice, ref, names=None) -> list:
    """The groups of superposed maps of ``lattice`` a network can be trained for (``names``: only these), each as a run
    from the entrance reference ``ref`` meets it (``GroupPlace``)."""
    from linac_gen.tracking.backtrack import build_replay_table
    from linac_gen.tracking.tracker import field_map_bundle_sizes, field_map_step_counts
    found = [(i, e) for i, e in enumerate(lattice.elements) if not why_not(e)]
    if not found:
        return []
    table = build_replay_table(lattice, ref, end=found[-1][0])
    out = []
    for i, e in found:
        n_int, _n_sc, ds, every, bundles = field_map_step_counts(lattice, e)
        out.append(GroupPlace(i, e, table[i].make_ref(ref.species), field_map_bundle_sizes(n_int, every, bundles), ds))
        e.reset_run_state()
    corrector_magnets(out)
    return out if names is None else [p for p in out if p.group.name in set(names)]


@dataclass
class GroupState:
    """A group of superposed maps of a lattice and its network: ``network``, or ``why`` there is none ("": none was
    trained for its maps yet).  ``place``: None when none is possible."""
    index: int
    group: SuperposedFieldMap
    place: GroupPlace | None
    network: G.GroupNetwork | None
    why: str


def states_of(lattice, ref, root=None) -> list:
    """Every group of superposed maps of ``lattice``, and the network kept for it (``find_network``) that stands for it as
    the lattice sets it and as a run from the entrance reference ``ref`` meets it (``GroupState``)."""
    places = {p.index: p for p in places_of(lattice, ref)}
    kept, out = kept_networks(root) if places else [], []
    for i, e in enumerate(lattice.elements):
        if isinstance(e, SuperposedFieldMap):
            network, why = find_network(places[i], kept=kept) if i in places else (None, why_not(e))
            out.append(GroupState(i, e, places.get(i), network, why))
    return out


def add_beam(places, lattice, config, should_stop=None) -> str:
    """Give every place the second moments of the beam ``config`` (``core.config.BeamConfig``) there, from an envelope run
    (``should_stop()`` true ends it early).  Returns what went wrong, in words, "": nothing."""
    from linac_gen.cli.common import run_envelope_sim
    try:
        if not places:
            return ""
        part = copy.copy(lattice)
        part.elements = lattice.elements[:max(1, *(p.index for p in places))]          # (the first element's: the beam given)
        res = run_envelope_sim(part, config, should_abort=should_stop)
        s = np.asarray(res.s, float)
        for p in places:
            row = int(np.searchsorted(s, p.ref.s + 1e-6, side="right")) - 1
            p.sigma = np.array(res.sigma_matrix[max(row, 0)], float)
    except Exception as error:                                             # noqa: BLE001 - the test takes its own beam then
        return f"{type(error).__name__}: {error}"
    return ""


def networks_root() -> Path:
    """Where the networks of groups are kept, relative to the working directory."""
    return Path("linac_gen/surrogates/weights/groups")


def _roots(root=None) -> list:
    """The folders to look in: ``root``, or the working directory's and the one of the HELIX tree in use."""
    if root is not None:
        return [Path(root)]
    tree = Path(__file__).resolve().parent / "weights" / "groups"
    here = networks_root()
    return [here] if here.resolve() == tree else [here, tree]


def kept_networks(root=None) -> list:
    """The networks kept in ``root`` (a folder of them, or one network's own; default: where ``train_groups`` puts them,
    in the working directory and in the HELIX tree), the newest first: ``[(folder, metadata)]``."""
    import json
    found = {}
    for folder in _roots(root):
        inside = [folder, *folder.iterdir()] if folder.is_dir() else []
        for f in inside:
            try:
                if (f / "network.npz").is_file():
                    found[f.resolve()] = ((f / "metadata.json").stat().st_mtime, f, json.loads((f / "metadata.json").read_text()))
            except (OSError, ValueError, RecursionError):          # a folder being written, or a torn one
                continue
    return [(f, meta) for _t, f, meta in sorted(found.values(), key=lambda q: -q[0]) if isinstance(meta, dict)]


def _around(nominal, now) -> bool:
    """Whether the settings ``nominal`` in a network's metadata are those of the group now (``groups.settings_record``)."""
    try:
        pairs = [q for one, other in zip(nominal, now, strict=True) for q in zip(one, other, strict=True)]
        return all(a is b is None or abs(a - b) <= G.SAME * max(1.0, abs(b)) for a, b in pairs)
    except (TypeError, ValueError):
        return False


def find_network(place: GroupPlace, root=None, *, kept=None):
    """``(network, "")``: a network kept for the maps of this group (``kept_networks``; ``kept``: its answer, when many
    groups are looked up) that stands for it as the lattice sets it and as the run cuts it: one trained around these very
    settings if there is one, at the energy nearest to the beam's, and the newest of them; or ``(None, why)``: what the
    closest one was not trained for, "" when there is none for these maps."""
    maps, stem, now = G.identity(place.group), place.stem(), G.settings_record(place.group)
    mine = [q for q in (kept_networks(root) if kept is None else kept) if q[1].get("identity") == maps]

    def order(q):                                                  # its own before the others; then the newest (stable)
        w = float(place.ref.w_kin)
        try:
            off = abs(float(q[1].get("energy_MeV")) - w) / w       # (to 0.01 %: below that it is the same energy)
        except (TypeError, ValueError):
            off = math.inf
        return not q[0].name.startswith(stem), not _around(q[1].get("nominal"), now), round(off, 4)

    mine.sort(key=order)
    why = ""
    for f, _meta in mine:
        try:
            network = G.load_network(f)
            reason = stands_for(network, place)
        except (OSError, ValueError, LookupError, TypeError, ArithmeticError) as error:
            network, reason = None, f"{f.name} cannot be read ({error})"
        if not reason:
            return network, ""
        why = why or reason
    return None, why


def stands_for(network: G.GroupNetwork, place: GroupPlace) -> str:
    """Why ``network`` does not stand for the group at ``place`` in a run, in words; "": it does."""
    beam = Beam(ref=place.ref.copy(), n_particles=1, current=0.0)
    try:
        G.GroupWalk(network, G.copy_group(place.group), beam, place.steps, place.ds, outside="maps")
    except G.NotTrained as why:
        return str(why)
    return ""


def _same_training(old: G.GroupNetwork, new: G.GroupNetwork) -> bool:
    """Whether two networks for the same maps were trained around the same settings, over the same ranges."""
    def what(q):
        return (q.nominal, [(s.kind, tuple(s.maps), s.low, s.high, s.phase) for s in q.settings],
                *(float(q.meta[k]) for k in ("energy_range_MeV", "phase_range_deg", "radius_mm")))

    w = new.meta["energy_MeV"]
    return what(old) == what(new) and abs(float(old.meta["energy_MeV"]) - w) <= 1e-6 * w


def _folder_for(network: G.GroupNetwork, place: GroupPlace, root) -> Path:
    """Where to save it: over one of the same training (``_same_training``), unless that can be used and this one
    cannot; else in a folder of its own."""
    root, n = Path(root), 1
    while True:
        folder = root / (place.stem() + (f"-{n}" if n > 1 else ""))
        try:
            old = G.load_network(folder)
            if _same_training(old, network) and (old.meta.get("failed") or not network.meta.get("failed")):
                return folder
        except FileNotFoundError:
            return folder
        except (OSError, LookupError, TypeError, ValueError):                 # not one that can be read: it stays
            pass
        n += 1


def _save(network: G.GroupNetwork, place: GroupPlace, root) -> None:
    """Save it (``_folder_for``), and look that it is there whole: another program can be writing into the same folder."""
    def there(file, sha) -> bool:
        try:
            return hashlib.sha256((folder / file).read_bytes()).hexdigest() == sha
        except OSError:
            return False

    for _ in range(10):
        folder = _folder_for(network, place, root)
        network.save(folder)
        if there("metadata.json", network.stamp) and there("network.npz", network.sha256):
            return
        time.sleep(random.uniform(0.0, 0.2))
    raise OSError(f"{folder}: another program writes there")


_SHARED = {}


def _worker(threads: int, parts, stop) -> None:
    import multiprocessing
    import threading

    from linac_gen.parallel.threads import init_worker
    init_worker(threads)
    _SHARED.update(parts=parts, stop=stop)
    parent = multiprocessing.parent_process()
    if parent is not None:                       # a program that is killed takes its training with it
        def leave():
            parent.join()
            os._exit(1)
        threading.Thread(target=leave, daemon=True).start()


def _train_one(n: int, place, ranges, options):
    parts, stop = _SHARED["parts"], _SHARED["stop"]

    def tell(part):
        parts[n] = part

    return GroupTraining(place, ranges, progress=tell, should_stop=lambda: bool(stop.value), **options).run()


def train_groups(places, ranges: Ranges | None = None, *, workers: int | None = None, root=None, progress=None,
                 should_stop=None, **options) -> list:
    """Train a network for every one of ``places`` (``places_of``) and save it: ``[(place, network or None, why not)]``, in
    their order.  ``workers`` processes (default: one per group, up to ``available_workers``); ``progress(parts)`` gets
    how far each group is (0..1) now and then; ``options``: those of ``GroupTraining``.  ``should_stop()`` true: the
    networks that are ready are kept, and ``OperationCancelled`` is raised.  A name in ``ranges`` that no map of these
    groups has is said in a warning.  OSError when nothing can be written into ``root``.  When a process dies (out of
    memory, killed), the groups that are not done start again, each in a pool of its own and half as many at a time: a
    group whose process dies three times gets no network, the others get theirs.  Any other error of one group is
    that group's "why not"."""
    from linac_gen.core.cancelled import OperationCancelled
    places, ranges = list(places), ranges or Ranges()
    if not places:
        return []
    unknown = unknown_maps(places, ranges)
    if unknown:
        import warnings
        warnings.warn(f"{', '.join(unknown)}: no field map of the groups to train; what the ranges say of it is not used",
                      stacklevel=2)
    root = Path(networks_root() if root is None else root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=root):                               # said now, not when the first one is trained
        pass
    workers = max(1, min(len(places), int(workers or available_workers())))
    done = [None] * len(places)

    def keep(n, network, why=""):
        if network is not None:
            try:
                _save(network, places[n], root)
            except OSError as error:
                network, why = None, f"it was trained, but could not be saved: {error}"
        done[n] = (places[n], network, why)

    asked = should_stop or (lambda: False)
    if workers == 1:
        parts = [0.0] * len(places)
        for n, place in enumerate(places):
            def tell(part, n=n):
                parts[n] = part
                if progress is not None:
                    progress(list(parts))
            try:
                keep(n, GroupTraining(place, ranges, progress=tell, should_stop=asked, **options).run())
            except OperationCancelled:
                raise
            except ValueError as why:
                keep(n, None, str(why))
            except Exception as why:                         # noqa: BLE001 - this group's; the others are trained
                keep(n, None, f"{type(why).__name__}: {why}")
        return done

    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool

    from linac_gen.parallel.threads import worker_threads
    context = multiprocessing.get_context("spawn")
    parts, stop = context.Array("d", len(places), lock=False), context.Value("b", 0, lock=False)
    # the longest first: samples times the steps they are pushed in times the maps
    cost = [(1 + 1.5 * sum(kind_of(c) == "cavity" for _z, c in p.group.children)) * len(p.group.children)
            * p.group.length / (max(0.5 * p.ds, TRUTH_STEP) if G.magnets_only(p.group) else 0.5 * p.ds) for p in places]

    def in_processes(left, workers) -> bool:
        """Train the groups ``left``; whether that was stopped.  A process that dies ends the others."""
        cancelled = False
        with ProcessPoolExecutor(workers, mp_context=context, initializer=_worker,
                                 initargs=(worker_threads(workers), parts, stop)) as pool:
            try:
                jobs = {pool.submit(_train_one, n, replace(places[n], group=G.copy_group(places[n].group)), ranges,
                                    options): n for n in left}
                pending = set(jobs)
                while pending:
                    ready, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    if asked() and not cancelled:
                        cancelled = True
                        stop.value = 1
                        pool.shutdown(wait=False, cancel_futures=True)
                    if cancelled:                            # (``wait`` never gives those the shutdown has cancelled)
                        pending = {job for job in pending if not job.cancelled()}
                    for job in ready:
                        if job.cancelled():
                            continue
                        try:
                            keep(jobs[job], job.result())
                        except ValueError as why:
                            keep(jobs[job], None, str(why))
                        except (OperationCancelled, BrokenProcessPool):
                            pass
                        except Exception as why:             # noqa: BLE001 - this group's; the others are trained
                            keep(jobs[job], None, f"{type(why).__name__}: {why}")
                    if progress is not None:
                        progress([float(p) for p in parts])
            except BrokenProcessPool:                        # (while they were handed over)
                pass
            except BaseException:                            # Ctrl-C: the others stop as well
                stop.value = 1
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        return cancelled

    def alone(left, workers) -> bool:
        """Train the groups ``left``, each in a pool of its own, ``workers`` at a time: a process that dies ends its own
        group, which is tried once more.  Whether that was stopped."""
        cancelled, waiting, running, died = False, list(left), {}, dict.fromkeys(left, 0)
        try:
            while waiting or running:
                while waiting and len(running) < workers and not cancelled:
                    n = waiting.pop(0)
                    parts[n] = 0.0
                    pool = ProcessPoolExecutor(1, mp_context=context, initializer=_worker,
                                               initargs=(worker_threads(workers), parts, stop))
                    running[pool.submit(_train_one, n, replace(places[n], group=G.copy_group(places[n].group)), ranges,
                                        options)] = n, pool
                ready, _rest = wait(set(running), timeout=0.25, return_when=FIRST_COMPLETED)
                if asked() and not cancelled:
                    cancelled, stop.value = True, 1
                    waiting.clear()
                for job in ready:
                    n, pool = running.pop(job)
                    try:
                        keep(n, job.result())
                    except BrokenProcessPool:
                        died[n] += 1
                        if not cancelled and died[n] < 2:
                            waiting.append(n)
                        elif not cancelled:
                            keep(n, None, "its training process died, three times")
                    except OperationCancelled:
                        pass
                    except ValueError as why:
                        keep(n, None, str(why))
                    except Exception as why:                 # noqa: BLE001 - this group's; the others are trained
                        keep(n, None, f"{type(why).__name__}: {why}")
                    pool.shutdown(wait=False)
                if progress is not None:
                    progress([float(p) for p in parts])
        except BaseException:                                # Ctrl-C: the others stop as well
            stop.value = 1
            for _n, pool in running.values():
                pool.shutdown(wait=False, cancel_futures=True)
            raise
        return cancelled

    left = sorted(range(len(places)), key=lambda n: -cost[n])
    if in_processes(left, workers):
        raise OperationCancelled("the training was stopped")
    left = [n for n in left if done[n] is None]
    if left:                                                 # a process died, and with it the pool of all that were in it
        if not any(done) and not any(parts):
            raise RuntimeError("the processes of the training died as they began; a script that calls train_groups has to "
                               'do it under if __name__ == "__main__":')
        if alone(left, max(1, workers // 2)):
            raise OperationCancelled("the training was stopped")
    return done


def available_workers() -> int:
    """The processes ``train_groups`` takes by default at most."""
    from linac_gen.parallel.threads import get_threads
    return max(1, min(get_threads(), os.cpu_count() or 1) - 2)
