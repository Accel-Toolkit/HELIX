"""Networks for groups of superposed field maps (``SUPERPOSE_MAP``) in multiparticle runs.

HELIX pushes a beam through a group of superposed maps -- quadrupoles, correctors, solenoids, RF cavities whose fields
overlap -- in up to thousands of small steps through the sum of its maps.  A network trained for the group
(``group_training``) gives the same motion in a few slices: the group is cut where the run puts its space-charge kicks
and where it ends its space-charge steps, two slices per kick, so the kicks, the pipe, the scrapers and the rows of
beam sizes stay HELIX's own.

What the network gives.  Per slice 62 numbers (mm, mrad, deg, MeV):

    0-5     what a particle on the axis gets over the slice: x, x', y, y', phase, energy
    6-29    how these six depend on x, x', y, y' at the slice's start
    30-56   what the kicks x', y' and the energy have beyond that away from the axis, as polynomials of x and y up to
            the third order (x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3; three times nine)
    57-61   the turn of the slopes by the longitudinal magnetic field away from the axis (x, y, x^2, xy, y^2)

Its inputs are the settings of the group's maps -- the factor of each magnet, amplitude and phase of each cavity -- and
the energy.  It is asked once per run and group, at five energies and eleven phases; between them the numbers follow a
short series, and every particle moves with the numbers of its own energy and its own RF phase (``_push_numpy``, or the
same loop compiled, ``csrc/slice_map_kernels.cpp``).

What stays HELIX's.  The reference particle goes through the field maps in the run's own steps, so the energy and the
RF clock behind the group are those of a run without networks, to the last bit.  A particle outside the trained range
(too far from the axis, off in energy or phase) goes through the field maps for that slice
(``GroupWalk._through_maps``; ``set_outside``).

A network answers only for what it was trained for: the same maps in the same places, the same slices, particle and
clock, and settings inside its ranges; and one that another version of HELIX trained only after a check against the
field maps at its first use (``first_use``).  Otherwise the whole group goes through its field maps, and the run says
why (``NotTrained``, ``start``).  ``surrogates.registry`` holds the networks in use, by the name of their element.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import sys
import threading
import warnings
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from linac_gen.core import momentum
from linac_gen.core.beam import Beam
from linac_gen.elements.superposed_field_map import SuperposedFieldMap

__all__ = ["CENTRE_LIMIT", "FORMAT", "N_OUT", "OUTSIDE_ENV", "SIZE_LIMIT", "GroupNetwork", "GroupWalk", "NotTrained",
           "Setting", "beam_errors", "copy_group", "copy_lattice", "errors_text", "failure", "first_use", "identity", "is_group", "load_network",
           "outside_held", "outside_rule", "reference_states", "set_outside", "settings_record", "start", "summary"]

#: the layout of a network's folder (``GroupNetwork.save``)
FORMAT = 1
#: the numbers a slice has
N_OUT = 62
#: a particle whose (p_z / p)^2 at a slice's end is below this goes through the field maps
Q_MIN = 1e-2
#: where the network is asked: phases against the training's reference (deg), as parts of the trained range, and
#: energies, as parts of the trained range (the zeros of the fifth Chebyshev polynomial)
PHASE_NODES = np.linspace(-1.0, 1.0, 11)
ENERGY_NODES = np.cos(np.pi * (np.arange(5) + 0.5) / 5)[::-1]
#: the push of the particles outside the trained range: the run's own steps; in a group of magnets, where those are
#: shorter than ``FINE_STEP`` (mm), steps of about ``MAP_STEP``
FINE_STEP, MAP_STEP = 0.5, 1.0
#: how far two factors may differ and still count as the same (relative)
SAME = 1e-9
#: how far the RF clock of a group with a cavity may be from the training's (relative)
DETUNING = 1e-3
#: a network is not used when a test against the field maps (after its training, ``group_training``; ``first_use``)
#: finds a larger error behind its group: of an rms width of the beam, relative; or of the beam's centre, in parts of
#: that width (``beam_errors``, ``failure``)
SIZE_LIMIT, CENTRE_LIMIT = 0.01, 0.05
#: for that, a beam narrower than this part of the trained range counts as so wide
NARROW = 0.01
#: the widths a test compares: the column of the particles, the narrowest that is compared (mm, deg, MeV), its name
WIDTHS = {"size_x": (0, 0.0, "the rms beam size"), "size_y": (2, 0.0, "the rms beam size"),
          "bunch_length": (4, 0.05, "the bunch length"), "energy_spread": (5, 1e-9, "the energy spread")}
#: ``NotTrained.kind`` of a setting, an energy or a phase outside the training's ranges
OUTSIDE = "outside its range"
#: the environment variable of :func:`set_outside` (processes started later inherit it)
OUTSIDE_ENV = "HELIX_GROUP_OUTSIDE"


class NotTrained(Exception):
    """A network does not stand for a group in this run: what it was not trained for, in words.  ``kind``: the same in
    short, for counts over many runs (``base.tally``)."""

    def __init__(self, why: str, kind: str = "not what it was trained on"):
        super().__init__(why)
        self.kind = kind


def outside_rule() -> str:
    """What a run does with a particle outside a network's trained range: ``"maps"`` (default), it goes through the
    field maps for that slice; ``"network"``, the network answers for it too, its series going on past what it was
    trained for.  The one this thread holds (:func:`outside_held`), else the process's (:func:`set_outside`)."""
    rule = getattr(_LOCAL, "outside", None)
    if rule is not None:
        return rule
    rule = os.environ.get(OUTSIDE_ENV, "maps").strip().lower() or "maps"
    if rule not in ("maps", "network"):
        raise ValueError(f"{OUTSIDE_ENV}={rule!r}: 'maps' or 'network'")
    return rule


def _a_rule(rule: str) -> str:
    if rule not in ("maps", "network"):
        raise ValueError(f"particles outside the trained range: {rule!r} is neither 'maps' nor 'network'")
    return rule


def set_outside(rule: str) -> None:
    """Set :func:`outside_rule` for the runs that start from now on in this process and in the ones it starts."""
    os.environ[OUTSIDE_ENV] = _a_rule(rule)


_LOCAL = threading.local()


@contextlib.contextmanager
def outside_held(rule: str | None = None):
    """Inside it, in this thread, :func:`outside_rule` is ``rule`` (None: what it is now), whatever is set meanwhile:
    one run, or all the runs of a study, treats such particles in one way."""
    rule = outside_rule() if rule is None else _a_rule(rule)
    before = getattr(_LOCAL, "outside", None)
    _LOCAL.outside = rule
    try:
        yield
    finally:
        _LOCAL.outside = before


def is_group(element) -> bool:
    """Whether ``element`` is a group of superposed maps on a straight axis, the kind a network can stand for (a
    curved group, ``SUPERPOSE_MAP_OUT``, is not)."""
    return isinstance(element, SuperposedFieldMap) and not hasattr(element, "prepare_reference")


def copy_group(group):
    """A copy of a group and of its maps' settings, as before a run; the fields themselves are shared."""
    g = copy.copy(group)
    g.children = [(z0, copy.copy(c)) for z0, c in group.children]
    g.reset_run_state()
    return g


# ---- what a group is -----------------------------------------------------------------------------------------------------
def copy_lattice(lattice):
    """A copy of ``lattice`` for a run of its own.  The data of its field maps, which no run changes, are shared."""
    shared = {}
    for e in lattice.elements:
        for part in (e, *(c for _z, c in getattr(e, "children", None) or ())):
            for name in ("field_data", "_interpolators", "_fused_packs"):
                data = getattr(part, name, None)
                if data is not None:
                    shared[id(data)] = data
    return copy.deepcopy(lattice, shared)


def _is_rf(child) -> bool:
    return any(not ch.is_static for ch in child.field_data.channels)


def _is_electric(child) -> bool:
    return any(ch.is_electric for ch in child.field_data.channels)


def magnets_only(group) -> bool:
    """Whether every map of ``group`` is a static magnetic field: nothing in it changes an energy or asks the clock."""
    return not any(_is_rf(c) or _is_electric(c) for _z, c in group.children)


def longer_steps(m: int, half: float, most: float) -> tuple:
    """``m`` steps of ``half`` mm through magnets as fewer steps of at most ``most`` mm: ``(how many, their length, early)``.
    A step of the run is a kick and then a drift, so its kick comes half a step early: a drift of ``early`` mm before the
    longer steps and one of minus that behind them has theirs as early."""
    n = max(1, math.ceil(m * half / most - 1e-9))
    step = m * half / n
    return n, step, 0.5 * (step - half)


def _unchangeable(a) -> bool:
    """Whether nobody can change the array ``a`` in place (the maps read from files are read-only)."""
    while isinstance(a, np.ndarray):
        if a.flags.writeable:
            return False
        a = a.base
    return a is None or isinstance(a, bytes)


def _content(channel) -> str:
    """The hash of one channel's grid and field values; kept on the channel while it has the same read-only arrays."""
    arrays = [(name, getattr(channel, name, None)) for name in ("x", "y", "z", "r", "Fx", "Fy", "Fz", "Fr", "Fq")]
    arrays = [(name, a) for name, a in arrays if a is not None]
    kept = getattr(channel, "_content_hash", None)
    if kept is not None and len(kept[0]) == len(arrays) and all(
            k is a and _unchangeable(a) for k, (_name, a) in zip(kept[0], arrays, strict=True)):
        return kept[1]
    h = hashlib.sha256()
    for name, a in arrays:
        a = np.asarray(a, dtype=float)
        h.update(f"{name}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    channel._content_hash = (tuple(a for _name, a in arrays), h.hexdigest())
    return channel._content_hash[1]


def _interpolation(child) -> str:
    """How ``child`` interpolates in its maps: as it was built, whatever the setting has become since."""
    for parts in (getattr(child, "_interpolators", None) or {}).values():
        for f in parts.values():
            return str(f.method)
    return "linear"


def identity(group) -> str:
    """What makes two groups the same to a network: the maps themselves (their values, not their file names), their
    places in the group and the RF frequency.  Not how they are set."""
    h = hashlib.sha256()
    for z0, child in group.children:
        h.update(repr((round(float(z0), 6), round(float(child.length), 6), round(float(child._z_map_start), 6),
                       _interpolation(child),
                       round(float(child.frequency), 9) if _is_rf(child) else 0.0)).encode())
        for kind, ch in sorted(child.field_data.channels.items(), key=lambda q: q[0].name):
            h.update(repr((kind.name, int(ch.geometry), float(ch.norm_factor))).encode())
            h.update(_content(ch).encode())
    return h.hexdigest()[:32]


def settings_record(group) -> list:
    """How the maps of ``group`` are set: per map the factor of its electric and of its magnetic field (None: it has
    no such field), errors of the cavities' amplitude included."""
    amp = float(group._child_amp())
    out = []
    for _z0, child in group.children:
        kinds = {ch.is_electric for ch in child.field_data.channels}
        out.append((float(child.effective_ke) * float(child.scale) * amp if True in kinds else None,
                    float(child.effective_kb) * float(child.scale) * amp if False in kinds else None))
    return out


@dataclass(frozen=True)
class Setting:
    """One input of the network: what is changed together, and how far it was trained.

    ``kind``: ``"rf"``, a cavity: its amplitude against the training lattice's (``low``..``high``), and its phase
    (``phase``: how far, in deg, the phase between it and the group's first cavity may differ from the training
    lattice's); ``"relative"``, a magnet: its factor against the training lattice's; ``"factor"``, a corrector: the
    factor itself.  ``maps``: the places in the group (from 0) of the maps it sets."""
    name: str
    kind: str
    maps: tuple
    low: float
    high: float
    phase: float = 0.0


def named(setting: Setting, group) -> str:
    """The maps of ``setting`` as ``group`` names them, with the file of a single one: a network also stands for another
    group of the same maps, whose names it does not have."""
    names = "+".join(group.children[i][1].name for i in setting.maps)
    return names + setting.name[setting.name.index(" ("):] if " (" in setting.name else names


# ---- the network -----------------------------------------------------------------------------------------------------------
class GroupNetwork:
    """The network of one group: its weights, and what it was trained for.

    ``meta`` (``metadata.json``): the group's name and its maps, ``identity``, the settings with their ranges, the
    particle, the clock, the ranges of phase and energy, how it was trained and what its test gave.  ``arrays``
    (``network.npz``): the weights and normalisation, the slices (``edges``, mm), the training's reference at them
    (``ref_w``, ``ref_clock``), where RF acts (``rf``), the trained distance from the axis (``radius``, mm)."""

    def __init__(self, meta: dict, arrays: dict, folder=None):
        self.meta = dict(meta)
        self.folder = None if folder is None else str(folder)
        self.settings = [s if isinstance(s, Setting) else Setting(**{**s, "maps": tuple(s["maps"])})
                         for s in meta["settings"]]
        self.nominal = [tuple(q) for q in meta["nominal"]]       # settings_record of the training lattice
        self.arrays = {k: np.asarray(v) for k, v in arrays.items()}
        self.sha256 = ""                                          # of network.npz, once saved or loaded
        self.stamp = ""                                           # of metadata.json, which holds the other one's
        self.checked = {}                                         # first_use: version of HELIX -> what it found
        a = self.arrays
        self.edges, self.rf, self.radius = a["edges"].astype(float), a["rf"].astype(bool), a["radius"].astype(float)
        self.ref_w, self.ref_clock = a["ref_w"].astype(float), a["ref_clock"].astype(float)
        self.ref_phase = np.asarray(a["ref_phase"], float)       # of each cavity as the reference enters the group (deg)
        self.weights = [a[f"w{i}"] for i in range(sum(k[0] == "w" and k[1:].isdigit() for k in a))]
        self.cavities = [i for s in self.settings if s.kind == "rf" for i in s.maps]
        self.energy_range, self.phase_range = float(meta["energy_range_MeV"]), float(meta["phase_range_deg"])

    # -- files ---------------------------------------------------------------------------------------------------------------
    def save(self, folder) -> Path:
        """Write ``network.npz`` and ``metadata.json`` into ``folder`` (made if missing; the metadata last, with the
        other file's hash, so that a half-written folder is not taken for a network).  What ``first_use`` found of a
        network that was there before is not this one's (``_found_before``)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        data = io.BytesIO()
        np.savez(data, **self.arrays)
        self.sha256 = hashlib.sha256(data.getvalue()).hexdigest()
        meta = {**self.meta, "format": FORMAT, "settings": [asdict(s) for s in self.settings],
                "nominal": [list(q) for q in self.nominal], "network_sha256": self.sha256}
        text = json.dumps(_plain(meta), indent=1, allow_nan=False).encode()
        _write(folder / "network.npz", data.getvalue())
        _write(folder / "metadata.json", text)
        self.stamp = hashlib.sha256(text).hexdigest()
        self.folder = str(folder)
        return folder

    def sound(self) -> None:
        """ValueError when the parts read from a folder do not belong together or a number of them is none (the weights of
        one that failed its test can be: it is there to say so)."""
        a, n = self.arrays, len(self.edges) - 1
        inputs = 1 + len(self.settings) + len(self.cavities)                    # (``features``)
        shapes = {"rf": (n,), "radius": (n,), "ref_w": (n + 1,), "ref_clock": (n + 1,),
                  "ref_phase": (len(self.cavities),), "linear": (inputs + 1, n * N_OUT), "in_mean": (inputs,),
                  "in_std": (inputs,), "out_mean": (n * N_OUT,), "out_std": (n * N_OUT,)}
        wrong = [k for k, shape in shapes.items() if a[k].shape != shape]
        width = inputs
        for i in range(0, len(self.weights), 2):
            w, b = self.weights[i:i + 2]
            if w.shape != (len(b), width):
                wrong.append(f"w{i}")
            width = len(b)
        if n < 1 or wrong or width != n * N_OUT:
            raise ValueError(f"its parts do not belong together ({', '.join(wrong) or 'its layers'})")
        numbers = [self.meta[k] for k in ("mass_MeV", "charge", "wavelength_mm", "energy_range_MeV", "phase_range_deg")]
        numbers += [q for s in self.settings for q in (s.low, s.high, s.phase)]
        numbers += [f for q in self.nominal for f in q if f is not None]
        whole = self.meta.get("failed") or all(np.isfinite(q).all() for q in a.values() if q.dtype.kind == "f")
        if not (whole and all(math.isfinite(q) for q in numbers)):
            raise ValueError("a number in it is none")
        if not self.energy_range > 0.0 or not (self.ref_w > 0.0).all():
            raise ValueError("it has no energy range")
        if not (self.meta["wavelength_mm"] > 0.0 and self.meta["mass_MeV"] > 0.0):
            raise ValueError("it has no RF clock, or no particle")
        if any(not s.maps or any(not 0 <= i < len(self.nominal) for i in s.maps) for s in self.settings):
            raise ValueError("its settings are not those of its maps")

    @property
    def name(self) -> str:
        return str(self.meta.get("name", "group"))

    # -- does it stand for this group ----------------------------------------------------------------------------------------
    def values(self, group) -> np.ndarray:
        """The network's settings as ``group`` is set; ``NotTrained`` when one is outside what it was trained for."""
        now, out, used = settings_record(group), [], set()
        for s in self.settings:
            found = []
            for i in s.maps:
                used.add(i)
                for f, f0, which in zip(now[i], self.nominal[i], ("electric", "magnetic"), strict=True):
                    if f is None:
                        continue
                    if s.kind == "factor":
                        found.append(f)
                    elif f0:
                        found.append(f / f0)
                    elif f:                                        # (it changes with the other one: from zero to zero)
                        raise NotTrained(f"the {which} field of {group.children[i][1].name} stood at zero in the training")
            v = found[0]
            if not all(abs(q - v) <= SAME * max(1.0, abs(v)) for q in found):
                raise NotTrained(f"the {'fields' if len(s.maps) == 1 else 'maps'} of {named(s, group)} are not set together, "
                                 "as they were in the training")
            if not s.low - SAME <= v <= s.high + SAME:
                of = "" if s.kind == "factor" else " of the training lattice's"
                raise NotTrained(f"{named(s, group)} is at {v:.4g}{of}; trained from {s.low:.4g} to {s.high:.4g}", OUTSIDE)
            out.append(v)
        for i, (q, q0) in enumerate(zip(now, self.nominal, strict=True)):
            if i not in used and any(f is not None and not abs(f - f0) <= SAME * max(1.0, abs(f0))
                                     for f, f0 in zip(q, q0, strict=True)):
                raise NotTrained(f"{group.children[i][1].name} was held in the training at another setting")
        return np.array(out)

    def check(self, group, ref, edges, steps: int) -> None:
        """``NotTrained`` when this network does not stand for ``group`` in a run with the slices ``edges`` (mm), cut into
        ``steps`` integration steps, and the particle of ``ref``.  (Its settings: ``values``; its clock, energy and
        phase: ``GroupWalk``.)"""
        failed = self.meta.get("failed")
        if failed:
            raise NotTrained(str(failed), "failed its test")
        _straight(group)
        if identity(group) != self.meta["identity"]:
            raise NotTrained("its field maps, their places or their frequency are not those of the training")
        if len(edges) != len(self.edges):                   # (two slices per kick)
            raise NotTrained(f"this run has {(len(edges) - 1) // 2} space-charge kicks in it, the training had "
                             f"{(len(self.edges) - 1) // 2}")
        if np.abs(np.asarray(edges) - self.edges).max() > 1e-3:
            raise NotTrained("its space-charge kicks are not where they were in the training")
        if steps != self.meta.get("integration_steps", steps):
            raise NotTrained(f"this run has {steps} integration steps in it, the training had "
                             f"{self.meta['integration_steps']}")
        sp = ref.species
        if abs(sp.mass - self.meta["mass_MeV"]) > 1e-6 * sp.mass or sp.charge != self.meta["charge"]:
            raise NotTrained("it was trained for another particle")
        if not momentum.enabled():
            raise NotTrained("this run gives every particle the reference's momentum, the training each its own")

    # -- the answers --------------------------------------------------------------------------------------------------------------
    def ask(self, features: np.ndarray) -> np.ndarray:
        """The network itself: (n, inputs) -> (n, slices, 62)."""
        a = self.arrays
        h = (features - a["in_mean"]) / a["in_std"]
        for i in range(0, len(self.weights) - 2, 2):
            h = h @ self.weights[i].T + self.weights[i + 1]
            h = h / (1.0 + np.exp(-h))                              # SiLU
        y = (h @ self.weights[-2].T + self.weights[-1]) * a["out_std"] + a["out_mean"]
        y = y + np.column_stack([np.ones(len(features)), features]) @ a["linear"]
        return y.reshape(len(features), len(self.edges) - 1, N_OUT)

    def series(self, values, between) -> list:
        """The numbers of every slice at these settings as the series over a particle's energy and phase
        (``_push_numpy``): a (3, 62) array where no RF acts, else (15, 62)."""
        phases = PHASE_NODES * self.phase_range if self.cavities else np.zeros(1)
        p, w = (q.ravel() for q in np.meshgrid(phases, ENERGY_NODES, indexing="ij"))
        y = self.ask(features(self.settings, w, p, values, between))
        still = np.abs(p) < 1e-9                                       # (without RF: the same at every phase)
        quiet = np.linalg.pinv(_basis(w[still], None))
        ring = np.linalg.pinv(_basis(w, np.radians(p))) if self.cavities else None
        return [np.ascontiguousarray(ring @ y[:, k] if self.rf[k] else quiet @ y[still, k])
                for k in range(len(self.rf))]


def _plain(q):
    """``q`` as JSON has it: a number that is not finite is null."""
    if isinstance(q, dict):
        return {str(k): _plain(v) for k, v in q.items()}
    if isinstance(q, (list, tuple)):
        return [_plain(v) for v in q]
    if isinstance(q, np.generic):
        q = q.item()
    return None if isinstance(q, float) and not math.isfinite(q) else q


def _write(path: Path, data: bytes) -> None:
    """``data`` into the file ``path``, whole or not at all."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_bytes(data)
    os.replace(part, path)


def features(settings, energy, phase, values, between) -> np.ndarray:
    """The network's inputs, one row per ``energy`` (part of the range): the energy; per cavity its amplitude times
    cosine and sine of its phase against the training's reference; the other settings.  ``phase``: of the first cavity
    (deg); ``between``: per cavity how far its phase against the first one's is off the training lattice's.
    ``values`` and ``between`` for all rows alike, or one row each."""
    energy, values, between = np.asarray(energy, float), np.asarray(values, float), np.asarray(between, float)
    n = len(energy)

    def column(q, j):
        return np.broadcast_to(q[..., j], (n,))

    cols, k = [energy], 0
    for j, s in enumerate(settings):
        if s.kind == "rf":
            a = np.radians(np.asarray(phase, float) + column(between, k))
            cols += [column(values, j) * np.cos(a), column(values, j) * np.sin(a)]
            k += 1
    cols += [column(values, j) for j, s in enumerate(settings) if s.kind != "rf"]
    return np.column_stack(cols)


def _basis(w, a) -> np.ndarray:
    """The series' terms at the energies ``w`` (part of the range) and phases ``a`` (rad; None: no RF)."""
    e = [np.ones_like(w), w, w * w]
    if a is None:
        return np.column_stack(e)
    c, s = np.cos(a), np.sin(a)
    return np.column_stack([p * q for p in (np.ones_like(w), c, s, c * c, c * s) for q in e])


def load_network(folder) -> GroupNetwork:
    """The network saved in ``folder``.  OSError or ValueError when there is none in it that this HELIX can read."""
    folder = Path(folder)
    text = (folder / "metadata.json").read_bytes()
    try:
        meta = json.loads(text)
        if not isinstance(meta, dict):
            raise ValueError("metadata.json is not one of a network")
        if meta.get("format") != FORMAT:
            raise ValueError(f"a network of format {meta.get('format')!r}, this HELIX reads {FORMAT}")
        data = (folder / "network.npz").read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != meta.get("network_sha256"):
            raise ValueError("network.npz is not the file its metadata.json was written with")
        with np.load(io.BytesIO(data), allow_pickle=False) as d:
            network = GroupNetwork(meta, {k: d[k] for k in d.files}, folder)
        network.sound()
    except (ArithmeticError, AttributeError, EOFError, LookupError, RecursionError, TypeError, ValueError,
            zipfile.BadZipFile) as error:
        raise ValueError(f"{folder}: {error if type(error) is ValueError else f'{type(error).__name__}: {error}'}") from error
    network.sha256, network.stamp = sha, hashlib.sha256(text).hexdigest()
    try:
        checked = json.loads((folder / "checked.json").read_text())
    except (OSError, ValueError, RecursionError):
        checked = None
    network.checked = checked if isinstance(checked, dict) else {}
    return network


# ---- the particles of one slice ---------------------------------------------------------------------------------------------
def _poly3(g, x, y):
    return ((((g[:, 5] * x + g[:, 6] * y) + g[:, 2]) * x + (g[:, 7] * y + g[:, 3]) * y) + g[:, 0]) * x \
        + ((g[:, 8] * y + g[:, 4]) * y + g[:, 1]) * y


@np.errstate(over="ignore", invalid="ignore")                    # (a particle that has diverged)
def _push_numpy(particles, lost, coef, cos, sin, w_range, w_max, dw_ref, ref_phase, ref_energy, length, w0, wavelength,
                mass, exact, r_max, cos_min, outside) -> int:
    """``slice_push`` of ``csrc/slice_map_kernels.cpp`` in numpy, the same expressions in the same order: every
    particle that is not lost through one slice, in place; the ones outside the trained range stay as they are and are
    marked in ``outside``.  Returns how many those are."""
    outside[:] = False
    h = 0.5e-3 * length
    pc0_2 = w0 * (w0 + 2.0 * mass)
    inv_b0 = (w0 + mass) / math.sqrt(pc0_2)
    to_deg = 360.0 / wavelength
    alive = np.flatnonzero(~lost)
    for first in range(0, len(alive), 4096):
        i = alive[first:first + 4096]
        p = particles[i]
        w = (dw_ref + p[:, 5]) / w_range
        ok = (p[:, 0] * p[:, 0] + p[:, 2] * p[:, 2] <= r_max * r_max) & (np.abs(w) <= w_max)
        if cos is not None:
            ok &= cos[i] >= cos_min
        outside[i[~ok]] = True
        i, p, w = i[ok], p[ok], w[ok]
        x, xp, y, yp, dphi, dw = p.T.copy()
        b = [np.ones(len(i)), w, w * w]
        if cos is not None:
            c, s = cos[i], sin[i]
            for t in (c, s, c * c, c * s):
                b += [t, t * w, t * b[2]]
        g = b[0][:, None] * coef[0]
        for k in range(1, len(b)):
            g = g + b[k][:, None] * coef[k]
        u, v, wi = xp, yp, 1.0
        if exact:
            a1, a2 = xp * 1e-3, yp * 1e-3
            wi = np.sqrt((1.0 + a1 * a1) + a2 * a2)
            u, v = xp / wi, yp / wi
            x = x + h * ((wi - 1.0) * u)
            y = y + h * ((wi - 1.0) * v)
        q = [(((g[:, k] + g[:, 6 + 4 * k] * x) + g[:, 7 + 4 * k] * u) + g[:, 8 + 4 * k] * y) + g[:, 9 + 4 * k] * v
             for k in range(6)]
        xm, ym = x + h * u, y + h * v
        n1, n3, n5 = (_poly3(g[:, k:k + 9], xm, ym) for k in (30, 39, 48))
        turn = ((g[:, 59] * xm + g[:, 60] * ym) + g[:, 57]) * xm + (g[:, 61] * ym + g[:, 58]) * ym
        if exact:
            turn = turn * wi + (0.5 * (g[:, 13] - g[:, 19])) * (wi - 1.0)
        n1 = n1 + (turn * 0.5) * (v + q[3])
        n3 = n3 - (turn * 0.5) * (u + q[1])
        q[1] = q[1] + n1
        q[3] = q[3] + n3
        q[5] = q[5] + n5
        q[0] = q[0] + h * n1
        q[2] = q[2] + h * n3
        if exact:
            a1, a2 = q[1] * 1e-3, q[3] * 1e-3
            left = (1.0 - a1 * a1) - a2 * a2
            ok = left > Q_MIN
            outside[i[~ok]] = True
            wo = 1.0 / np.sqrt(np.where(ok, left, 1.0))
            q[0] = q[0] + h * ((wo - 1.0) * q[1])
            q[2] = q[2] + h * ((wo - 1.0) * q[3])
            q[1] = q[1] * wo
            q[3] = q[3] * wo
        a = 0.5 * (((xp * xp + yp * yp) + q[1] * q[1]) + q[3] * q[3]) * 1e-6
        d_w = dw_ref + dw
        e = w0 + d_w
        pc_2 = e * (e + 2.0 * mass)
        inv_b = (e + mass) / np.sqrt(pc_2)
        d_inv_b = -(mass * mass) * d_w * (e + w0 + 2.0 * mass) / (pc_2 * pc0_2 * (inv_b + inv_b0))
        way = length * d_inv_b + (length * (a / (np.sqrt(1.0 + a) + 1.0))) * inv_b
        q[4] = (dphi - ref_phase) + (q[4] + to_deg * way)
        q[5] = (dw - ref_energy) + q[5]
        out = np.column_stack(q)
        particles[i[ok] if exact else i] = out[ok] if exact else out
    return int(np.count_nonzero(outside))


# The same loop compiled and threaded (linac_gen._slice_map_kernels), bit for bit; LINAC_GEN_SLICE_KERNEL=0, or a HELIX
# built without it, keeps numpy.  Looked up at the first slice, and never by importing torch: on macOS the module binds
# the OpenMP runtime that torch loads (elements/field_map.py, _fm1d_lookup).
_kernel = None                          # the kernel; False: none to be had


def _kernel_lookup():
    global _kernel
    if _kernel is None:
        if os.environ.get("LINAC_GEN_SLICE_KERNEL", "1") == "0":
            _kernel = False
            return None
        if sys.platform == "darwin" and "torch" not in sys.modules:
            return None
        try:
            from linac_gen._slice_map_kernels import slice_push
        except ImportError:
            _kernel = False
        else:
            from linac_gen.parallel.threads import sync_kernels
            sync_kernels()
            _kernel = slice_push
    return _kernel or None


# ---- one traversal ------------------------------------------------------------------------------------------------------------
def reference_states(group, ref, n_half: int, ds: float) -> np.ndarray:
    """The reference particle through ``group``'s field maps on the tracker's own calls (``n_half`` steps of ``ds``
    mm), its entrance included (a new RF frequency, the cavities' phases): kinetic energy (MeV), clock (deg) and place
    (mm) before the first and after every call, (n_half + 1, 3), to the last bit those of a run through the maps.
    ``ref`` stays as it is; ``group``, reset by the caller, is left in the state such a run leaves it in."""
    ghost = Beam(ref=ref.copy(), n_particles=1, current=0.0)
    ghost.lost[:] = True
    r = ghost.ref
    group._entrance_ops(r, beam=ghost)
    out = np.empty((n_half + 1, 3))
    out[0] = r.w_kin, r.phi_s, r.s
    if not magnets_only(group):
        for j in range(n_half):
            group.track_rk4(ghost, ds)
            out[j + 1] = r.w_kin, r.phi_s, r.s
        return out
    # the energy stays, the clock and the place grow by the same step each time
    out[1:, 0] = r.w_kin
    out[1:, 1] = 360.0 * ds / (r.beta * r.wavelength)
    out[1:, 2] = ds
    out[:, 1] = np.add.accumulate(out[:, 1])
    out[:, 2] = np.add.accumulate(out[:, 2])
    z = np.add.accumulate(np.concatenate([[0.0], np.full(n_half, ds)]))
    for z0, _child in group.children:                      # the clock where each map begins (track_rk4)
        j = int(np.searchsorted(z, max(z0, 0.0), side="left")) - 1
        if 0 <= j < n_half:
            r.phi_s = float(out[j, 1])
            group._snapshot_crossings(r, float(z[j]), float(z[j + 1]))
    group._z_history = z[:-1].tolist()
    group._z_cursor, group._step_idx = float(z[-1]), n_half
    return out


def cavity_phases(group, cavities, end, start_clock: float) -> np.ndarray:
    """The RF phase of each of the maps ``cavities`` (their places in the group) as the reference enters the group
    (deg), from its phase behind the group at the reference ``end``: whatever rule sets it (the line's clock, a
    synchronous phase, the phase at the map's start), it runs with the clock from the map's start on."""
    return np.array([math.degrees(group._child_phase_rad(group.children[i][1], end, end.phi_s))
                     - end.phi_s + start_clock for i in cavities])


def slice_edges(steps, ds: float) -> np.ndarray:
    """Where the slices of a group begin and end (mm): the space-charge steps of ``steps`` integration steps of ``ds``
    (``tracker.field_map_bundle_sizes``), each cut in the middle, where its kick is."""
    out, z = [0.0], 0.0
    for k in steps:
        out += [z + 0.5 * k * ds, z + k * ds]
        z += k * ds
    return np.array(out)


def wrap(deg):
    """An angle in deg between -180 and 180."""
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


class GroupWalk:
    """One pass of a beam through a group with its network: ``half(k)`` moves it through slice ``k``; the tracker kicks
    between the two slices of a space-charge step, writes its row and checks a plain pipe behind it, as it always does.

    ``steps``: the integration steps of every space-charge step (``field_map_bundle_sizes``), ``ds`` their length (mm).
    ``pipe``: the pipe's half axes along the group (z, r_x, r_y; an ``.ouv`` file), checked at every half integration
    step as through the maps.  ``markers``: ``(z, marker)`` diagnostics inside the group, in order, recorded with
    ``record(beam, s, element_name=)``.  ``NotTrained`` when the network does not stand for this group in this run;
    the beam is untouched then."""

    def __init__(self, network: GroupNetwork, group, beam, steps, ds: float, *, pipe=None, markers=(), record=None,
                 outside: str | None = None):
        if not beam.ref.wavelength > 0.0:
            raise NotTrained("this run has no RF clock")
        network.check(group, beam.ref, slice_edges(steps, ds), int(sum(steps)))
        values = network.values(group)
        self.network, self.group, self.beam, self.ds = network, group, beam, float(ds)
        self.outside_rule = outside_rule() if outside is None else outside
        self.s_entry = float(beam.ref.s)
        halves = np.repeat(np.asarray(steps, dtype=np.int64), 2)
        self.j = np.concatenate([[0], np.cumsum(halves)])            # the half step each slice begins at
        self.states = reference_states(group, beam.ref, int(self.j[-1]), 0.5 * self.ds)
        end = beam.ref.copy()
        group._propagate_frequency_to_ref(end)
        end.w_kin, end.phi_s, end.s = (float(q) for q in self.states[-1])
        clock_ratio = float(network.meta["wavelength_mm"]) / float(end.wavelength)
        if network.cavities and abs(clock_ratio - 1.0) > DETUNING:
            raise NotTrained("its RF frequency is not that of the training")
        off = wrap(cavity_phases(group, network.cavities, end, self.states[0, 1]) - network.ref_phase)
        first = float(off[0]) if len(off) else 0.0
        between = wrap(off - first)
        for s, q in zip((s for s in network.settings if s.kind == "rf"), between, strict=True):
            if abs(q) > s.phase + 1e-6:
                raise NotTrained(f"the phase between {named(s, group)} and the group's first cavity is {q:+.1f} deg off the "
                                 f"training lattice's; trained up to {s.phase:g}", OUTSIDE)
        at = self.states[self.j]
        clock = at[:, 1] - at[0, 1]
        self.dw_ref = at[:, 0] - network.ref_w
        self.dphi_ref = first + clock - network.ref_clock                # the RF's phase at the reference (deg)
        self.behind = np.diff(clock - network.ref_clock * clock_ratio)    # what its clock gains per slice, beyond that
        if np.abs(self.dw_ref).max() > network.energy_range:
            raise NotTrained(f"the reference energy is {1e3 * self.dw_ref[np.abs(self.dw_ref).argmax()]:+.1f} keV off "
                             f"the training's; trained up to {1e3 * network.energy_range:.1f}", OUTSIDE)
        if network.rf.any():
            worst = float(np.abs(wrap(self.dphi_ref[:-1][network.rf])).max())
            if worst > network.phase_range:
                raise NotTrained(f"the RF phase is {worst:.1f} deg off the training's; trained up to "
                                 f"{network.phase_range:g}", OUTSIDE)
        self.coef = network.series(values, between)
        if clock_ratio != 1.0:                                         # another clock: the same times, other phases
            for c in self.coef:
                c[:, [4, 22, 23, 24, 25]] *= clock_ratio
        self.exact = bool(group._static_b)
        self.pipe, self._record = pipe, record
        # as the tracker looks for a diagnostic
        from linac_gen.tracking.tracker import marker_half_step
        at = [(marker_half_step(dz, self.ds, int(self.j[-1])), dz, m) for dz, m in markers]
        self.markers = [q for q in at if q[0]]                        # (one at the entrance is the tracker's to write)
        n = beam.n_particles
        self.mark = np.zeros(n, dtype=bool)
        self.through = np.zeros(n, dtype=bool)                       # which particles went through the maps anywhere
        self.passages = {"radius": 0, "energy": 0, "phase": 0, "slope": 0}    # how often, times slices, and why
        # from here on the beam is this walk's
        group._entrance_ops(beam.ref, beam=beam)

    # -- the reference -------------------------------------------------------------------------------------------------------------
    def _set_reference(self, j: int) -> None:
        ref = self.beam.ref
        ref.w_kin, ref.phi_s, ref.s = (float(q) for q in self.states[j])

    # -- the particles -------------------------------------------------------------------------------------------------------------
    def half(self, k: int) -> None:
        """Slice ``k``: the reference and every particle to its end, the pipe and the diagnostics inside it."""
        net, beam = self.network, self.beam
        j0, j1 = int(self.j[k]), int(self.j[k + 1])
        P, lost = beam.particles, beam.lost
        markers = [m for m in self.markers if j0 < m[0] <= j1]
        before = (P.copy(), lost.copy()) if (self.pipe is not None or markers) else None
        cos = sin = None
        if net.rf[k]:
            a = np.radians(self.dphi_ref[k] + P[:, 4])
            cos, sin = np.cos(a), np.sin(a)
        # (a particle that has lost all its energy, or nearly, is the field maps' in any case: they stop it)
        w_max, r_max, cos_min = ((0.999 * float(net.ref_w[k]) / net.energy_range, math.inf, -2.0)
                                 if self.outside_rule == "network" else
                                 (1.0, float(net.radius[k]), math.cos(math.radians(net.phase_range))))
        plain = (P.dtype == np.float64 and P.flags.c_contiguous and P.flags.writeable
                 and lost.dtype == np.bool_ and lost.flags.c_contiguous)
        push = _kernel_lookup() if plain else None
        n = (push or _push_numpy)(
            P, lost, self.coef[k], cos, sin, net.energy_range, w_max, float(self.dw_ref[k]),
            float(self.behind[k]), float(self.dw_ref[k + 1] - self.dw_ref[k]),
            float(net.edges[k + 1] - net.edges[k]), float(net.ref_w[k]), float(beam.ref.wavelength),
            float(beam.ref.species.mass), self.exact, r_max, cos_min, self.mark)
        places = {}                                                   # particle lost in this slice -> its half step
        if n:
            who = np.flatnonzero(self.mark)
            self._count(k, who, r_max, w_max * net.energy_range, None if cos is None else cos[who] < cos_min)
            self._through_maps(k, who, places)
        end = P.copy() if markers and self.pipe is not None else P       # (the pipe puts the lost ones where they hit)
        if self.pipe is not None:
            self._check_pipe(k, before[0], places)
        for j, dz, marker in markers:
            self._look(k, j, dz, marker, before, end, places)
        self._set_reference(j1)

    def _count(self, k: int, who: np.ndarray, r_max: float, dw_max: float, phase) -> None:
        """Why the particles ``who`` go through the maps in slice ``k`` (``passages``): the first that holds of further
        than ``r_max`` from the axis, off in energy by more than ``dw_max``, off in ``phase``, and a slope the slice
        cannot turn."""
        p, rest = self.beam.particles[who], np.ones(len(who), dtype=bool)
        for why, hit in (("radius", p[:, 0] ** 2 + p[:, 2] ** 2 > r_max ** 2),
                         ("energy", np.abs(self.dw_ref[k] + p[:, 5]) > dw_max), ("phase", phase)):
            if hit is not None:
                self.passages[why] += int(np.count_nonzero(rest & hit))
                rest &= ~hit
        self.passages["slope"] += int(np.count_nonzero(rest))

    def _through_maps(self, k: int, who: np.ndarray, places: dict) -> None:
        """Slice ``k`` for the particles ``who`` through the group's field maps, in the run's own steps, or, in magnets
        where those are shorter than ``FINE_STEP``, in steps of about ``MAP_STEP`` (``longer_steps``)."""
        group, beam = self.group, self.beam
        self.through[who] = True
        j0, j1 = int(self.j[k]), int(self.j[k + 1])
        m, step, early = j1 - j0, 0.5 * self.ds, 0.0
        if step < FINE_STEP and magnets_only(group):
            m, step, early = longer_steps(m, step, MAP_STEP)
        b = Beam(ref=beam.ref.copy(), n_particles=len(who), current=0.0)
        b.ref.w_kin, b.ref.phi_s, b.ref.s = (float(q) for q in self.states[j0])
        b.particles[:] = beam.particles[who]
        kept = group._z_cursor, group._step_idx, len(group._z_history)
        marks = [(c, c._phi_s_at_entrance, c._rephase_at_entrance) for _z, c in group.children]
        group._z_cursor, group._step_idx = j0 * 0.5 * self.ds, 1           # (0 would do the entrance again)
        try:
            if early:
                momentum.push_drift(b, early)
            for _ in range(m):
                group.track_rk4(b, step)
            if early:
                momentum.push_drift(b, -early)
        finally:
            group._z_cursor, group._step_idx = kept[:2]
            del group._z_history[kept[2]:]
            for c, clock, rephase in marks:                             # where a map begins inside this slice
                c._phi_s_at_entrance = clock
                if c._rephase_at_entrance != rephase:
                    c._rephase_at_entrance = rephase
        beam.particles[who] = b.particles
        for i, s, _x, _y, w, _name in b._loss_list:                       # turned back, or stopped
            beam.record_loss(int(who[i]), float(s), group.name, w_ref=float(w) - float(b.particles[i, 5]))
            places[int(who[i])] = min(j1, j0 + max(1, math.ceil((float(s) - self.states[j0, 2]) / (0.5 * self.ds) - 1e-6)))

    def _between(self, k: int, a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The particles at the parts ``t`` of slice ``k``, from where they are at its start (``a``) and its end
        (``b``): x and y the cubics through both places with both slopes, phase and energy straight between."""
        L = 1e-3 * float(self.network.edges[k + 1] - self.network.edges[k])
        out = a + t * (b - a)
        for x in (0, 2):
            d = a[..., x] - b[..., x]
            u = t[..., 0]
            out[..., x] = (((2 * u - 3) * u * u + 1) * a[..., x] + (3 - 2 * u) * u * u * b[..., x]
                           + L * (((u - 2) * u + 1) * u * a[..., x + 1] + (u - 1) * u * u * b[..., x + 1]))
            out[..., x + 1] = (6 * (u - 1) * u * d / L + ((3 * u - 4) * u + 1) * a[..., x + 1]
                               + (3 * u - 2) * u * b[..., x + 1])
        return out

    def _check_pipe(self, k: int, before: np.ndarray, places: dict) -> None:
        """The pipe of an ``.ouv`` file along slice ``k`` (``Tracker._check_aperture`` at every half step): a particle
        whose path leaves it is lost at the first half step where it is outside."""
        beam, P = self.beam, self.beam.particles
        j0, j1 = int(self.j[k]), int(self.j[k + 1])
        z = np.clip(self.states[j0 + 1:j1 + 1, 2] - self.s_entry, 0.0, self.group.length)
        rx, ry = (np.interp(z, self.pipe[0], np.asarray(q, float)) for q in self.pipe[1:3])
        open_ = ~((rx > 0) & (ry > 0))                                    # (no pipe where the file gives none)
        if open_.all():
            return
        rx, ry = np.where(open_, np.inf, rx), np.where(open_, np.inf, ry)
        least = float(min(rx.min(), ry.min()))
        L = 1e-3 * float(self.network.edges[k + 1] - self.network.edges[k])
        # near the wall: a path stays within 0.6 L (largest slope) of the straight line between its ends
        far = np.maximum(before[:, 0] ** 2 + before[:, 2] ** 2, P[:, 0] ** 2 + P[:, 2] ** 2) > (0.8 * least) ** 2
        steep = np.maximum(np.abs(before[:, [1, 3]]).max(1), np.abs(P[:, [1, 3]]).max(1)) * L > 0.2 * least
        near = np.flatnonzero((far | steep) & ~beam.lost)
        if not len(near):
            return
        t = (np.arange(1, j1 - j0 + 1) / (j1 - j0))[None, :, None]
        found = []
        for first in range(0, len(near), 2048):
            i = near[first:first + 2048]
            path = self._between(k, before[i, None, :], P[i, None, :], t)
            out = (path[:, :, 0] / rx) ** 2 + (path[:, :, 2] / ry) ** 2 > 1.0
            for q in np.flatnonzero(out.any(1)):
                h = int(out[q].argmax())
                found.append((j0 + 1 + h, int(i[q]), path[q, h]))
        for j, i, place in sorted(found, key=lambda q: q[:2]):
            P[i] = place
            beam.record_loss(i, float(self.states[j, 2]), self.group.name, w_ref=float(self.states[j, 0]))
            places[i] = j

    def _look(self, k: int, j: int, dz: float, marker, before, end: np.ndarray, places: dict) -> None:
        """The row of a diagnostic at the half step ``j`` inside slice ``k``: the beam there, on its way from ``before``
        to ``end``, with the particles that are lost behind it."""
        beam = self.beam
        j0, j1 = int(self.j[k]), int(self.j[k + 1])
        kept = beam.particles, beam.lost
        there = before[1].copy()
        for i, h in places.items():
            there[i] = h <= j
        part = end if j == j1 else self._between(k, before[0], end, np.full((1, 1), (j - j0) / (j1 - j0)))
        beam.particles, beam.lost = part, there
        try:
            self._set_reference(j)
            self._record(beam, self.s_entry + dz, element_name=marker.name)
        finally:
            beam.particles, beam.lost = kept

    def report(self) -> dict:
        """What this pass did, for the results (``recorder.group_networks``)."""
        return {"element": self.group.name, "used": True, "network": self.network.folder or "",
                "sha256": self.network.sha256[:16], "outside": self.outside_rule,
                "through_maps": int(np.count_nonzero(self.through)), "particles": int(self.beam.n_particles),
                "passages": dict(self.passages)}


def summary(said) -> str:
    """What the networks did in a run (``recorder.group_networks``), in words; "" for a run that asked none."""
    if not said:
        return ""
    used = [q for q in said if q["used"]]
    passages = {k: sum(q["passages"].get(k, 0) for q in used) for k in ("radius", "energy", "phase", "slope")}
    n = sum(passages.values())
    out = [f"networks for {len(used)} of {len(said)} groups of superposed field maps"]
    if n:
        why = ", ".join(f"{k} {v}" for k, v in passages.items() if v)
        out.append(f"{n} times a particle outside their trained range went through the field maps for one slice ({why})")
    elif used and used[0]["outside"] == "maps":
        out.append("no particle outside their trained range")
    out += [f"{q['element']} through its field maps: {q['why']}" for q in said if not q["used"]]
    return "; ".join(out)


def worst(values):
    """The largest of ``values`` that are not None; not-a-number when one of them is; None without any."""
    values = [float(v) for v in values if v is not None]
    return (math.nan if any(v != v for v in values) else max(values)) if values else None


def beam_errors(network: GroupNetwork, beam: np.ndarray, truth: np.ndarray) -> dict:
    """How far ``beam`` is off ``truth`` behind the group of ``network``: the same particles, (n, 6), against the same
    reference.  The relative error of each width (``WIDTHS``; None: the beam has none), and ``centre``: the largest
    distance of the two centres in parts of the width there (``NARROW``), in x and y and, behind a cavity, in phase and
    energy."""
    r = float(network.radius.min())
    ranges = {0: r, 2: r, 4: network.phase_range, 5: network.energy_range}
    out, centre = {}, []
    for name, (column, least, _what) in WIDTHS.items():
        width = float(truth[:, column].std())
        out[name] = abs(float(beam[:, column].std()) / width - 1.0) if width > least else None
        if network.cavities or column < 4:
            centre.append(abs(float(beam[:, column].mean() - truth[:, column].mean())) / max(width, NARROW * ranges[column]))
    out["centre"] = worst(centre)
    return out


def failure(network: GroupNetwork, found: dict) -> str:
    """Why ``network`` is not used when a test found the errors ``found`` (``beam_errors``), in words; "": it is good.
    The bunch length and the energy spread count behind a cavity only."""
    for name, (column, _least, what) in WIDTHS.items():
        e = worst([found.get("size_x"), found.get("size_y")]) if column < 4 else found.get(name)
        if e is not None and (network.cavities or column < 4) and not e <= SIZE_LIMIT:
            return (f"an error of {100 * e:.1f} % in {what}, more than {100 * SIZE_LIMIT:g} %" if math.isfinite(e) else
                    f"no number for {what}")
    e = found.get("centre")
    if e is not None and not e <= CENTRE_LIMIT:
        return (f"an error of the beam's centre of {100 * e:.1f} % of the beam's rms width, more than "
                f"{100 * CENTRE_LIMIT:g} %" if math.isfinite(e) else "no number for the beam's centre")
    return ""


def errors_text(network: GroupNetwork) -> str:
    """What the test of ``network`` after its training found (``GroupTraining.test``), in words: its largest errors
    behind the group; "not tested" without one."""
    test = network.meta.get("test")
    found = test.get("errors") if isinstance(test, dict) else None
    if not isinstance(found, dict):
        return "not tested"

    def part(e) -> str:
        return "no number" if e is None or not math.isfinite(e) else f"{100 * e:.2g} %"

    out = [f"rms size {part(worst([found.get('size_x'), found.get('size_y')]))}"]
    if network.cavities:
        out += [f"{what} {part(found[k])}" for k, what in (("bunch_length", "bunch length"),
                                                           ("energy_spread", "energy spread")) if found.get(k) is not None]
    return ", ".join([*out, f"centre {part(found.get('centre'))} of the rms width"])


def _found_before(network: GroupNetwork, version: str):
    """What ``first_use`` found before of this very network with this version of HELIX; None: nothing that counts."""
    kept = network.checked.get(version)
    if not isinstance(kept, dict) or kept.get("network") != network.stamp:
        return None
    found = {k: kept.get(k) for k in (*WIDTHS, "centre")}
    numbers = [v for v in found.values() if v is not None]
    if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in numbers) or found["size_x"] is None
            or found["centre"] is None):
        return None
    try:
        return {k: None if v is None else float(v) for k, v in found.items()}
    except OverflowError:                                            # (a whole number too long for one)
        return None


def _straight(group) -> None:
    if not is_group(group):
        raise NotTrained("it is not a group of superposed maps on a straight axis")


def first_use(network: GroupNetwork, group, ref, steps, ds: float) -> None:
    """The check of a network that another version of HELIX trained, once per version: a beam of 500 particles through
    the group as it is set here, with the network and through the field maps, without space charge.  ``NotTrained`` when
    the two differ too much behind it (``failure``).  What it found is kept beside the network (``checked.json``, with
    the network's ``stamp``), so that later runs and other processes need not repeat it."""
    from linac_gen import __version__
    _straight(group)
    if network.meta.get("helix_version") == __version__ and network.meta.get("test"):
        return                                                     # its test after the training was this version's
    found = _found_before(network, __version__)
    if found is None:
        n, r = 500, 0.25 * float(network.radius.min())
        slope = 1e3 * r / max(float(network.edges[-1]), 1.0)
        spread = np.array([r, slope, r, slope, 0.1 * network.phase_range, 0.05 * network.energy_range])
        start_ = np.random.default_rng(1).standard_normal((n, 6)).clip(-3.0, 3.0) * spread
        ends = []
        for maps in (False, True):
            beam = Beam(ref=ref.copy(), n_particles=n, current=0.0)
            beam.particles[:] = start_
            walk = GroupWalk(network, copy_group(group), beam, steps, ds, outside="maps")
            for k in range(len(network.edges) - 1):
                if maps:
                    walk._through_maps(k, np.flatnonzero(~beam.lost), {})
                else:
                    walk.half(k)
            ends.append(beam)
        both = ~ends[0].lost & ~ends[1].lost
        found = beam_errors(network, *(b.particles[both] for b in ends)) if both.any() else {"size_x": math.nan}
        network.checked[__version__] = {**found, "network": network.stamp}
        if network.folder is not None and all(v is None or math.isfinite(v) for v in found.values()):
            with contextlib.suppress(OSError):                     # a folder this user cannot write: checked again
                _write(Path(network.folder) / "checked.json", json.dumps(network.checked, indent=1).encode())
    why = failure(network, found)
    if why:
        raise NotTrained(f"HELIX {network.meta.get('helix_version', 'of another version')} trained it, and its check "
                         f"against the field maps of this version gave {why}: train it again", "failed its test")


def start(network: GroupNetwork, group, beam, steps, ds: float, **parts):
    """The pass of ``beam`` through ``group`` with ``network`` (:class:`GroupWalk`); or, when the network does not stand
    for the group in this run, what the results say about it (``GroupWalk.report``), after a warning: the beam and the
    group are then as the tracker had them, ready to go through the field maps."""
    from linac_gen.surrogates.base import _tally_call, _tally_refusal
    try:
        first_use(network, group, beam.ref, steps, ds)
        walk = GroupWalk(network, group, beam, steps, ds, **parts)
    except NotTrained as why:
        group.reset_run_state()
        _tally_refusal(why.kind)
        warnings.warn(f"{group.name}: through its field maps, not its network: {why}.", stacklevel=3)
        return {"element": group.name, "used": False, "why": str(why), "network": network.folder or ""}
    _tally_call()
    return walk
