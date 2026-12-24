"""MAD-X exporter — the exact inverse of :mod:`linac_gen.io.madx_parser`.

``write_madx(lattice, filepath, ref)`` serialises a HELIX lattice as a
MAD-X input file: a ``BEAM`` line built from the reference particle,
one element definition per HELIX element, and a single
``SEQUENCE … ENDSEQUENCE`` with ``refer=entry`` positions taken from the
lattice's cumulative *s* (no centre rounding), followed by ``USE``.

Conversions (MAD-X units are metres, radians, MV, MHz; HELIX uses mm,
degrees, MV, MHz; Bρ is the charge-*signed* rigidity so that MAD-X
strengths — which are normalised to the reference charge — come out
right for H⁻ as well as protons):

    Drift                 -> DRIFT       l
    Quadrupole            -> QUADRUPOLE  l, k1 = G/Bρ, tilt = skew [rad]
    Edge+Dipole+Edge      -> SBEND       l (arc), angle, e1, e2,
                                         k1 = -n/ρ², tilt=π/2 if vertical,
                                         hgap = gap/2, fint = K1
    Dipole (no edges)     -> SBEND       e1 = e2 = 0
    Solenoid              -> SOLENOID    l, ks = B/Bρ
    RFGap                 -> RFCAVITY    volt = V0·T [MV], freq,
                                         lag = (φs + 90°)/360
                                         (MAD-X gain q·V·sin 2π·lag; HELIX
                                         q·V·T·cos φs)
    Steerer (magnetic)    -> KICKER      hkick = ∫By dl / Bρ, vkick = ∫Bx dl / Bρ
    Multipole             -> MULTIPOLE   knl, ksl (MAD-X convention already)
    Marker / BPM marker   -> MARKER / MONITOR
    Aperture              -> RCOLLIMATOR / ECOLLIMATOR (half-apertures; a finger -> MARKER)
    FreqCommand           -> comment (RFCAVITY carries its own freq)
    SET_* / ADJUST_* / ERROR_* / DIAG_* / LATTICE / SPACE_CHARGE_COMP
                          -> ``! HELIX: <card>`` comment lines (nothing is
                             dropped silently)

Elements MAD-X cannot represent — field maps, ``NCELLS`` cavities, RFQ
cells, foils, explicit matrices, thin lenses, electric steerers — are
handled by ``on_unsupported``: ``"marker"`` (default) keeps the geometry
with a ``MARKER`` plus a body ``DRIFT`` of the element's length and
records a warning naming the element; ``"error"`` raises ``ValueError``.
Quadrupole multipole content (``g3..g6``, ``gfr``), edge ``K2`` and
misalignments have no counterpart on the MAD-X element and are reported
as warnings.

Every warning is returned as a list (the same channel the importer uses
in ``metadata["warnings"]``).
"""
from __future__ import annotations

import copy
import datetime as _dt
import math
import re
from pathlib import Path

import numpy as np

from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import ELECTRON, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.aperture import Aperture
from linac_gen.elements.base import FieldMapElement
from linac_gen.elements.dipole import Dipole
from linac_gen.elements.drift import Drift
from linac_gen.elements.edge import Edge
from linac_gen.elements.lattice_commands import Freq as FreqCommand
from linac_gen.elements.lattice_commands import SetReferenceEnergy
from linac_gen.core.track_state import TrackState
from linac_gen.elements.lattice_commands import LatticeCommand
from linac_gen.elements.marker import Marker
from linac_gen.elements.matrix_element import MatrixElement
from linac_gen.elements.multipole import Multipole
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.elements.rf_gap import RFGap
from linac_gen.elements.solenoid import Solenoid
from linac_gen.elements.sc_grid import ScGridDirective
from linac_gen.elements.space_charge_comp import SpaceChargeComp
from linac_gen.elements.steerer import Steerer
from linac_gen.elements.thin_lens import ThinLens
from linac_gen.io.madx_parser import _signed_brho

_MM_TO_M = 1.0e-3
_DEG_TO_RAD = math.pi / 180.0

# MAD-X reserved words that must not be used as element names.
_RESERVED = {
    "drift", "quadrupole", "sbend", "rbend", "solenoid", "multipole",
    "sextupole", "octupole", "rfcavity", "kicker", "hkicker", "vkicker",
    "tkicker", "marker", "monitor", "hmonitor", "vmonitor", "rcollimator",
    "ecollimator", "collimator", "instrument", "placeholder", "sequence",
    "endsequence", "beam", "use", "title", "line", "matrix", "dipedge",
    "twiss", "track", "match", "call", "option", "select", "value",
    "const", "real", "int", "if", "while", "macro", "at", "from",
    "refer", "l", "k1", "k2", "angle", "e1", "e2", "tilt", "ks", "volt",
    "lag", "freq", "hkick", "vkick", "kick", "knl", "ksl", "xsize",
    "ysize", "aperture", "true", "false", "pi", "twopi", "e", "clight",
    # MAD-X commands — an element with one of these names is fatal
    "start", "stop", "exit", "quit", "run", "save", "plot", "set", "print",
    "write", "create", "delete", "remove", "cycle", "flatten", "emit",
    "survey", "eoption", "ealign", "efcomp", "error", "seqedit", "endedit",
    "install", "move", "makethin", "sodd", "ibs", "aperture", "resplot",
    "help", "show", "system", "return", "exec", "readtable", "readmytable",
    "fill", "shrink", "setvars", "copyfile", "assign", "endmatch", "vary",
    "constraint", "lmdif", "migrad", "simplex", "jacobian", "global",
    "weight", "gweight", "rmatrix", "ptc_create_universe", "ptc_twiss",
    "ptc_track", "ptc_end", "dumpsequ", "extract", "seqedit", "reflect",
    "beta0", "savebeta", "sxfread", "sxfwrite", "touschek", "sectormap",
    "endtrack", "observe", "dynap", "coguess", "correct", "usekick",
    "usemonitor", "cmatrix", "setcorr", "getcorr", "esave", "select_ptc",
    "ptc_align", "ptc_setswitch", "ptc_normal", "ptc_moments", "printf",
    "proton", "antiproton", "electron", "positron", "ion", "posmuon",
    "negmuon",
    # MAD-X element classes — an element with one of these names is
    # silently turned into that class (a quad named "wire" becomes a wire)
    "wire", "translation", "srotation", "xrotation", "yrotation",
    "crabcavity", "rfmultipole", "nllens", "twcavity", "beambeam",
    "elseparator", "changeref", "hacdipole", "vacdipole", "sixmarker",
    "decapole", "dodecapole", "yrot", "xrot", "srot", "tdipole",
}
_MAX_NAME_LEN = 40          # MAD-X 5.09 is fatal on element names > 41 chars
_NAME_RE = re.compile(r"[^A-Za-z0-9_.]")


def _fmt(x: float) -> str:
    """Exact shortest repr; never 'nan'/'inf'."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"cannot write non-finite number {x!r} to MAD-X")
    if x == 0.0:
        return "0"
    # Shortest repr that round-trips the double exactly (MAD-X reads it
    # verbatim), so the export→import path loses nothing but arithmetic.
    return repr(x)


def _name_sanitiser(reserved_names=()):
    """Element-name sanitiser.  ``reserved_names`` (e.g. the sequence
    name) are pre-registered: MAD-X crashes outright — no error message —
    when an element and the sequence share a name."""
    seen: dict[str, int] = {n.lower(): 1 for n in reserved_names}

    def sanitise(raw: str, fallback: str) -> str:
        base = (raw or "").strip() or fallback
        base = _NAME_RE.sub("_", base)
        if not re.match(r"^[A-Za-z]", base):
            base = "e_" + base
        if base.lower() in _RESERVED:
            base = base + "_el"
        if len(base) > _MAX_NAME_LEN:
            base = base[:_MAX_NAME_LEN]
        key = base.lower()
        n = seen.get(key, 0)
        seen[key] = n + 1
        if n == 0:
            return base
        # uniquify; keep re-checking so a suffixed name cannot collide
        # with a later raw name
        while True:
            suffix = f"_{n}"
            cand = base[:_MAX_NAME_LEN - len(suffix)] + suffix
            if cand.lower() not in seen:
                seen[cand.lower()] = 1
                return cand
            n += 1

    return sanitise


def _beam_line(ref: ReferenceParticle) -> str:
    sp = ref.species
    total_GeV = (ref.w_kin + sp.mass) / 1000.0
    name = (getattr(sp, "name", "") or "").lower()
    if name == "proton" or (sp.charge == 1 and abs(sp.mass - PROTON.mass) < 1e-6):
        return f"BEAM, particle=proton, energy={_fmt(total_GeV)};"
    if name == "electron" or (sp.charge == -1 and abs(sp.mass - ELECTRON.mass) < 1e-9):
        return f"BEAM, particle=electron, energy={_fmt(total_GeV)};"
    # H⁻, deuteron and anything else: generic ion with explicit mass/charge.
    return (f"BEAM, particle=ion, mass={_fmt(sp.mass / 1000.0)}, "
            f"charge={int(sp.charge)}, energy={_fmt(total_GeV)};")


def _command_comment(elem) -> str:
    """One-line ``! HELIX: …`` reproduction of a TraceWin command card."""
    card = getattr(elem, "comment_card", None)
    if callable(card):                       # a HELIX card: the line a deck carries it as
        return "! HELIX: " + card().lstrip(";").strip()
    kw = getattr(elem, "KEYWORD", None) or type(elem).__name__
    try:
        args = elem.to_tracewin_args()
    except Exception:  # pragma: no cover - defensive
        args = []
    text = kw if not args else kw + " " + " ".join(str(a) for a in args)
    return f"! HELIX: {text}"


def _thin_bend_note(names: list) -> str:
    """The warning for Multipoles with a dipole component (the importer's
    note, the other way): MAD-X takes such a MULTIPOLE as a thin bend."""
    uniq = list(dict.fromkeys(names))
    which = (f"Multipole {uniq[0]!r} has" if len(uniq) == 1 else
             f"{len(uniq)} Multipoles (e.g. {', '.join(repr(u) for u in uniq[:4])}"
             f"{' …' if len(uniq) > 4 else ''}) have")
    return (f"{which} a dipole component (knl[0]/ksl[0]), a kick about a straight reference "
            "in HELIX.  MAD-X takes it as a thin bend: its reference orbit turns there "
            "(KNL[0] in SURVEY and TWISS, KSL[0] in TWISS; an ANGLE=0 does not prevent it), so "
            "MAD-X's closed orbit and dispersion differ from HELIX's there, and so does its "
            "survey for knl[0] (reading the file back into HELIX gives the same kick)")


def _misalignment_warning(elem, warnings: list) -> None:
    fr = getattr(elem, "field_rel", 0.0)
    if fr and type(elem).__name__ == "Dipole":
        warnings.append(
            f"{elem.name!r}: field error field_rel={fr:g} is not exported "
            "(MAD-X: K0 = h·(1+field_rel), or EFCOMP) — exported at design field")
    for attr in ("dx", "dy", "tilt_deg"):
        v = getattr(elem, attr, 0.0)
        if v:
            warnings.append(
                f"{elem.name!r}: misalignment {attr}={v:g} has no MAD-X "
                "element attribute (use EALIGN) — exported aligned")
            return


#: cards that move the reference energy, which a MAD-X sequence cannot do
ENERGY_CARDS = (SetReferenceEnergy,)


def _sized_by_walk(e) -> bool:
    """A run sizes it for the beam that reaches it: a curved field-map cluster
    (its length is the reference's path) or an NCELLS with βg ≤ 0 (its cells)."""
    if getattr(e, "is_curved", False):
        return True
    bg = getattr(e, "beta_g", None)
    return hasattr(e, "prepare_reference") and bg is not None and float(bg) <= 0.0


def _length_before_any_run(e) -> float:
    """The length of an element ``_sized_by_walk`` before any run sized it, which
    does not depend on what it went through: a curved cluster's estimate from its
    exit frame, a cavity's provisional length.  ``e`` is a copy (it is reset)."""
    if hasattr(e, "_provisional_length"):
        return float(e._provisional_length())
    e.reset_run_state()
    return float(e.length)


def _walk_lengths(lattice, ref):
    """The lengths a run gives the elements it sizes for the beam that reaches
    them (``_sized_by_walk``), from the deck's own walk of the reference on a
    copy of the lattice (its energy cards applied, as in every run).

    Returns ``{index: length}`` and, for the elements that walk cannot size,
    ``{index: (length before any run, why)}``."""
    els = list(lattice.elements)
    idx = [k for k, e in enumerate(els) if _sized_by_walk(e)]
    if not idx:
        return {}, {}
    from linac_gen.tracking.matrix_tracking import _replay_ref
    cp = copy.deepcopy(lattice)
    cels = list(cp.elements)
    sized, unsized = {}, {}
    r = ref.copy()
    done = 0
    for j, k in enumerate(idx):
        try:
            _replay_ref(cels[done:k], r, cp)
            if not r.w_kin > 0:
                raise ValueError(f"W = {r.w_kin:g} MeV")
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            why = f"the deck's own reference does not reach it ({exc})"
        else:
            try:
                if isinstance(cels[k], FieldMapElement):
                    cels[k].reset_run_state()
                cels[k].prepare_reference(r.copy())
                sized[k] = float(cels[k].length)
                done = k
                continue
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                why = (f"its reference path cannot be traced ({exc})"
                       if getattr(cels[k], "is_curved", False)
                       else f"it cannot be sized for the beam that reaches it ({exc})")
        for kk in idx[j:]:                # (no energy for this one or any after it)
            unsized[kk] = (_length_before_any_run(cels[kk]), why if kk == k else (
                f"the deck's own reference does not reach it (it does not get past "
                f"{els[k].name!r})"))
        break
    return sized, unsized


def _synchronism_changes_map(elem, ref, M) -> bool:
    """Whether an NCELLS's matrix-engine synchronism factor changes its matrix-mode
    map ``M`` at ``ref`` (the multiparticle tracker never applies it).  The factor
    is skipped for βg ≤ 0, a βs≠0 transit-time table, a cavity with no field, below
    βg/2 and past its validity clamp (``NCells._sync_delta``), so this compares
    with the map built without it, on a copy of ``elem``."""
    if not getattr(elem, "synchronism", False):     # (only an NCELLS has one)
        return False
    from linac_gen.tracking.matrix_tracking import get_element_matrix
    off = copy.deepcopy(elem)
    off.synchronism = False
    off.reset_run_state()
    M_off = np.asarray(get_element_matrix(off, ref.copy()), dtype=float)
    return float(np.abs(M - M_off).max()) > 1e-12 * max(1.0, float(np.abs(M).max()))


def write_madx(lattice: Lattice, filepath, ref: ReferenceParticle, *,
               sequence_name: str | None = None,
               on_unsupported: str = "marker",
               linearize: bool = False,
               title: str | None = None) -> list[str]:
    """Write *lattice* as a MAD-X file.  Returns the list of warnings.

    The lattice is left as it is: the export walks the reference on a copy.
    An element a run sizes for the beam that reaches it (a curved field-map
    cluster, an ``NCELLS`` with βg ≤ 0) is written with that length, from the
    deck's own walk (its energy cards applied).

    Parameters
    ----------
    lattice : Lattice
    filepath : str or Path
    ref : ReferenceParticle
        Species and kinetic energy at the lattice entrance; sets ``BEAM``
        and the rigidity used for every k1 / ks / kick conversion.
    sequence_name : str, optional
        Defaults to the file stem.
    on_unsupported : {"marker", "error"}
        What to do with elements MAD-X cannot represent.
    linearize : bool
        Export field maps, multi-gap cavities, RFQ cells, thin lenses and
        explicit-matrix elements as MAD-X ``MATRIX`` elements built from
        their first-order map at the local reference energy (MAD-X
        canonical basis, see :mod:`linac_gen.tracking.longitudinal_coords`).
        The map is matrix mode's, for the element as aligned: a misalignment
        is warned of, as for every element (a curved field-map cluster, which
        moves its own maps, keeps its own).  An ``NCELLS`` map carries
        TraceWin's matrix-engine synchronism factor where it acts, which the
        multiparticle tracker does not apply; the export says so for each
        such cavity, and setting the cavity's ``synchronism`` attribute to
        False gives the tracker's map.
        MAD-X cannot move its reference energy, so each map is written about
        HELIX's reference orbit in MAD-X's coordinates (pt the energy it has
        gained, t restarting at each ``MATRIX`` exit): its kicks take that
        orbit through, a gain as ``kick6``, which the importer reads back as
        the reference's gain.  Foils and electric steerers still fall under
        ``on_unsupported``.
    title : str, optional
        ``TITLE`` text; defaults to the file stem.
    """
    if on_unsupported not in ("marker", "error"):
        raise ValueError("on_unsupported must be 'marker' or 'error'")
    filepath = Path(filepath)
    seq_name = _NAME_RE.sub("_", (sequence_name or filepath.stem or "").strip()) or "helix"
    if not re.match(r"^[A-Za-z]", seq_name):
        seq_name = "seq_" + seq_name
    if seq_name.lower() in _RESERVED:
        seq_name = seq_name + "_seq"
    # TITLE text: MAD-X reads it verbatim between quotes, but ``!`` / ``;``
    # / quotes / newlines would break the HELIX importer's line splitter.
    title = re.sub(r'[!;"\r\n]+', " ", str(title or filepath.stem)).strip() or "helix"
    warnings: list[str] = []
    thin_bends: list[str] = []    # Multipoles MAD-X takes as thin bends
    brho = _signed_brho(ref)
    sanitise = _name_sanitiser(reserved_names=(seq_name,))

    defs: list[str] = []          # element definition lines
    members: list[str] = []       # sequence member lines (incl. comments)
    s_mm = 0.0                    # running entry position
    current_freq = float(getattr(ref, "frequency", 0.0) or 0.0)

    elems = list(lattice.elements)
    i = 0
    n = len(elems)
    # The export's own walk of the reference runs on a copy, made when the walk is
    # first needed: a walk leaves run state on the field maps it passes and sizes
    # some elements for the energy that reaches them, which an export must not do
    # to the lattice it is given.
    walk_copy: list = []

    def walk_elem(k):
        if not walk_copy:
            walk_copy.append(list(copy.deepcopy(lattice).elements))
        return walk_copy[0][k]

    # The elements a run sizes for the beam that reaches them are written with
    # that length, from the deck's own walk (which applies the energy cards).
    sized, unsized = _walk_lengths(lattice, ref)
    skipped_cards: list = []      # (index, name): energy cards MAD-X cannot hold

    # Local reference replay (same rules as compute_transfer_matrix) —
    # only consulted by the linearised MATRIX path.
    ref_local = ref.copy()
    adv = [0]                     # elements [0, adv) already replayed
    rf_gain = [0.0]               # MeV: design gain through exported RFCAVITYs
    n_rfcav = [0]
    lin_gain = [0.0]              # MeV: reference gain emitted as MATRIX kick6
    n_lin = [0]
    # HELIX's reference in MAD-X's coordinates, the orbit the MATRIX maps are
    # written about (the importer replays it): pt from the energy the importer
    # will see (the BEAM's, the RFCAVITY gains, the maps' gains), and t, reset
    # at each MATRIX exit, growing by L·(1/β₀ − 1/β) over the length between.
    orbit = {"s": 0.0, "t": 0.0, "w": ref.w_kin}

    def orbit_t(s_now) -> float:
        """The orbit's t [m] at ``s_now`` [mm]."""
        r = ref.copy()
        r.w_kin = orbit["w"]
        orbit["t"] += (s_now - orbit["s"]) * _MM_TO_M * (1.0 / ref.beta - 1.0 / r.beta)
        orbit["s"] = s_now
        return orbit["t"]

    def _advance(r, e, *, reset: bool = True) -> None:
        if isinstance(e, FieldMapElement):
            # as compute_transfer_matrix: FieldMap / FieldMap3D /
            # SuperposedFieldMap on the tracker's schedule (that walk
            # starts from a clean state of its own)
            from linac_gen.tracking.matrix_tracking import _advance_field_map_ref
            if reset:
                e.reset_run_state()
            _advance_field_map_ref(lattice, e, r, reset=reset)
        else:
            from linac_gen.tracking.matrix_tracking import _advance_ref_past
            # MAD-X holds one reference energy: the line stays at the energy
            # before such a card (a warning below says so).
            if not isinstance(e, ENERGY_CARDS):
                _advance_ref_past(e, r)

    dead = [None]                 # (index, name) where the reference died

    def ref_at(k):
        """Local reference before element k, or None once the replay has
        failed (a deck whose cavities decelerate this species below zero
        energy — e.g. a proton DTL exported with an H⁻ reference)."""
        while adv[0] < k and dead[0] is None:
            try:
                _advance(ref_local, walk_elem(adv[0]))
                if not ref_local.w_kin > 0:          # (W = 0 passes the kinematics)
                    raise ValueError(f"W = {ref_local.w_kin:g} MeV")
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                dead[0] = (adv[0], elems[adv[0]].name)
                warnings.append(
                    f"reference particle lost at {elems[adv[0]].name!r} "
                    f"(element {adv[0] + 1}) — {loss_cause(adv[0], exc)}; the energy-"
                    "dependent notes (line gain, linearised maps) stop "
                    "there, the static conversions are unaffected")
            adv[0] += 1
        return None if dead[0] is not None else ref_local.copy()

    def deck_gets_past(k) -> bool:
        """Whether the deck's own walk (its energy cards applied) gets past element k."""
        from linac_gen.tracking.matrix_tracking import _replay_ref
        cp = copy.deepcopy(lattice)
        r = ref.copy()
        try:
            _replay_ref(list(cp.elements)[:k + 1], r, cp)
        except (ValueError, ZeroDivisionError, OverflowError):
            return False
        return r.w_kin > 0

    def loss_cause(k, exc) -> str:
        cards = [nm for kc, nm in skipped_cards if kc < k]
        if cards and deck_gets_past(k):
            return (f"the export stays at the energy before the energy card(s) "
                    f"{', '.join(repr(c) for c in cards)} (MAD-X holds one reference "
                    "energy), so its walk loses the reference the deck keeps")
        e = walk_elem(k)
        if getattr(e, "is_curved", False):
            return f"its reference path cannot be traced ({exc})"
        gain = float(getattr(e, "ref_gain", 0.0) or 0.0)
        if gain < 0:
            return f"its reference gain of {gain:g} MeV takes the reference to zero energy or below"
        return "this species decelerates below zero energy in the deck's RF"

    def not_linearised(elem, reason: str) -> str:
        why = f"{elem.name!r} ({type(elem).__name__}): {reason}"
        warnings.append(why + " — exported as MARKER + body DRIFT instead of MATRIX")
        return why

    def linearised(elem):
        """Emit *elem* as a MAD-X MATRIX.  True when written; otherwise why it
        could not be (a message), or None when it is not one to linearise."""
        nonlocal s_mm, current_freq
        if not linearize or not isinstance(
                elem, (FieldMapElement, MatrixElement, ThinLens)):
            return None
        from linac_gen.tracking.longitudinal_coords import (
            matrix_to_madx, vector_to_madx)
        from linac_gen.tracking.matrix_tracking import get_element_matrix
        r_true = ref_at(i)            # i: the loop's current index
        if r_true is None:
            return None               # no local energy: MARKER + DRIFT path
        welem = walk_elem(i)          # (the walk's copy: its state, its traced length)
        if isinstance(welem, FieldMapElement):
            welem.reset_run_state()   # same order as compute_transfer_matrix
        gain = float(getattr(welem, "ref_gain", 0.0) or 0.0)    # (a matrix element's)
        if gain and not r_true.w_kin + gain > 0:
            return not_linearised(elem, f"its energy change ΔW={gain:.6g} MeV takes the "
                                        f"reference to zero energy or below (W={r_true.w_kin:.6g} MeV)")
        try:
            M = np.asarray(get_element_matrix(welem, r_true.copy()), dtype=float)
            r_after = r_true.copy()
            _advance(r_after, welem, reset=False)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            return not_linearised(elem, f"first-order map unavailable at "
                                        f"W_in={r_true.w_kin:.6g} MeV ({exc})")
        dW = r_after.w_kin - r_true.w_kin
        offset = (elem.map_at(r_true)[1] if isinstance(elem, MatrixElement)   # (its clock's dphi
                  else getattr(elem, "offset", None))                          # in the walk's)
        dW_off = float(offset[5]) if offset is not None else 0.0
        # The energies the importer will see: the orbit's, then its gain (an
        # explicit matrix's energy offset included: it comes back as the
        # reference's gain).  Each must be above zero: W = 0 passes the
        # kinematics, which the maps cannot convert about.
        w_in = orbit["w"]
        if not w_in > 0:
            return not_linearised(elem, f"the reference orbit it would be written about is at "
                                        f"zero energy or below there (W={w_in:.6g} MeV, after the "
                                        "RF cavities before it)")
        w_out = w_in + dW + dW_off
        if not w_out > 0:
            return not_linearised(elem, f"its energy change ΔW={dW + dW_off:.6g} MeV takes the "
                                        f"reference to zero energy or below (W={w_in:.6g} MeV)")
        r_in = r_true.copy()
        r_in.w_kin = w_in
        r_out = r_in.copy()
        r_out.w_kin = w_out
        r_out.frequency = r_after.frequency      # a map can make its own jump
        if r_after.frequency > 0:
            current_freq = r_after.frequency     # which a gap with no frequency then reads
        R = matrix_to_madx(M, ref, r_in, r_out)
        # The map about the orbit: it takes the orbit (t, pt) at its entrance to
        # (0, pt_out) at its exit, so a particle's coordinates there are HELIX's.
        p0c = ref.bg * ref.species.mass
        z_in = np.zeros(6)
        z_in[4] = orbit_t(s_mm)
        z_in[5] = (r_in.w_kin - ref.w_kin) / p0c
        z_out = np.zeros(6)
        z_out[5] = (r_out.w_kin - ref.w_kin) / p0c
        kick = z_out - R @ z_in
        if offset is not None:
            o = np.array(offset, dtype=float)
            o[5] = 0.0                           # (its energy is the reference's gain)
            kick += vector_to_madx(o, ref, r_out)
        lin_gain[0] += dW + dW_off
        n_lin[0] += 1
        nm = sanitise(elem.name, type(elem).__name__.lower())
        length = sized.get(i, float(getattr(welem, "length", 0.0) or 0.0))
        parts = [f"l={_fmt(length * _MM_TO_M)}"]
        parts += [f"kick{a + 1}={_fmt(kick[a])}" for a in range(6) if kick[a] != 0.0]
        rows = [", ".join(f"rm{a + 1}{b + 1}={_fmt(R[a, b])}" for b in range(6))
                for a in range(6)]
        defs.append(f"{nm}: MATRIX, " + ", ".join(parts) + ",\n    "
                    + ",\n    ".join(rows) + ";")
        members.append(f"  {nm}, at={_fmt(s_mm * _MM_TO_M)};")
        note = (f"{elem.name!r} ({type(elem).__name__}): linearised as MAD-X "
                f"MATRIX — first-order map at W_in={r_true.w_kin:.6g} MeV")
        if _synchronism_changes_map(welem, r_true, M):
            note += ("; matrix mode's map, with TraceWin's matrix-engine synchronism "
                     "factor, which the multiparticle tracker does not apply (setting "
                     "the cavity's synchronism attribute to False in Python gives the "
                     "tracker's map)")
        A = R[:4, :4]
        J = np.zeros((4, 4)); J[0, 1] = J[2, 3] = 1.0; J[1, 0] = J[3, 2] = -1.0
        symp_err = float(np.abs(A.T @ J @ A - J).max())
        if symp_err > 1e-6:
            note += (f"; transverse symplectic error {symp_err:.2e} — MAD-X "
                     "TWISS symplectifies MATRIX elements (TRACK applies "
                     "the map verbatim)")
        if abs(dW + dW_off) > 0.0:
            note += (f"; reference energy gain ΔW={dW + dW_off:.6g} MeV in "
                     f"kick6={kick[5]:.6g} (pt, about the orbit) — MAD-X keeps the "
                     "BEAM energy fixed, so downstream strengths stay normalised "
                     "by the entrance rigidity")
        warnings.append(note)
        s_mm += length
        orbit.update(s=s_mm, t=0.0, w=r_out.w_kin)
        return True

    def unsupported(elem, why: str) -> None:
        nonlocal s_mm
        done = linearised(elem)
        if done is True:
            # written aligned, as every element is (matrix mode tilts the map; a
            # curved field-map cluster moves its own maps, so its map keeps them)
            if not getattr(elem, "self_aligned", False):
                _misalignment_warning(elem, warnings)
            return
        msg = f"{elem.name!r} ({type(elem).__name__}): {why}"
        if on_unsupported == "error":
            raise ValueError("MAD-X export refused: " + (done or msg))
        if not done:                  # (the reason it was not linearised is a warning)
            warnings.append(msg + " — exported as MARKER + body DRIFT")
        nm = sanitise(elem.name, type(elem).__name__.lower())
        defs.append(f"{nm}: MARKER;")
        members.append(f"  {nm}, at={_fmt(s_mm * _MM_TO_M)};")
        if i in sized:
            length = sized[i]
        elif i in unsized:
            length, short = unsized[i]
            warnings.append(f"{elem.name!r} ({type(elem).__name__}): {short} — written "
                            f"with its length before any run, {length:.6g} mm")
        else:
            length = float(getattr(elem, "length", 0.0) or 0.0)
        if length > 0:
            bn = sanitise(elem.name + "_body", "body")
            defs.append(f"{bn}: DRIFT, l={_fmt(length * _MM_TO_M)};")
            members.append(f"  {bn}, at={_fmt(s_mm * _MM_TO_M)};")
            s_mm += length

    def energy_card(e, k) -> None:
        """A card that would move the line's energy has no MAD-X equivalent."""
        if not isinstance(e, ENERGY_CARDS):
            return
        before = ref_at(k)
        if before is not None:
            after = before.copy()
            try:
                e.apply_command(TrackState(ref=after))
                moved = after.w_kin != before.w_kin
            except (ValueError, ZeroDivisionError, OverflowError):
                moved = True          # (it cannot apply at the energy the export stays at)
            if not moved:
                return
        msg = (f"{e.name!r} ({e.KEYWORD}): MAD-X holds one reference energy, so the "
               "exported line stays at the energy before this card")
        if on_unsupported == "error":
            raise ValueError("MAD-X export refused: " + msg)
        warnings.append(msg + " — written as a comment")
        skipped_cards.append((k, e.name))

    while i < n:
        elem = elems[i]
        length = float(getattr(elem, "length", 0.0) or 0.0)
        at = _fmt(s_mm * _MM_TO_M)

        # ---- commands and markers that become comments -------------------
        if isinstance(elem, FreqCommand):
            f = float(getattr(elem, "frequency_mhz", 0.0) or 0.0)
            if f > 0:
                current_freq = f
            members.append(f"  ! HELIX: FREQ {_fmt(f)}")
            i += 1
            continue
        if isinstance(elem, LatticeCommand):
            energy_card(elem, i)
            members.append("  " + _command_comment(elem))
            i += 1
            continue
        if isinstance(elem, SpaceChargeComp):
            members.append(f"  ! HELIX: SPACE_CHARGE_COMP {_fmt(elem.factor)}")
            i += 1
            continue
        if isinstance(elem, ScGridDirective):
            members.append("  " + _command_comment(elem))
            i += 1
            continue

        # ---- Edge + Dipole(s) + Edge -> SBEND(s) ------------------------
        # The parser writes Edge, Dipole, Edge; TraceWin decks may also
        # carry SET_*/ADJUST_* cards between them and split a magnet into
        # consecutive BEND cards sharing one pair of EDGEs.  Commands in
        # between still become comments at their position.
        if isinstance(elem, Edge):
            group = _bend_group(elems, i)
            if group is not None:
                e_in, bodies, e_out, next_i = group
                for k in range(i, next_i):
                    e = elems[k]
                    if isinstance(e, FreqCommand):
                        f = float(getattr(e, "frequency_mhz", 0.0) or 0.0)
                        if f > 0:
                            current_freq = f
                        members.append(f"  ! HELIX: FREQ {_fmt(f)}")
                    elif isinstance(e, (LatticeCommand, ScGridDirective)):
                        energy_card(e, k)
                        members.append("  " + _command_comment(e))
                    elif isinstance(e, SpaceChargeComp):
                        members.append(f"  ! HELIX: SPACE_CHARGE_COMP {_fmt(e.factor)}")
                for j, body in enumerate(bodies):
                    _emit_sbend(body,
                                e_in if j == 0 else None,
                                e_out if j == len(bodies) - 1 else None,
                                brho, sanitise, defs, members,
                                _fmt(s_mm * _MM_TO_M), warnings)
                    _misalignment_warning(body, warnings)
                    s_mm += float(body.length)
                if len(bodies) > 1:
                    warnings.append(
                        f"{bodies[0].name!r}..{bodies[-1].name!r}: "
                        f"{len(bodies)} consecutive BEND cards share one "
                        "EDGE pair — exported as adjacent SBENDs with the "
                        "entrance edge on the first and the exit edge on "
                        "the last")
                i = next_i
                continue
        if isinstance(elem, Dipole):
            _emit_sbend(elem, None, None, brho, sanitise, defs, members,
                        at, warnings)
            _misalignment_warning(elem, warnings)
            s_mm += length
            i += 1
            continue
        if isinstance(elem, Edge):
            unsupported(elem, "a pole-face rotation without its bend "
                              "(MAD-X DIPEDGE is not emitted)")
            i += 1
            continue

        # ---- ordinary elements ------------------------------------------
        if length < 0:
            raise ValueError(
                f"MAD-X export refused: {elem.name!r} ({type(elem).__name__}) "
                f"has negative length {length:g} mm at s={s_mm:g} mm — a MAD-X "
                "sequence cannot step backwards (TraceWin negative drifts "
                "overlap elements); remove or fold it first")
        if isinstance(elem, Drift):
            nm = sanitise(elem.name, "drift")
            defs.append(f"{nm}: DRIFT, l={_fmt(length * _MM_TO_M)};")
            members.append(f"  {nm}, at={at};")
        elif isinstance(elem, Quadrupole):
            nm = sanitise(elem.name, "quad")
            k1 = float(elem.gradient) / brho
            parts = [f"l={_fmt(length * _MM_TO_M)}", f"k1={_fmt(k1)}"]
            skew = float(getattr(elem, "skew_angle", 0.0) or 0.0)
            if skew:
                parts.append(f"tilt={_fmt(skew * _DEG_TO_RAD)}")
            for attr in ("g3", "g4", "g5", "g6", "gfr"):
                if getattr(elem, attr, 0.0):
                    warnings.append(
                        f"{elem.name!r}: quadrupole {attr}={getattr(elem, attr):g} "
                        "has no MAD-X QUADRUPOLE attribute — dropped")
            defs.append(f"{nm}: QUADRUPOLE, " + ", ".join(parts) + ";")
            members.append(f"  {nm}, at={at};")
            _misalignment_warning(elem, warnings)
        elif isinstance(elem, Solenoid):
            nm = sanitise(elem.name, "sol")
            ks = float(elem.field) / brho
            defs.append(f"{nm}: SOLENOID, l={_fmt(length * _MM_TO_M)}, "
                        f"ks={_fmt(ks)};")
            members.append(f"  {nm}, at={at};")
            _misalignment_warning(elem, warnings)
        elif isinstance(elem, RFGap):
            nm = sanitise(elem.name, "cav")
            ttf = float(getattr(elem, "ttf", 1.0) or 1.0)
            volt = float(elem.effective_voltage) * ttf      # as it fires (an ERROR_CAV amplitude too)
            if abs(ttf - 1.0) > 1e-12:
                warnings.append(
                    f"{elem.name!r}: transit-time factor T={ttf:g} folded "
                    "into RFCAVITY volt (MAD-X has no TTF)")
            if getattr(elem, "p_flag", 0):
                warnings.append(
                    f"{elem.name!r}: absolute-phase gap (p_flag="
                    f"{elem.p_flag}) exported at the phase it fires at in this walk")
            freq = float(elem.frequency or current_freq or 0.0)
            if freq > 0:
                current_freq = freq
            r_gap = ref_at(i)
            wgap = walk_elem(i)               # (the walk's copy records its entry phase)
            # the phase it fires at: its own (an ERROR_CAV phase too) and a
            # SET_BEAM_PHASE_ERROR shift before it — what the importer replays,
            # and so what the orbit the maps after it are written about gains
            phase = (wgap._operating_phase(r_gap) if r_gap is not None
                     else float(elem.effective_phase))
            if getattr(elem, "p_flag", 0) == 1:             # the clock's, many turns
                phase = (phase + 180.0) % 360.0 - 180.0
            lag = (phase + 90.0) / 360.0
            # MAD-X does not multiply the RF kick by the beam charge;
            # HELIX gains q·V·T·cos φs, or |q|·V·T·cos φs for a TraceWin GAP
            # card.  A signed volt carries the sign of the charge the gap
            # takes, so the reference gain AND the phase slope match for H⁻ / ions.
            volt *= 1.0 if elem.force_charge(ref.species) >= 0 else -1.0
            defs.append(f"{nm}: RFCAVITY, l=0, volt={_fmt(volt)}, "
                        f"lag={_fmt(lag)}, freq={_fmt(freq)};")
            members.append(f"  {nm}, at={at};")
            _misalignment_warning(elem, warnings)
            if r_gap is not None:
                g = r_gap.copy()
                try:
                    wgap.advance_ref(g)
                    rf_gain[0] += g.w_kin - r_gap.w_kin
                    orbit_t(s_mm)                       # the orbit gains there too
                    orbit["w"] += g.w_kin - r_gap.w_kin
                except (ValueError, ZeroDivisionError, OverflowError):
                    pass                      # reported by ref_at next time
            n_rfcav[0] += 1
        elif isinstance(elem, Steerer):
            if getattr(elem, "elec", False):
                unsupported(elem, "electrostatic steerer has no MAD-X "
                                  "kicker equivalent")
                i += 1
                continue
            nm = sanitise(elem.name, "kick")
            hk = float(elem.by_l) / brho
            vk = float(elem.bx_l) / brho
            defs.append(f"{nm}: KICKER, hkick={_fmt(hk)}, vkick={_fmt(vk)};")
            members.append(f"  {nm}, at={at};")
        elif isinstance(elem, Multipole):
            nm = sanitise(elem.name, "mult")
            knl = [float(x) for x in (elem.knl or [0.0])]
            ksl = [float(x) for x in (elem.ksl or [])]
            if knl[0] or (ksl and ksl[0]):
                thin_bends.append(elem.name)
            parts = ["knl={" + ", ".join(_fmt(x) for x in knl) + "}"]
            if any(ksl):
                parts.append("ksl={" + ", ".join(_fmt(x) for x in ksl) + "}")
            tilt_deg = float(getattr(elem, "tilt_deg", 0.0) or 0.0)
            if tilt_deg:
                # Multipole.tilt_deg and MAD-X's tilt share one rotation
                # sense (the sense of Quadrupole.skew_angle) — pinned
                # against MAD-X's R-matrix and TRACK in
                # tests/io/test_madx_conventions.py.
                parts.append(f"tilt={_fmt(tilt_deg * _DEG_TO_RAD)}")
            defs.append(f"{nm}: MULTIPOLE, " + ", ".join(parts) + ";")
            members.append(f"  {nm}, at={at};")
        elif isinstance(elem, Aperture):
            t = int(getattr(elem, "aperture_type", 0))
            # (reserved only where a collimator is written: an unsupported card takes
            # its marker's name itself, and would otherwise become ``<name>_1``)
            nm = (sanitise(elem.name, "coll")
                  if t in (Aperture.RECTANGULAR, Aperture.FRACTION, Aperture.CIRCULAR) else None)
            dx_m, dy_m = elem.dx * _MM_TO_M, elem.dy * _MM_TO_M
            # xsize/ysize feed MAD-X TRACK's collimator losses; apertype/
            # aperture feed its APERTURE module — emit both.
            if t in (Aperture.RECTANGULAR, Aperture.FRACTION):
                if t != Aperture.RECTANGULAR:
                    warnings.append(
                        f"{elem.name!r}: aperture type {t} is a rectangular "
                        "cut in HELIX tracking — exported as RCOLLIMATOR")
                defs.append(f"{nm}: RCOLLIMATOR, xsize={_fmt(dx_m)}, "
                            f"ysize={_fmt(dy_m)}, apertype=rectangle, "
                            f"aperture={{{_fmt(dx_m)}, {_fmt(dy_m)}}};")
                members.append(f"  {nm}, at={at};")
            elif t == Aperture.CIRCULAR:
                defs.append(f"{nm}: ECOLLIMATOR, xsize={_fmt(dx_m)}, "
                            f"ysize={_fmt(dx_m)}, apertype=circle, "
                            f"aperture={{{_fmt(dx_m)}}};")
                members.append(f"  {nm}, at={at};")
            else:
                # a finger (types 4, 5) is a one-sided plate (dx its centre, dy its
                # width): no MAD-X collimator has that shape, and a rectangle would
                # cut a different set of particles
                what = (f"finger aperture (type {t})"
                        if t in (Aperture.FINGER_H, Aperture.FINGER_V)
                        else f"aperture type {t}")
                unsupported(elem, f"{what} has no MAD-X collimator")
                i += 1
                continue
        elif isinstance(elem, Marker):
            card_args = getattr(elem, "lattice_card_args", None)
            if card_args:
                members.append(f"  ! HELIX: LATTICE {' '.join(str(a) for a in card_args)}")
            fm = float(getattr(elem, "frequency_MHz", 0.0) or 0.0)
            if fm > 0:
                current_freq = fm
                members.append(f"  ! HELIX: FREQ {_fmt(fm)}")
                i += 1
                continue
            nm = sanitise(elem.name, "mark")
            kind = "MONITOR" if getattr(elem, "is_bpm", False) else "MARKER"
            defs.append(f"{nm}: {kind};")
            members.append(f"  {nm}, at={at};")
        elif isinstance(elem, ThinLens):
            unsupported(elem, "asymmetric thin lens has no MAD-X element")
            i += 1
            continue
        elif getattr(elem, "is_curved", False):
            why = ("a field map with a curved reference trajectory "
                   "(SUPERPOSE_MAP_OUT) has no MAD-X element, and the bend "
                   "of the reference line cannot be kept")
            if on_unsupported == "error":
                raise ValueError(f"MAD-X export refused: {elem.name!r} "
                                 f"({type(elem).__name__}): {why}")
            warnings.append(f"{elem.name!r} ({type(elem).__name__}): {why} "
                            "— the MAD-X line continues straight after it")
            unsupported(elem, "no MAD-X representation")
            i += 1
            continue
        else:
            gain = float(getattr(elem, "ref_gain", 0.0) or 0.0)
            unsupported(elem, "no MAD-X representation" + (
                f" (and its reference gain of {gain:g} MeV is lost: the energies after "
                "it change on reload; --linearize writes it as a MATRIX)" if gain else ""))
            i += 1
            continue

        s_mm += length
        i += 1

    if thin_bends:
        warnings.append(_thin_bend_note(thin_bends))

    if n_rfcav[0] and abs(rf_gain[0]) > 1e-9 * max(float(ref.w_kin), 1e-9):
        warnings.append(
            f"line accelerates: design gain ΔW={rf_gain[0]:.6g} MeV over "
            f"{n_rfcav[0]} RFCAVITY element(s).  MAD-X keeps the BEAM energy "
            "fixed along a sequence — every k1/ks is normalised by the "
            "entrance rigidity (the exact inverse of the importer); MAD-X "
            "TWISS does not follow the energy gain (TRACK sees it as pt) and "
            "its RFCAVITY carries no transverse RF (de)focusing")

    if n_lin[0] and abs(lin_gain[0]) > 0.0:
        # pt = ΔE/(p₀c) is a deviation coordinate about the ENTRANCE
        # momentum.  MAD-X's kinematics are exact in pt, but its TWISS
        # closed-orbit search and the linear MATRIX maps assume it stays
        # small; measured on a 2→10 MeV linac (cpymad, 2026-09-03): TWISS
        # fails once the accumulated pt reaches a few 1e-2 and TRACK's pt
        # overflows to NaN by the end.  Say how far the line goes.
        p0c = ref.bg * ref.species.mass
        pt_total = lin_gain[0] / p0c
        # MAD-X TWISS expands the drifts between the maps to second order
        # about the orbit: its R56 is off by about 7.5·(pt/β₀)² (measured; the
        # maps themselves are exact about the orbit, as TRACK shows)
        err = 7.5 * (pt_total / ref.beta) ** 2
        level = "" if err < 1e-3 else (
            f"MAD-X TWISS's R56 may be off by about {100.0 * err:.2g} % — " if err < 0.1
            else "MAD-X TWISS will NOT reproduce this line — ")
        warnings.append(
            f"linearised export: {n_lin[0]} MATRIX element(s) carry a total "
            f"reference gain ΔW={lin_gain[0]:.6g} MeV = pt {pt_total:.3g} of the "
            f"entrance momentum ({p0c:.6g} MeV/c), pt/β₀ {pt_total / ref.beta:.3g}.  "
            f"{level}for a full linac export a section at a time from its own "
            "entrance energy")

    n_err = len(getattr(lattice, "errors", None) or [])
    n_berr = len(getattr(lattice, "beam_errors", None) or [])
    if n_err or n_berr:
        # Same contract as write_tracewin: an error STUDY (ERROR_* cards)
        # is not a lattice element and is not serialised — MAD-X carries
        # tolerances through EALIGN/EFCOMP + a seed, a different model.
        warnings.append(
            f"this lattice carries {n_err} element + {n_berr} beam ERROR_* "
            "definitions (an error study) — not exported: MAD-X models "
            "tolerances through EALIGN/EFCOMP, which this writer does not "
            "emit; keep the original deck for error work")
        members.append(f"  ! HELIX: {n_err} ERROR_* element + {n_berr} beam "
                       "error definitions were attached to this lattice "
                       "(not representable here)")

    total_m = s_mm * _MM_TO_M
    if not total_m > 0:
        raise ValueError(
            "MAD-X export refused: the lattice has zero total length — MAD-X "
            "requires a sequence of positive length (add a drift)")
    stamp = _dt.date.today().isoformat()
    try:
        from linac_gen import __version__ as _ver
    except Exception:  # pragma: no cover
        _ver = "?"
    sp = ref.species
    lines = [
        f"! HELIX {_ver} MAD-X export — {title}  ({stamp})",
        f"! reference: {getattr(sp, 'name', 'proton')} W_kin={_fmt(ref.w_kin)} MeV, "
        f"f={_fmt(getattr(ref, 'frequency', 0.0) or 0.0)} MHz, Bρ={_fmt(abs(brho))} T·m",
        "! lengths in m, angles in rad, k1 in 1/m², ks in 1/m, volt in MV, freq in MHz",
        f'TITLE, "{title}";',
        _beam_line(ref),
        "",
        *defs,
        "",
        f"{seq_name}: SEQUENCE, refer=entry, l={_fmt(total_m)};",
        *members,
        "ENDSEQUENCE;",
        "",
        f"USE, sequence={seq_name};",
        "",
    ]
    filepath.write_text("\n".join(lines), encoding="utf-8")
    return warnings


def _bend_group(elems, i):
    """From an Edge at ``elems[i]``: (edge_in, [bodies], edge_out, next_i)
    when the run Edge, {commands}, Dipole, {commands, Dipole}…, Edge
    closes; ``None`` otherwise.  Commands between are comment-only."""
    e_in = elems[i]
    bodies = []
    k = i + 1
    n = len(elems)
    while k < n:
        e = elems[k]
        if isinstance(e, (LatticeCommand, SpaceChargeComp, ScGridDirective)):
            k += 1
            continue
        if isinstance(e, Dipole):
            bodies.append(e)
            k += 1
            continue
        if isinstance(e, Edge) and bodies:
            return e_in, bodies, e, k + 1
        return None
    return None


def _edge_angle_madx(edge, body, warnings) -> float:
    """HELIX pole rotation β [deg] → MAD-X e [rad].

    HELIX's Edge focusing is ``tan β / ρ`` with the edge's own ρ and a
    sign fixed by β alone (β > 0 defocuses horizontally whichever way the
    magnet bends); MAD-X uses ``h·tan e`` with the SIGNED curvature
    h = angle/l.  So e = sign(angle·ρ)·β, and an edge whose ρ differs
    from the body's is re-expressed through the body's h (exact for the
    thin-edge term; the fringe-field term keeps the body's ρ)."""
    beta = float(edge.pole_rotation) * _DEG_TO_RAD
    rho_e = float(edge.rho)
    rho_b = float(body.rho)
    sgn = 1.0 if float(body.angle) * rho_b >= 0 else -1.0
    if rho_e and abs(abs(rho_e) - abs(rho_b)) > 1e-9 * max(abs(rho_b), 1.0):
        warnings.append(
            f"{body.name!r}: edge {edge.name!r} has ρ={rho_e:g} mm but the "
            f"body has ρ={rho_b:g} mm — pole-face angle re-expressed "
            "through the body's curvature (exact for the thin-edge term)")
        beta = math.atan(math.tan(beta) * abs(rho_b) / abs(rho_e))
    return sgn * beta


def _emit_sbend(body: Dipole, e_in, e_out, brho: float, sanitise, defs,
                members, at: str, warnings: list) -> None:
    nm = sanitise(body.name, "bend")
    angle_rad = float(body.angle) * _DEG_TO_RAD
    rho_mm = float(body.rho)
    l_m = float(body.length) * _MM_TO_M
    rho_m = abs(rho_mm) * _MM_TO_M
    hv = int(getattr(body, "hv", 0) or 0)
    # MAD-X: signed angle, positive arc length; a HELIX body with ρ < 0
    # (legacy signed-ρ convention) bends the way its angle says.
    parts = [f"l={_fmt(l_m)}", f"angle={_fmt(angle_rad)}"]
    sgn = 1.0 if angle_rad * rho_mm >= 0 else -1.0
    e1_body = float(getattr(body, "e1", 0.0) or 0.0) * _DEG_TO_RAD * sgn
    e2_body = float(getattr(body, "e2", 0.0) or 0.0) * _DEG_TO_RAD * sgn
    e1 = e1_body
    e2 = e2_body
    for edge, which in ((e_in, "e1"), (e_out, "e2")):
        if edge is None:
            continue
        if int(getattr(edge, "hv", 0) or 0) != hv:
            warnings.append(
                f"{body.name!r}: edge {edge.name!r} is in the other bend "
                "plane (hv differs) — folded into the SBEND anyway")
        e_edge = _edge_angle_madx(edge, body, warnings)
        e_prev = e1_body if which == "e1" else e2_body
        if e_prev:
            warnings.append(
                f"{body.name!r}: both the body's {which} and an EDGE element "
                "carry a pole-face angle — combined as one MAD-X edge")
            e_edge = math.atan(math.tan(e_edge) + math.tan(e_prev))
        if which == "e1":
            e1 = e_edge
        else:
            e2 = e_edge
    if e1:
        parts.append(f"e1={_fmt(e1)}")
    if e2:
        parts.append(f"e2={_fmt(e2)}")
    n_idx = float(getattr(body, "field_index", 0.0) or 0.0)
    if n_idx and rho_m:
        parts.append(f"k1={_fmt(-n_idx / (rho_m * rho_m))}")
    if hv == 1:
        parts.append("tilt=pi/2")
    gap_in = float(getattr(e_in, "gap", 0.0) or 0.0) if e_in is not None else 0.0
    gap_out = float(getattr(e_out, "gap", 0.0) or 0.0) if e_out is not None else 0.0
    gap = gap_in or gap_out
    if gap > 0:
        parts.append(f"hgap={_fmt(gap / 2.0 * _MM_TO_M)}")
        # each face its own fringe term, fint*hgap (MAD-X applies fint at the
        # exit too unless fintx is given): a face whose edge has no gap, or
        # that has no edge of its own (the inner faces of a split magnet),
        # gets none; an exit gap other than the hgap written goes into fintx,
        # since an edge's fringe term is K1*gap
        k1_in = float(getattr(e_in, "k1", 0.45)) if gap_in > 0 else 0.0
        k1_out = float(getattr(e_out, "k1", 0.45)) * gap_out / gap if gap_out > 0 else 0.0
        parts.append(f"fint={_fmt(k1_in)}")
        if abs(k1_out - k1_in) > 1e-12:
            parts.append(f"fintx={_fmt(k1_out)}")
            if k1_out < 0.0:
                warnings.append(
                    f"{body.name!r}: the exit edge's fringe integral is negative "
                    f"(fintx={k1_out:g}) — MAD-X reads a negative fintx as fint (its "
                    f"default, -1, means 'as the entrance'), so the exit face gets "
                    f"fint={k1_in:g} in MAD-X and when the file is read back")
        if gap_in and gap_out and abs(gap_out - gap_in) > 1e-9:
            warnings.append(
                f"{body.name!r}: entrance/exit edges differ in gap — MAD-X "
                "SBEND carries one hgap (the entrance's); the exit's fringe "
                "term K1*gap is kept through fintx")
        for edge in (e_in, e_out):
            if edge is not None and abs(float(getattr(edge, "k2", 2.80)) - 2.80) > 1e-12:
                warnings.append(
                    f"{body.name!r}: edge K2={edge.k2:g} has no MAD-X "
                    "counterpart (only fint/hgap) — dropped")
                break
    defs.append(f"{nm}: SBEND, " + ", ".join(parts) + ";")
    members.append(f"  {nm}, at={at};")


__all__ = ["write_madx"]
