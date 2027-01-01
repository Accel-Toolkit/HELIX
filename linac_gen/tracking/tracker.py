# linac_gen/tracking/tracker.py
"""Multi-particle Tracker: dispatches elements and records diagnostics."""
import contextlib
import sys
import threading
import warnings
from dataclasses import dataclass

import numpy as np
from linac_gen.core import bunching
from linac_gen.core.reference import whole_ratio
from linac_gen.core.track_state import TrackState
from linac_gen.elements.base import TransferMapElement, ThinKickElement, FieldMapElement, PassiveElement
from linac_gen.elements.lattice_commands import Freq, LatticeCommand
from linac_gen.elements.sc_grid import ScGridDirective
from linac_gen.diagnostics.recorder import DiagnosticRecorder


class PeriodicPhaseWarning(UserWarning):
    """``periodic_phase`` was requested where folding is not meaningful.

    The fold moves a particle by one bunch spacing, which is only a
    real place for it to be when the local RF frequency is a whole
    multiple of the bunch repetition rate.  At a genuine sub-harmonic
    the neighbouring bunch is somewhere else entirely, so the fold is
    skipped and this is raised once.

    Note the failure mode is PLACEMENT, not force: the fold period is
    360·round(ratio), a whole number of local degrees, and cos/sin are
    exactly 360°-periodic in those.  The force only goes wrong for
    folds that a LATER frequency change rescales into a non-period —
    that case raises ``ValueError`` instead, because it cannot be
    undone.
    """


class NoSpaceChargeWarning(UserWarning):
    """A bunched beam carrying current is tracked with NO space-charge
    solver — every SC kick is silently omitted.

    Only raw API calls can reach this state: ``Simulation(lattice, beam)``
    without ``space_charge=`` (or ``Tracker`` without ``pic_solver=``).
    The CLI and GUI always build a solver when the beam current is > 0.
    """


@contextlib.contextmanager
def through_field_maps():
    """Inside it, in this thread, groups of superposed field maps go through their maps,
    whatever networks are in use (``surrogates.registry.groups_only``): for tracking that is
    part of another calculation (a tune footprint, an orbit correction, a scan of the steps),
    which nobody has compared with the maps.  Also a decorator."""
    # (not loaded: none is in use now; a run inside loads it, and asks ``_MAPS_ONLY`` what comes in use meanwhile)
    registry = sys.modules.get("linac_gen.surrogates.registry")
    before = getattr(_MAPS_ONLY, "on", False)
    _MAPS_ONLY.on = True
    try:
        with registry.groups_only(()) if registry is not None else contextlib.nullcontext():
            yield
    finally:
        _MAPS_ONLY.on = before


#: in this thread: inside ``through_field_maps``
_MAPS_ONLY = threading.local()


def _is_magnetic_only_fieldmap(element) -> bool:
    """True for any static-B-only field map — solenoid-type element.

    Covers both representations our parser produces:
      * ``FieldMap`` with ``geometry == 1`` (TraceWin ``FIELD_MAP 10``,
        1-D on-axis, ``.bsz``).
      * ``FieldMap3D`` with ``geometry == 7`` (TraceWin ``FIELD_MAP 70``,
        3-D Cartesian triplet, ``.bsx/.bsy/.bsz``).

    Solenoid-type elements need much finer integration sub-stepping than
    the default 100 steps/m at strong B and low β (first-order thin-slice
    integrator has O((K·ds)²) error per sub-step).  RF cavities — which
    carry electric channels — are fine at the default.
    """
    try:
        from linac_gen.elements.field_map import FieldMap
        from linac_gen.elements.field_map_3d import FieldMap3D
        from linac_gen.elements.superposed_field_map import (
            SuperposedFieldMap,
        )
    except Exception:
        return False
    element = field_map_behind(element)      # a surrogate placed in the lattice
    if getattr(element, "is_curved", False):
        # a curved cluster (SUPERPOSE_MAP_OUT) has its own exact RK4 push
        # and step policy: the floor below is for the first-order KD push
        return False
    if isinstance(element, SuperposedFieldMap):
        # A cluster is solenoid-type iff EVERY child is.
        return all(_is_magnetic_only_fieldmap(child)
                   for _z0, child in element.children)
    if not isinstance(element, (FieldMap, FieldMap3D)):
        return False
    fd = getattr(element, "field_data", None)
    if fd is None or not fd.channels:
        return False
    ok_geoms = {1, 7}     # 1-D on-axis or 3-D Cartesian
    for ch_enum, ch in fd.channels.items():
        if ch_enum.is_electric:
            return False
        if getattr(ch, "geometry", None) not in ok_geoms:
            return False
    return True


# Backward-compatible alias for the narrower old predicate name.
_is_magnetic_only_1d_fieldmap = _is_magnetic_only_fieldmap


def _exit_edge_after(lattice, element):
    """The bend's OWN exit pole face when the deck writes it as a separate
    Edge element (EDGE + BEND + EDGE), else None.

    Ownership is proven, not assumed: the element right after the bend (or
    after a split-magnet chain of identical bends) must be an Edge with
    the bend's |ρ| and plane, AND the chain must open with such an Edge.
    An edge-less sector bend that abuts another magnet's EDGE + BEND +
    EDGE therefore gets None — that Edge is the next magnet's entrance
    face (adversarial-review round 3).  Used by
    :meth:`Dipole.roll_exit_offset`; called only for rolled bends, so a
    plain identity scan (no cache a deep-copied lattice could carry
    stale) is cheap enough.
    """
    from linac_gen.elements.dipole import Dipole
    from linac_gen.elements.edge import Edge
    els = lattice.elements
    k = next((i for i, e in enumerate(els) if e is element), None)
    if k is None:
        return None

    def same(e) -> bool:
        r0 = abs(float(getattr(element, "rho", 0.0) or 0.0))
        r1 = abs(float(getattr(e, "rho", 0.0) or 0.0))
        return (int(getattr(e, "hv", 0) or 0) == int(getattr(element, "hv", 0) or 0)
                and r0 > 0.0 and abs(r1 - r0) <= 1e-9 * r0)

    j = k + 1
    while j < len(els) and isinstance(els[j], Dipole) and same(els[j]):
        j += 1                                   # split magnet: chain forward
    if j >= len(els) or not (isinstance(els[j], Edge) and same(els[j])):
        return None
    if j != k + 1:
        return None      # the exit face belongs to the LAST bend of the chain
    i = k - 1
    while i >= 0 and isinstance(els[i], Dipole) and same(els[i]):
        i -= 1                                   # chain backward
    if i < 0 or not (isinstance(els[i], Edge) and same(els[i])):
        return None
    return els[j]


def _is_rf_bunching_element(element) -> bool:
    """True if *element* is an RF bunching element — an RFGap, an RFQ
    cell, or a FIELD_MAP carrying an electric channel.  The tracker uses
    this to transition a continuous beam to bunched at the first such
    element.  Pure magnetic FIELD_MAPs (solenoids), zero-length RFGaps
    with voltage=0, and 1-D quadrupole-gradient maps (geometry digit 9)
    don't count.
    """
    try:
        from linac_gen.elements.rf_gap import RFGap
    except Exception:
        RFGap = None
    if RFGap is not None and isinstance(element, RFGap) \
            and abs(getattr(element, "voltage", 0.0) or 0.0) > 0:
        return True
    # RFQ cells are buncher-accelerators by construction (TraceWin RFQ_CELL
    # carries a non-zero V and a vane-tip modulation that bunches
    # longitudinally).  RfqCell is a FieldMapElement subclass but NOT a
    # FieldMap/FieldMap3D, so the channel-based detection below skips it;
    # treat it explicitly here.
    try:
        from linac_gen.elements.rfq_cell import RfqCell
    except Exception:
        RfqCell = None
    if RfqCell is not None and isinstance(element, RfqCell) \
            and abs(getattr(element, "voltage_V", 0.0) or 0.0) > 0:
        return True
    # VaneRFQ is a WHOLE RFQ in one element — same physics as the RfqCell
    # chain it replaces, but it carries its voltage per CellSpan rather
    # than on the element, so the getattr above finds nothing.  Without
    # this branch a DC beam tracked through a VaneRFQ never flips to
    # bunched and the longitudinal dynamics never engage.
    try:
        from linac_gen.elements.vane_rfq import VaneRFQ
    except Exception:
        VaneRFQ = None
    if VaneRFQ is not None and isinstance(element, VaneRFQ) \
            and any(abs(c.voltage_V or 0.0) > 0 for c in element.cells):
        return True
    # NCELLS multi-gap cavities are buncher-accelerators (non-zero EoT).
    # Like RfqCell they subclass FieldMapElement but not FieldMap/FieldMap3D,
    # so the channel-based detection below skips them — treat explicitly.
    try:
        from linac_gen.elements.ncells import NCells
    except Exception:
        NCells = None
    if NCells is not None and isinstance(element, NCells) \
            and abs(getattr(element, "eot_v_per_m", 0.0) or 0.0) > 0:
        return True
    try:
        from linac_gen.elements.field_map import FieldMap
        from linac_gen.elements.field_map_3d import FieldMap3D
        from linac_gen.elements.superposed_field_map import (
            SuperposedFieldMap,
        )
    except Exception:
        return False
    element = field_map_behind(element)      # a surrogate placed in the lattice
    if isinstance(element, SuperposedFieldMap):
        # A cluster bunches iff ANY child does (electric non-quad-grad
        # channel).
        return any(_is_rf_bunching_element(child)
                   for _z0, child in element.children)
    if not isinstance(element, (FieldMap, FieldMap3D)):
        return False
    fd = getattr(element, "field_data", None)
    if fd is None:
        return False
    for ch_enum, ch in fd.channels.items():
        if ch_enum.is_electric and int(getattr(ch, "geometry", 0) or 0) != 9:
            return True
    return False


def _is_time_varying_rf_buncher(element) -> bool:
    """True only for a genuinely TIME-VARYING RF buncher.

    Deliberately narrower than :func:`_is_rf_bunching_element`, which
    accepts any ELECTRIC channel and therefore also matches a static
    field — an einzel lens or DC extraction column (``Channel.STAT_E``,
    ``is_electric`` but not ``is_rf``).  A static electrostatic element
    cannot bunch anything, so a beam that meets one is still DC and
    must never be marked a bunch train: folding it would compress a
    genuinely uniform ±180° phase distribution into a fictitious
    bucket.

    Used ONLY to set ``Beam.bunch_train``.  The looser predicate keeps
    driving ``beam.continuous`` so this change cannot alter any
    existing run.
    """
    try:
        from linac_gen.elements.rf_gap import RFGap
    except Exception:
        RFGap = None
    if RFGap is not None and isinstance(element, RFGap) \
            and abs(getattr(element, "voltage", 0.0) or 0.0) > 0:
        return True
    try:
        from linac_gen.elements.rfq_cell import RfqCell
    except Exception:
        RfqCell = None
    if RfqCell is not None and isinstance(element, RfqCell) \
            and abs(getattr(element, "voltage_V", 0.0) or 0.0) > 0:
        return True
    try:
        from linac_gen.elements.ncells import NCells
    except Exception:
        NCells = None
    if NCells is not None and isinstance(element, NCells) \
            and abs(getattr(element, "eot_v_per_m", 0.0) or 0.0) > 0:
        return True
    try:
        from linac_gen.elements.field_map import FieldMap
        from linac_gen.elements.field_map_3d import FieldMap3D
        from linac_gen.elements.superposed_field_map import (
            SuperposedFieldMap,
        )
    except Exception:
        return False
    element = field_map_behind(element)      # a surrogate placed in the lattice
    if isinstance(element, SuperposedFieldMap):
        return any(_is_time_varying_rf_buncher(child)
                   for _z0, child in element.children)
    if not isinstance(element, (FieldMap, FieldMap3D)):
        return False
    fd = getattr(element, "field_data", None)
    if fd is None:
        return False
    for ch_enum, ch in fd.channels.items():
        if ch_enum.is_electric and ch_enum.is_rf \
                and int(getattr(ch, "geometry", 0) or 0) != 9:
            return True
    return False


def _bunches_nothing(element) -> bool:
    """True for a bunching element (:func:`_is_rf_bunching_element`: it ends
    the continuous-beam treatment) that makes no bunches in this run: a field
    map with static electric fields only (an einzel lens, an extraction
    column), or a cavity that is switched off (a failed one, ``voltage_rel``
    −1; a field map of amplitude 0)."""
    from linac_gen.elements.field_map import FieldMap
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    element = field_map_behind(element)
    if getattr(element, "voltage_rel", 0.0) == -1.0:
        return True
    if isinstance(element, SuperposedFieldMap):
        return all(_bunches_nothing(child) for _z0, child in element.children)
    return isinstance(element, (FieldMap, FieldMap3D)) and (
        element.ke * element.scale == 0.0
        or not _is_time_varying_rf_buncher(element))


def _own_clock(element) -> float:
    """The design frequency (MHz) of an element that sets the RF clock to it on
    entry, and scales the particles' Δφ with it: an RF gap, an NCELLS cavity,
    a field map with an electric field.  0.0 for any other: it runs on the
    clock it finds (an RFQ cell), or has none."""
    from linac_gen.elements.field_map import FieldMap
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.elements.ncells import NCells
    from linac_gen.elements.rf_gap import RFGap
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    element = field_map_behind(element)
    if not isinstance(element, (RFGap, NCells, FieldMap, FieldMap3D,
                                SuperposedFieldMap)):
        return 0.0
    if not getattr(element, "_has_electric_channel", lambda: True)():
        return 0.0
    own = float(element.frequency or 0.0)
    return own if own > 0.0 else max(
        0.0, float(getattr(element, "effective_frequency", 0.0) or 0.0))


@dataclass(frozen=True)
class FirstRfStep:
    """What :func:`first_rf_step` finds in front of an element; the defaults:
    nothing."""
    cut: float = 1.0         # Δφ is scaled by this
    rate: float = 0.0        # MHz: Beam.bunch_frequency from here on, unless it was set by hand (0.0: as before)
    unbunched: float = 0.0   # MHz: Beam.unbunched from here on
    is_rf: bool = False      # the element is the first RF


def _line_rate(lattice, element, rf: float) -> float:
    """The bunch rate [MHz] that the RF of a line gives a continuous beam
    whose first RF is ``element``, at ``rf``: that frequency, or the lowest of
    a later RF of which it is a harmonic (a harmonic buncher in front of the
    main RF: the bunches it makes in one period of that one meet it at
    different phases, so only all of them together come again).  An RFQ is the
    main RF itself: the search ends there.  Of a part of a line the whole
    counts (``Lattice.part_of``)."""
    from linac_gen.elements.rfq_cell import RfqCell
    from linac_gen.elements.vane_rfq import VaneRFQ
    line = (getattr(lattice, "part_of", None) or lattice).elements
    here = next((i for i, e in enumerate(line) if e is element), len(line))
    rate = clock = rf
    for e in line[here:]:
        if isinstance(e, Freq) and e.frequency_mhz > 0:
            clock = float(e.frequency_mhz)
        clock = _own_clock(e) or clock
        if not _is_rf_bunching_element(e) or _bunches_nothing(e):
            continue
        if clock < rate and (whole_ratio(rf, clock) or (1,))[0] > 1:
            rate = clock
        if isinstance(e, (RfqCell, VaneRFQ)):
            break
    return rate


def first_rf_step(element, lattice, ref, unbunched: float, continuous: bool,
                  stated: float = 0.0) -> FirstRfStep:
    """What changes in front of ``element`` for a beam that was injected
    continuous and that no RF has bunched yet: one rule for the tracker, the
    envelope and the backward walk.

    Such a beam has no bunches.  Its particles are one period of the RF
    clock, Δφ within ±180°, and its space charge needs the current only.  The
    first RF makes one bunch in each of ITS periods: from there on the
    particles are one of them and carry its charge, I/f.  Where they are one
    period of another frequency, one of the RF's is cut out of the beam: Δφ is
    scaled by the ratio of the periods, whatever the RF itself does to it when
    it sets the clock to its own frequency.

    Where the first RF is a harmonic of a later one (a harmonic buncher in
    front of the main RF), it is one period of the later one, with all the
    bunches in it (:func:`_line_rate`); unless the beam was created at the
    frequency of the first, or its rate stated as that.

    Up to the first RF nothing changes for the particles.  Of which frequency
    they are one period is their rate until then, and kept
    (``Beam.unbunched``) where the clock does not tell it:

    * An element that sets the clock to its own frequency scales Δφ along (a
      gap without voltage, an electrostatic quadrupole): the same piece of
      the beam, no longer one period of the clock.
    * A FREQ card leaves Δφ of a continuous beam alone: one period of the
      clock in front of it is one of the new clock behind.
    * An electrostatic lens (einzel lens, extraction column) and a cavity
      that is switched off end the continuous-beam treatment, but bunch
      nothing.  Behind them the beam is tracked as a bunch: the piece it came
      with, and the charge of that.

    A bunch rate that was set by hand to another value than the RF gives
    stays, and the particles with it: they are the bunch it describes.

    Parameters: the ``lattice`` that is tracked; the reference particle
    ``ref`` in front of the element; the beam's ``unbunched`` [MHz] and
    ``continuous``; its ``stated`` rate [MHz] (``Beam.stated_rate``)."""
    clock = float(ref._clock or ref.frequency)
    period = unbunched or clock
    own = _own_clock(element)
    if _is_rf_bunching_element(element):
        if _bunches_nothing(element):
            return FirstRfStep(rate=period, unbunched=period)
        rate = rf = own or clock
        if rf != (stated or getattr(ref, "f_beam", 0.0)):
            rate = _line_rate(lattice, element, rf)
        if stated and stated != rate:
            return FirstRfStep(is_rf=True)
        return FirstRfStep(cut=period / rate, rate=rate, is_rf=True)
    if own:
        return FirstRfStep(unbunched=period)
    if continuous and isinstance(element, Freq) and element.frequency_mhz > 0:
        new = float(element.frequency_mhz)
        period = unbunched * (new / clock)
        return FirstRfStep(rate=period or new, unbunched=period)
    return FirstRfStep(unbunched=unbunched)


def field_map_step_counts(lattice, element):
    """Canonical sub-step cadence for a field-map element.

    Returns ``(n_int, n_sc, ds_mm, sc_every, n_bundles)`` — the SINGLE
    source of truth shared by the multi-particle tracker, both envelope
    walks (with and without space charge) and the backtracker, so they
    walk a field map with byte-identical slicing (matrices, SC kick planes
    and diagnostics then compose consistently across modes).

    Rules (in order, each with its physics rationale at the original
    call site in ``Tracker._track_field_map``):

    1. Base counts from ``lattice.step_config`` (PARTRAN_STEP), falling
       back to the element's own ``n_steps``.
    2. Magnetic-only 1-D maps (cryomodule solenoids) get a 5000 steps/m
       floor on the integration count — first-order thin-slice error at
       low β/strong B.  ``n_sc`` deliberately stays at its configured
       cadence (forcing it up collapsed ``sc_every`` to 1 and applied
       ~100× too many PIC kicks).
    3. ``RfqCell`` and ``VaneRFQ`` honour their own ``n_steps`` floor
       (0.1 mm per substep; ~2× the .vane slice resolution) — PARTRAN_STEP
       at 100/m gives 1 substep on a 7 mm cell and a ~5 % synchronous-W
       shortfall.  ``NCells`` honours its ~2-per-cell floor (SC cadence).
    4. RF FIELD_MAP cavities (1-D and 3-D) honour the parser-set
       ``n_steps`` (the map's own grid resolution) — undercutting it
       coarsens the transit-time integral (~130 keV bias on SSR1).
    """
    cfg = getattr(lattice, "step_config", None)
    if cfg is not None:
        n_int = cfg.integration_steps_for_length_mm(element.length)
        n_sc = cfg.sc_steps_for_length_mm(element.length)
    else:
        n_int = max(int(getattr(element, "n_steps", 1) or 1), 1)
        n_sc = n_int

    if _is_magnetic_only_1d_fieldmap(element):
        min_int = int((5000.0 * element.length * 1e-3) + 0.5)
        if min_int > n_int:
            n_int = min_int

    # RFQ: honour the element's own substep count.  VaneRFQ sizes itself
    # at ~2× the .vane slice resolution (~0.13 mm on PXIE); left to a
    # coarse PARTRAN_STEP it gets ~10 mm slices, the RK4 push goes
    # unstable and drives the reference energy negative ("math domain
    # error" out of sqrt).  Same floor as the RfqCell chain it replaces.
    from linac_gen.elements.rfq_cell import RfqCell
    from linac_gen.elements.vane_rfq import VaneRFQ
    if isinstance(element, (RfqCell, VaneRFQ)) and element.n_steps > n_int:
        n_int = element.n_steps

    # NCELLS: honour the element's own ~2-per-cell floor so the SC-kick cadence
    # isn't undercut by a coarse PARTRAN_STEP (the interior gap kicks are exact
    # regardless; this only sets how often space charge is applied).
    from linac_gen.elements.ncells import NCells
    if isinstance(element, NCells) and element.n_steps > n_int:
        n_int = element.n_steps

    from linac_gen.elements.field_map import FieldMap as _FM1D
    from linac_gen.elements.field_map_3d import FieldMap3D as _FM3D
    from linac_gen.elements.superposed_field_map import (
        SuperposedFieldMap as _SFM,
    )
    native = field_map_behind(element)       # a surrogate placed in the lattice
    if isinstance(native, (_FM1D, _FM3D, _SFM)) and native.n_steps > n_int:
        n_int = native.n_steps

    ds_mm = element.length / n_int
    sc_every = max(1, n_int // n_sc)
    n_bundles = n_int // sc_every
    return n_int, n_sc, ds_mm, sc_every, n_bundles


def field_map_bundle_sizes(n_int, sc_every, n_bundles):
    """Integration steps of each space-charge bundle along a field map, in order.

    ``n_bundles`` bundles of ``sc_every`` steps and, when ``n_int`` is not a
    multiple of ``sc_every``, one short last bundle of the leftover steps with
    its own space-charge kick over its own length — those steps used to run
    after the last bundle without any.  Each bundle is walked as half steps,
    the kick, half steps.  Shared by the tracker, the envelope solver's
    space-charge path, the backtracker and the time-domain RFQ's reference
    table.
    """
    sizes = [sc_every] * n_bundles
    leftover = n_int - n_bundles * sc_every
    if leftover > 0:
        sizes.append(leftover)
    return sizes


def marker_half_step(dz_mm: float, ds_mm: float, n_half: int):
    """Behind which half integration step the row of a diagnostic at
    ``dz_mm`` inside a field map is written (``SHIFT_IN_FIELD_MAP``): the
    first end of a half step at or behind it.  0 is the entrance, ``n_half``
    the exit; None for a place beyond the exit, which is never reached.

    The ends of the half steps are counted at their own places ``k * ds/2``.
    Up to 1.28.1 the place was taken from the reference particle's ``s``,
    which is added up step by step: far along a line its rounding let a
    diagnostic that stands exactly at the end of a step wait for the next
    half step, and one at the exit was never written.  A place within
    1e-9 mm behind an end counts as that end, as before.
    """
    j = max(0, int(np.ceil((float(dz_mm) - 1e-9) / (0.5 * float(ds_mm)))))
    return j if j <= int(n_half) else None


@dataclass(frozen=True)
class FieldMapStep:
    """One forward ``track_rk4`` call of a field map, as the tracker
    schedules it: the call's ``_step_idx``, its per-call ``ds`` (``ds/2``:
    every call is a half step of a Strang bundle), a COPY of the reference
    state at the call's entrance, for step 0 only the FREQ-jump rescale
    ratio the forward pass applied, and the map-local position where the
    call began (FieldMap / FieldMap3D: the position cursor's value)."""
    step_idx: int
    ds: float
    ref_before: object
    freq_ratio: float | None = None
    z_entry: float | None = None


def field_map_behind(element):
    """The native element a surrogate placed in the lattice stands for, else ``element``:
    the reference follows that element's own schedule, as in a run without the
    surrogate (the surrogate serves the map only)."""
    if getattr(element, "stands_for_wrapped", False):
        return getattr(element, "_wrapped", element)
    return element


def tracks_reference_on_tracker_schedule(element) -> bool:
    """True for the field maps whose reference the envelope, matrix and
    backtracking modes advance with :func:`field_map_reference_states`
    (FieldMap, FieldMap3D and SuperposedFieldMap, not a curved cluster),
    so their reference energy and phase equal a multiparticle run's; so too
    a surrogate placed in the lattice for one of them (``field_map_behind``).
    RFQ cells, VaneRFQ and NCells keep their own ``advance_ref``."""
    from linac_gen.elements.field_map import FieldMap
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    element = field_map_behind(element)
    return (isinstance(element, (FieldMap, FieldMap3D, SuperposedFieldMap))
            and not getattr(element, "is_curved", False))


def field_map_reference_states(lattice, element, ref, *,
                               reset: bool = True) -> list[FieldMapStep]:
    """Drive ``ref`` through ``element`` on the LITERAL tracker schedule.

    A zero-particle beam is pushed through the exact per-call sequence of
    ``Tracker._track_field_map`` (``k`` × ``track_rk4(ds/2)`` twice per
    bundle, ``k`` from the shared ``field_map_step_counts`` and
    ``field_map_bundle_sizes``), snapshotting ``ref.copy()`` before each
    call.  ``track_rk4`` early-outs on the empty alive mask only AFTER
    the reference advance and the step-0 entry operations (frequency
    propagation, SET_SYNC_PHASE calibration), so the resulting reference
    states, ψ calibration and ``_phi_s_at_entrance`` are BIT-IDENTICAL
    to a forward tracker run — with zero changes to forward code.

    ``ref`` is mutated in place to the element-exit state (like
    ``advance_ref``); the returned list carries the per-call entry
    snapshots (``2 * n_int`` of them).  The element's run state is reset
    first and the calibration is left in place for the caller (the
    envelope's matrix walk, :meth:`FieldMap.untrack_rk4`) to reuse.

    ``reset=False`` is for a caller that has just reset the element and
    computed its matrix at this same entry reference (the envelope's and
    the matrix mode's whole-element step): the walk only restarts the
    position cursor and reuses the SET_SYNC_PHASE calibration that matrix
    computed — the same ψ a reset would recompute, at half the cost.
    """
    from linac_gen.core.beam import Beam

    # a curved cluster (SUPERPOSE_MAP_OUT): its length — hence the step
    # counts — is the path it traces for this reference (Tracker order)
    _prep = getattr(element, "prepare_reference", None)
    if _prep is not None:
        _prep(ref)
    n_int, n_sc, ds, sc_every, n_bundles = field_map_step_counts(
        lattice, element)

    if reset:
        element.reset_run_state()
    else:
        restart_field_map_walk(element)
    ghost = Beam(ref=ref, n_particles=1, current=0.0)
    ghost.lost[:] = True                       # zero alive → ref-only walk

    # The forward step-0 FREQ-jump rescale fires when the cavity's
    # frequency differs from the INCOMING ref frequency.
    eff_freq = element.effective_frequency
    ratio = None
    if (eff_freq > 0 and eff_freq != ref.frequency
            and element._has_electric_channel()):
        ratio = eff_freq / ref.frequency

    steps: list[FieldMapStep] = []
    from linac_gen.elements.field_map import FieldMap
    from linac_gen.elements.field_map_3d import FieldMap3D
    records_z = isinstance(element, (FieldMap, FieldMap3D))

    def _call(ds_call: float) -> None:
        idx = len(steps)
        ref_before = ref.copy()
        element.track_rk4(ghost, ds_call)
        steps.append(FieldMapStep(
            step_idx=idx, ds=ds_call, ref_before=ref_before,
            freq_ratio=(ratio if idx == 0 else None),
            z_entry=(element._last_z_entry if records_z else None),
        ))

    # FieldMap3D: interpolate the on-axis field at every position this walk
    # samples in one call (the cursor gives z_map_start + k*h + h/2 for a
    # constant half step h; a position computed otherwise is simply not
    # found and interpolated on its own)
    _prefill = getattr(element, "prefill_onaxis", None)
    if _prefill is not None:
        h = ds / 2
        _prefill([element._z_map_start + k * h + h / 2.0
                  for k in range(2 * n_int)])

    for k_steps in field_map_bundle_sizes(n_int, sc_every, n_bundles):
        for _k in range(2 * k_steps):
            _call(ds / 2)
    return steps


def load_reference_state(dst, src) -> None:
    """Make ``dst`` the state ``src`` holds (energy, frequency, phase, s),
    keeping the ``dst`` object: run-time commands hold it (``TrackState``)."""
    dst._w_kin = src._w_kin
    dst._frequency = src._frequency
    dst._clock = getattr(src, "_clock", src._frequency)
    dst.phi_s = src.phi_s
    dst.s = src.s
    dst.rf_shift = getattr(src, "rf_shift", 0.0)
    dst.rf_rephase = getattr(src, "rf_rephase", 0.0)
    dst._update_derived()


def restart_field_map_walk(element) -> None:
    """Put a field map's position cursor back at its entrance after
    :func:`field_map_reference_states`, keeping what the walk set up —
    the SET_SYNC_PHASE calibration, the entrance phase and, in a
    SuperposedFieldMap, its children's entrance phases — so the envelope's
    matrix walk that follows sees the multiparticle run's phases.  For a
    surrogate placed in the lattice, the native element behind it, whose
    cursor its partial slices use."""
    element = field_map_behind(element)
    element._step_idx = 0
    if hasattr(element, "_z_history"):           # SuperposedFieldMap
        element._z_cursor = 0.0
        element._z_history = []


class Tracker:
    """Iterates over lattice elements and dispatches to the correct tracking strategy."""

    def __init__(self, lattice, beam, pic_solver=None, recorder=None,
                 snapshot_locations=None, snapshot_every_n=None,
                 snapshot_elements=None,
                 record_substeps=False,
                 progress_callback=None, should_abort=None,
                 csr_kicker=None,
                 element_entry_hook=None, element_exit_hook=None):
        self.lattice = lattice
        self.beam = beam
        # ``pic_solver="off"`` is the explicit no-space-charge sentinel:
        # identical physics to None, but it declares intent and
        # suppresses NoSpaceChargeWarning.
        if isinstance(pic_solver, str) and pic_solver != "off":
            raise ValueError(
                f"pic_solver={pic_solver!r}: the only string sentinel "
                f"is \"off\" (lowercase); pass a PIC solver instance "
                f"to enable space charge")
        self._sc_explicitly_off = (pic_solver == "off")
        self.pic_solver = None if self._sc_explicitly_off else pic_solver
        # Optional 1-D steady-state CSR kicker — applied inside Dipole
        # elements when present.  None ⇒ CSR disabled.
        self._csr_kicker = csr_kicker
        self.recorder = recorder or DiagnosticRecorder()
        self._sc_factor = 1.0  # space charge compensation factor
        self._snapshot_locations = set(snapshot_locations or [])
        self._snapshot_every_n = snapshot_every_n
        # Snapshot at named elements — robust (name match, not fragile
        # float-s equality like snapshot_locations).  This is what the GUI
        # "snapshot at elements" control feeds.
        self._snapshot_elements = set(snapshot_elements or [])
        # When True, record diagnostics at every internal sub-step bundle
        # inside long drifts and field maps — produces TraceWin-like
        # fine-resolution σ(s) curves at the cost of ~50× more records.
        self._record_substeps = record_substeps
        # Multibunch train hooks (opt-in; default None = zero-cost).
        # ``element_entry_hook(element, index, beam)`` fires immediately
        # before an element is tracked; ``element_exit_hook`` immediately
        # after its physics (before the exit-plane aperture check, so the
        # hook sees the charge that actually traversed the element).
        # Used by linac_gen.train to couple bunches through cavity state.
        self._element_entry_hook = element_entry_hook
        self._element_exit_hook = element_exit_hook
        # Multibunch M6 hybrid replay: per-element static HOM kick
        # attributes (``hom_kick_x``/``hom_kick_y``, mrad — see
        # linac_gen/train/replay.py).  Populated once per run() by a
        # lattice scan; None (every normal run — the attributes default
        # to 0.0) costs one is-None check per element in the loop.
        self._hom_kick_map = None
        # Progress / cancellation hooks.  ``progress_callback`` (if given)
        # is invoked with ``(s_mm, element_index, n_elements)`` after each
        # element so the GUI can update a progress bar using the real
        # longitudinal position.  ``should_abort`` is polled between
        # elements and, if it returns True, the tracker returns early with
        # whatever diagnostics it has collected so far.
        self._progress_callback = progress_callback
        self._should_abort = should_abort
        self.aborted = False
        # time-domain RFQ driver (set by run() when the RFQ solver resolves
        # to "time_domain"); None everywhere else, incl. direct
        # _track_element callers
        self._rfq_td = None
        # (solver, note) when the caller already resolved StepConfig.
        # rfq_solver (Simulation does, before arming the vane profile);
        # None: run() resolves it
        self.rfq_solver_resolved = None
        # ``TrackState`` carries run-time state (energy, phase shift, sync
        # mode, error cutoff) that ``LatticeCommand.apply_command`` mutates
        # at its position in the lattice.  Bind to the live beam ref so
        # ``SetReferenceEnergy`` etc. flow straight through to the tracker.
        self.track_state = TrackState(ref=self.beam.ref, beam=self.beam)
        self._warned_no_sc = False
        # Periodic phase coordinates: read once so the hot path (called
        # per element AND per SC kick) is a plain attribute test.
        self._periodic_phase = bool(getattr(self.beam, "periodic_phase",
                                            False))
        self._phase_fold_warned = False
        self._n_phase_folded = 0
        self._pending_bunch_train = False
        self._train_rate = 0.0   # MHz, of that train (_before_element)
        # Stamp the run so downstream consumers (notably the GUI display
        # fold) can tell folded results from unfolded ones instead of
        # guessing from a checkbox.
        try:
            self.recorder.periodic_phase = self._periodic_phase
            # Run current [mA]: the CONFIGURED beam current (an SC-off
            # run at 5 mA records 5.0 — the stale-banner check detects
            # config drift, not space-charge strength).  None = unknown.
            _cur = getattr(self.beam, "current", None)
            self.recorder.current_mA = (None if _cur is None
                                        else float(_cur))
        except Exception:                                   # noqa: BLE001
            pass        # custom/null recorders need not carry provenance
        if self._periodic_phase:
            self._check_periodic_phase_compatible()

    def _warn_if_sc_missing(self, where: str) -> None:
        """Warn (once per run) when a bunched beam carries current but no
        space-charge solver exists — the run omits SC physics entirely.

        Suppressed when the caller passed the explicit ``"off"``
        sentinel: intent declared, no footgun."""
        if self._warned_no_sc or self._sc_explicitly_off:
            return
        current = float(getattr(self.beam, "current", 0.0) or 0.0)
        if current <= 0:
            return
        self._warned_no_sc = True
        warnings.warn(
            f"Tracking a bunched beam carrying {current:g} mA with NO "
            f"space-charge solver ({where}) — all space-charge kicks are "
            "OMITTED. Pass space_charge=SpaceChargeConfig(...) to "
            "Simulation (or pic_solver=... to Tracker); pass "
            "space_charge=\"off\" / pic_solver=\"off\" (or set the beam "
            "current to 0) if tracking without space charge is intended.",
            NoSpaceChargeWarning, stacklevel=3)

    def _apply_train_hom_kick(self, kx: float, ky: float) -> None:
        """Consume the M6-replay ``hom_kick_x``/``hom_kick_y`` element
        attributes: one static transverse kick (mrad) to every alive
        particle at element entry — the replay image of
        ``HomManager.entry_hook``'s live kick, using the SAME guarded
        array ops so a replayed bunch stays bit-identical to the tracked
        bunch it reconstructs."""
        beam = self.beam
        alive = beam.alive_mask
        p = beam.particles
        if kx != 0.0:
            p[alive, 1] += kx
        if ky != 0.0:
            p[alive, 3] += ky

    def run(self) -> DiagnosticRecorder:
        """Track beam through entire lattice."""
        bunching.take_up(self.beam)
        its = self.beam.bunching
        if its and not (its.first_rf or its.dc_end or self.beam.continuous):
            bunching.note(self.beam, dc_end=bunching.BEFORE)
        self.beam.tracked = True
        # the networks for groups of superposed maps (surrogates.groups): those in use now are
        # this run's to its end, whatever another thread registers or removes meanwhile
        networks = contextlib.nullcontext()
        if any(getattr(e, "children", None) for e in self.lattice.elements):
            from linac_gen.surrogates import registry
            networks = registry.groups_only(()) if getattr(_MAPS_ONLY, "on", False) else registry.held()
        try:
            with networks:
                return self._run_line()
        finally:
            bunching.leave(self.beam)

    def _run_line(self) -> DiagnosticRecorder:
        if self.pic_solver is None \
                and not getattr(self.beam, "continuous", False):
            self._warn_if_sc_missing("from the start of the run")
        # the step settings this run uses (provenance: the live lattice's
        # can change before the results are written)
        self.recorder.step_config = getattr(self.lattice, "step_config", None)
        # RFQ solver (StepConfig.rfq_solver, "auto" resolved): the
        # time-domain driver validates before anything is tracked
        self._rfq_td = None
        self.beam.stats_one_period = False
        from linac_gen.elements.rfq_cell import RfqCell
        if any(isinstance(e, RfqCell) for e in self.lattice.elements):
            from linac_gen.rfq_td.chain import resolve_rfq_solver
            used, note = (self.rfq_solver_resolved
                          or resolve_rfq_solver(self.lattice, self.beam,
                                                self._element_entry_hook,
                                                self._element_exit_hook))
            if used == "time_domain":
                from linac_gen.rfq_td.chain import RfqTdDriver
                self._rfq_td = RfqTdDriver(self)
            # provenance: what tracked the RFQ, and why "auto" did not
            # pick the time-domain solver
            self.recorder.rfq_solver_used = used
            self.recorder.rfq_solver_note = note
        # Record initial state
        self.recorder.record(self.beam, self.beam.ref.s, element_name="INPUT")
        n_el = len(self.lattice.elements)

        # M6 hybrid replay: collect nonzero static HOM-kick attributes
        # (one O(n_elements) getattr scan; zero float work for normal
        # runs, whose attributes are all at the 0.0 class default).
        _hk = {}
        for _i, _el in enumerate(self.lattice.elements):
            _kx = float(getattr(_el, "hom_kick_x", 0.0) or 0.0)
            _ky = float(getattr(_el, "hom_kick_y", 0.0) or 0.0)
            if _kx != 0.0 or _ky != 0.0:
                _hk[_i] = (_kx, _ky)
        self._hom_kick_map = _hk or None

        for i, element in enumerate(self.lattice.elements):
            if self._should_abort is not None and self._should_abort():
                self.aborted = True
                return self.recorder
            if self._rfq_td is not None:
                # inside the RFQ the statistics count every particle in one
                # RF period (diagnostics.recorder.stat_particles)
                inside = self._rfq_td.owns(element)
                self.beam.stats_one_period = inside
                if inside:
                    self._rfq_td.note_entry(
                        element, getattr(self.beam, "continuous", False))
            s_entry, done = self.beam.ref.s, self.beam.bunching
            self._before_element(element, i, self._element_entry_hook)
            changed = done is not None and self.beam.bunching.rf[:2] != done.rf[:2]
            if self._hom_kick_map is not None:
                _kk = self._hom_kick_map.get(i)
                if _kk is not None:
                    self._apply_train_hom_kick(*_kk)
            try:
                self._track_element(element)
            except Exception as exc:
                from linac_gen.rfq_td.tracker import Aborted
                if isinstance(exc, Aborted):
                    # stopped in the time loop: the beam is still the one
                    # in front of the RFQ
                    self.beam.stats_one_period = False
                    self.aborted = True
                    return self.recorder
                raise
            if self.beam.bunching is not None:
                train = {}
                if self._pending_bunch_train:         # (see below; a run that the hook breaks off has it already)
                    train["train_rate"] = self._rate_of_the_train()
                    if self.beam.bunch_train:
                        self.beam.bunch_train_frequency = train["train_rate"]
                bunching.note(self.beam, self.beam.ref.s - s_entry, **train)
                if changed:
                    bunching.remember(self.beam)
            if self._element_exit_hook is not None:
                self._call_hook(self._element_exit_hook, element, i)
            if self._pending_bunch_train:
                # The bunching element has now run, so ``ref.frequency``
                # holds ITS clock — that, not the beam-config frequency,
                # is the rate at which bunches are produced.  Pinning it
                # here is what makes the fold period right for a beam
                # created at one frequency and bunched at another (a
                # 162.5 MHz config bunched by a 325 MHz gap would
                # otherwise fold with a 720° period and leave every
                # satellite in place, silently).  Where that is not the
                # rate (a harmonic buncher, a cavity that is switched off)
                # ``first_rf_step`` has said it.  ``bunch_frequency``, of
                # the space-charge Q = I/f, was set in front of the element
                # (``_before_element``); it differs where it was set by hand.
                self._pending_bunch_train = False
                self.beam.bunch_train = True
                self.beam.bunch_train_frequency = self._rate_of_the_train()
                bunching.note(self.beam)
            self._check_aperture(element)
            s = self.beam.ref.s
            if self._progress_callback is not None:
                try:
                    self._progress_callback(s, i + 1, n_el)
                except Exception:
                    # Progress hook failures must never break the run.
                    pass
            # When _record_substeps is on, drifts / field maps already
            # recorded their end state (a time-domain RFQ cell too: its
            # replay records its sub-step planes, the last at the exit);
            # avoid logging a duplicate row.
            substep_already_recorded = (
                self._record_substeps
                and isinstance(element, (TransferMapElement, FieldMapElement))
                and getattr(element, "length", 0.0) > 0
            )
            if not substep_already_recorded:
                self.recorder.record(self.beam, s, element_name=element.name)
            # Row index of this element's exit — with substeps the last
            # row came from the element's own interior recording.
            self.recorder.element_exit_idx.append(len(self.recorder.s) - 1)
            # Snapshot triggers: Marker(snapshot=True), snapshot_locations
            # (by s), snapshot_elements (by name), snapshot_every_n
            should_snap = (
                (hasattr(element, 'snapshot') and element.snapshot)
                or s in self._snapshot_locations
                or element.name in self._snapshot_elements
                or (self._snapshot_every_n and (i + 1) % self._snapshot_every_n == 0)
            )
            if should_snap:
                self.recorder.save_snapshot(self.beam, s)

        return self.recorder

    def _call_hook(self, hook, element, i) -> None:
        before = bunching.look(self.beam)
        hook(element, i, self.beam)
        bunching.look_again(self.beam, before)

    def _rate_of_the_train(self) -> float:
        """The rate [MHz] of the train that begins behind this element; an
        LLRF offset of the cavity counts for it too."""
        ref, rate = self.beam.ref, self._train_rate
        clock = ref._clock or ref.frequency
        return float(ref.frequency if rate in (0.0, clock) else rate * (ref.frequency / clock))

    def _before_element(self, element, i=0, hook=None) -> None:
        """In front of ``element``: at the first bunching element the
        continuous-beam treatment ends; the entry ``hook``, if there is one, for
        element ``i``; and a beam that no RF has bunched yet goes through what
        :func:`first_rf_step` says, for the element, the clock and the
        particles as the hook leaves them.  A bunch passes unchanged; one that a
        script has flagged continuous has its neighbours one of its bunches
        away.  :meth:`run` calls this in front of every element; so must a walk
        that calls :meth:`_track_element` itself."""
        beam = self.beam
        continuous = getattr(beam, "continuous", False)
        # DC → bunched transition: the first RF bunching element seen
        # by a continuous beam flips the flag.  From this element on,
        # SC dispatches to the normal PIC path and longitudinal
        # dynamics are honoured.  The uniform-phase particles already
        # carry the right longitudinal coordinates for the cavity to
        # bunch them physically — no coordinate remapping needed.
        if getattr(self.beam, "continuous", False) \
                and _is_rf_bunching_element(element):
            self.beam.continuous = False
            # This beam was injected DC and has just been bunched:
            # from here on it is ONE PERIOD OF A BUNCH TRAIN.  Only
            # such a beam may use periodic phase coordinates — a
            # beam born bunched never gets the marker, so it can
            # never be folded.  The stricter predicate excludes
            # STATIC electric elements (einzel lens, DC extraction
            # column), which satisfy the looser flip test above but
            # cannot bunch anything.
            if _is_time_varying_rf_buncher(element):
                # Defer by one element: the bunch repetition rate is
                # the RF clock of the element doing the bunching,
                # which for an RFGap/FieldMap is only installed on
                # ``ref`` once that element has been tracked.
                self._pending_bunch_train = True
            if self.pic_solver is None:
                # The built-in continuous-beam 2-D analytic kick no
                # longer applies past this point — without a solver
                # the rest of the line runs with no SC at all.
                self._warn_if_sc_missing(
                    f"after the DC-to-bunched transition at "
                    f"'{getattr(element, 'name', element)}'")
        if hook is not None:
            if continuous and not beam.continuous \
                    and beam.bunching is not None:
                # what the hook sees, and may keep: a bunch, or a beam that
                # no RF has bunched yet
                bunching.note(beam, **({} if beam.bunching.first_rf else dict(
                    unbunched=beam.unbunched or float(
                        beam.ref._clock or beam.ref.frequency))))
                bunching.remember(beam)
            self._call_hook(hook, element, i)
        if getattr(beam, "_by_flag", 0.0) and _is_rf_bunching_element(element) \
                and not _bunches_nothing(element):
            beam._by_flag = 0.0      # RF bunches what a script tracks as a bunch
        done = getattr(beam, "bunching", None)
        if done is not None and done.by_looks \
                and _is_rf_bunching_element(element) \
                and not _bunches_nothing(element):
            # flagged continuous, but its particles do not look like it
            done = bunching.at_first_rf(beam, first_rf_step(
                element, self.lattice, beam.ref, 0.0, True,
                beam.stated_rate).rate)
        if done is not None and done.first_rf is not None:
            self._train_rate = (bunching.number(beam.bunch_frequency)
                                if continuous and not beam.stated_rate else 0.0)
        elif continuous or done is not None:
            step = first_rf_step(element, self.lattice, beam.ref,
                                 getattr(beam, "unbunched", 0.0),
                                 getattr(beam, "continuous", False),
                                 beam.stated_rate)
            noted = dict(unbunched=step.unbunched, piece=float(
                step.unbunched or step.rate or beam.unbunched
                or beam.ref._clock or beam.ref.frequency))
            if step.is_rf:
                noted["first_rf"] = 0.0, getattr(element, "name", "")
                noted["came_as"] = float(beam.unbunched or beam.ref._clock or beam.ref.frequency)
            if continuous and not beam.continuous:
                noted["dc_end"] = 0.0, getattr(element, "name", "")
            if _is_rf_bunching_element(element):
                # (a train already, from an earlier run or a walk back to
                # here: one of these bunches or pieces from now on, see below)
                self._pending_bunch_train |= bool(beam.bunch_train)
            if step.cut != 1.0:
                beam.particles[beam.alive_mask, 4] *= step.cut
                noted["told"] = bool(done and done.told)     # (they are the same ones)
            if step.rate:
                if beam.bunch_train and not beam.stated_rate \
                        and step.rate != beam.bunch_frequency:
                    beam.bunch_train_frequency = step.rate
                beam.follow_clock(step.rate)
            self._train_rate = step.rate
            bunching.note(beam, **noted)
        bunching.tell(beam, self.pic_solver)

    def _track_element(self, element) -> None:
        # LatticeCommand mutations happen *before* any optics change.
        # The PassiveElement branch below is a separate no-op call to
        # ``element.apply(beam)`` (also harmless), but ``apply_command``
        # is what touches ``track_state``.
        if isinstance(element, LatticeCommand):
            element.apply_command(self.track_state)
            # Fall through to PassiveElement dispatch (which is a no-op)
            # so the existing element-end recording logic still fires.

        # Stamp the element's entrance s so the aperture-profile check
        # inside ``_check_aperture`` can compute a particle's z-offset
        # inside this element without walking the whole lattice.
        element._s_entry = self.beam.ref.s
        # Alignment offsets only apply to elements that support misalignment
        # (quads, solenoids, RF cavities).  Passive elements like Aperture
        # reuse the attribute names ``dx`` / ``dy`` for their own geometry
        # (half-widths / radii; a finger's centre and width) — we must NOT
        # treat those as beam shifts.
        # Multipole handles its OWN dx/dy/tilt inside apply_kick (the
        # manual's contract: kick evaluated at (x−dx, y−dy) in the tilted
        # frame) — wrapping it here DOUBLE-applied both offset and tilt
        # (a 1 mm offset kicked like 2 mm; a 45° skew tracked as 90°).
        # The envelope solver has always excluded it for this reason.
        from linac_gen.elements.multipole import Multipole
        if (isinstance(element, (PassiveElement, Multipole))
                or getattr(element, "self_aligned", False)):
            # (a curved field-map cluster moves its own maps)
            dx = dy = 0.0
            tilt_deg = 0.0
        else:
            dx = getattr(element, 'dx', 0.0)
            dy = getattr(element, 'dy', 0.0)
            tilt_deg = getattr(element, 'tilt_deg', 0.0)
        alive = self.beam.alive_mask
        # Pre-element transform: translate to element-centred frame, then
        # rotate by -tilt_deg around z so the element body operates in its
        # own (rotated) frame.  Rotates both positions (x, y) and angles
        # (x', y').  Tracker convention: particles[:,0]=x, [:,1]=x', etc.
        if dx or dy:
            self.beam.particles[alive, 0] -= dx
            self.beam.particles[alive, 2] -= dy
        if tilt_deg:
            import math as _math
            theta = _math.radians(tilt_deg)
            c, s = _math.cos(theta), _math.sin(theta)
            x = self.beam.particles[alive, 0].copy()
            y = self.beam.particles[alive, 2].copy()
            xp = self.beam.particles[alive, 1].copy()
            yp = self.beam.particles[alive, 3].copy()
            self.beam.particles[alive, 0] = c * x + s * y
            self.beam.particles[alive, 2] = -s * x + c * y
            self.beam.particles[alive, 1] = c * xp + s * yp
            self.beam.particles[alive, 3] = -s * xp + c * yp

        if self._rfq_td is not None and self._rfq_td.owns(element):
            # time-domain RFQ: the chain was tracked as a whole at its first
            # cell; this loads the element's exit state (linac_gen.rfq_td)
            self._rfq_td.track(element)
        elif isinstance(element, TransferMapElement):
            from linac_gen.elements.drift import Drift
            from linac_gen.elements.matrix_element import MatrixElement
            if isinstance(element, Drift):
                self._track_drift(element)
            elif isinstance(element, MatrixElement):
                self._track_matrix(element)
            else:
                self._track_transfer_map(element)
        elif isinstance(element, ThinKickElement):
            element.apply_kick(self.beam)
        elif isinstance(element, FieldMapElement):
            self._track_field_map(element)
        elif isinstance(element, PassiveElement):
            element.apply(self.beam)
            # Update SC compensation factor if this is a SpaceChargeComp element
            if hasattr(element, 'factor'):
                self._sc_factor = 1.0 - element.factor
            elif isinstance(element, ScGridDirective):
                # HELIX_SC_GRID card: retarget the 3-D bunched PIC grid
                # extent from here on (e.g. linac at the default, BTL at
                # 20 sigma in one combined deck).
                self._sc_grid_card(element)

        # Post-element transform: inverse rotation, then restore offset.
        if tilt_deg:
            import math as _math
            theta = _math.radians(tilt_deg)
            c, s = _math.cos(theta), _math.sin(theta)
            alive = self.beam.alive_mask
            x = self.beam.particles[alive, 0].copy()
            y = self.beam.particles[alive, 2].copy()
            xp = self.beam.particles[alive, 1].copy()
            yp = self.beam.particles[alive, 3].copy()
            self.beam.particles[alive, 0] = c * x - s * y
            self.beam.particles[alive, 2] = s * x + c * y
            self.beam.particles[alive, 1] = c * xp - s * yp
            self.beam.particles[alive, 3] = s * xp + c * yp
            # A rolled BEND exits off the design exit (R(−ψ) is exact
            # only for straight elements): add the geometric exit offset.
            roll = getattr(element, "roll_exit_offset", None)
            o_roll = (roll(self.beam.ref,
                           exit_edge=_exit_edge_after(self.lattice, element))
                      if roll is not None else None)
            if o_roll is not None:
                self.beam.particles[alive, :6] += o_roll
        if dx or dy:
            alive = self.beam.alive_mask
            self.beam.particles[alive, 0] += dx
            self.beam.particles[alive, 2] += dy
        # Reporting hook: every recorded row, snapshot, .dst export and
        # aperture-loss coordinate downstream of here sees folded
        # phases, and SC-off runs are covered (they never reach the
        # kick hook below).
        self._fold_phase()

    # ------------------------------------------------------------------
    def _sc_grid_card(self, element) -> None:
        """A ``HELIX_SC_GRID`` card: give its extent to the 3-D PIC solver,
        or ignore it when the space-charge config says so (``grid_card``).
        Every card reached is recorded in ``recorder.sc_grid_cards`` (a
        tuple, so per-step series handling never touches it) for the
        results provenance; one warning per run unless all were applied."""
        from linac_gen.pic.methods import card_policy, effective_method
        pic = self.pic_solver
        cfg = getattr(pic, "config", None)
        extent = float(element.extent_sigma)
        if pic is None:
            action = "inert: no 3-D bunched PIC solver"
        elif card_policy(cfg) == "ignore":
            action = "ignored"
        elif hasattr(pic, "set_grid_extent"):
            pic.set_grid_extent(extent)
            action = "applied"
        else:
            action = "inert: solver has no grid-extent setting"
        self.recorder.sc_grid_cards = tuple(
            getattr(self.recorder, "sc_grid_cards", ())) + (
            {"element": str(element.name), "s_mm": float(self.beam.ref.s),
             "extent_sigma": extent, "action": action},)
        if action == "applied" or getattr(self, "_warned_sc_grid", False):
            return
        self._warned_sc_grid = True
        where = f"HELIX_SC_GRID {extent:g} at '{element.name}'"
        if action == "ignored":
            if getattr(cfg, "grid_card", None) == "ignore":
                why = "the space-charge configuration sets grid_card='ignore'."
            else:
                why = (f"the space-charge method '{effective_method(cfg)}' "
                       "resizes its grid to the beam at every kick, so a "
                       "wider extent would only make the cells coarser.")
            msg = f"{where} is ignored, as are any later ones: {why}"
            if hasattr(pic, "set_grid_extent"):
                msg += "  Set grid_card='apply' to honour the cards."
        elif pic is None:
            msg = (f"{where} has NO effect: no 3-D bunched PIC solver is "
                   "active in this run (the card does not apply to "
                   "DC/continuous SC models or envelope runs).")
        else:
            msg = (f"{where} has NO effect: the active space-charge solver "
                   f"({type(pic).__name__}) takes its grid extent from its "
                   "configuration only.")
        warnings.warn(msg, stacklevel=3)

    # ------------------------------------------------------------------
    # Periodic phase coordinates (opt-in; see BeamConfig.periodic_phase)
    # ------------------------------------------------------------------
    def _fold_phase(self) -> None:
        """Fold Δφ into ONE BUNCH SPACING about the synchronous particle.

        No-op unless the run opted in AND the beam is genuinely a bunch
        train (DC-injected then bunched).  The period is the bunch
        spacing expressed in LOCAL RF degrees,

            P = 360 · f_local / f_bunch,

        so it is 360° at the RFQ's own frequency and 720° after a
        162.5 → 325 MHz jump.  ``f_bunch`` is
        ``Beam.bunch_train_frequency`` — the clock of the element that
        actually bunched the beam, pinned at the transition — and NOT
        ``bunch_frequency``, which comes from the beam config and only
        coincides when the config frequency equals the buncher's.
        Because the FREQ rescale multiplies Δφ and P by the same ratio,
        the fold and the rescale commute exactly; P is therefore
        recomputed from the LIVE ``ref.frequency`` every time and never
        cached.

        Physics: the RF kicks depend on Δφ only through cos/sin, whose
        period is 360° in LOCAL degrees, and the fold shifts by
        360·round(ratio) — so the force a folded particle then feels is
        exactly unchanged, always.  What the integer test protects is
        MEANING: the shift only lands the particle on a real
        neighbouring bunch when the local frequency is a whole multiple
        of the bunch rate.  Harmonic linacs qualify; a sub-harmonic
        buncher does not, and is skipped with a single warning.

        The one case where the force does go wrong is a fold that a
        LATER frequency change rescales by a non-integer factor, at
        which point it is no longer a whole RF period.  That is not
        recoverable, so it raises rather than warns.

        Only particles that actually left the bucket are touched: the
        blanket ``(φ+P/2) % P − P/2`` is not exactly the identity in
        floating point and drifts ~1e-13 per application, which over a
        2872-element line accumulated to 8e-11 deg on a beam that
        should not have moved at all.
        """
        beam = self.beam
        if not self._periodic_phase or not getattr(beam, "bunch_train",
                                                   False):
            return
        f_local = float(beam.ref.frequency)
        # The BUNCH REPETITION RATE — the clock of the element that
        # actually bunched this beam, captured at the transition.  NOT
        # ``bunch_frequency``, which comes from the beam config and is
        # only the same number when the config frequency happens to
        # match the buncher's.
        f_bunch = float(getattr(beam, "bunch_train_frequency", 0.0) or 0.0)
        # np.isfinite, not just > 0: a NaN frequency passes ``<= 0`` and
        # would then blow up inside round() with an opaque
        # "cannot convert float NaN to integer".
        if not (np.isfinite(f_local) and np.isfinite(f_bunch)
                and f_local > 0.0 and f_bunch > 0.0):
            return
        ratio = f_local / f_bunch
        # Tolerance 1e-3, NOT machine epsilon.  The fold period is
        # 360·round(ratio) — a whole number of LOCAL RF degrees — so the
        # RF force it produces is exactly unchanged whatever the
        # residual: cos has period 360° in local degrees, full stop.
        # What the residual costs is placement: the particle lands
        # 360·|ratio − round(ratio)| degrees off the neighbouring
        # bunch's true centre, i.e. ≤ 0.36° here, against a bunch that
        # is several degrees wide.  Machine-epsilon strictness instead
        # made the feature hostage to cavity detuning — an error study
        # perturbing a cavity by a few kHz (Δratio ~ 6e-5) would have
        # tripped it — while a genuine sub-harmonic sits 0.5 away and
        # is still caught with three orders of magnitude to spare.
        if abs(ratio - round(ratio)) > 1e-3 or round(ratio) < 1:
            # Skipping is only safe while NOTHING has been folded yet.
            # Once folds are baked in, every downstream RF element
            # rescales them by f_new/f_old, and a non-integer ratio
            # means those already-applied 360° shifts are no longer
            # whole RF periods — the beam is silently corrupted by up
            # to the full crest-to-trough cavity voltage.  There is no
            # way to undo them, so fail loudly instead of continuing.
            if self._n_phase_folded:
                raise ValueError(
                    f"periodic_phase: the RF clock moved to "
                    f"{f_local:g} MHz, which is not an integer multiple "
                    f"of the {f_bunch:g} MHz bunch repetition rate "
                    f"(ratio {ratio:.6f}), AFTER "
                    f"{self._n_phase_folded} phase folds had already "
                    "been applied.  Those folds are rescaled by every "
                    "downstream RF element and are no longer whole RF "
                    "periods, so the run is not recoverable.  Re-run "
                    "with periodic_phase=False, or with a lattice whose "
                    "frequencies are all harmonics of the buncher.")
            if not self._phase_fold_warned:
                self._phase_fold_warned = True
                warnings.warn(
                    f"periodic_phase: local RF frequency {f_local:g} MHz "
                    f"is not an integer multiple of the bunch repetition "
                    f"rate {f_bunch:g} MHz (ratio {ratio:.4f}) — one "
                    "bunch spacing is not a whole number of local RF "
                    "degrees here, so a fold would move a particle to a "
                    "phase where no bunch exists.  Skipped.",
                    PeriodicPhaseWarning, stacklevel=2)
            return
        period = 360.0 * round(ratio)
        half = 0.5 * period
        phi = beam.particles[:, 4]
        need = beam.alive_mask & (np.abs(phi) > half)
        n = int(np.count_nonzero(need))
        if not n:
            return
        beam.particles[need, 4] = (phi[need] + half) % period - half
        # Running tally of bucket crossings — the honest measure of how
        # much of the run this feature actually changed.  Read it off the
        # tracker after a run; it is 0 whenever the fold never fired.
        self._n_phase_folded += n

    def _check_periodic_phase_compatible(self) -> None:
        """Refuse the combinations where folding is provably wrong.

        CSR is the one longitudinal model in HELIX that is NOT
        360°-periodic: ``csr.py`` converts Δφ to metres, then derives
        the histogram range, bin width and smoothing scale from
        ``z.min()``/``z.max()`` of the whole ensemble.  Folding
        therefore changes the wake felt by particles it never touched
        (measured: 5 % of σ_W on the unfolded core), and it teleports a
        head particle to the tail, flipping the sign of its wake.
        There is no cheap fix — a train's CSR needs the real
        multi-bunch geometry — so the two features are declared
        mutually exclusive rather than silently combined.
        """
        cfg = getattr(self.pic_solver, "config", None)
        if cfg is not None and getattr(cfg, "csr_enabled", False):
            raise ValueError(
                "periodic_phase and csr_enabled cannot be used together: "
                "the CSR wake is computed from the ensemble's absolute "
                "longitudinal extent (z from Δφ, then a histogram over "
                "z.min()..z.max()), so it is not periodic in the bunch "
                "spacing and the fold changes the force on particles it "
                "never moved.  Disable one of the two.")
        # A hand-supplied 6×6 (Elegant EMATRIX) applies column 4
        # LINEARLY: any M[i,4] != 0 for i != 4 turns a fold into a
        # deterministic shift of M[i,4]·P in coordinate i.  Every
        # HELIX-generated matrix has column 4 = [0,0,0,0,1,0], so this
        # only ever fires on an imported one.
        try:
            from linac_gen.elements.matrix_element import MatrixElement
        except Exception:                                   # noqa: BLE001
            return
        bad = []
        for el in getattr(self.lattice, "elements", ()):
            if not isinstance(el, MatrixElement):
                continue
            m = getattr(el, "matrix", None)
            if m is None:
                continue
            m = np.asarray(m)
            if m.shape != (6, 6):
                continue
            col = np.delete(m[:, 4], 4)
            if np.any(np.abs(col) > 0):
                bad.append(getattr(el, "name", "?"))
        if bad:
            raise ValueError(
                f"periodic_phase cannot be used with a MATRIX element "
                f"whose column 4 couples Δφ into another coordinate "
                f"({', '.join(bad[:5])}): that coupling is linear in "
                "Δφ, not 360°-periodic, so folding a particle by one "
                "bunch spacing P shifts its output by M[i,4]·P.  Use "
                "periodic_phase=False for this lattice.")

    def _record_substep(self, element) -> None:
        """Record one substep row, folded first.

        Without the fold a substep-resolved σ_φ(s) of a flagged run
        would still spike wherever a particle is transiently outside
        its bucket mid-element — precisely the artefact the flag exists
        to remove.  The whole-element hook cannot cover this because it
        runs after the element finishes.  A no-op when the flag is off.
        """
        self._fold_phase()
        self.recorder.record(self.beam, self.beam.ref.s,
                             element_name=element.name)

    def _apply_sc_kick(self, ds_mm: float) -> None:
        """Dispatch to the correct SC kick based on beam type.

        - Continuous (DC) beam → 2-D analytic line-charge kick.
        - Bunched beam → 3-D PIC kick via ``self.pic_solver`` if one was
          configured, else no kick.
        """
        # Correctness hook: fold BEFORE the guards below, so the solver
        # can never see an unwrapped train — this is the single choke
        # point through which all five SC call sites pass (including the
        # torch PIC solver, which bypasses pic.coordinates).
        self._fold_phase()
        if ds_mm <= 0 or self._sc_factor <= 0:
            return
        if self._sc_explicitly_off:
            # "off" means OFF for every beam type — the DC branch used
            # to ignore the sentinel and apply the 2-D kick anyway.
            return
        if getattr(self.beam, "continuous", False):
            cfg = getattr(self.pic_solver, "config", None)
            kind = getattr(cfg, "dc_kernel", "uniform") if cfg else "uniform"
            if kind == "gaussian":
                from linac_gen.pic.pic_solver import kick_continuous_2d_gauss
                kick_continuous_2d_gauss(self.beam, ds_mm * self._sc_factor)
            elif kind == "pic2d":
                from linac_gen.pic.pic_solver import kick_continuous_2d_pic
                nx = int(getattr(cfg, "nx", 128))
                ny = int(getattr(cfg, "ny", 128))
                ext = float(getattr(cfg, "grid_extent", 6.0))
                kick_continuous_2d_pic(self.beam, ds_mm * self._sc_factor,
                                       nx=nx, ny=ny, grid_extent=ext)
            else:
                from linac_gen.pic.pic_solver import kick_continuous_2d
                kick_continuous_2d(self.beam, ds_mm * self._sc_factor)
        elif self.pic_solver:
            self.pic_solver.kick(self.beam, ds_mm * self._sc_factor)

    def _track_matrix(self, element) -> None:
        """Apply a MatrixElement's explicit map ONCE.

        A general 6x6 cannot be decomposed into the 2-sub-step grid
        ``_track_transfer_map`` uses, so the matrix is applied whole and
        any space-charge kick is taken over the element length afterward
        (a no-op for the common thin, length-0 case).
        """
        ds = element.length
        element.track(self.beam, ds=ds)
        if ds:
            self._apply_sc_kick(ds)
        self._check_aperture(element)
        if self._record_substeps and ds > 0:
            # (with sub-steps the element loop leaves an extended transfer
            # map's exit row to the element)
            self._record_substep(element)

    def _track_transfer_map(self, element) -> None:
        """Split-operator on a 2-sub-step grid (TraceWin "2 steps" convention)."""
        n = 2
        ds = element.length / n
        for _ in range(n):
            element.track(self.beam, ds=ds / 2)
            self._apply_sc_kick(ds)
            self._apply_csr_kick(element, ds)
            element.track(self.beam, ds=ds / 2)
            self._check_aperture(element)
            if self._record_substeps:
                self._record_substep(element)

    def _apply_csr_kick(self, element, ds_mm: float) -> None:
        """Apply a 1-D steady-state CSR energy kick — Dipole elements only.

        No-op unless a CsrKicker was configured (``csr_enabled``) and the
        element being tracked is a :class:`Dipole`.  CSR in straight
        elements (drifts, quads) is zero by construction, so the
        isinstance gate is the physics, not just an optimisation.
        """
        if self._csr_kicker is None:
            return
        from linac_gen.elements.dipole import Dipole
        if isinstance(element, Dipole):
            self._csr_kicker.apply(self.beam, element, ds_mm)

    def _track_field_map(self, element) -> None:
        """Field-map: integration sub-steps per PARTRAN_STEP.step1, SC per step2.

        Uses Strang-split bundles: for each group of ``sc_every`` RK4 sub-steps
        we do RK4(ds·sc_every/2) → SC(ds·sc_every) → RK4(ds·sc_every/2) so the
        SC kick is placed at the midpoint of the bundle (symmetric 2nd order).

        Per-element ``ki``: TraceWin's manual defines Ki as the normalisation
        factor for an external ``FileName.scc`` Z-vs-Scc table.  When ``Ki>0``
        and a ``.scc`` file is present, the reader loads it onto
        ``field_data.scc_profile`` (and ``scc_scale = Ki``); the per-bundle
        loop below interpolates ``Scc(z_local)`` and overrides the running
        ``_sc_factor`` for that kick to ``max(0, 1 − Ki·Scc(z_local))``.
        When no .scc file is present, Ki is a no-op and the global
        ``SPACE_CHARGE_COMP`` marker controls compensation as usual.
        """
        # M7 hook: if MP-engagement is on AND a surrogate is registered
        # for this element, route the per-substep `track_rk4` calls
        # through the surrogate: a safe delegate to the wrapped element
        # by default (bit-identical), or the linear-matrix fast path
        # when the registry fast-path flag is also on (no hybrid
        # RK4-residual mode exists; see SurrogateFieldMap.track_rk4).
        # Per-element decisions (length, n_steps, isinstance
        # type checks, .scc/.field_data attributes) still come from
        # the original lattice element -- only the per-substep tracking
        # call is swapped, mirroring the envelope hook's pattern.
        # If the surrogate's ref input is OOD it transparently falls
        # back to the wrapped element inside its own track_rk4.
        from linac_gen.surrogates import registry as _surr_reg
        _surr = (_surr_reg.get_for_element(element)
                 if _surr_reg.is_mp_enabled() else None)
        effective_element = _surr if _surr is not None else element

        # Reset per-run integrator state before this pass.  Beyond the
        # sub-step cursor (without which a re-used cavity samples past the
        # end of its map and silently becomes a drift), the SET_SYNC_PHASE
        # calibration cache (`_sync_offset_deg`) is tuned to the reference
        # β at cavity entry of the *previous* run; if the previous run was
        # the envelope solver and the present run is multi-particle, the
        # MP pass would inherit env's calibration and mis-phase the cavity.
        effective_element.reset_run_state()
        # A curved cluster (SUPERPOSE_MAP_OUT) traces its reference for the
        # entering energy first: its length is that path's length.
        _prep = getattr(element, "prepare_reference", None)
        if _prep is not None:
            _prep(self.beam.ref)
        # Canonical cadence — shared with EnvelopeSolver and the
        # backtracker so all modes slice field maps identically (rules
        # and rationale live on field_map_step_counts).
        n_int, n_sc, ds, sc_every, n_bundles = field_map_step_counts(
            self.lattice, element)
        # The record of what pushes this beam, per field-map element of the lattice it is
        # tracked through, each element's latest traversal: the calls surrogate weights made
        # (SurrogateFieldMap._record_push; none in a traversal no weights stand for,
        # base.native_push_record), its step schedule, the reference at the element's entrance
        # and the settings its push depends on (SurrogateFieldMap._record_call).  The
        # backtracker undoes each push as it was made, and trusts the record only while its
        # walk has those three the same: an edit that changes none of them (a marker added, a
        # BPM deleted) leaves it valid; after any other, the backtracker undoes the element as
        # the weights would push it with the current settings, with a caveat unless the native
        # element pushes it both in the record and with them.  Another lattice starts it over.
        beam = self.beam
        if beam.__dict__.get("surrogate_pushes_lattice") != id(self.lattice):
            beam.surrogate_pushes = {}
            beam.surrogate_pushes_lattice = id(self.lattice)
        if effective_element is element:
            from linac_gen.surrogates.base import native_push_record
            pushed = native_push_record(element, beam.ref, 2 * n_int, ds / 2)
        else:
            pushed = effective_element._push_record
        beam.surrogate_pushes[id(element)] = (element.name, pushed)
        # Per-slice diagnostic recording inside field maps.  When
        # ``record_substeps`` is on the tracker records at every
        # integration sub-step (every ``ds``), so 1-D / 3-D solenoids
        # refined to 5000 steps/m contribute ~2000 data points per
        # element instead of the ~20-per-bundle the old implementation
        # produced.  That matches the user's "every field-map point"
        # resolution and gives smooth σ(s) curves inside solenoids.
        # Per-element ``.scc`` table: when present, overrides the global
        # SPACE_CHARGE_COMP factor inside this field map.  Manual: the
        # local space-charge compensation is ``Ki × scc(z_local)`` and
        # the active SC fraction is ``1 - Ki × scc(z_local)``.
        fd = getattr(field_map_behind(element), "field_data", None)
        scc_prof = getattr(fd, "scc_profile", None) if fd is not None else None
        scc_scale = getattr(fd, "scc_scale", 0.0) if fd is not None else 0.0
        scc_mode = getattr(fd, "scc_mode", 0) if fd is not None else 0
        scc_active = (scc_prof is not None and scc_scale != 0.0
                      and scc_mode == 0)
        # An aperture map (.ouv, Ka=1) is checked after EVERY integration
        # call: the PXIE solenoids' narrowest rings are a few mm long, and
        # a check once per space-charge bundle (20 mm there) let particles
        # through them that TraceWin stops.  Without a map, the scalar
        # aperture keeps its once-per-bundle check.
        fine_aperture = (fd is not None and getattr(
            fd, "pipe_radius_profile", None) is not None)

        # SHIFT_IN_FIELD_MAP interior diagnostics (SUPERPOSE containers):
        # record one row per marker at the first sub-step boundary ≥ dz,
        # attributed to the MARKER's name (accuracy = the walk's per-call
        # ds).  The boundary is found by its number (marker_half_step),
        # not by the added-up position.  Zero overhead when no markers exist.
        _interior = sorted(getattr(element, "interior_markers", []) or [],
                           key=lambda t: t[0])
        if _interior:
            _mk_s_entry = getattr(element, "_s_entry", self.beam.ref.s)
            _mk_at = [marker_half_step(dz_mk, ds, 2 * n_int)
                      for dz_mk, _mk in _interior]
            _mk_state = {"i": 0, "half": 0}

            def _record_marker_crossings(done: int = 1):
                _mk_state["half"] += done
                while (_mk_state["i"] < len(_interior)
                       and _mk_at[_mk_state["i"]] is not None
                       and _mk_at[_mk_state["i"]] <= _mk_state["half"]):
                    dz_mk, mk = _interior[_mk_state["i"]]
                    self.recorder.record(self.beam, _mk_s_entry + dz_mk,
                                         element_name=mk.name)
                    _mk_state["i"] += 1
        else:
            def _record_marker_crossings(done: int = 1):
                return None

        # A diagnostic at the entrance itself: its row now, before the first
        # step and before a network's walk is made -- either switches the
        # clock where the group's RF has another frequency than the beam
        # comes with, and this row shows the beam that arrives.  (A walk
        # writes the rows from the first half step on.)
        _record_marker_crossings(0)

        # A network in use for this group of superposed maps (surrogates.groups) moves the
        # beam through each half of a bundle in one slice instead of its track_rk4 calls;
        # the pipe profile and the interior diagnostics inside a slice are the walk's.
        walk = None
        _network = _surr_reg.group_for(element)
        if _network is not None:
            from linac_gen.surrogates import groups as _groups
            walk = _groups.start(
                _network, element, beam, field_map_bundle_sizes(n_int, sc_every, n_bundles), ds,
                pipe=fd.pipe_radius_profile if fine_aperture else None,
                markers=_interior, record=self.recorder.record)
            if isinstance(walk, dict):           # it goes through its field maps: why
                self._note_group_network(walk)
                walk = None
            else:
                pushed["network"] = _network.folder or _network.name
        elif getattr(element, "children", None) and _surr_reg.networks_in_use():
            self._note_group_network({"element": element.name, "used": False, "network": "",
                                      "why": "no network is in use for it"})

        for b, k_steps in enumerate(field_map_bundle_sizes(n_int, sc_every, n_bundles)):
            # A bundle is 2·k_steps half-steps of ds/2 with the SC kick
            # between its two halves (k_steps = sc_every, or the leftover
            # steps in the short last bundle).  Sub-step rows go after every
            # SECOND half-step, counted through the kick, so they fall every
            # full ds over the whole bundle (k_steps rows, the last at the
            # bundle exit); a row in the first half shows the beam before
            # this bundle's kick, as the split step has it there.
            n_half = 0
            calls = range(k_steps)
            if walk is not None:
                calls = ()
                walk.half(2 * b)
            for k in calls:
                effective_element.track_rk4(self.beam, ds / 2)
                if fine_aperture:
                    self._check_aperture(element)
                _record_marker_crossings()
                n_half += 1
                if self._record_substeps and n_half % 2 == 0:
                    self._record_substep(element)
            if scc_active:
                z_local_mm = ((b + 0.5) * sc_every * ds if k_steps == sc_every
                              else (b * sc_every + 0.5 * k_steps) * ds)
                scc_z = float(np.interp(
                    z_local_mm, scc_prof[:, 0], scc_prof[:, 1]))
                local_factor = max(0.0, 1.0 - scc_scale * scc_z)
                saved = self._sc_factor
                self._sc_factor = local_factor
                self._apply_sc_kick(k_steps * ds)
                self._sc_factor = saved
            else:
                self._apply_sc_kick(k_steps * ds)
            if walk is not None:
                walk.half(2 * b + 1)
                if self._record_substeps:        # (one row per bundle, at its exit)
                    self._record_substep(element)
            for k in calls:
                effective_element.track_rk4(self.beam, ds / 2)
                if fine_aperture:
                    self._check_aperture(element)
                _record_marker_crossings()
                n_half += 1
                if self._record_substeps and n_half % 2 == 0:
                    self._record_substep(element)
            if not fine_aperture:
                self._check_aperture(element)
        if walk is not None:
            self._note_group_network(walk.report())

    def _note_group_network(self, note: dict) -> None:
        """What a network did for a group of superposed maps, or why the group went through
        its field maps, for the results (``recorder.group_networks``)."""
        self.recorder.group_networks = (*getattr(self.recorder, "group_networks", ()), note)

    def _space_charge_active(self) -> bool:
        """True when ``_apply_sc_kick`` would actually kick — the same gates it
        applies (explicit off, full compensation, zero current, DC kernels need
        no solver, bunched beams need a PIC solver)."""
        if self._sc_explicitly_off or self._sc_factor <= 0:
            return False
        if float(getattr(self.beam, "current", 0.0) or 0.0) == 0.0:
            return False
        if getattr(self.beam, "continuous", False):
            return True
        return self.pic_solver is not None

    def _drift_single_push(self, element) -> bool:
        """``StepConfig.drift_single_push``: a drift needs sub-steps only for what
        happens BETWEEN them — space-charge kicks, sub-step diagnostics, the
        bunch-train phase fold, the multibunch snapshot ordinal that a PIC
        solver with train hooks advances on every call.  With none of those
        active the exact map is applied once (losses inside the pipe are then
        located analytically, see ``_freeze_analytic_drift_losses``)."""
        cfg = getattr(self.lattice, "step_config", None)
        if not getattr(cfg, "drift_single_push", True):     # a config lacking the field: the default (on)
            return False
        if self._space_charge_active() or self._record_substeps:
            return False
        if self._periodic_phase and getattr(self.beam, "bunch_train", False):
            return False
        ps = self.pic_solver
        if ps is not None and (getattr(ps, "train_snapshot_recorder", None) is not None
                               or getattr(ps, "train_neighbor_provider", None) is not None):
            return False
        if getattr(element, "field_data", None) is not None:   # never set on a Drift; defensive
            return False
        return True

    def _push_drift_once(self, element) -> None:
        """The single-push walk of a drift: analytic losses, one map, exit check."""
        s_entry = self.beam.ref.s
        if float(getattr(element, "aperture", 0.0) or 0.0) > 0.0:
            self._freeze_analytic_drift_losses(element, s_entry)
        element.track(self.beam, ds=element.length)
        self._check_aperture(element)          # element-frame exit check (rounding stragglers)

    def _freeze_analytic_drift_losses(self, element, s_entry: float) -> None:
        """Locate, freeze and record every alive particle that leaves the pipe
        inside a field-free drift, from its straight-line trajectory.

        Runs in the element frame (after ``_track_element``'s misalignment
        pre-transform), so the wall coordinates match what the sub-stepped
        walk records.  Units: x, y mm; x', y' mrad (``u = x'·1e-3`` mm per mm);
        the strict outside test of ``_check_aperture`` is kept:
          * circular pipe of radius ``a``: r²(s) = A s² + B s + C with
            A = u²+w², B = 2(x·u + y·w), C = x²+y²−a²; outside at entry
            (C > 0) → lost at s = 0; else the larger root, in the
            cancellation-free form; A = 0 never crosses;
          * rectangular pipe (``aperture_y`` > 0): per plane the linear
            crossing of ±half-width, the earlier of the two planes.
        A particle is lost when its crossing lies strictly inside (0, L);
        it is moved to the crossing point (x, y on the wall, x', y', ΔW
        unchanged, phase advanced as the drift map would over that length)
        and recorded at ``s_entry + s_cross``.  A particle outside at entry
        is recorded at ``s_entry``.  Survivors are untouched here and are
        pushed by the caller with the full map.
        """
        beam = self.beam
        alive_idx = np.where(beam.alive_mask)[0]
        if len(alive_idx) == 0:
            return
        P = beam.particles
        L = float(element.length)
        a = float(element.aperture)
        x0 = P[alive_idx, 0]
        u = P[alive_idx, 1] * 1e-3
        y0 = P[alive_idx, 2]
        w = P[alive_idx, 3] * 1e-3
        inf = np.inf
        ap_y = getattr(element, "aperture_y", None)
        # non-finite coordinates or angles (a diverged particle) take no part in the
        # algebra: they are left to the exit check, exactly as the sub-stepped walk
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            if ap_y is not None and ap_y > 0.0:
                def plane(q0, v, h):
                    sc = np.full(q0.shape, inf)
                    outside = np.abs(q0) > h
                    sc[outside] = 0.0
                    pos = (~outside) & (v > 0.0)
                    neg = (~outside) & (v < 0.0)
                    sc[pos] = (h - q0[pos]) / v[pos]
                    sc[neg] = (-h - q0[neg]) / v[neg]
                    return sc
                s_cross = np.minimum(plane(x0, u, a), plane(y0, w, float(ap_y)))
            else:
                A = u * u + w * w
                B = 2.0 * (x0 * u + y0 * w)
                C = x0 * x0 + y0 * y0 - a * a
                s_cross = np.full(x0.shape, inf)
                s_cross[C > 0.0] = 0.0
                m = (C <= 0.0) & (A > 0.0)
                if np.any(m):
                    Am, Bm, Cm = A[m], B[m], C[m]
                    sq = np.sqrt(np.maximum(Bm * Bm - 4.0 * Am * Cm, 0.0))
                    # the non-negative root in two forms so neither suffers cancellation;
                    # B + sq > 0 whenever B > 0, the guard only silences the unused branch
                    den = np.where(Bm > 0.0, Bm + sq, 1.0)
                    s_plus = np.where(Bm > 0.0, -2.0 * Cm / den, (sq - Bm) / (2.0 * Am))
                    s_cross[m] = np.maximum(s_plus, 0.0)
            s_cross[~np.isfinite(s_cross)] = inf
        lost = s_cross < L
        if not np.any(lost):
            return
        # record in order of s so loss_table["s"] stays non-decreasing, as the
        # sub-stepped walk (bundle by bundle) produced it
        order = np.argsort(s_cross[lost], kind="stable")
        idx = alive_idx[lost][order]
        s_l = s_cross[lost][order]
        # move to the crossing point: the drift map over s_l (same expression
        # order as Drift.transfer_matrix / Drift.track)
        ref = beam.ref
        P[idx, 0] = P[idx, 0] + P[idx, 1] * 1e-3 * s_l
        P[idx, 2] = P[idx, 2] + P[idx, 3] * 1e-3 * s_l
        from linac_gen.core import momentum
        if momentum.enabled():
            # each particle's own time of flight to the crossing, as Drift.track gives it (momentum.push_drift)
            a = (P[idx, 1] * P[idx, 1] + P[idx, 3] * P[idx, 3]) * 1e-6
            P[idx, 4] = P[idx, 4] + momentum.phase_slip_deg(ref, P[idx, 5], s_l, a)
        else:
            m45 = -360.0 * s_l / (ref.beta ** 3 * ref.gamma ** 3 * ref.species.mass * ref.wavelength)
            P[idx, 4] = P[idx, 4] + m45 * P[idx, 5]
        for i, si in zip(idx, s_l):
            beam.record_loss(int(i), s_entry + float(si), element.name)

    def _track_drift(self, element) -> None:
        """Drift integration on the global step1/step2 grid.

        Drifts have an exact analytic map, so sub-stepping only matters for
        SC kick placement.  We use a Strang bundle: drift(bundle/2) →
        SC(bundle) → drift(bundle/2) per group of ``sc_every`` sub-steps.
        Sub-steps left after the last bundle (``n_int`` not a multiple of
        ``sc_every``) form a short last bundle with its own kick over its
        own length, so the kicks cover the whole drift.  When nothing sits
        between the sub-steps and the step config allows it
        (``StepConfig.drift_single_push``, see ``_drift_single_push``) the
        map is applied once.
        """
        if self._drift_single_push(element):
            self._push_drift_once(element)
            return
        cfg = getattr(self.lattice, "step_config", None)
        n_int = (cfg.integration_steps_for_length_mm(element.length)
                 if cfg is not None else 2)
        n_sc = (cfg.sc_steps_for_length_mm(element.length)
                if cfg is not None else n_int)
        ds = element.length / n_int
        sc_every = max(1, n_int // n_sc)
        n_bundles = n_int // sc_every
        bundle_len = sc_every * ds
        for b in range(n_bundles):
            element.track(self.beam, ds=bundle_len / 2)
            self._apply_sc_kick(bundle_len)
            element.track(self.beam, ds=bundle_len / 2)
            self._check_aperture(element)
            if self._record_substeps:
                self._record_substep(element)
        remainder_len = element.length - n_bundles * bundle_len
        if remainder_len > 0:
            if n_int > n_bundles * sc_every:
                # leftover sub-steps: a short last bundle with its own kick
                element.track(self.beam, ds=remainder_len / 2)
                self._apply_sc_kick(remainder_len)
                element.track(self.beam, ds=remainder_len / 2)
            else:
                # only the rounding of n_bundles * bundle_len (~1e-13 mm)
                element.track(self.beam, ds=remainder_len)
            self._check_aperture(element)
            if self._record_substeps:
                self._record_substep(element)

    def _check_aperture(self, element) -> None:
        """Mark alive particles outside the element's aperture as lost.

        Loss s-position is ``beam.ref.s`` at call time (the end of the
        just-completed sub-step, so sub-step granularity applies); the
        recorded (x, y) is the particle's position at that s.

        Shape selection follows the TraceWin DRIFT convention:
          * FIELD_MAP with a z-varying profile loaded from ``.ouv``
            (Ka=1): per-slice half-widths ``rx(s_local)``, ``ry(s_local)``
            linearly interpolated from the .ouv table.  Elliptical-shape
            check ``(x/rx)² + (y/ry)² > 1`` (the TraceWin "FIELD_MAP
            flag = 1" behaviour, manual §"Aperture map").
          * ``element.aperture_y`` missing or <= 0 → **circular** pipe
            of radius ``element.aperture``.
          * ``element.aperture_y`` > 0 → **rectangular** pipe with
            half-widths (``element.aperture``, ``element.aperture_y``).
        Richer shapes (elliptical, pepperpot, …) live on the dedicated
        :class:`linac_gen.elements.aperture.Aperture` element.
        """
        # ------------------------------------------------------------------
        # Per-z pipe-radius profile from an .ouv aperture file (Ka=1 on
        # the FIELD_MAP card).  Takes precedence over the flat
        # ``element.aperture`` scalar when present.
        # ------------------------------------------------------------------
        # (a surrogate placed in the lattice: its native element's map)
        fd = getattr(field_map_behind(element), "field_data", None)
        profile = getattr(fd, "pipe_radius_profile", None) if fd is not None else None
        if profile is not None:
            # s-local is the particle's z offset from the element entrance.
            # beam.ref.s is the global s (mm) at the end of the current
            # sub-step.  ``element._s_entry`` is set by _track_element so
            # we can compute the local z without knowing the lattice layout.
            alive_idx = np.where(self.beam.alive_mask)[0]
            if len(alive_idx) == 0:
                return
            s_entry = getattr(element, "_s_entry", self.beam.ref.s - element.length)
            s_local_mm = max(0.0, min(element.length,
                                      self.beam.ref.s - s_entry))
            z_tab_mm, rx_tab_mm, ry_tab_mm = profile
            rx_mm = float(np.interp(s_local_mm, z_tab_mm, rx_tab_mm))
            ry_mm = float(np.interp(s_local_mm, z_tab_mm, ry_tab_mm))
            x = self.beam.particles[alive_idx, 0]
            y = self.beam.particles[alive_idx, 2]
            # Elliptical pipe (TraceWin FIELD_MAP flag=1 default).
            if rx_mm > 0 and ry_mm > 0:
                lost = (x / rx_mm) ** 2 + (y / ry_mm) ** 2 > 1.0
            else:
                lost = np.zeros_like(x, dtype=bool)
            s = self.beam.ref.s
            for idx in alive_idx[lost]:
                self.beam.record_loss(int(idx), s, element.name)
            return

        if element.aperture <= 0:
            return
        alive_idx = np.where(self.beam.alive_mask)[0]
        if len(alive_idx) == 0:
            return
        x = self.beam.particles[alive_idx, 0]
        y = self.beam.particles[alive_idx, 2]
        ap_y = getattr(element, "aperture_y", None)
        if ap_y is not None and ap_y > 0.0:
            lost = (np.abs(x) > element.aperture) | (np.abs(y) > ap_y)
        else:
            lost = x ** 2 + y ** 2 > element.aperture ** 2
        s = self.beam.ref.s
        for idx in alive_idx[lost]:
            self.beam.record_loss(int(idx), s, element.name)
