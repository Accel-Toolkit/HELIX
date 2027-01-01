# linac_gen/tracking/backtrack.py
"""Backward transport of a particle distribution through a lattice range.

Walks a beam from the EXIT of ``elements[end]`` to the ENTRANCE of
``elements[start]`` by applying, in reverse element/sub-step order, the
exact algebraic inverse of every forward operation the multi-particle
tracker would perform.

Physics formulation
-------------------
*Algebraic undo, no coordinate flip.*  For each forward operation
``v_out = Φ(v_in)`` the backward walk applies ``Φ⁻¹``.  This is
equivalent to the textbook time-reversal recipe (flip the momentum-like
coordinates with ``F = diag(+1,−1,+1,−1,−1,+1)``, track forward through
the reversed lattice, flip back): time-reversal-even maps satisfy
``M⁻¹ = F·M·F``.  The undo formulation is used because solenoids and
dipoles then need no field-sign bookkeeping and every mid-walk
diagnostic (σ, ε, Twiss) is directly physical.

Matrix inverses use :func:`numpy.linalg.inv` — HELIX matrices in
(mm, mrad, deg, MeV) units are *not* symplectic (RF adiabatic damping
puts ``bg_old/bg_new`` on the diagonal), so the cheap symplectic
inverse would be silently wrong for every accelerating element.

Reference-particle strategy
---------------------------
``advance_ref`` is ``+=``-hardcoded throughout HELIX and is never
called in reverse.  Instead :func:`build_replay_table` replays the
design reference FORWARD over ``elements[0..end]`` once (the same idiom
``compute_transfer_matrix`` uses, plus the tracker's LatticeCommand /
SpaceChargeComp / DC-transition bookkeeping) and records a
:class:`BoundaryState` at every element boundary.  The backward walk
*sets* the beam's reference from the table at each boundary.  This also
lets SET_SYNC_PHASE cavities calibrate with correct forward semantics
(the calibration is left on the element and reused).

Space charge
------------
The forward tracker applies Strang bundles ``half-map → SC(+ds) →
half-map``; the SC kick depends only on particle positions, which the
inverse of the trailing half-map recovers exactly.  The backward bundle
is therefore ``inv(M₂) → SC kick SUBTRACTED → inv(M₁)``.  Subtraction
is implemented kernel-agnostically by flipping the momentum-like
columns (x′, y′, dW) around the ordinary forward kick call — no SC
kernel needs to know about direction.

PIC grid caveat: with ``grid_mode="fixed"`` the forward solver freezes
its grid on the run's FIRST kick, and a fresh backward solver cannot
reproduce those bounds (they derive from the very distribution being
reconstructed).  Pass the forward run's own ``pic_solver`` to reuse its
frozen grid (exact undo), or the backward walk falls back to per-kick
adaptive grids with a warning.  With ``grid_mode="adaptive"`` forward
and backward evaluate every kick on identical positions → identical
grids → exact subtraction (round-trip ~1e-6, float accumulation only).
The analytic DC kernels are stateless and always undo exactly.

Invertibility limits (documented, guarded)
------------------------------------------
* Aperture losses are non-invertible: the backward walk applies NO
  cuts; a warning notes the reconstruction covers survivors only.
* Field maps (``field_map_mode="rk4"``, the default since 2026-07-11)
  are undone EXACTLY: each forward kick–drift call is closed-form
  invertible, and a zero-particle replay of the literal tracker
  schedule supplies bit-identical per-call entry references and
  SET_SYNC_PHASE calibration.  Round trips close at float round-off
  (~1e-13 over the full MEBT).  ``field_map_mode="linear"`` keeps the
  v1 inverted fitted-matrix path (nonlinear-in-cavity effects not
  undone, ~2 % closure through strong bunchers); RfqCell / VaneRFQ and
  NCells always use it.  A push through surrogate weights (the
  multiparticle fast path: a matrix slice per call) is undone exactly
  too, call by call, from the record the forward run leaves on the beam
  (``surrogate_pushes``, per element of the lattice it went through,
  the traversals the native element made alone among them), while the
  element's settings, its step schedule and the reference at its
  entrance are still those of the run; otherwise, and for a beam with
  no record of the lattice walked (read from a file, tracked through
  another lattice or a copy), it is undone as the weights would push it
  with the current settings (warned unless the native element pushes
  it so and, as far as the walk can tell, pushed it in the run).
* Quadrupole g3–g6 thin-multipole content is undone exactly (the kicks
  are position-only and never move positions, so re-applying with
  ``fraction=−0.5`` at the same positions subtracts them IEEE-exactly).
* The envelope backward walk keeps the linear per-slice matrices — a
  Σ propagates by matrices by construction.
* DC↔bunched: a bunched beam inverts through RF elements exactly (the
  forward tracker flips ``continuous`` only for DC beams, so a bunched
  beam sees no transition).  ``allow_dc_crossing=True`` asserts the
  forward beam was DC upstream of the first bunching element — the
  backward walk then flips ``beam.continuous`` there, mirroring the
  forward flip, so the space-charge undo dispatches to the DC kernel
  upstream.  What changed in front of the first RF (one of its periods, with
  the charge of one: ``tracker.first_rf_step``) is undone as well, without
  the assertion too for a beam straight from a run through the line, which
  knows it (``Beam.bunching``).  Of a beam that HELIX has not seen (of a file,
  or in a new ``Beam``) the assertion says that its bunches have the rate of
  the first RF, unless another one was given or stated.  A line may begin
  behind the lens or the switched-off cavity at which the treatment as a
  continuous beam ended: the beam, or a copy of its reference particle from
  there, says so (:func:`_as_it_came`).  A beam still flagged continuous
  downstream of a bunching element is refused as inconsistent input.
* LatticeCommands are skipped (their effects live in the replay table).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import numpy as np

from linac_gen.core import bunching
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.track_state import TrackState
from linac_gen.diagnostics.recorder import DiagnosticRecorder
from linac_gen.elements.base import (
    FieldMapElement, PassiveElement, ThinKickElement, TransferMapElement,
)
from linac_gen.elements.lattice_commands import Freq, LatticeCommand
from linac_gen.tracking.tracker import (
    FieldMapStep, _is_rf_bunching_element, field_map_bundle_sizes,
    field_map_reference_states, field_map_step_counts, first_rf_step,
    load_reference_state, restart_field_map_walk,
    tracks_reference_on_tracker_schedule,
)

__all__ = [
    "BacktrackWarning", "BoundaryState", "build_replay_table",
    "backtrack_distribution", "backtrack_envelope",
]

# Beam coordinate columns that behave like momenta under time reversal —
# flipped around a forward SC kick call to turn it into an exact
# subtraction (positions are untouched by SC kicks).
_MOMENTUM_COLS = (1, 3, 5)          # x', y', dW


class BacktrackWarning(UserWarning):
    """Non-fatal physics caveats raised during a backward walk."""


@dataclass(frozen=True)
class BoundaryState:
    """Design reference state at one element boundary.

    ``index`` is the boundary number: boundary ``i`` is the ENTRANCE of
    ``elements[i]``; a table over ``elements[0..end]`` has ``end + 2``
    rows, the last being the exit of ``elements[end]``.
    """
    index: int
    s: float                 # mm
    w_kin: float             # MeV
    phi_s: float             # deg
    frequency: float         # MHz
    sc_factor: float         # active SC fraction in force at this boundary
    rf_seen: bool            # an RF bunching element lies upstream (≤ here)
    element_name: str        # element STARTING at this boundary ("EXIT" last)
    clock: float = 0.0       # MHz, the machine clock phi_s is counted on (0: the frequency)
    rf_shift: float = 0.0    # deg, SET_BEAM_PHASE_ERROR's RF shift in force here
    rf_rephase: float = 0.0  # deg, and its correction
    f_beam: float = 0.0      # MHz, the input beam's frequency (0: the frequency)
    unbunched: float = 0.0   # MHz, of a beam injected continuous: Bunching.unbunched here

    @property
    def rf_bunched(self) -> bool:
        """True where RF has bunched a beam injected continuous: a bunching
        element lies upstream, and not only electrostatic lenses and cavities
        that are switched off."""
        return self.rf_seen and not self.unbunched

    def make_ref(self, species) -> ReferenceParticle:
        ref = ReferenceParticle(species=species, w_kin=self.w_kin,
                                frequency=self.frequency)
        ref.s = self.s
        ref.phi_s = self.phi_s
        if self.clock > 0.0:
            ref._clock = self.clock
        if self.f_beam > 0.0:
            ref.f_beam = self.f_beam
        ref.rf_shift = self.rf_shift
        ref.rf_rephase = self.rf_rephase
        return ref


# One forward ``track_rk4`` call of a field map and the literal-schedule
# reference walk now live in tracker.py, shared with the envelope and the
# matrix mode; the old names stay for this module and its tests.
_FmStep = FieldMapStep
_replay_field_map_ref_states = field_map_reference_states


def build_replay_table(lattice, entrance_ref: ReferenceParticle, *,
                       end: int,
                       field_map_ref_mode: str = "tracker",
                       ) -> list[BoundaryState]:
    """Forward-replay the design reference over ``elements[0..end]``.

    Mirrors ``compute_transfer_matrix``'s replay (matrix_tracking.py)
    plus the tracker bookkeeping it lacks: LatticeCommands are applied
    to a throwaway :class:`TrackState` bound to the replay ref (so
    ``FREQ`` and the HELIX energy card shape the table exactly as they shape a
    forward run), ``SpaceChargeComp`` updates the active SC fraction,
    and the first RF bunching element flips ``rf_seen``.  Field maps get
    ``reset_run_state()`` first so SET_SYNC_PHASE calibrates with
    forward semantics; the calibration is left on the element for the
    backward walk to reuse.

    ``field_map_ref_mode`` selects how FieldMap/FieldMap3D advance the
    replay reference:

    * ``"tracker"`` (default) — the zero-particle literal-schedule replay
      (:func:`linac_gen.tracking.tracker.field_map_reference_states`):
      boundary states are BIT-IDENTICAL to a forward tracker run, and
      equal to the envelope's and the matrix mode's, which advance the
      reference the same way.
    * ``"advance_ref"`` — the element's own full-``ds`` on-axis
      integrator (the behaviour up to 1.22).  Differs from the tracker's
      half-step schedule by ~2e-6 relative through strong bunchers and
      by ~4e-4 through a 650 MHz β = 0.9 cavity.
    """
    elements = lattice.elements
    ref = entrance_ref.copy()
    state = TrackState(ref=ref)
    sc_factor = 1.0

    table: list[BoundaryState] = []
    for i in range(end + 1):
        element = elements[i]
        table.append(BoundaryState(
            index=i, s=ref.s, w_kin=ref.w_kin, phi_s=ref.phi_s,
            frequency=ref.frequency, clock=ref._clock, sc_factor=sc_factor,
            rf_seen=False, rf_shift=ref.rf_shift, rf_rephase=ref.rf_rephase, f_beam=ref.f_beam,
            element_name=getattr(element, "name", "?"),
        ))
        if isinstance(element, LatticeCommand):
            element.apply_command(state)
            continue
        if isinstance(element, PassiveElement):
            if hasattr(element, "factor"):
                sc_factor = 1.0 - element.factor
            continue
        if isinstance(element, FieldMapElement):
            from linac_gen.elements.field_map import FieldMap as _FM1D
            from linac_gen.elements.field_map_3d import FieldMap3D as _FM3D
            from linac_gen.elements.superposed_field_map import (
                SuperposedFieldMap as _SFM,
            )
            from linac_gen.tracking.tracker import field_map_behind
            if (field_map_ref_mode == "tracker"
                    and isinstance(field_map_behind(element), (_FM1D, _FM3D, _SFM))):
                # Literal tracker schedule — boundary states bit-identical
                # to a forward run (resets + recalibrates internally).
                _replay_field_map_ref_states(lattice, element, ref)
            else:
                element.reset_run_state()
                element.advance_ref(ref)
        elif isinstance(element, ThinKickElement):
            element.advance_ref(ref)
        else:
            length = getattr(element, "length", 0.0) or 0.0
            if length != 0:             # (a negative drift steps both back)
                ref.s += length
                ref.phi_s += 360.0 * length / (ref.beta * ref.wavelength)
            gain = getattr(element, "ref_gain", 0.0)   # a matrix element that moves the reference
            if gain:
                ref.w_kin = ref.w_kin + gain

    table.append(BoundaryState(
        index=end + 1, s=ref.s, w_kin=ref.w_kin, phi_s=ref.phi_s,
        frequency=ref.frequency, clock=ref._clock, sc_factor=sc_factor, rf_seen=False,
        rf_shift=ref.rf_shift, rf_rephase=ref.rf_rephase, f_beam=ref.f_beam,
        element_name="EXIT",
    ))
    return _with_the_beam(lattice, table, ref.species)


def _with_the_beam(lattice, table: list[BoundaryState], species, rf_seen: bool = False,
                   unbunched: float = 0.0) -> list[BoundaryState]:
    """The table with ``rf_seen`` and ``unbunched`` of a beam that is a continuous
    one at the entrance of the line, and one period of the clock there; or, where
    the line begins behind an electrostatic lens or a cavity that is switched off
    (``rf_seen``), one period of ``unbunched`` [MHz]."""
    rows: list[BoundaryState] = []
    for row in table:
        rows.append(replace(row, rf_seen=rf_seen, unbunched=unbunched))
        if row is table[-1]:
            break
        element = lattice.elements[row.index]
        if not rows[-1].rf_bunched:
            unbunched = first_rf_step(element, lattice, row.make_ref(species),
                                      unbunched, not rf_seen).unbunched
        rf_seen = rf_seen or _is_rf_bunching_element(element)
    return rows


def _as_it_came(elements, table: list[BoundaryState], beam, its, first_rf: int | None,
                came, dc_upstream: bool) -> tuple[bool, float]:
    """``rf_seen`` and ``unbunched`` at the entrance of the line, of a beam that was
    injected continuous.  The line may be the second part of one, and the beam
    then something else there than what :func:`build_replay_table` takes it for.

    The beam knows of which frequency it is one period at the exit, if no RF has
    bunched it yet, or was at the entrance of the RF ``first_rf`` of this line that
    did; and where its treatment as a continuous beam ended, in this line or in
    front of it (``its``).  From the one place back to the entrance only a FREQ card
    changes the period, and only while it is a continuous beam.  For a beam that no
    run has brought here (``its``: None) the reference particle of the entrance
    tells, if it is a copy from there.  Where a script has set or cleared the flag on
    the way, its caller tells (``dc_upstream``: allow_dc_crossing), or what it is
    known to have been there (``came``: :func:`bunching.at_entrance`)."""
    n = len(table) - 1
    place, there = came if came[1] and came[1].first_rf is None else (None, None)
    behind_a_lens = there is not None and place.continuous is False
    if its and its.first_rf is None and not table[n].rf_bunched:
        i, period = n, its.unbunched or table[n].clock or table[n].frequency
    elif its and its.came_as and first_rf is not None:
        i, period = first_rf, its.came_as
    else:
        return behind_a_lens, there.unbunched if there else 0.0
    end = next((k for k in range(n) if _is_rf_bunching_element(elements[k])), n)
    off = its.dc_end[0] - (table[n].s - table[end].s) if its.dc_end else -math.inf
    if end == n:
        dc = beam.continuous
    elif off > -1e-3:
        dc = off < 1e-3 and its.dc_end[1] == getattr(elements[end], "name", "")
    else:
        dc = True
    dc = dc and (dc_upstream or came[0] is None or came[0].continuous)
    clock = [row.clock or row.frequency for row in table]
    for k in range(min(i, end)):
        if dc and isinstance(elements[k], Freq):
            period *= clock[k] / clock[k + 1]
    return not dc, 0.0 if dc and abs(period - clock[0]) <= 1e-9 * clock[0] else period


def _behind_the_first_rf(lattice, table: list[BoundaryState], species,
                         stated: float = 0.0) -> bunching.Bunching:
    """What the line tells of a beam that was injected continuous, at its exit
    behind the first RF: which that is, and of which frequency [MHz] the particles
    are one period; 0.0: no RF has bunched it.  ``stated``: its bunch rate, if one
    was stated."""
    for entry, exit_ in zip(table, table[1:], strict=False):
        if exit_.rf_bunched:
            element, came_as = lattice.elements[entry.index], entry.unbunched or entry.clock or entry.frequency
            step = first_rf_step(element, lattice, entry.make_ref(species),
                                 entry.unbunched, not entry.rf_seen, stated)
            rate = step.rate or came_as
            return bunching.Bunching(
                first_rf=(table[-1].s - entry.s, getattr(element, "name", "")),
                rate=rate, piece=rate, came_as=came_as)
    return bunching.Bunching()


def _if_it_was_continuous(lattice, table: list[BoundaryState], beam, species,
                          start: int, end: int, came) -> str:
    """Why the way back through ``elements[start..end]`` would be another one for
    a beam that was injected continuous than for a bunch, in words; "": it would
    be the same.  A FREQ card leaves Δφ of a continuous beam alone and scales
    that of a bunch, up to the electrostatic lens or the first RF that ends its
    treatment as a continuous one; and the first RF cuts one of its periods out of
    a continuous beam that comes to it as one period of another frequency
    (:func:`first_rf_step`).  ``came``: what is known of the beam at the entrance
    of the line (:func:`bunching.at_entrance`)."""
    elements = lattice.elements
    what = _as_it_came(elements, table, beam, None, None, came, True)
    rows = _with_the_beam(lattice, table, species, *what) if what != (False, 0.0) else table
    card, a = False, table[start].clock
    for i in range(start, end + 1):
        entry = rows[i]
        if entry.rf_bunched:
            break
        step = first_rf_step(elements[i], lattice, entry.make_ref(species),
                             entry.unbunched, not entry.rf_seen, beam.stated_rate)
        b = rows[i + 1].clock
        if step.cut != 1.0 or step.is_rf and card:
            if a != b:
                return (f"the RF clock changes from {a:g} to {b:g} MHz up to the "
                        "first RF bunching element")
            if step.cut != 1.0:
                return ("a continuous beam comes to the first RF bunching element "
                        f"as one period of {step.cut * step.rate:g} MHz, and that "
                        f"makes bunches of {step.rate:g} MHz")
            return ("the RF clock changes on the way to the first RF bunching "
                    "element")
        card = card or (not entry.rf_seen and isinstance(elements[i], Freq)
                        and b != entry.clock)
    return ("the RF clock changes in front of an electrostatic lens or a cavity "
            "that is switched off" if card and rows[end + 1].rf_seen else "")


def _invert(M: np.ndarray, element_name: str) -> np.ndarray:
    """Inverse of a 6×6 transfer matrix, with a conditioning guard."""
    cond = np.linalg.cond(M)
    if not np.isfinite(cond) or cond > 1e12:
        raise np.linalg.LinAlgError(
            f"transfer matrix of element '{element_name}' is "
            f"near-singular (cond={cond:.3e}) — cannot backtrack "
            "through it.")
    return np.linalg.inv(M)


#: the energy and phase of the reference at an element's entrance agree between the forward
#: run and the replay table to round-off, not bit for bit: the run steps drifts and magnets in
#: parts that the table takes whole (a magnet in quarters, a drift in sub-steps wherever
#: something acts between them, space charge or sub-step rows).  Within this part of the
#: larger, or of 1 where both are smaller, they are the same reference
#: (``_Backtracker._record_changed``); over a whole linac the phases differ by up to 2.2e-15 of
#: their value, and by 2.6e-14 with every drift in sub-steps.
_REFERENCE_ROUND_OFF = 1e-11
#: the fields of the reference that a push record holds (``BoundaryState``'s names), in words
_REFERENCE_NAMES = {"w_kin": "energy", "phi_s": "phase", "frequency": "frequency",
                    "clock": "clock", "rf_shift": "RF phase shift",
                    "rf_rephase": "RF phase correction"}


def _same_reference(name: str, a: float, b: float) -> bool:
    """Whether the forward run's value ``a`` of the reference field ``name`` at an element's
    entrance and the replay table's ``b`` are the same: within round-off for the energy and
    the phase (``_REFERENCE_ROUND_OFF``), exactly for the others."""
    if name in ("w_kin", "phi_s"):
        return abs(a - b) <= _REFERENCE_ROUND_OFF * max(abs(a), abs(b), 1.0)
    return a == b


class _Backtracker:
    """Backward mirror of :class:`~linac_gen.tracking.tracker.Tracker`.

    Bundle structures, SC kick planes and sub-step cadences replicate
    the forward tracker byte-for-byte (via the shared
    ``field_map_step_counts`` helper) so that undoing composes against
    exactly the operations a forward run performed.
    """

    def __init__(self, lattice, beam, table, *, start, end,
                 pic_solver=None, recorder=None, record_substeps=False,
                 progress_callback=None, should_abort=None,
                 dc_upstream=False, injected_dc=False, bunched_here=False,
                 field_map_mode="rk4", came_with=0.0, cleared=False, unseen=False):
        self.lattice = lattice
        self.beam = beam
        self.table = table
        self.start = start
        self.end = end
        # Same "off" sentinel as Tracker: explicit no-SC intent —
        # disables the DC 2-D kick too (which a bare None does not).
        self._sc_explicitly_off = (pic_solver == "off")
        self.pic_solver = None if self._sc_explicitly_off else pic_solver
        self.recorder = recorder or DiagnosticRecorder()
        # Run-current provenance on the backward recorder — same stamp
        # (and same custom-recorder guard) as Tracker.__init__.
        try:
            _cur = getattr(beam, "current", None)
            self.recorder.current_mA = (None if _cur is None
                                        else float(_cur))
        except Exception:                                   # noqa: BLE001
            pass
        self._record_substeps = record_substeps
        self._progress_callback = progress_callback
        self._should_abort = should_abort
        self._dc_upstream = dc_upstream
        # the first RF of this line bunched the beam, which was injected
        # continuous; whether or not the walk takes it for a continuous one
        # upstream of the first bunching element (dc_upstream)
        self._injected_dc = injected_dc
        self._bunched_here = bunched_here            # that RF did, as the beam itself knows
        self._came_with = came_with                  # Bunching.piece at the entrance, if no RF of this line has changed it
        self._cleared = cleared                      # a script took the flag of a continuous beam away in front of the first RF
        self._unseen = unseen                        # no run has brought it to where the walk begins
        self._sc_factor = 1.0
        # how often each element object appears in the lattice (_weights_push)
        self._element_count: dict = {}
        for e in lattice.elements:
            self._element_count[id(e)] = self._element_count.get(id(e), 0) + 1
        self.aborted = False
        if field_map_mode not in ("rk4", "linear"):
            raise ValueError(
                f"field_map_mode must be 'rk4' or 'linear', "
                f"got {field_map_mode!r}")
        self._field_map_mode = field_map_mode

    # ------------------------------------------------------------------
    def run(self) -> DiagnosticRecorder:
        # The solver keeps what the last forward run told it: that counts for
        # the next beam that HELIX has not seen.
        told = getattr(self.pic_solver, "period_of", None)
        try:
            return self._run()
        finally:
            if told is not None:
                self.pic_solver.period_of = told

    def _run(self) -> DiagnosticRecorder:
        # Same refusal as backtrack_distribution, repeated here because
        # this class is also driven directly (tests, Simulation
        # internals) and the fold is no more invertible on that path.
        if getattr(self.beam, "periodic_phase", False) \
                and getattr(self.beam, "bunch_train", False):
            raise ValueError(
                "the supplied beam was tracked with periodic phase "
                "coordinates — the fold discards which bunch of the "
                "train each particle landed in and cannot be undone.")
        elements = self.lattice.elements
        species = self.beam.ref.species
        n_total = self.end - self.start + 1
        if getattr(getattr(self.lattice, "step_config", None),
                   "rfq_solver", "auto") != "cells":
            from linac_gen.elements.rfq_cell import RfqCell
            if any(isinstance(elements[k], RfqCell)
                   for k in range(self.start, self.end + 1)):
                warnings.warn(
                    "the time-domain RFQ solver tracks forward only: the "
                    "backward walk undoes the RFQ cell by cell with the "
                    "per-cell model", BacktrackWarning, stacklevel=2)

        # a beam from the end of a time-domain RFQ: no such RFQ on the way back
        self.beam.stats_one_period = False
        exit_state = self.table[self.end + 1]
        if self._injected_dc and exit_state.unbunched:
            self.beam.follow_clock(exit_state.unbunched)
        # Of which frequency the particles are one period behind the first RF:
        # the line tells it; or the entrance, if there is no RF; of a beam that
        # HELIX has not seen, and of which neither is known, the run that used
        # the solver last.
        behind, cut, its = 0.0, 0.0, self.beam.bunching
        if self._injected_dc and self._bunched_here and its.came_as and its.piece:
            behind, cut = its.piece, its.came_as / its.piece         # (the beam knows both itself)
        elif self._injected_dc:
            behind = _behind_the_first_rf(self.lattice, self.table, species, self.beam.stated_rate).piece
        elif self._came_with and not (its and its.piece):
            behind = self._came_with
        elif (self._unseen or not (its or self.beam.tracked)) and not (its and (its.piece or its.by_looks)):
            behind = getattr(self.pic_solver, "period_of", 0.0)
            fitted = [getattr(one, "_fitted", None) for one in (
                self.pic_solver, getattr(self.pic_solver, "_train_solver", None))]
            if not behind and any(f and f[2] for f in fitted):
                warnings.warn(
                    "the grid of this space-charge solver was fitted to a "
                    "continuous beam, its last run was that of a bunch: this "
                    "beam, which HELIX has not seen, is taken for a bunch too.  "
                    "If it was injected continuous, pass allow_dc_crossing=True; "
                    "with a part of a line that begins behind the first RF, "
                    "also a copy of the reference particle that the beam had "
                    "there (beam.ref.copy()).",
                    BacktrackWarning, stacklevel=4)
        if behind and its and its.first_rf and not its.piece:
            bunching.note(self.beam, piece=behind)   # (it goes on from the entrance with that)
        self.recorder.record(self.beam, exit_state.s, element_name="INPUT")

        for done, i in enumerate(range(self.end, self.start - 1, -1)):
            if self._should_abort is not None and self._should_abort():
                self.aborted = True
                break
            element = elements[i]
            entry, exit_ = self.table[i], self.table[i + 1]
            # SC strength in force INSIDE this element is the one at its
            # entrance boundary (SpaceChargeComp acts from its position
            # onward in a forward run).
            self._sc_factor = entry.sc_factor
            bunching.tell(self.beam, self.pic_solver, (
                behind if exit_.rf_bunched or not self._injected_dc
                else exit_.unbunched or exit_.clock or exit_.frequency))
            self._untrack_element(element, entry, exit_, species)
            # No RF had bunched the beam yet in front of this element: undo
            # what the first one changed there.
            step = None
            if self._injected_dc and not entry.rf_bunched:
                step = first_rf_step(element, self.lattice,
                                     entry.make_ref(species), entry.unbunched,
                                     not entry.rf_seen, self.beam.stated_rate)
                by = cut if exit_.rf_bunched and cut else step.cut
                if by != 1.0:
                    self.beam.particles[self.beam.alive_mask, 4] /= by
            # Restore the design entrance reference for this element —
            # never advance a ref backwards.
            self.beam.ref = entry.make_ref(species)
            # DC-upstream assertion: mirror the forward tracker's
            # continuous→bunched flip.  Forward, the flag flipped just
            # BEFORE the first bunching element tracked, so backward the
            # beam becomes DC at that element's entrance boundary
            # (entry.rf_seen is False there for the first time).
            if self._dc_upstream and not entry.rf_seen \
                    and not self.beam.continuous:
                self.beam.continuous = True
                # Mirror the forward marker too.  Leaving it set gave a
                # beam that was simultaneously continuous AND a bunch
                # train, and a later forward run of that object would
                # have folded a genuinely DC distribution — the fold
                # tests only the marker, never ``continuous``.
                self.beam.bunch_train = False
                self.beam.bunch_train_frequency = 0.0
            if step is not None:
                self._unbunched_again(entry, exit_)
            elif self.beam.bunching is not None:
                bunching.note(self.beam, entry.s - exit_.s)
            if self._progress_callback is not None:
                try:
                    self._progress_callback(entry.s, done + 1, n_total)
                except Exception:
                    pass
            self.recorder.record(self.beam, entry.s,
                                 element_name=getattr(element, "name", "?"))

        _reverse_recorder_in_place(self.recorder)
        self.recorder.direction = "backward"
        self.recorder.backtrack_range = (self.start, self.end)
        return self.recorder

    # ------------------------------------------------------------------
    def _unbunched_again(self, entry, exit_) -> None:
        """The beam at ``entry``, where no RF had bunched it yet: a continuous
        one, or a bunch, the piece of one period (``Bunching.unbunched``), in
        a train of such; with the charge of that period."""
        beam = self.beam
        period = entry.unbunched or entry.clock or entry.frequency
        beam.follow_clock(period)
        if beam.bunch_train and abs(                             # (within 1 %: a detuned cavity)
                beam.bunch_train_frequency / period - 1.0) > 0.01:
            beam.bunch_train_frequency = period
        what = {} if entry.rf_seen else dict(dc_end=None)
        bunching.note(beam, entry.s - exit_.s, first_rf=None, piece=period,
                      unbunched=entry.unbunched if beam.continuous else period, **what)

    def _untrack_element(self, element, entry, exit_, species) -> None:
        if isinstance(element, LatticeCommand):
            # Ref-state effects live in the replay table — but Freq is the
            # one command that also mutates the BEAM (Δφ *= f_new/f_old at
            # the card), which a ref-only table cannot carry.  Undo it here
            # or the exact-closure contract silently degrades on every
            # FREQ-jump deck (×2 Δφ error across a 162.5→325 boundary).
            # A beam that was continuous there kept its phases, a bunch that
            # a script had flagged did not.  Where a script took the flag away
            # in front of the first RF, the particles tell on which side of the
            # card: if one period of the clock behind it, they came as a beam.
            kept = self._injected_dc and (
                self.beam.continuous or not entry.rf_seen)
            if self._cleared and self.beam.continuous:
                kept = bunching.may_be_one_period(self.beam, exit_.clock)
            if (isinstance(element, Freq)
                    and entry.frequency > 0 and exit_.frequency > 0
                    and exit_.frequency != entry.frequency and not kept):
                alive = self.beam.alive_mask
                self.beam.particles[alive, 4] *= (
                    entry.frequency / exit_.frequency)
            return
        # Misalignment wrap: the forward pre-transform (translate −dx,
        # rotate +θ) and post-transform (rotate −θ, translate +dx) are
        # mutual inverses, so the backward wrap is IDENTICAL — same pre,
        # inverse body, same post.
        from linac_gen.elements.multipole import Multipole
        if isinstance(element, (PassiveElement, Multipole)):
            # Multipole self-handles dx/dy/tilt inside its kick — the
            # forward tracker no longer wraps it, so neither do we
            # (symmetry keeps the exact-closure contract).
            dx = dy = tilt_deg = 0.0
        else:
            dx = getattr(element, "dx", 0.0)
            dy = getattr(element, "dy", 0.0)
            tilt_deg = getattr(element, "tilt_deg", 0.0)
        # A rolled BEND's forward post-transform also adds the geometric
        # exit offset after the exit rotation; undo it between the
        # translation and the rotation (beam.ref holds the exit state).
        roll = getattr(element, "roll_exit_offset", None) if tilt_deg else None
        if roll is not None:
            from linac_gen.tracking.tracker import _exit_edge_after
            o_roll = roll(entry.make_ref(species),
                          exit_edge=_exit_edge_after(self.lattice, element))
        else:
            o_roll = None
        self._pre_transform(dx, dy, tilt_deg, exit_offset=o_roll)
        try:
            self._untrack_body(element, entry, exit_, species)
        finally:
            self._post_transform(dx, dy, tilt_deg)

    def _untrack_body(self, element, entry, exit_, species) -> None:
        from linac_gen.elements.drift import Drift

        if isinstance(element, ThinKickElement):
            # beam.ref still holds the element's EXIT state here.
            element.inverse_kick(self.beam, entry.make_ref(species))
            return
        if isinstance(element, FieldMapElement):
            self._untrack_field_map(element, entry, species)
            return
        from linac_gen.elements.matrix_element import MatrixElement
        if isinstance(element, MatrixElement):
            self._untrack_matrix(element, entry.make_ref(species))
            return
        if isinstance(element, TransferMapElement):
            if isinstance(element, Drift):
                self._untrack_drift(element, entry, species)
            else:
                self._untrack_transfer_map(element, entry, species)
            return
        if isinstance(element, PassiveElement):
            # Aperture: NO cuts backward (losses are non-invertible).
            # SpaceChargeComp: handled via the table.  Edge is passive
            # but carries a matrix:
            if hasattr(element, "transfer_matrix"):
                ref_entry = entry.make_ref(species)
                M = element.transfer_matrix(ref_entry)
                self._apply_matrix(_invert(np.asarray(M, dtype=float),
                                           element.name))
            return
        raise NotImplementedError(
            f"element type {type(element).__name__} cannot be "
            "backtracked yet")

    # ------------------------------------------------------------------
    def _untrack_drift(self, element, entry, species) -> None:
        """Inverse of Tracker._track_drift: remainder first (the short last
        bundle when sub-steps are left over), then the Strang bundles in
        reverse — [inv(half), SC⁻, inv(half)].  A drift
        the forward tracker pushed once (no space charge, no aperture) is
        undone with one inverse map, mirroring ``_drift_single_push``."""
        cfg = getattr(self.lattice, "step_config", None)
        if self._drift_single_push(element):
            ref_entry = entry.make_ref(species)
            M = np.asarray(element.transfer_matrix(ref_entry, ds=element.length), dtype=float)
            self._undo_drift(element, ref_entry, _invert(M, element.name), element.length)
            return
        n_int = (cfg.integration_steps_for_length_mm(element.length)
                 if cfg is not None else 2)
        n_sc = (cfg.sc_steps_for_length_mm(element.length)
                if cfg is not None else n_int)
        ds = element.length / n_int
        sc_every = max(1, n_int // n_sc)
        n_bundles = n_int // sc_every
        bundle_len = sc_every * ds

        ref_entry = entry.make_ref(species)   # β constant through a drift
        M_half_inv = _invert(np.asarray(
            element.transfer_matrix(ref_entry, ds=bundle_len / 2),
            dtype=float), element.name)

        remainder_len = element.length - n_bundles * bundle_len
        if remainder_len > 0 and n_int > n_bundles * sc_every:
            # the short last bundle of leftover sub-steps, with its kick
            M_rem_half_inv = _invert(np.asarray(
                element.transfer_matrix(ref_entry, ds=remainder_len / 2),
                dtype=float), element.name)
            self._undo_drift(element, ref_entry, M_rem_half_inv, remainder_len / 2)
            self._apply_sc_kick_negated(remainder_len)
            self._undo_drift(element, ref_entry, M_rem_half_inv, remainder_len / 2)
        elif remainder_len > 0:
            M_rem = np.asarray(
                element.transfer_matrix(ref_entry, ds=remainder_len),
                dtype=float)
            self._undo_drift(element, ref_entry, _invert(M_rem, element.name), remainder_len)
        for _ in range(n_bundles):
            self._undo_drift(element, ref_entry, M_half_inv, bundle_len / 2)
            self._apply_sc_kick_negated(bundle_len)
            self._undo_drift(element, ref_entry, M_half_inv, bundle_len / 2)

    def _undo_drift(self, element, ref_entry, M_inv: np.ndarray, L_mm: float) -> None:
        """Undo ``L_mm`` of a drift: with each particle's own momentum (``linac_gen.core.momentum``) the element's
        exact per-particle undo (its time of flight taken back), otherwise the inverse matrix ``M_inv``."""
        from linac_gen.core import momentum
        undo = getattr(element, "transport_each_momentum", None)
        if undo is None or not momentum.enabled():
            self._apply_matrix(M_inv)
            return
        saved = self.beam.ref
        self.beam.ref = ref_entry
        try:
            undo(self.beam, M_inv, -L_mm)
        finally:
            self.beam.ref = saved

    def _space_charge_active(self) -> bool:
        """True when ``_apply_sc_kick_negated`` would actually un-kick (its gates
        plus the kernels' zero-current early return)."""
        if getattr(self, "_sc_explicitly_off", False) or self._sc_factor <= 0:
            return False
        if float(getattr(self.beam, "current", 0.0) or 0.0) == 0.0:
            return False
        if getattr(self.beam, "continuous", False):
            return True
        return self.pic_solver is not None

    def _drift_single_push(self, element) -> bool:
        """Forward-tracker rule (``Tracker._drift_single_push``) evaluated with
        the backtracker's own state, so a drift the forward run pushed once is
        undone with one inverse map (losses are never undone backwards, so
        apertures do not enter the decision)."""
        cfg = getattr(self.lattice, "step_config", None)
        if not getattr(cfg, "drift_single_push", True):     # same default as the forward tracker
            return False
        if self._space_charge_active() or getattr(self, "_record_substeps", False):
            return False
        if getattr(self.beam, "periodic_phase", False) and getattr(self.beam, "bunch_train", False):
            return False
        ps = self.pic_solver
        if ps is not None and (getattr(ps, "train_snapshot_recorder", None) is not None
                               or getattr(ps, "train_neighbor_provider", None) is not None):
            return False
        if getattr(element, "field_data", None) is not None:
            return False
        return True

    def _untrack_matrix(self, element, ref_entry) -> None:
        """Inverse of Tracker._track_matrix, which applies a MatrixElement's
        map once (a general 6x6 cannot be sliced) and then a space-charge
        kick over its length: the kick undone, then p = M⁻¹(p − o), with o
        the element's centroid offset (both at the clock of its entrance)."""
        if element.length:
            self._apply_sc_kick_negated(element.length)
        M, o = element.map_at(ref_entry)
        if o is not None:
            alive = self.beam.alive_mask
            self.beam.particles[alive, :6] -= o
        self._apply_matrix(_invert(np.asarray(M, dtype=float), element.name))

    def _untrack_transfer_map(self, element, entry, species) -> None:
        """Inverse of Tracker._track_transfer_map (n=2 split-operator).

        Forward per bundle: ``track(L/4)`` → SC(L/2) → ``track(L/4)``,
        where a Quadrupole's ``track`` is K½ → M(L/4) → K½ (the g3–g6
        thin-multipole split).  The kicks depend only on positions and
        never modify them, and Bρ is constant through the magnet, so
        re-applying each kick with ``fraction=−0.5`` at the same
        positions is an IEEE-exact subtraction — the quarter undo is
        K⁻ → inv(M) → K⁻, making the g3–g6 content EXACTLY undone
        (v1 warned and dropped it)."""
        n = 2
        ds = element.length / n
        ref_entry = entry.make_ref(species)
        M_q_inv = _invert(np.asarray(
            element.transfer_matrix(ref_entry, ds=ds / 2), dtype=float),
            element.name)
        kick = getattr(element, "_apply_higher_multipole_kick", None)

        def _k_neg() -> None:
            # No-op for non-Quadrupoles and for g3..g6 == 0 (the kick
            # itself early-returns) — the g-free path stays bit-identical
            # to v1.
            if kick is not None:
                kick(self.beam, ds_slice=ds / 2, fraction=-0.5)

        # Dipole field error / roll: forward is p → M p + o per quarter,
        # so the undo is p → M⁻¹(p − o).  None for every other element
        # and for an ideal magnet (path bit-identical to before).
        hook = getattr(element, "orbit_offset", None)
        o_q = hook(ref_entry, ds=ds / 2) if hook is not None else None

        def _o_neg() -> None:
            if o_q is not None:
                alive = self.beam.alive_mask
                self.beam.particles[alive, :6] -= o_q

        # Each particle's own momentum (linac_gen.core.momentum): the element undoes its own per-particle
        # body exactly (it carries a dipole's field-error offset in it); otherwise M^-1 after the offset.
        undo_each = getattr(element, "untrack_each_momentum", None)

        def _body_neg() -> None:
            if undo_each is not None and undo_each(self.beam, ref_entry, ds / 2):
                return
            _o_neg()
            self._apply_matrix(M_q_inv)

        for _ in range(n):
            _k_neg()
            _body_neg()
            _k_neg()
            self._apply_sc_kick_negated(ds)
            _k_neg()
            _body_neg()
            _k_neg()

    def _untrack_field_map(self, element, entry, species) -> None:
        """Dispatch a field map to the exact (rk4) or linear inverse.

        The exact path applies to FieldMap / FieldMap3D in
        ``field_map_mode="rk4"`` (the default).  Everything else — the
        explicit ``"linear"`` mode, RfqCell / VaneRFQ (no per-step
        inverse yet) — takes the v1 linear path.  The calls surrogate
        weights pushed (``_weights_push``) are undone with the inverse of
        their own slices, exactly.
        """
        from linac_gen.elements.field_map import FieldMap as _FM1D
        from linac_gen.elements.field_map_3d import FieldMap3D as _FM3D
        from linac_gen.elements.superposed_field_map import (
            SuperposedFieldMap as _SFM,
        )

        use_rk4 = (self._field_map_mode == "rk4"
                   and isinstance(element, (_FM1D, _FM3D, _SFM)))
        if self._field_map_mode == "rk4" and not use_rk4:
            # Exact mode was requested but this element type has no exact
            # inverse (NCells / RfqCell / VaneRFQ) — warn once per element
            # so the "~1e-13 closure" promise never fails silently (an
            # NCELLS cavity leaves ~5%/35% of the input Δφ/ΔW spreads as
            # linear-inverse residuals).
            warned = getattr(self, "_warned_linear_fallback", None)
            if warned is None:
                warned = self._warned_linear_fallback = set()
            if element.name not in warned:
                warned.add(element.name)
                warnings.warn(
                    f"'{element.name}' ({type(element).__name__}) has no "
                    "exact backward integrator — falling back to the "
                    "LINEAR field-map inverse for this element; "
                    "longitudinal closure is degraded.",
                    BacktrackWarning, stacklevel=4)
        if use_rk4:
            self._untrack_field_map_rk4(element, entry, species,
                                        self._weights_push(element, entry, species))
        else:
            self._untrack_field_map_linear(element, entry, species)

    def _weights_push(self, element, entry, species):
        """What surrogate weights pushed of ``element`` in the forward multiparticle run:
        None where the native element made every call, else ``(calls, M_full, log_M_full,
        length, surrogate)`` — the indices of the element's ``track_rk4`` calls the weights
        made (None: to be decided on the replay, as the fast path decides) and the map they
        cut their slices from.  The beam's own record decides (``surrogate_pushes``: per
        element object of the lattice it was tracked through, its latest traversal, through
        the weights or by the native element alone), whatever the registry says now: a beam
        tracked with the fast path on and backtracked with it off, or the other way round, is
        undone as it was pushed.  The record also holds the traversal's step schedule, the
        reference at the element's entrance and the settings its push depends on, and the
        walk takes the traversal from it, the weights' calls and the native element's alike,
        only while this walk has all three the same (``_record_changed``): an edit that
        changes none of them (a marker added, a BPM deleted) leaves it valid.  Where the
        record does not cover the element in this lattice (a beam read from a file, tracked
        through another lattice or a copy of this one, an element that appears twice or was
        renamed, or one of those three changed since the run), the walk undoes it as the
        weights would push it with the current settings (``SurrogateFieldMap.fast_path_map``),
        with a caveat where they push it, and where they leave it to the native element but
        pushed it in the run, as the record that covers it says, or could have, where the
        record does not cover it (weights stand for it now, or made calls in the record of its
        object or of an element of its name; for a beam with no record, where they would push
        it with the fast path on)."""
        record = getattr(self.beam, "surrogate_pushes", None)
        ours = (record is not None and self._element_count.get(id(element)) == 1
                and getattr(self.beam, "surrogate_pushes_lattice", None) == id(self.lattice))
        seen = record.get(id(element)) if ours else None
        if seen is not None and seen[1].get("network"):
            warnings.warn(
                f"'{element.name}': its network pushed the beam in the forward run "
                "(surrogates.groups); undone through its field maps, so the beam comes back as "
                "near as the two agree.", BacktrackWarning, stacklevel=4)
        changed = None
        if seen is not None and seen[0] == getattr(element, "name", None):
            rec = seen[1]
            changed = self._record_changed(element, entry, rec)
            if changed is None:
                if not rec["calls"]:
                    return None
                return set(rec["calls"]), rec["M_full"], rec["log_M_full"], rec["length"], None
        from linac_gen.surrogates import registry as _surr_reg
        surr = (_surr_reg.get_for_element(element)
                if _surr_reg.is_mp_enabled() else None)
        ref = entry.make_ref(species)
        ask = getattr(surr, "fast_path_map", None)
        got = ask(ref) if ask is not None else None
        why = (f"{changed} since the forward run, so the beam's record of that run does not "
               "cover it" if changed is not None else
               "the beam carries no record of its forward run" if record is None else
               "the beam's record of its forward run does not cover this element in this "
               "lattice")
        if got is not None:
            warnings.warn(
                f"'{element.name}': {why}; undone as the surrogate weights push it with the "
                "current settings (the multiparticle fast path).", BacktrackWarning,
                stacklevel=4)
            return None, got[0], got[1], float(surr.length), surr
        if record is None:
            # the walk cannot tell from such a beam whether its run had the fast path on
            drives = getattr(surr, "drives_mp", None)
            if drives is not None and drives(ref, fast_path=True):
                warnings.warn(
                    f"'{element.name}': {why}; undone natively, as the multiparticle fast "
                    "path is off, though a run with it on pushes it through the surrogate "
                    "weights.", BacktrackWarning, stacklevel=4)
        elif (rec["calls"] if changed is not None else surr is not None
              or (seen is not None and seen[1]["calls"])
              or any(n == element.name and r["calls"] for n, r in record.values())):
            # weights pushed it in the run by the record that covers it, or could have where
            # the record does not cover it: weights stand for it now, or made calls in the
            # record of its object or of an element of its name
            warnings.warn(
                f"'{element.name}': {why}; undone natively, as the surrogate weights would "
                "leave it with the current settings.", BacktrackWarning, stacklevel=4)
        return None

    def _record_changed(self, element, entry, rec):
        """What of ``element`` changed since the forward run made ``rec``, its record of the
        element's traversal, in words for the caveat; None where nothing did, and the walk
        takes the traversal from the record.  Its step schedule (the number of calls and their
        step), taken in the run and in this walk by the same rule (``field_map_step_counts``),
        and the settings its push depends on, taken of the same object by the same function
        (``push_settings_of``), are compared exactly.  So are the frequency, the clock and the
        RF shifts at its entrance, which the same cards and cavity entries set in the run and
        in the replay table (``entry``); its energy and phase there agree to round-off only
        (``_REFERENCE_ROUND_OFF``)."""
        from linac_gen.surrogates.base import push_settings_of
        parts = []
        n_int, _n_sc, ds, _sc_every, _n_bundles = field_map_step_counts(self.lattice, element)
        if (rec["n_calls"], rec["ds"]) != (2 * n_int, ds / 2):
            parts.append(f"step schedule ({rec['n_calls']} half-steps of {rec['ds']:.4g} mm "
                         f"then, {2 * n_int} of {ds / 2:.4g} mm now)")
        then, now = rec["settings"], push_settings_of(element)
        moved = sorted(k for k in set(then) | set(now)
                       if k not in then or k not in now or then[k] != now[k])
        if moved:
            parts.append(f"settings ({', '.join(moved)})")
        moved = [_REFERENCE_NAMES.get(k, k) for k, v in rec["entry"].items()
                 if not _same_reference(k, v, getattr(entry, k))]
        if moved:
            parts.append(f"entrance reference ({', '.join(moved)})")
        return "its " + " and its ".join(parts) + " changed" if parts else None

    def _untrack_field_map_rk4(self, element, entry, species, push=None) -> None:
        """EXACT inverse of Tracker._track_field_map.

        A zero-particle replay reconstructs the per-call entry reference
        states on the literal tracker schedule (and re-establishes the
        SET_SYNC_PHASE calibration on the element); each forward
        ``track_rk4`` call is then undone in exact reverse order via the
        element's closed-form ``untrack_rk4``.  The SC undo is byte-
        identical to the linear path: same bundle boundaries, same
        ``bundle_len``, same ``.scc`` interpolation — only the half-
        bundle CONTENT changed from inverted fitted matrices to exact
        per-step inverses.  Round-trip residual: float round-off
        (~1e-12 per element), vs ~1e-2 for the linear fit through
        strong bunchers.
        """
        n_int, n_sc, ds, sc_every, n_bundles = field_map_step_counts(
            self.lattice, element)
        bundle_len = sc_every * ds

        # .scc local compensation profile — mirror the forward tracker.
        fd = getattr(element, "field_data", None)
        scc_prof = getattr(fd, "scc_profile", None) if fd is not None else None
        scc_scale = getattr(fd, "scc_scale", 0.0) if fd is not None else 0.0
        scc_mode = getattr(fd, "scc_mode", 0) if fd is not None else 0
        scc_active = (scc_prof is not None and scc_scale != 0.0
                      and scc_mode == 0)

        steps = _replay_field_map_ref_states(
            self.lattice, element, entry.make_ref(species))

        # the calls surrogate weights made: each undone with the inverse of its own slice
        weights: set = set()
        if push is not None:
            calls, m_full, log_m, length, surr = push
            if calls is None and steps:
                # decided as the fast path decides (its entrance in range, fast_path_map):
                # each call checked with the reference as it stands and the entrance phase
                phi0 = float(getattr(steps[0].ref_before, "phi_s", 0.0))
                calls = {k for k, st in enumerate(steps)
                         if surr.in_fast_scope(st.ref_before, phi0)}
            weights = calls or set()
            if weights:
                from linac_gen.surrogates.base import fast_slice

        def _undo(k: int, st: _FmStep) -> None:
            if k in weights:
                alive = self.beam.alive_mask
                if alive.any():
                    m = fast_slice(m_full, log_m, length, st.ds)
                    self.beam.particles[alive] = np.linalg.solve(
                        m, self.beam.particles[alive].T).T
                return
            if st.z_entry is None:
                element.untrack_rk4(self.beam, st.ds, st.ref_before,
                                    st.step_idx, freq_ratio=st.freq_ratio)
            else:
                element.untrack_rk4(self.beam, st.ds, st.ref_before,
                                    st.step_idx, freq_ratio=st.freq_ratio,
                                    z_entry=st.z_entry)

        n_before = self.beam.n_alive
        # Bundles in reverse (the short last bundle, if any, first): each
        # was 2·k half-steps with the SC kick in the middle.
        sizes = field_map_bundle_sizes(n_int, sc_every, n_bundles)
        starts = [0]
        for k_steps in sizes:
            starts.append(starts[-1] + 2 * k_steps)
        for b in reversed(range(len(sizes))):
            k_steps = sizes[b]
            first = range(starts[b], starts[b] + k_steps)
            second = range(starts[b] + k_steps, starts[b + 1])
            kick_len = bundle_len if k_steps == sc_every else k_steps * ds
            for k in reversed(second):
                _undo(k, steps[k])
            if scc_active:
                z_mid = ((b + 0.5) * bundle_len if k_steps == sc_every
                         else (b * sc_every + 0.5 * k_steps) * ds)
                scc_z = float(np.interp(z_mid, scc_prof[:, 0],
                                        scc_prof[:, 1]))
                local_factor = max(0.0, 1.0 - scc_scale * scc_z)
                saved = self._sc_factor
                self._sc_factor = local_factor
                self._undo_kick_at(steps[starts[b] + k_steps].ref_before, kick_len)
                self._sc_factor = saved
            else:
                self._undo_kick_at(steps[starts[b] + k_steps].ref_before, kick_len)
            for k in reversed(first):
                _undo(k, steps[k])

        turned = n_before - self.beam.n_alive
        if turned:
            # a static magnetic map's step loses them (field_map.lose_turned_back)
            warnings.warn(
                f"{turned} of {n_before} particles cannot have come through the static magnetic map "
                f"'{element.name}': followed backwards, its field turns them to 90 degrees to the axis or "
                "further, or stops them.  The reconstructed beam in front of it is without them.",
                BacktrackWarning, stacklevel=5)

    def _untrack_field_map_linear(self, element, entry, species) -> None:
        """Inverse of Tracker._track_field_map using inverted per-slice
        fitted (linear) matrices — v1 fidelity, exactly the envelope
        solver's slicing.  Ops are built FORWARD (so SET_SYNC_PHASE
        calibration and the ref evolution are the replay's), then
        applied in reverse: inv(M₂) → SC⁻(bundle) → inv(M₁)."""
        from linac_gen.tracking.envelope import _fitted_matrix_slice_at

        n_int, n_sc, ds, sc_every, n_bundles = field_map_step_counts(
            self.lattice, element)
        bundle_len = sc_every * ds

        # .scc local compensation profile — mirror the forward tracker.
        fd = getattr(element, "field_data", None)
        scc_prof = getattr(fd, "scc_profile", None) if fd is not None else None
        scc_scale = getattr(fd, "scc_scale", 0.0) if fd is not None else 0.0
        scc_mode = getattr(fd, "scc_mode", 0) if fd is not None else 0
        scc_active = (scc_prof is not None and scc_scale != 0.0
                      and scc_mode == 0)

        # ---- forward pass: build the op stream at replay-consistent refs
        element.reset_run_state()
        ref = entry.make_ref(species)
        # An element off the tracker's schedule (NCells) switches the clock on entry,
        # scaling the particles' Δφ: the ops are built on its clock, as the forward
        # run's were, and the scale is undone last.
        jump = 1.0
        if not tracks_reference_on_tracker_schedule(element):
            f = float(getattr(element, "frequency", 0.0) or 0.0)
            if f > 0.0 and ref.frequency > 0.0 and f != ref.frequency:
                jump = ref.switch_clock(f)
        # The reference at each half-bundle boundary: the tracker's (as the
        # envelope takes it), or the element's own sub-range advance.
        if tracks_reference_on_tracker_schedule(element):
            walk_ref = ref.copy()
            states = field_map_reference_states(self.lattice, element, walk_ref)
            restart_field_map_walk(element)
        else:
            states = None
        n_half = 0

        def _advance(z_from, z_to, k_steps):
            nonlocal n_half
            if states is None:
                element.advance_ref_over(ref, z_from, z_to)
                return
            n_half += k_steps
            load_reference_state(
                ref, states[n_half].ref_before if n_half < len(states) else walk_ref)

        z = 0.0
        bundle_ops = []                  # (M1, M2, z_mid, kick length, reference at the kick)
        for b, k_steps in enumerate(field_map_bundle_sizes(n_int, sc_every, n_bundles)):
            blen = bundle_len if k_steps == sc_every else k_steps * ds
            half = blen / 2
            M1 = np.asarray(_fitted_matrix_slice_at(element, ref, half, z),
                            dtype=float)
            _advance(z, z + half, k_steps)
            ref_mid = ref.copy()
            M2 = np.asarray(_fitted_matrix_slice_at(element, ref, half,
                                                    z + half), dtype=float)
            _advance(z + half, z + blen, k_steps)
            z_mid = ((b + 0.5) * bundle_len if k_steps == sc_every
                     else (b * sc_every + 0.5 * k_steps) * ds)
            bundle_ops.append((M1, M2, z_mid, blen, ref_mid))
            z += blen

        # ---- backward pass
        for M1, M2, z_mid, blen, ref_mid in reversed(bundle_ops):
            self._apply_matrix(_invert(M2, element.name))
            if scc_active:
                scc_z = float(np.interp(z_mid, scc_prof[:, 0],
                                        scc_prof[:, 1]))
                local_factor = max(0.0, 1.0 - scc_scale * scc_z)
                saved = self._sc_factor
                self._sc_factor = local_factor
                self._undo_kick_at(ref_mid, blen)
                self._sc_factor = saved
            else:
                self._undo_kick_at(ref_mid, blen)
            self._apply_matrix(_invert(M1, element.name))
        if jump != 1.0:
            self.beam.particles[self.beam.alive_mask, 4] /= jump

    # ------------------------------------------------------------------
    def _apply_matrix(self, M: np.ndarray) -> None:
        alive = self.beam.alive_mask
        self.beam.particles[alive, :6] = self.beam.particles[alive, :6] @ M.T

    def _undo_kick_at(self, ref_there, ds_mm: float) -> None:
        """Subtract a space-charge kick that the forward run gave INSIDE a
        field map, with the reference particle as it was at the place of
        the kick.

        On the way back through a map the beam's reference stands at the
        map's exit.  The forward kick was given between the two halves of
        its bundle, at the energy the reference had there; in a map that
        changes the energy the kick at the exit's energy is another one
        (up to 1.28.1 the way back took that, and did not close).  The
        beam keeps its reference object, with what it knows of the beam;
        only the state (energy, clock, phase, place) is that of the kick
        for the moment."""
        ref = self.beam.ref
        at_exit = ref.copy()
        load_reference_state(ref, ref_there)
        try:
            self._apply_sc_kick_negated(ds_mm)
        finally:
            load_reference_state(ref, at_exit)

    def _apply_sc_kick_negated(self, ds_mm: float) -> None:
        """Subtract the forward SC kick.

        SC kicks write only to the momentum-like columns (x′, y′ and —
        for the 3-D PIC — dW) as functions of positions alone.  Flipping
        those columns around the ordinary FORWARD kick therefore turns
        addition into exact subtraction, independent of kernel
        internals: −(−p + Δ) = p − Δ.
        """
        if ds_mm <= 0 or self._sc_factor <= 0:
            return
        if self._sc_explicitly_off:
            return
        if not getattr(self.beam, "continuous", False) \
                and self.pic_solver is None:
            return
        p = self.beam.particles
        for c in _MOMENTUM_COLS:
            p[:, c] *= -1.0
        try:
            self._forward_sc_kick(ds_mm)
        finally:
            for c in _MOMENTUM_COLS:
                p[:, c] *= -1.0

    def _forward_sc_kick(self, ds_mm: float) -> None:
        """Verbatim mirror of Tracker._apply_sc_kick's dispatch."""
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

    # ------------------------------------------------------------------
    def _pre_transform(self, dx, dy, tilt_deg, exit_offset=None) -> None:
        alive = self.beam.alive_mask
        if dx or dy:
            self.beam.particles[alive, 0] -= dx
            self.beam.particles[alive, 2] -= dy
        if exit_offset is not None:
            self.beam.particles[alive, :6] -= exit_offset
        if tilt_deg:
            theta = math.radians(tilt_deg)
            c, s = math.cos(theta), math.sin(theta)
            x = self.beam.particles[alive, 0].copy()
            y = self.beam.particles[alive, 2].copy()
            xp = self.beam.particles[alive, 1].copy()
            yp = self.beam.particles[alive, 3].copy()
            self.beam.particles[alive, 0] = c * x + s * y
            self.beam.particles[alive, 2] = -s * x + c * y
            self.beam.particles[alive, 1] = c * xp + s * yp
            self.beam.particles[alive, 3] = -s * xp + c * yp

    def _post_transform(self, dx, dy, tilt_deg) -> None:
        alive = self.beam.alive_mask
        if tilt_deg:
            theta = math.radians(tilt_deg)
            c, s = math.cos(theta), math.sin(theta)
            x = self.beam.particles[alive, 0].copy()
            y = self.beam.particles[alive, 2].copy()
            xp = self.beam.particles[alive, 1].copy()
            yp = self.beam.particles[alive, 3].copy()
            self.beam.particles[alive, 0] = c * x - s * y
            self.beam.particles[alive, 2] = s * x + c * y
            self.beam.particles[alive, 1] = c * xp - s * yp
            self.beam.particles[alive, 3] = s * xp + c * yp
        if dx or dy:
            self.beam.particles[alive, 0] += dx
            self.beam.particles[alive, 2] += dy


# ---------------------------------------------------------------------------
def _reverse_recorder_in_place(rec: DiagnosticRecorder) -> None:
    """Reverse every per-step series so consumers see increasing s.

    Applies to every list attribute whose length equals ``len(rec.s)``
    (the per-step series), plus per-axis density row lists.
    """
    n = len(rec.s)
    if n == 0:
        return
    for name, val in list(vars(rec).items()):
        if isinstance(val, list) and len(val) == n:
            setattr(rec, name, list(reversed(val)))
        elif isinstance(val, dict):
            for k, rows in val.items():
                if isinstance(rows, list) and len(rows) == n:
                    val[k] = list(reversed(rows))


# ---------------------------------------------------------------------------
def _warn_applied_grid_cards(lattice, start, end, pic) -> None:
    """The backward walk passes HELIX_SC_GRID cards without undoing their
    grid-extent change; say so when the walked range holds a card the walk's
    solver would apply (the space-charge undo across it is approximate)."""
    if pic is None or isinstance(pic, str) or not hasattr(pic,
                                                         "set_grid_extent"):
        return
    from linac_gen.elements.sc_grid import ScGridDirective
    from linac_gen.pic.methods import card_policy
    if card_policy(getattr(pic, "config", None)) != "apply":
        return
    cards = [e.name for e in lattice.elements[start:end + 1]
             if isinstance(e, ScGridDirective)]
    if cards:
        shown = ", ".join(cards[:3]) + (" ..." if len(cards) > 3 else "")
        warnings.warn(
            f"the walked range holds HELIX_SC_GRID card(s) ({shown}); the "
            "backward walk does not undo their grid-extent change, so the "
            "space-charge undo across them is approximate.",
            BacktrackWarning, stacklevel=3)


# ---------------------------------------------------------------------------

def _refuse_curved(lattice, start, end) -> None:
    """Backtracking through a curved field-map cluster (SUPERPOSE_MAP_OUT)
    is not supported — TraceWin does not offer it either."""
    els = lattice.elements
    stop = len(els) - 1 if end is None else int(end)
    for e in els[int(start):stop + 1]:
        if getattr(e, "is_curved", False):
            raise NotImplementedError(
                f"backtracking through '{getattr(e, 'label', None) or e.name}', "
                "a field map with a curved reference trajectory "
                "(SUPERPOSE_MAP_OUT), is not supported — TraceWin does not "
                "offer it either")

def backtrack_distribution(lattice, beam,
                           entrance_ref: ReferenceParticle, *,
                           start: int = 0, end: int | None = None,
                           sc_config=None, pic_solver=None,
                           recorder: DiagnosticRecorder | None = None,
                           record_substeps: bool = False,
                           progress_callback=None, should_abort=None,
                           allow_dc_crossing: bool = False,
                           approximate_backtracking: bool = False,
                           energy_tolerance: float = 1e-3,
                           energy_hard_limit: float = 5e-2,
                           field_map_mode: str = "rk4"
                           ) -> DiagnosticRecorder:
    """Backtrack ``beam`` from the exit of ``elements[end]`` to the
    entrance of ``elements[start]``.

    Parameters
    ----------
    beam :
        The distribution AT THE EXIT PLANE (e.g. loaded from a measured
        ``.dst`` — ``beam.ref`` then carries the file's energy).  On
        return it holds the reconstructed upstream distribution with
        ``beam.ref`` set to the design entrance-of-``start`` state.
    entrance_ref :
        The DESIGN reference at the lattice entrance (element 0) — the
        machine's fields and phases are evaluated on its forward replay.
        Where the line is a part of one, kept as a lattice of its own, that
        begins behind the first RF, or behind an electrostatic lens or a
        switched-off cavity in front of it, a copy of the beam's own one from
        there (``beam.ref.copy()``) says what the beam was: a bunch, and of
        which rate, or which piece of the continuous beam.
    allow_dc_crossing :
        The beam was injected continuous.  It is one again upstream of the
        first bunching element; and the bunches of a beam that HELIX has not
        seen have the rate of the line's first RF, unless another one was
        given or stated.  (Where the line is a part that begins behind the
        first RF only the ``entrance_ref`` says so: without that copy the
        first RF of the part is taken for the first of all.)
    sc_config / pic_solver :
        Space-charge configuration.  Prefer passing the FORWARD run's
        ``pic_solver`` instance when undoing a run you just made — with
        ``grid_mode="fixed"`` its frozen grid is then reused and the SC
        undo is exact (of a beam that was injected continuous and that HELIX
        has not seen, with ``allow_dc_crossing=True``, also behind the first
        RF: the grid is as long as the first RF of the line says then).
        When only ``sc_config`` is given and it has
        ``grid_mode="fixed"``, the backward solver falls back to
        per-kick adaptive grids (warned): the forward frozen grid
        derives from the distribution being reconstructed and cannot be
        rebuilt in advance.
    energy_tolerance / energy_hard_limit :
        Relative |ΔW|/W between the supplied beam's reference energy and
        the design exit energy: warn above the tolerance, refuse above
        the hard limit (linearised maps and SET_SYNC_PHASE calibrations
        are design-energy-specific).

    Returns
    -------
    DiagnosticRecorder
        Reversed to increasing s (index 0 = reconstructed entrance,
        last = the supplied exit distribution, tagged ``"INPUT"``), with
        ``.direction == "backward"`` and ``.backtrack_range``.
    """
    _refuse_curved(lattice, start, end)
    elements = lattice.elements
    if end is None:
        end = len(elements) - 1
    if not (0 <= start <= end < len(elements)):
        raise ValueError(
            f"invalid backtrack range [start={start}, end={end}] for a "
            f"lattice of {len(elements)} elements (need "
            "0 <= start <= end < n)")

    # Boundary refs bit-identical to the forward tracker, in both modes:
    # the exact per-step inverse needs them, and the linear mode's
    # matrices are the envelope's, which advances the reference the same
    # way.
    table = build_replay_table(lattice, entrance_ref, end=end)

    # ---- guards ---------------------------------------------------------
    skipped_cmds = [getattr(e, "name", type(e).__name__)
                    for e in elements[start:end + 1]
                    if isinstance(e, LatticeCommand)]
    if skipped_cmds:
        warnings.warn(
            f"backtrack skips {len(skipped_cmds)} lattice command(s) "
            f"({', '.join(skipped_cmds[:5])}{'…' if len(skipped_cmds) > 5 else ''}) — "
            "their effects are honoured through the forward replay "
            "table only.", BacktrackWarning, stacklevel=2)

    has_aperture = any(
        (getattr(e, "aperture", 0.0) or 0.0) > 0
        for e in elements[start:end + 1]
        if not isinstance(e, LatticeCommand))
    lost = beam.n_particles - beam.n_alive
    if has_aperture or lost > 0:
        warnings.warn(
            "aperture losses are non-invertible — the backward walk "
            "applies no cuts and the reconstruction is valid for the "
            f"surviving particles only ({lost} already lost in the "
            "supplied distribution).", BacktrackWarning, stacklevel=2)

    # Periodic phase coordinates are NOT invertible.  The forward fold
    # discards which bunch of the train a particle ended up in, so the
    # backward walk cannot know whether to put it back at Δφ, Δφ ± P,
    # Δφ ± 2P …  Reconstructing it would silently miss by whole bunch
    # spacings and quietly break the machine-precision closure contract
    # this module exists to provide.  Refuse rather than approximate.
    # The test is the MARKER, not the flag: ``bunch_train`` is set only
    # by a forward run that actually bunched this beam, so it is the
    # thing that says "these coordinates have been folded".  Testing the
    # flag alone refused design-mode backtracking of a freshly generated
    # beam that had never been tracked at all — including the shipped
    # LEBT+RFQ examples, which now enable the flag.  The other hazard,
    # backtracking a .dst exported FROM a folded run, is caught at the
    # CLI where the file source is known (``cli/backtrack.py``).
    if getattr(beam, "periodic_phase", False) \
            and getattr(beam, "bunch_train", False):
        raise ValueError(
            "the supplied beam was tracked with periodic phase "
            "coordinates (BeamConfig.periodic_phase) — the phase fold "
            "is non-invertible (it discards which bunch of the train "
            "each particle landed in), so backtracking it would be "
            "wrong by whole multiples of the bunch spacing.  Re-run the "
            "forward pass with periodic_phase=False to backtrack.")

    # DC↔bunched.  The forward tracker flips `continuous` only for DC
    # beams, so a bunched exit beam inverts through RF elements with no
    # transition at all — the default walk stays bunched everywhere.
    # `allow_dc_crossing=True` asserts the forward beam WAS DC upstream
    # of the first bunching element: the walk then flips the flag there
    # (mirroring the forward flip position) so the SC undo uses the DC
    # kernel upstream.
    if getattr(beam, "continuous", False) and table[end + 1].rf_seen:
        raise ValueError(
            "the supplied beam is flagged continuous (DC) but the range "
            "end lies downstream of an RF bunching element — a forward "
            "run would have bunched it there.  Check the beam/lattice "
            "pairing (or clear beam.continuous).")
    given, length = beam._rate_is == "given", table[end + 1].s - table[0].s
    unseen = bunching.take_up(beam, injected_dc=allow_dc_crossing, back=True)
    ran = beam.bunching is not None and not unseen
    # Was the beam injected continuous?  Asserted by the caller (for an exit
    # behind a bunching element), or known from the beam itself: still
    # continuous, behind an electrostatic lens or a cavity that is switched
    # off, or bunched by RF as far back as this line has its first.
    first_rf = next((i for i in range(start, end + 1)
                     if table[i + 1].rf_bunched and not table[i].rf_bunched),
                    None)
    came = bunching.at_entrance(beam, entrance_ref, length, {
        getattr(e, "name", "") for e, row in zip(elements, table[1:], strict=False)
        if row.s - table[0].s < 1e-3 and _is_rf_bunching_element(e)}, ran)
    rf = bunching.bunched_in_front(came[1])
    if rf and unseen:
        if allow_dc_crossing:
            bunching.behind_the_first_rf(beam, came[1].rate, given, entrance_ref)
        bunching.bunched_by(beam, came[1], length)
    its_rf = beam.bunching.first_rf if beam.bunching is not None else None
    bunched_here = (
        first_rf is not None and its_rf is not None
        and its_rf[1] == getattr(elements[first_rf], "name", "")
        and abs(table[end + 1].s - table[first_rf].s - its_rf[0]) < 1e-3
        and not (rf and rf[1] == its_rf[1]           # (two gaps of one name, both there)
                 and abs(rf[0] + length - its_rf[0]) < 1e-3))
    # The first RF is in front of this line: it is a bunch in all of it.  (Right
    # in front: it has no length.)
    in_front = (its_rf not in (None, bunching.BEFORE) and not bunched_here
                and its_rf[0] - length > -1e-3)
    whole = beam.bunching.by_flag if beam.bunching is not None else 0.0
    if whole and allow_dc_crossing and not (in_front or table[end + 1].rf_bunched) \
            and (not came[1].by_looks if came[1] else ran or table[end + 1].rf_seen):
        # No RF has bunched it, a script has only cleared its flag: behind a lens
        # it is the piece of the continuous beam that the caller says.
        bunching.note(beam, first_rf=None, unbunched=whole, piece=whole)
        its_rf = None
    # (Not injected continuous for this line.  The caller's word counts for more
    # than a guess.)
    bunched_before = in_front or (
        its_rf is not None and not (allow_dc_crossing and beam.bunching.told)
        and (first_rf is None or its_rf == bunching.BEFORE))
    injected_dc = not bunched_before and bool(
        (allow_dc_crossing and table[end + 1].rf_seen)
        or getattr(beam, "continuous", False)
        or getattr(beam, "unbunched", 0.0) or bunched_here)
    if injected_dc:
        what = _as_it_came(elements, table, beam, beam.bunching if ran else None,
                           first_rf if bunched_here else None, came,
                           allow_dc_crossing)
        if what != (False, 0.0):
            table = _with_the_beam(lattice, table, entrance_ref.species, *what)
        if table[end + 1].rf_bunched and allow_dc_crossing and beam.bunching.told:
            bunching.behind_the_first_rf(
                beam, _behind_the_first_rf(lattice, table, entrance_ref.species).rate,
                given, entrance_ref)
            if first_rf is None:                     # (the range begins behind it)
                bunching.bunched_by(beam, _behind_the_first_rf(
                    lattice, table, entrance_ref.species, beam.stated_rate))
    crosses_dc = table[start].rf_seen != table[end + 1].rf_seen
    dc_upstream = False
    if allow_dc_crossing and crosses_dc \
            and (not in_front or came[0] and came[0].continuous) \
            and not getattr(beam, "continuous", False):
        dc_upstream = True
        warnings.warn(
            "backtracking across the DC↔bunched transition — "
            "beam.continuous is set upstream of the first RF bunching "
            "element and the space-charge undo switches to the DC "
            "kernel there, mirroring the forward flip.",
            BacktrackWarning, stacklevel=2)
    elif crosses_dc and not in_front and sc_config is not None:
        warnings.warn(
            "the range crosses the first RF bunching element with space "
            "charge enabled — the undo assumes the beam was BUNCHED "
            "upstream too (3-D PIC kernel).  If the forward beam was DC "
            "there (LEBT-style front end), pass allow_dc_crossing=True.",
            BacktrackWarning, stacklevel=2)
    elif (first_rf is not None or crosses_dc) \
            and not (injected_dc or allow_dc_crossing or rf) \
            and (its_rf == bunching.BEFORE and beam.bunching.told if its_rf
                 else not beam.tracked) \
            and (why := _if_it_was_continuous(
                lattice, table, beam, entrance_ref.species, start, end, came)):
        warnings.warn(
            f"{why} — the undo assumes the beam "
            "was BUNCHED upstream too, and keeps its length in time.  If the "
            "forward beam was DC there (LEBT-style front end), pass "
            "allow_dc_crossing=True.", BacktrackWarning, stacklevel=2)

    if sc_config is not None and getattr(sc_config, "csr_enabled", False):
        # CSR kicks cannot be undone (no backward CSR model): the
        # reconstruction is APPROXIMATE.  Refuse unless the caller
        # opts in — a warn-and-skip used to let the degraded result
        # pass as an exact undo.
        if not approximate_backtracking:
            raise ValueError(
                "the forward run applied CSR kicks, which have no "
                "backward model — the reconstruction would be "
                "approximate.  Pass approximate_backtracking=True to "
                "accept a CSR-skipped (approximate) undo."
            )
        warnings.warn(
            "approximate_backtracking=True: CSR kicks are SKIPPED on "
            "the backward walk — the reconstructed distribution is "
            "approximate.", BacktrackWarning, stacklevel=2)

    # ---- energy re-centring on the design exit reference ----------------
    design_exit = table[end + 1]
    w_meas = beam.ref.w_kin
    rel = abs(w_meas - design_exit.w_kin) / max(abs(design_exit.w_kin), 1e-12)
    if rel > energy_hard_limit:
        raise ValueError(
            f"supplied beam reference energy {w_meas:.6f} MeV deviates "
            f"{rel * 100:.2f} % from the design exit energy "
            f"{design_exit.w_kin:.6f} MeV — beyond energy_hard_limit "
            f"({energy_hard_limit * 100:.1f} %).  The machine maps are "
            "design-energy-specific; check the lattice/beam pairing or "
            "raise the limit explicitly.")
    if rel > energy_tolerance:
        warnings.warn(
            f"supplied beam energy deviates {rel * 100:.3f} % from the "
            "design exit energy — re-centring dW on the design "
            "reference (maps stay design-energy).",
            BacktrackWarning, stacklevel=2)
    if w_meas != design_exit.w_kin:
        alive = beam.alive_mask
        beam.particles[alive, 5] += (w_meas - design_exit.w_kin)
    beam.ref = design_exit.make_ref(beam.ref.species)

    # ---- PIC solver -------------------------------------------------------
    # Prefer the forward run's solver: with grid_mode="fixed" its frozen
    # grid is exactly the one the forward kicks used.
    pic = pic_solver
    # A forward HaloPicSolver must NOT drive the backward walk (the
    # shipped Simulation.run_backtrack path passes it here directly):
    # the learned corrector is stateful (kick index, anchor cadence,
    # alpha gate) and has no backward model, so reusing it mid-state is
    # a silent approximate undo.  Same contract as CSR: refuse unless
    # the caller opts in, then swap to a fresh plain PicSolver.
    _reuse = (pic is not None and not isinstance(pic, str)
              and int(getattr(pic, "reuse_every", 1) or 1) > 1)
    if _reuse:
        # The forward run solved the field every few kicks and rescaled it
        # in between; the backward walk visits the kicks in reverse order and
        # cannot retrace that, so it solves at every kick (as for a fixed
        # grid rebuilt from a config: warn, no opt-in needed).
        import dataclasses
        from linac_gen.pic.factory import make_sc_solver
        warnings.warn(
            "the forward run solved the space-charge field every "
            f"{pic.reuse_every} kicks and rescaled it in between, which a "
            "backward walk cannot retrace -- the backward walk solves the "
            "field at every kick on adaptive grids instead (approximate SC "
            "undo).", BacktrackWarning, stacklevel=2)
        extent = getattr(pic, "_extent_override", None)
        pic = make_sc_solver(dataclasses.replace(pic.config, reuse_every=1),
                             purpose="backward")
        if extent is not None:                # a card applied going forward
            pic._extent_override = extent
    elif (pic is not None and not isinstance(pic, str)
            and not getattr(pic, "exact_backward", True)):
        if not approximate_backtracking:
            raise ValueError(
                "the forward run used sc_backend='halo' (learned defect "
                "corrector), which has no backward model — the backward "
                "walk would reuse the stateful forward solver and the "
                "reconstruction would be approximate.  Pass "
                "approximate_backtracking=True to accept a plain-PIC "
                "(approximate) undo."
            )
        warnings.warn(
            "approximate_backtracking=True: sc_backend='halo' is not "
            "supported on the backward walk — using a fresh plain "
            "PicSolver (no anchors, no corrector) for the backward SC "
            "kicks (approximate undo).", BacktrackWarning, stacklevel=2)
        import dataclasses
        from linac_gen.pic.factory import make_sc_solver
        _cfg = getattr(pic, "config", None) or sc_config
        if _cfg is not None:
            if getattr(_cfg, "grid_mode", "fixed") == "fixed" \
                    and not getattr(beam, "continuous", False):
                _cfg = dataclasses.replace(_cfg, grid_mode="adaptive")
            _cfg = dataclasses.replace(_cfg, sc_backend="numpy")
            pic = make_sc_solver(_cfg, purpose="backward")
        else:
            pic = None
    if pic is None and sc_config is not None:
        from linac_gen.pic.factory import make_sc_solver
        # The frozen-grid concern only applies to the 3-D PIC path; the
        # analytic DC kernels are stateless (grid-free) either way.
        if getattr(sc_config, "grid_mode", "fixed") == "fixed" \
                and not getattr(beam, "continuous", False):
            import dataclasses
            warnings.warn(
                "sc_config uses grid_mode='fixed', but the forward run's "
                "frozen PIC grid cannot be rebuilt from the exit "
                "distribution — the backward walk uses per-kick ADAPTIVE "
                "grids instead (approximate SC undo).  For an exact undo "
                "pass the forward run's pic_solver, or track forward "
                "with grid_mode='adaptive'.", BacktrackWarning,
                stacklevel=2)
            sc_config = dataclasses.replace(sc_config, grid_mode="adaptive")
        if int(getattr(sc_config, "reuse_every", 1) or 1) > 1:
            import dataclasses
            warnings.warn(
                f"sc_config solves the field every {sc_config.reuse_every} "
                "kicks, which a backward walk cannot retrace -- the backward "
                "walk solves it at every kick (approximate SC undo).",
                BacktrackWarning, stacklevel=2)
            sc_config = dataclasses.replace(sc_config, reuse_every=1)
        if getattr(sc_config, "sc_backend", "numpy") == "halo":
            # The learned-defect (halo) backend has no backward model:
            # swapping in the plain PicSolver changes the SC physics of
            # the undo.  Refuse unless the caller opts into an
            # approximate reconstruction (same contract as CSR above —
            # a warn-and-swap used to let the degraded result pass as
            # an exact undo).
            if not approximate_backtracking:
                raise ValueError(
                    "the forward run used sc_backend='halo' (learned "
                    "defect corrector), which has no backward model — "
                    "the backward SC kicks would use the plain "
                    "PicSolver and the reconstruction would be "
                    "approximate.  Pass approximate_backtracking=True "
                    "to accept the plain-PIC (approximate) undo."
                )
            warnings.warn(
                "approximate_backtracking=True: sc_backend='halo' is "
                "not supported on the backtrack rebuild path — using "
                "the plain PicSolver (no anchors, no corrector) for "
                "the backward SC kicks (approximate undo).",
                BacktrackWarning, stacklevel=2)
        pic = make_sc_solver(sc_config, purpose="backward")

    _warn_applied_grid_cards(lattice, start, end, pic)
    walker = _Backtracker(
        lattice, beam, table, start=start, end=end, pic_solver=pic,
        recorder=recorder, record_substeps=record_substeps,
        progress_callback=progress_callback, should_abort=should_abort,
        dc_upstream=dc_upstream, injected_dc=injected_dc,
        bunched_here=bunched_here, field_map_mode=field_map_mode,
        came_with=came[1].piece if came[1] and (ran or unseen) and not table[end + 1].rf_bunched else 0.0,
        cleared=dc_upstream and not injected_dc and not (came[1] and came[1].first_rf), unseen=unseen)
    try:
        rec = walker.run()
    finally:
        bunching.leave(beam, undone=first_rf is not None, echo=True, unseen=unseen)
    # The space-charge configuration the walk ran with (a fixed-grid config
    # rebuilt from the exit distribution is walked on adaptive grids, see
    # above), for the results provenance.
    rec.sc_config = getattr(pic, "config", None)
    return rec


# ---------------------------------------------------------------------------
def backtrack_envelope(lattice, entrance_ref: ReferenceParticle,
                       exit_twiss: dict, *, start: int = 0,
                       end: int | None = None, current: float = 0.0,
                       progress_callback=None, should_abort=None):
    """Backtrack an RMS envelope: Σ_entry = M⁻¹ · Σ · M⁻ᵀ per element.

    Walks the 6×6 sigma matrix from the exit of ``elements[end]`` to the
    entrance of ``elements[start]`` using the inverse of each element's
    linear matrix (``get_element_matrix`` dispatch — the same matrices
    the forward envelope solver composes), with the reference restored
    from the forward replay table at every boundary.

    Parameters
    ----------
    exit_twiss :
        Twiss at the EXIT plane: ``alpha_x, beta_x, emit_x, alpha_y,
        beta_y, emit_y, alpha_z, beta_z, emit_z`` (+ optional
        ``disp_x/disp_xp/disp_y/disp_yp``).  Same conventions as the
        forward solver's ``initial`` dict (β in mm/mrad·π, ε in mm·mrad
        transverse / deg·MeV longitudinal).
    current :
        Must be 0 in v1.  Backward envelope transport with space charge
        is ill-posed as a marching problem (the SC kick at each step
        depends on the unknown upstream σ); use
        ``linac_gen.matching.periodic.find_sc_matched_input_twiss`` —
        forward shooting — for the SC-consistent reconstruction.

    Returns
    -------
    EnvelopeResults
        Reversed to increasing s (index 0 = reconstructed entrance
        state), tagged ``.direction = "backward"`` and
        ``.backtrack_range = (start, end)``.
    """
    _refuse_curved(lattice, start, end)
    if current and current > 0.0:
        raise ValueError(
            "backtrack_envelope does not support space charge (the "
            "backward SC kick depends on the unknown upstream sigma).  "
            "Use matching.periodic.find_sc_matched_input_twiss — "
            "forward shooting — for an SC-consistent input match, or "
            "backtrack at current=0.")
    elements = lattice.elements
    if end is None:
        end = len(elements) - 1
    if not (0 <= start <= end < len(elements)):
        raise ValueError(
            f"invalid backtrack range [start={start}, end={end}] for a "
            f"lattice of {len(elements)} elements (need "
            "0 <= start <= end < n)")

    from linac_gen.tracking.envelope import (
        EnvelopeResults, EnvelopeSolver, _build_sigma_matrix,
    )
    from linac_gen.tracking.matrix_tracking import get_element_matrix

    table = build_replay_table(lattice, entrance_ref, end=end)
    species = entrance_ref.species

    sigma = _build_sigma_matrix(
        exit_twiss["alpha_x"], exit_twiss["beta_x"], exit_twiss["emit_x"],
        exit_twiss["alpha_y"], exit_twiss["beta_y"], exit_twiss["emit_y"],
        float(exit_twiss.get("alpha_z", 0.0) or 0.0),
        float(exit_twiss.get("beta_z", 1.0) or 1.0),
        float(exit_twiss.get("emit_z", 0.0) or 0.0),
        disp_x=float(exit_twiss.get("disp_x", 0.0) or 0.0),
        disp_xp=float(exit_twiss.get("disp_xp", 0.0) or 0.0),
        disp_y=float(exit_twiss.get("disp_y", 0.0) or 0.0),
        disp_yp=float(exit_twiss.get("disp_yp", 0.0) or 0.0),
    )

    # Shell solver: reuses the forward solver's rich _record (Twiss,
    # eigen-emittances, εt, …) without running it.
    exit_ref = table[end + 1].make_ref(species)
    shell = EnvelopeSolver(lattice, exit_ref, dict(exit_twiss), current=0.0)
    results = EnvelopeResults()
    results.current_mA = 0.0
    results.continuous = False
    results.mass_mev = float(getattr(species, "mass", 0.0))
    shell._results = results
    shell._record(results, sigma, exit_ref, element_name="INPUT")

    n_total = end - start + 1
    for done, i in enumerate(range(end, start - 1, -1)):
        if should_abort is not None and should_abort():
            break
        element = elements[i]
        ref_entry = table[i].make_ref(species)
        M = np.asarray(get_element_matrix(element, ref_entry.copy()),
                       dtype=float)
        M_inv = _invert(M, getattr(element, "name", "?"))
        sigma = M_inv @ sigma @ M_inv.T
        shell._record(results, sigma, ref_entry,
                      element_name=getattr(element, "name", "?"))
        if progress_callback is not None:
            try:
                progress_callback(ref_entry.s, done + 1, n_total)
            except Exception:
                pass

    _reverse_recorder_in_place(results)   # generic per-step list reversal
    results.direction = "backward"
    results.backtrack_range = (start, end)
    return results
