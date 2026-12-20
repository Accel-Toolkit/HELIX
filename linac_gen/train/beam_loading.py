"""Fundamental-mode beam loading — ONE implementation, two drivers.

`BeamLoadingManager` owns the per-cavity phasor state and exposes the
element entry/exit hooks consumed by the tracked driver (TrainRunner);
the fast full-pulse driver (M3) advances the same registry slot-by-slot
through `advance_empty_slot` / `bunch_passage`.  Conventions and the
slot-mapping of (voltage_rel, phase_offset) are documented in
cavity_state.py and anchored by tests/train/test_beam_loading.py.

Self-kick: the entry hook includes HALF of the bunch's own predicted
induced voltage (fundamental theorem of beam loading), predicted from
the ENTRY charge; the exit hook then adds the FULL induced phasor of
the charge that actually traversed.  Generator model v1: the generator
holds V_design rigidly (no LLRF dynamics beyond that; plan-scoped).
"""
from __future__ import annotations

import math
import warnings

from linac_gen.elements.field_map import P_SYNC, FieldMap, synchronous_phase_deg
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.phase_hold import phase_sense
from linac_gen.pic.macrocharge import macro_charge_for
from linac_gen.train.cavity_state import CavityStateRegistry


def clock_scale(element, ref) -> float:
    """Degrees of ``element``'s clock per degree of the reference's at its
    entrance (a cavity with a clock of its own makes the jump behind it)."""
    f = float(getattr(element, "frequency", 0.0) or 0.0)
    f_eff = float(getattr(element, "effective_frequency", f) or 0.0)    # (NCELLS: frequency)
    if f_eff > 0 and f_eff != ref.frequency:
        return ref.clock_scale(f if f > 0 else f_eff, f_eff)
    return 1.0


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _loses_at_crest(gap, ref) -> bool:
    """Whether the thin gap ``gap`` gains A cos(phase) with a negative A: for a
    negative beam where it takes the signed charge (a TraceWin GAP card's takes
    |q|), or with a negative voltage.  Its synchronous phase is then the phase it
    fires at plus 180 degrees."""
    return gap.force_charge(ref.species) * gap.effective_voltage * gap.ttf < 0.0


def synchronous_phase(element, ref) -> float | None:
    """The phase (deg, gain +V cos phi) at which the reference ``ref`` in front
    of ``element`` is accelerated by it, a SET_BEAM_PHASE_ERROR shift in force
    included; None for a field map without SET_SYNC_PHASE and for a group."""
    from linac_gen.elements.ncells import NCells
    from linac_gen.elements.rf_gap import RFGap
    if isinstance(element, RFGap):
        phi = float(element._operating_phase(ref))
        if _loses_at_crest(element, ref):
            phi += 180.0
        return phi if abs(phi) <= 180.0 else _wrap(phi)
    if isinstance(element, NCells):
        return element.synchronous_phase_deg(ref)
    if isinstance(element, (FieldMap, FieldMap3D)) and element.p_flag == P_SYNC:
        at = ref.copy()
        element._propagate_frequency_to_ref(at)
        return synchronous_phase_deg(element, at)
    return None


def _given_phase(given: float, element, ref) -> float:
    """The synchronous phase behind a ``phi_s_deg`` of the sidecar.  For a gap that
    loses at the crest of its own phase, that phase may have been given."""
    from linac_gen.elements.rf_gap import RFGap
    phi = float(given)
    if isinstance(element, RFGap) and _loses_at_crest(element, ref) \
            and abs(_wrap(phi - float(element._operating_phase(ref)))) < 1.0:
        return _wrap(phi + 180.0)
    return phi


class BeamLoadingManager:
    def __init__(self, registry: CavityStateRegistry,
                 bunch_frequency_MHz: float):
        self.reg = registry
        self.T_slot_s = 1.0 / (bunch_frequency_MHz * 1e6)
        self.current_slot = 0
        self._design_mode = False   # True during the design pass (measure)
        # Pre-existing slot values (error studies, manual settings) are
        # PRIORS: the design pass runs with them active, so the derived
        # V_design/phi_s already describe the erred cavity; the loading
        # kick then COMPOSES on the prior and teardown RESTORES it
        # (adversarial check 2: zeroing clobbered user state).
        self._priors: dict = {}
        # Tracked-mode ledger of APPLIED slot values (M6 replay):
        # (slot, element_index, name) -> (voltage_rel, phase_offset) as
        # written onto the element by entry_hook.  Pure bookkeeping —
        # feeds TrainResults.applied_loading so a tracked bunch can be
        # replayed losslessly from its own recorded state.
        self.applied: dict = {}
        # Tracked-mode phasor history (M7 persistence): (slot,
        # element_index, name) -> v_beam AFTER the bunch's full induced
        # kick (complex MV, rotating frame) — the state the next arrival
        # decays from, mirroring FastCavityRecord.v_beam_MV.  Hook-only
        # bookkeeping: ``bunch_passage`` (the fast-mode primitive, run
        # per slot over ~89k-slot pulses with its own stride-decimated
        # storage) records nothing here.
        self.v_beam_after: dict = {}

    def snapshot_priors(self, lattice) -> None:
        for (idx, name), st in self.reg.items():
            el = lattice.elements[idx]
            self._priors[(idx, name)] = (
                float(getattr(el, "voltage_rel", 0.0) or 0.0),
                float(getattr(el, "phase_offset", 0.0) or 0.0))

    # ------------------------------------------------------------ design
    def begin_design_pass(self):
        self._design_mode = True

    def end_design_pass(self, lattice):
        """Derive V_design (and phi_s where possible) for every bound
        cavity from the design pass; refuse loudly where underivable."""
        self._design_mode = False
        problems = []
        for (idx, name), st in self.reg.items():
            el = lattice.elements[idx]
            if st.design_ref is None:
                problems.append(f"{name}: the design pass did not reach it")
                continue
            if st.mode.phi_s_deg is not None:
                st.phi_s_deg = _given_phase(st.mode.phi_s_deg, el, st.design_ref)
            else:
                phi = synchronous_phase(el, st.design_ref)
                if phi is None:
                    problems.append(
                        f"{name}: synchronous phase not derivable "
                        "(relative-phase field map?) — set phi_s_deg in "
                        "the sidecar")
                    continue
                st.phi_s_deg = float(phi)
            if st.mode.v_design_MV is not None:
                st.v_design_MV = float(st.mode.v_design_MV)
            else:
                cphi = math.cos(math.radians(st.phi_s_deg))
                if abs(cphi) < 1e-6 or st.dw_design_MeV == 0.0:
                    problems.append(
                        f"{name}: V_design not derivable (dW="
                        f"{st.dw_design_MeV:.4g} MeV, phi_s="
                        f"{st.phi_s_deg:.4g} deg) — set v_design_MV in "
                        "the sidecar")
                    continue
                st.v_design_MV = abs(st.dw_design_MeV / cphi)
            if st.dw_design_MeV * math.cos(math.radians(st.phi_s_deg)) < 0.0 \
                    and abs(st.dw_design_MeV) > 0.05 * st.v_design_MV:
                warnings.warn(
                    f"beam loading: {name} changes the energy by {st.dw_design_MeV:+.4g} MeV on the "
                    f"design pass, at a synchronous phase of {st.phi_s_deg:.4g} deg it would be the "
                    "other way: with this phi_s_deg in the sidecar the field the beam leaves behind "
                    "gives it energy", stacklevel=2)
        if problems:
            raise ValueError(
                "beam loading: missing design quantities:\n  "
                + "\n  ".join(problems))

    # ------------------------------------------------------------- hooks
    def entry_hook(self, element, index, beam):
        name = getattr(element, "name", "")
        st = self.reg.get(index, name)
        if st is None:
            return
        if self._design_mode:
            st.design_ref = beam.ref.copy()
            return
        st.late_deg = _wrap(clock_scale(element, beam.ref) * (
            float(beam.ref.phi_s) - float(st.design_ref.phi_s)))
        # decay to this bunch's arrival
        if st.last_slot is not None:
            dt = (self.current_slot - st.last_slot) * self.T_slot_s
            CavityStateRegistry.decay(st, dt)
        st.last_slot = self.current_slot
        q_entry = macro_charge_for(beam) * beam.n_alive
        half_self = 0.5 * CavityStateRegistry.induced_dv_MV(
            st, q_entry, st.late_deg)
        v_tot = st.v_design_MV + st.v_beam + half_self
        vr0, po0 = self._priors.get((index, name), (0.0, 0.0))
        # Compose on the prior: V_design already IS the erred voltage
        # (measured by the design pass with priors active), so the slot
        # values reproduce the prior exactly when v_beam == 0.
        element.voltage_rel = \
            (abs(v_tot) / st.v_design_MV) * (1.0 + vr0) - 1.0
        element.phase_offset = po0 + phase_sense(element) * math.degrees(
            math.atan2(v_tot.imag, v_tot.real))
        self.applied[(self.current_slot, index, name)] = (
            element.voltage_rel, element.phase_offset)

    def exit_hook(self, element, index, beam):
        name = getattr(element, "name", "")
        st = self.reg.get(index, name)
        if st is None:
            return
        if self._design_mode:
            st.dw_design_MeV = float(beam.ref.w_kin) - float(st.design_ref.w_kin)
            return
        q_traversed = macro_charge_for(beam) * beam.n_alive
        st.v_beam += CavityStateRegistry.induced_dv_MV(
            st, q_traversed, st.late_deg)
        self.v_beam_after[(self.current_slot, index, name)] = st.v_beam

    # ------------------------------------------------- per-slot advance
    def begin_bunch(self, slot: int):
        self.current_slot = int(slot)

    def restore_design(self, lattice):
        """Restore the PRIOR slot values on every cavity this manager
        perturbed (train teardown; zero-coupling contract)."""
        for (idx, name), st in self.reg.items():
            el = lattice.elements[idx]
            vr0, po0 = self._priors.get((idx, name), (0.0, 0.0))
            el.voltage_rel = vr0
            el.phase_offset = po0

    # Fast-mode primitive (M3): a bunch of charge q at slot k passing the
    # cavity WITHOUT tracking, ``late_deg`` later than the design bunch —
    # returns (voltage_rel, dphi_deg), the change of the voltage's amplitude
    # and phase (which an element with a negative phase_sense takes off).
    def bunch_passage(self, st, slot: int, charge_C: float,
                      late_deg: float = 0.0):
        if st.last_slot is not None:
            CavityStateRegistry.decay(
                st, (slot - st.last_slot) * self.T_slot_s)
        st.last_slot = slot
        dv = CavityStateRegistry.induced_dv_MV(st, charge_C, late_deg)
        v_tot = st.v_design_MV + st.v_beam + 0.5 * dv
        vr = abs(v_tot) / st.v_design_MV - 1.0
        po = math.degrees(math.atan2(v_tot.imag, v_tot.real))
        st.v_beam += dv
        return vr, po
