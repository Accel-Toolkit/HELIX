"""Frozen-phase pins: freeze every cavity at its DESIGN operating point.

HELIX re-solves ``SET_SYNC_PHASE`` cavities on every run and applies a
thin ``GAP``'s deck phase as its synchronous phase, so a fault upstream is
always tracked with the downstream RF ideally re-phased.  A reliability
campaign also wants the other bracket — the machine frozen as it was set
before the fault — and that is what a pin does: every cavity keeps the RF
clock at which the design pass reached it, so the slower reference of a
faulted line shows up as a phase error at every cavity downstream.  A thin
gap and an RF field map at the phase of its entrance (P = 0) keep it in
``sync_phase_pin``.  A cavity with ``SET_SYNC_PHASE`` keeps there the ψ its
design pass calibrated (the multibunch mechanism) and the clock in
``sync_clock_pin``; until 1.24.1 it kept ψ alone, so it followed the late
beam.

:func:`harvest_pins` runs one envelope design pass on a **deep copy** of
the lattice and returns the pins as ``@index.sync_phase_pin`` overrides,
the form :func:`linac_gen.cli.common.apply_element_override` and the
scan-pool workers transport (as ``linac_gen.train.replay`` does for
bunch trains).  The live lattice is never touched.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from linac_gen.core.reference import whole_ratio
from linac_gen.elements.field_map import P_SYNC, FieldMap, has_rf_channel
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.ncells import NCells
from linac_gen.elements.phase_hold import PHASE_RULES, held_cavities, held_pins, hold_kind
from linac_gen.elements.rf_gap import RFGap

__all__ = ["PHASE_RULES", "PinSet", "cavities_frozen_otherwise", "cavities_read_otherwise",
           "collect_pins", "harvest_pins"]

def cavities_read_otherwise(lattice, charge: int, f_beam: float = 0.0) -> list[str]:
    """The cavities of ``lattice`` that ``PHASE_RULES`` 1 (HELIX until 1.24.1) gave
    another phase, for a beam of ``charge`` at the frequency ``f_beam`` (MHz)."""
    names = []
    for el in lattice.elements:
        maps = [c for _z0, c in (getattr(el, "children", None) or ())] or [el]
        rf = [m for m in maps if isinstance(m, (FieldMap, FieldMap3D)) and has_rf_channel(m.field_data.channels)]
        for m in maps:
            if (m in rf and (m.p_flag != P_SYNC or len(rf) > 1)) \
                    or (isinstance(m, RFGap) and (m.p_flag == 1 or (charge < 0 and m.abs_charge))) \
                    or (isinstance(m, NCells) and m.p_flag == 1 and not m.sync_phase
                        and m.frequency_mhz != f_beam and whole_ratio(m.frequency_mhz, f_beam) is not None):
                names.append(getattr(m, "name", type(m).__name__))
    return names


def cavities_frozen_otherwise(lattice) -> list[str]:
    """The cavities of ``lattice`` that ``PHASE_RULES`` before 3 did not freeze on the
    RF clock: those with SET_SYNC_PHASE, and an NCELLS phased at its first gap."""
    return [getattr(m, "name", address) for address, m, kind in held_cavities(lattice) if kind in ("psi", "gap1")]


@dataclass(frozen=True)
class PinSet:
    """The pins of one design pass.

    ``overrides`` — ``(("@7.sync_phase_pin", 123.4), …)`` in lattice order
    (``@7.2`` for the second map of a group);
    ``kinds`` — ``{name: "psi" | "clock" | "entrance" | "gap1" | "flight" |
    "cells"}``: a cavity at its synchronous phase (its calibration ψ and the
    clock it was reached at are held), a thin gap, a field map at the phase of
    its entrance, an NCELLS at the phase of its first gap (their clock is held),
    a P = 1 map inside a group (the flight to it), a P = 1 NCELLS that sizes its
    cells to the beam (:func:`linac_gen.elements.phase_hold.hold_kind`);
    ``pins`` — ``{name: ψ or clock}`` and ``clocks`` — ``{name: clock}`` of
    the ``"psi"`` ones, in degrees: a thin gap's at the reference frequency,
    any other at the cavity's own; ``skipped`` — pinnable elements
    whose design pass left no value (their calibration never ran)."""
    overrides: tuple = ()
    pins: dict = field(default_factory=dict)
    kinds: dict = field(default_factory=dict)
    skipped: tuple = ()
    clocks: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.overrides)


def _clock_frequency_after(el, current: float) -> float:
    """The reference-clock frequency after ``el``: a FREQ card or an RF
    element with a live electric channel switches it (what both engines
    do); everything else leaves it."""
    f = getattr(el, "frequency_mhz", None)
    if f is not None and type(el).__name__ == "Freq":
        return float(f)
    if hasattr(el, "sync_phase_pin"):                       # RFGap / FieldMap / FieldMap3D / NCells
        ke = getattr(el, "ke", None)
        if ke is not None and abs(float(ke or 0.0)) < 1e-12:  # unpowered / magnetic field map
            return current
        eff = float(getattr(el, "effective_frequency", 0.0) or getattr(el, "frequency_mhz", 0.0) or 0.0)
        return eff if eff > 0.0 else current
    return current


def collect_pins(lattice, ref_frequency: float | None = None) -> PinSet:
    """Read the pins a design pass left on ``lattice``'s elements.

    Pure: no tracking, no mutation.  Raises ``NotImplementedError`` when a thin
    gap's frequency differs from the reference clock's at its entrance
    (``ref_frequency`` = the beam frequency the clock starts at; the walk
    follows FREQ cards and RF elements as both engines do): the clock pin
    is in degrees at the reference frequency, and the two engines switch
    the reference at different points of a per-element jump.
    """
    if ref_frequency:
        f_clock = float(ref_frequency)
        for idx, el in enumerate(lattice.elements):
            if getattr(el, "children", None):
                continue
            f_gap = float(getattr(el, "effective_frequency", 0.0) or 0.0)
            if hold_kind(el) == "clock" and f_gap > 0.0 and f_gap != f_clock:
                raise NotImplementedError(
                    f"frozen-phase pin of thin gap {getattr(el, 'name', idx + 1)!r}: its "
                    f"frequency ({f_gap:g} MHz) differs from the reference clock's at its "
                    f"entrance ({f_clock:g} MHz) — a per-element frequency jump is not "
                    "supported by the clock pin; put a FREQ card before the gap")
            f_clock = _clock_frequency_after(el, f_clock)
    overrides: list = []
    pins: dict = {}
    kinds: dict = {}
    clocks: dict = {}
    skipped: list = []
    for address, el, kind in held_cavities(lattice):
        name = getattr(el, "name", address)
        held = held_pins(el, kind)
        if held is None:
            skipped.append(name)
            continue
        overrides.extend((f"{address}.{pin}", value) for pin, value in held)
        pins[name] = held[0][1]
        kinds[name] = kind
        if kind == "psi":
            clocks[name] = held[1][1]
    return PinSet(overrides=tuple(overrides), pins=pins, kinds=kinds,
                  skipped=tuple(skipped), clocks=clocks)


def harvest_pins(lattice, beam_cfg, *, mode: str = "envelope",
                 env_solver: str = "matrix", sc_config=None,
                 step_config=None, seed: int = 42) -> PinSet:
    """One design pass on a deep copy of ``lattice``, then
    :func:`collect_pins` on the copy.

    ``mode`` picks the engine the pins are for: ``"envelope"`` (with
    ``env_solver`` as in ``cli.common.run_envelope_sim``) or ``"mp"`` (a
    multiparticle pass with the campaign's ``sc_config`` / ``step_config``
    and 4 macroparticles — the reference clock is particle-independent).
    The two engines accumulate the RF clock with different rounding
    (per sub-step vs per element: ~1e-13 deg without and up to ~1e-11 deg
    with space charge on the demo deck), so a bracket must be pinned by
    the engine that runs it for the nominal frozen and re-phased runs to
    agree bit for bit.  ``beam_cfg`` is the campaign's
    ``BeamConfig``; the live lattice is never touched."""
    work = copy.deepcopy(lattice)
    if mode == "envelope":
        from linac_gen.cli.common import run_envelope_sim
        run_envelope_sim(work, beam_cfg, env_solver=env_solver)
    elif mode == "mp":
        from linac_gen.core.simulation import Simulation
        from linac_gen.core.step_config import StepConfig
        from linac_gen.distributions.factory import create_beam
        cfg = copy.deepcopy(beam_cfg)
        cfg.n_particles = 4
        work.step_config = step_config or StepConfig()
        sc = sc_config if cfg.current > 0 else None
        Simulation(work, create_beam(cfg, seed=seed), space_charge=sc).run()
    else:
        raise ValueError(f"harvest_pins: mode must be 'envelope' or 'mp', got {mode!r}")
    return collect_pins(work, ref_frequency=float(getattr(beam_cfg, "frequency", 0.0) or 0.0))
