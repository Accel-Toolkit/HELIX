"""Holding the RF phase of a cavity as a design run set it.

HELIX phases most cavities on the arrival of the beam it tracks: one at its
synchronous phase is calibrated for it, one at the phase of its entrance (a
FIELD_MAP card with P = 0, a GAP, an NCELLS with P = 0) starts from it.  The
RF of a machine runs on a clock instead.  Where the beam of a run is not the
one the machine was phased for — behind a failed cavity (a reliability
campaign's frozen bracket), or bunch k of a train, slowed down by the loading
of the bunches before it — every cavity has to keep the clock at which the
design run reached it.  The late beam then finds its phase off by the delay.

The *pins* that do it are attributes of the elements, ``None`` when unused:
``sync_phase_pin`` holds the calibration ψ of a cavity at its synchronous
phase, and the clock of a thin gap or of a map at the phase of its entrance;
``sync_clock_pin`` holds the clock of the others; ``cells_pin`` the cells of
an NCELLS that sizes them to its beam.  A clock is the one the cavity reads,
the correction of a SET_BEAM_PHASE_ERROR card included.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager

from linac_gen.elements.field_map import P_CLOCK, P_ENTRANCE, P_SYNC, FieldMap, has_rf_channel
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.ncells import NCells
from linac_gen.elements.rf_gap import RFGap

#: How HELIX sets and freezes the phases of a campaign's cavities, kept with its
#: pins: 2 since FIELD_MAP cards without SET_SYNC_PHASE, GAP cards with P = 1 and,
#: for a negative beam, all GAP cards are read as TraceWin reads them, as is
#: SET_SYNC_PHASE in a group of several cavities, and an NCELLS with P = 1 counts its
#: phase in degrees of the beam's frequency; 3 since a frozen cavity with
#: SET_SYNC_PHASE stays on the RF clock too.
PHASE_RULES = 3


def hold_kind(el, group=None) -> str | None:
    """How a run phases ``el`` on the arrival of its own beam: ``"psi"`` (a cavity
    at its synchronous phase), ``"clock"`` (a thin gap), ``"entrance"`` (a field
    map at the phase of its entrance), ``"gap1"`` (an NCELLS at the phase of its
    first gap), ``"flight"`` (a P = 1 map that starts inside its ``group``: the
    flight to it is taken off the clock), ``"cells"`` (a P = 1 NCELLS that sizes
    its cells to the beam).  ``None`` for any other cavity whose card gives an
    absolute phase, which sees every delay anyway, and for everything else."""
    if isinstance(el, RFGap):
        return None if el.p_flag == 1 else "clock"
    if isinstance(el, NCells):
        return "psi" if el.sync_phase else "gap1" if el.p_flag != 1 else "cells" if el.beta_g <= 0 else None
    if isinstance(el, (FieldMap, FieldMap3D)) and has_rf_channel(el.field_data.channels):
        if el.p_flag == P_CLOCK:
            inside = getattr(group, "clock_at_start", False) and any(c is el and z0 != 0.0 for z0, c in group.children)
            return "flight" if inside else None
        return {P_SYNC: "psi", P_ENTRANCE: "entrance"}.get(el.p_flag)
    return None


def held_pins(el, kind: str) -> list[tuple[str, float | str]] | None:
    """``[(pin, value), …]`` that hold ``el`` as the run just made left it; ``None``
    where that run did not reach it."""
    def clock(name):
        at = getattr(el, name, None)
        return None if at is None else float(at) + float(getattr(el, "_rephase_at_entrance", 0.0))

    here = "_phi_s_at_gap1" if isinstance(el, NCells) else "_phi_s_at_entrance"
    held = {"clock": lambda: [("sync_phase_pin", el._entry_phi_s)],
            "entrance": lambda: [("sync_phase_pin", clock(here))],
            "psi": lambda: [("sync_phase_pin", getattr(el, "_sync_offset_deg", None)), ("sync_clock_pin", clock(here))],
            "gap1": lambda: [("sync_clock_pin", clock(here))],
            "flight": lambda: [("sync_clock_pin", el._flight_deg)],
            "cells": list}[kind]()
    if isinstance(el, NCells) and el.beta_g <= 0:
        held.append(("cells_pin", el._cell_betas))
    if any(v is None for _pin, v in held):
        return None
    return [(pin, v if isinstance(v, str) else float(v)) for pin, v in held]


def held_cavities(lattice):
    """``(selector, element, kind)`` of every cavity to hold, in lattice order:
    ``"@7"``, or ``"@7.2"`` for the second map of a group (the selectors of
    :func:`linac_gen.cli.common.apply_element_override`)."""
    for i, el in enumerate(lattice.elements, 1):
        maps = getattr(el, "children", None)
        for address, m, group in ([(f"@{i}.{j}", c, el) for j, (_z0, c) in enumerate(maps, 1)] if maps
                                  else [(f"@{i}", el, None)]):
            kind = hold_kind(m, group)
            if kind is not None:
                yield address, m, kind


@contextmanager
def each_place_its_own(lattice):
    """While it lasts, an element that stands at several places of ``lattice`` (one
    Python object added more than once) is a copy of its own at each: a hold, and
    what a bunch train writes on a cavity, belongs to one place."""
    places, seen, own = lattice.elements, set(), []
    for el in lattice.elements:
        maps = getattr(el, "children", None) or ()
        ids = {id(el), *(id(c) for _z0, c in maps)}
        if ids & seen:
            at0 = getattr(el, "_pos0_child", None)
            el = copy.copy(el)
            if maps:
                twins = {id(c): copy.copy(c) for _z0, c in maps}
                el.children = [(z0, twins[id(c)]) for z0, c in maps]
                el._pos0_child = twins.get(id(at0))
        seen |= ids
        own.append(el)
    if all(a is b for a, b in zip(places, own, strict=True)):
        yield
        return
    shared = list(places)
    places[:] = own
    try:
        yield
    finally:
        places[:] = shared


def phase_sense(el) -> float:
    """−1 for a cavity that fires at the clock *minus* its card's phase (P = 1 of an
    NCELLS or a GAP): what is added to its phase is taken off the phase the beam
    sees.  +1 for every other."""
    absolute = getattr(el, "p_flag", 0) == 1 and not getattr(el, "sync_phase", False)
    return -1.0 if absolute and isinstance(el, (NCells, RFGap)) else 1.0
