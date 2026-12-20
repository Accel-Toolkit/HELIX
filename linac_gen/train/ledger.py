"""The energy and the delay of a bunch along the line, against the design bunch's:
what the fast mode (:class:`linac_gen.train.fast.FastPulseRunner`) has in place
of tracking.

The RF of the cavities keeps the phase of the design pass (``elements.phase_hold``).
A bunch that lost energy in one of them is slower behind it, reaches the next ones
late and finds their phases off by the delay.  So two numbers are followed through
the line for every bunch: how late it is, ``late`` (deg of the RF clock), and the
energy it has more than the design bunch, ``dw`` (MeV).

* Where the reference coasts (drifts, magnets) the delay grows by the difference
  of the flight times at the two energies.  Exact.
* A cavity changes the energy by ``A (1 + vr) cos(phi + x)``, where the design bunch
  gains ``A cos(phi)``: ``x`` is the delay at its entrance plus the phase the beam
  loading adds, ``vr`` the relative change of the voltage.  Exact for a thin gap.
  A cavity with a length changes the speed of the beam on the way: terms of first
  order in ``x``, ``vr`` and ``dw`` are added, to the energy and to the clock at
  its exit.
* A cavity without an entry in the sidecar responds to the delay in the same way.

``A``, ``phi`` and the first-order terms come from the element: the reference is
sent through it with each of the quantities moved a little both ways.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from linac_gen.elements.base import FieldMapElement, ThinKickElement
from linac_gen.elements.field_map import has_rf_channel
from linac_gen.elements.lattice_commands import REFERENCE_COMMANDS
from linac_gen.elements.rf_gap import RFGap
from linac_gen.train.beam_loading import clock_scale

#: How far the quantities are moved: deg of the cavity's RF, and relative.
_STEP_DEG, _STEP_REL = 0.05, 1e-5


@dataclass(slots=True)
class _Coast:
    """A stretch in which the reference keeps its energy."""
    name: str
    k: float                    # what the clock advances by, times the reference's beta (deg)
    w: float                    # the reference's energy (MeV)
    inv_beta: float


@dataclass(slots=True)
class _Response:
    """An element that changes the energy, or the clock, of the reference."""
    name: str
    scale: float                # deg of its RF per degree of the clock in front of it
    amp: float = 0.0            # MeV
    phi: float = 0.0            # deg
    gain: float = 0.0           # amp cos(phi)
    w_v: float = 0.0            # first-order terms: energy at the exit by vr, dw
    w_w: float = 0.0
    p_x: float = 0.0            # and the clock there by x, vr, dw
    p_v: float = 0.0
    p_w: float = 0.0


def _inv_beta(w: float, mass: float) -> float:
    t = w / mass
    return (1.0 + t) / math.sqrt(t * (t + 2.0))


def _has_rf(el) -> bool:
    """Whether the energy gain of ``el`` goes with the cosine of an RF phase."""
    maps = [m for _z0, m in (getattr(el, "children", None) or ())] or [el]
    return any(has_rf_channel(m.field_data.channels) if hasattr(m, "field_data")
               else float(getattr(m, "frequency", 0.0) or 0.0) > 0.0 for m in maps)


def _coasts(el) -> bool:
    """Whether the reference passes ``el`` at a constant speed and over a constant path,
    whatever its energy (maps that bend it, SUPERPOSE_MAP_OUT, take it another way)."""
    if isinstance(el, REFERENCE_COMMANDS) or getattr(el, "is_curved", False):
        return False
    if isinstance(el, FieldMapElement):
        electric = getattr(el, "_has_electric_channel", None)       # (an RFQ cell has none: it is one)
        return electric is not None and not electric()
    return not (isinstance(el, ThinKickElement)
                and type(el).advance_ref is not ThinKickElement.advance_ref)


class BunchLedger:
    """Built from one design pass (``entry_hook`` / ``exit_hook`` ride on it) by
    :meth:`build`, once the cavities are held; then, per bunch, :meth:`to_cavity`
    and :meth:`through_cavity` for every cavity with beam loading in line order,
    and :meth:`to_end`."""

    def __init__(self):
        self._passage: dict[int, list] = {}     # element index -> reference in front of and behind it
        self._stages: list[list] = []           # what lies in front of each cavity with loading, and behind the last
        self._cavities: list[_Response] = []
        self._mass = 1.0

    def entry_hook(self, element, index, beam) -> None:
        self._passage[index] = [beam.ref.copy()]

    def exit_hook(self, element, index, beam) -> None:
        self._passage[index].append(beam.ref.copy())

    # ------------------------------------------------------------------
    def build(self, lattice, loaded) -> None:
        """``loaded``: the lattice indices of the cavities with beam loading."""
        loaded = set(loaded)
        self._stages, self._cavities = [[]], []
        for i, el in enumerate(lattice.elements):
            refs = self._passage.get(i, ())
            if len(refs) != 2:                  # the design pass ended before it
                break
            before, behind = refs
            self._mass = float(before.species.mass)
            stage = self._stages[-1]
            if i in loaded:
                self._cavities.append(self._response(lattice, el, before, behind, loading=True))
                self._stages.append([])
            elif not _coasts(el):
                stage.append(self._response(lattice, el, before, behind))
            elif behind.phi_s != before.phi_s:
                w = float(before.w_kin)
                k = (behind.phi_s - before.phi_s) * before.beta
                if stage and isinstance(stage[-1], _Coast) and stage[-1].w == w:
                    stage[-1].k += k
                else:
                    stage.append(_Coast(getattr(el, "name", f"@{i + 1}"), k, w, _inv_beta(w, self._mass)))

    @staticmethod
    def _response(lattice, el, before, behind, loading: bool = False) -> _Response:
        from linac_gen.tracking.matrix_tracking import _replay_ref

        scale = clock_scale(el, before)
        out = _Response(getattr(el, "name", type(el).__name__), scale)
        if isinstance(el, RFGap):
            out.amp = el.force_charge(before.species) * el.effective_voltage * el.ttf
            out.phi = el._operating_phase(before)
        else:
            gain = float(behind.w_kin - before.w_kin)

            def slopes(step, move):
                ends = []
                for h in (step, -step):
                    ref = before.copy()
                    undo = move(ref, h)
                    try:
                        _replay_ref([el], ref, lattice)
                    finally:
                        if undo is not None:
                            undo()
                    ends.append((float(ref.w_kin), float(ref.phi_s)))
                return [(a - b) / (2.0 * step) for a, b in zip(*ends, strict=True)]

            def late(ref, h):
                ref.phi_s += h / scale

            def faster(ref, h):
                ref.w_kin += h

            def stronger(_ref, h):
                vr = float(getattr(el, "voltage_rel", 0.0) or 0.0)
                el.voltage_rel = (1.0 + vr) * (1.0 + h) - 1.0
                return lambda: setattr(el, "voltage_rel", vr)

            w_x, p_x = slopes(_STEP_DEG, late)
            if _has_rf(el):
                sine = -math.degrees(w_x)               # amp sin(phi)
                out.amp, out.phi = math.hypot(gain, sine), math.degrees(math.atan2(sine, gain))
                out.p_x = p_x - 1.0
            else:                                       # a card, a static field: no phase to see
                out.scale = scale * p_x
            w_w, out.p_w = slopes(_STEP_REL * before.w_kin, faster)
            out.w_w = w_w - 1.0
            if loading:
                w_v, out.p_v = slopes(_STEP_REL, stronger)
                out.w_v = w_v - gain
        out.gain = out.amp * math.cos(math.radians(out.phi))
        return out

    # ------------------------------------------------------------------
    def _run(self, stage, late: float, dw: float) -> tuple[float, float]:
        for part in stage:
            if type(part) is _Coast:
                if dw:
                    if part.w + dw <= 0.0:
                        raise ValueError(
                            f"fast train: the beam loading takes all the energy of a bunch in front of "
                            f"{part.name!r}")
                    late += part.k * (_inv_beta(part.w + dw, self._mass) - part.inv_beta)
            elif late or dw:
                late, dw = self._through(part, late, dw)
        return late, dw

    @staticmethod
    def _through(r: _Response, late: float, dw: float, vr: float = 0.0,
                 dphi: float = 0.0) -> tuple[float, float]:
        late *= r.scale
        x = late + dphi
        return (late + r.p_x * x + r.p_v * vr + r.p_w * dw,
                dw + r.amp * (1.0 + vr) * math.cos(math.radians(r.phi + x)) - r.gain
                + r.w_v * vr + r.w_w * dw)

    def to_cavity(self, j: int, late: float, dw: float) -> tuple[float, float, float]:
        """From behind cavity ``j - 1`` (the entrance of the line) to the front of
        cavity ``j``: the delay, the energy, and the delay in degrees of its RF."""
        late, dw = self._run(self._stages[j], late, dw)
        return late, dw, late * self._cavities[j].scale

    def through_cavity(self, j: int, late: float, dw: float, vr: float,
                       dphi: float) -> tuple[float, float]:
        """Through cavity ``j``, whose voltage the beam loading changes by ``vr``
        (relative) and turns by ``dphi`` (deg)."""
        return self._through(self._cavities[j], late, dw, vr, dphi)

    def to_end(self, late: float, dw: float) -> tuple[float, float]:
        return self._run(self._stages[-1], late, dw)
