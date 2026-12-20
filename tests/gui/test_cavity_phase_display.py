"""Where the GUI builds or shows a cavity's phase: the palette, the lattice listing, the synchronous-phase chart.

The phase of a FIELD_MAP card without SET_SYNC_PHASE is not the synchronous phase.  The chart showed it as if it were
(9.4 deg for a buncher that works at -91.5 deg); it now takes the phase the map worked at from the run.
"""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from linac_gen.core.config import BeamConfig
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import H_MINUS
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.drift import Drift
from linac_gen.elements.field_map import P_CLOCK, P_ENTRANCE, P_SYNC, FieldMap
from linac_gen.elements.rf_gap import RFGap
from linac_gen.io.field_map_data import FieldMapData
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.tracking.envelope import EnvelopeSolver

F, W = 162.5, 2.5
TWISS = dict(alpha_x=0.0, beta_x=1.0, emit_x=0.2, alpha_y=0.0, beta_y=1.0, emit_y=0.2, alpha_z=0.0, beta_z=1.0,
             emit_z=0.2)


def _map(name, p_flag, phase):
    z = np.linspace(0.0, 60.0, 61)
    return FieldMap(name, length=60.0, field_data=FieldMapData(z=z, Ez=3.0 * np.sin(np.pi * z / 60.0), symmetry="1d"),
                    phase=phase, frequency=F, n_steps=60, p_flag=p_flag)


def _solenoid():
    z = np.linspace(0.0, 60.0, 61)
    return FieldMap("SOL", length=60.0, field_data=FieldMapData(z=z, Bz=0.1 * np.sin(np.pi * z / 60.0), symmetry="1d"),
                    n_steps=60)


def _chart(state):
    from linac_gen_gui.interphase.tabs.results_tab import _sync_phase_deg
    return [_sync_phase_deg(state)(e) for e in state.lattice.elements if not isinstance(e, Drift)]


def test_the_chart_does_not_call_an_llrf_offset_a_mistyped_frequency(recwarn):
    lat = Lattice()
    for e in (Drift("D1", 100.0), _map("A", P_SYNC, -30.0), Drift("D2", 210.0), _map("B", P_ENTRANCE, 10.0)):
        lat.add(e)
    lat.elements[1].frequency_offset = 0.5
    state = SimpleNamespace(lattice=lat, beam_config=BeamConfig(species="H-", energy=W, frequency=F, current=0.0), results=None)
    state.results = EnvelopeSolver(lat, ReferenceParticle(H_MINUS, W, F), TWISS, record_substeps=True).run()
    assert _chart(state)[1] is not None
    assert not [w for w in recwarn if "not quite" in str(w.message)]


def test_the_chart_takes_the_synchronous_phase_of_a_bare_map_from_the_run():
    lat = Lattice()
    for e in (Drift("D1", 100.0), _map("A", P_SYNC, -30.0), Drift("D2", 210.0), _map("B", P_ENTRANCE, 10.0),
              Drift("D3", 45.0), _map("C", P_CLOCK, 10.0), RFGap("G", 0.05, -40.0, F, abs_charge=True), _solenoid()):
        lat.add(e)
    cfg = BeamConfig(species="H-", energy=W, frequency=F, current=0.0)
    state = SimpleNamespace(lattice=lat, beam_config=cfg, results=None)
    a, b, c, g, s = _chart(state)
    assert (a, b, c, g, s) == (-30.0, None, None, -40.0, 0.0)            # no run: only what the cards say
    state.results = EnvelopeSolver(lat, ReferenceParticle(H_MINUS, W, F), TWISS, record_substeps=True).run()
    a, b, c, g, s = _chart(state)
    assert (a, g, s) == (-30.0, -40.0, 0.0)
    # the energy each map gave is V cos(phi_s), with the V of the same map at phi_s = 0
    from linac_gen.tracking.matrix_tracking import reference_at
    ref = ReferenceParticle(H_MINUS, W, F)
    for i, phi in ((3, b), (5, c)):
        into, out = reference_at(lat, ref, i), reference_at(lat, ref, i + 1)
        crest = into.copy()
        _map("X", P_SYNC, 0.0).advance_ref(crest)
        want = np.cos(np.radians(phi)) * (crest.w_kin - into.w_kin)
        assert out.w_kin - into.w_kin == pytest.approx(want, rel=0.03, abs=3e-4)
        assert abs(phi - 10.0) > 5.0
    # a run of another lattice gives nothing
    state.lattice = Lattice()
    for e in lat.elements[:4]:
        state.lattice.add(e)
    assert _chart(state)[1] is None


@pytest.mark.parametrize("shift", [0.0, 15.0], ids=["", "behind a phase error card"])
def test_the_chart_takes_the_phase_of_an_absolute_gap_from_the_run(shift):
    """The shift of a SET_BEAM_PHASE_ERROR card is a time: 30 deg behind a FREQ card that doubles the frequency."""
    from linac_gen.elements.lattice_commands import Freq, SetBeamPhaseError
    lat = Lattice()
    for e in (Drift("D1", 310.0), SetBeamPhaseError("P", dphi_deg=shift), Drift("D2", 50.0), Freq("F", 2 * F),
              RFGap("G", 0.05, 200.0, 2 * F, p_flag=1, abs_charge=True), Drift("D3", 10.0)):
        lat.add(e)
    state = SimpleNamespace(lattice=lat, beam_config=BeamConfig(species="H-", energy=W, frequency=F, current=0.0),
                            results=None)
    from linac_gen_gui.interphase.tabs.results_tab import _sync_phase_deg
    gap = lat.elements[4]
    assert _sync_phase_deg(state)(gap) is None                           # the card's 200 deg is no synchronous phase
    state.results = EnvelopeSolver(lat, ReferenceParticle(H_MINUS, W, F), TWISS).run()
    shown = _sync_phase_deg(state)(gap)
    gain = state.results.ref_w_kin[-1] - W
    assert -180.0 <= shown < 180.0 and gain == pytest.approx(0.05 * np.cos(np.radians(shown)), rel=1e-9)


def test_a_groups_field_is_the_sum_at_the_phases_of_the_run():
    """The peak field and the voltage of two overlapping cavities that start apart: each card's phase counts from its
    own map's start, so the sum needs the phases of the run (added up as they stand they gave up to twice the field)."""
    from linac_gen_gui.interphase.tabs import results_tab as rt

    from linac_gen.elements.superposed_field_map import SuperposedFieldMap

    def group(p_flag, a, b, at=40.0):
        return SuperposedFieldMap("G", [(0.0, _map("A", p_flag, a)), (at, _map("B", p_flag, b))])

    lat = Lattice()
    for e in (Drift("D1", 100.0), group(P_ENTRANCE, 10.0, -60.0), Drift("D2", 50.0)):
        lat.add(e)
    cfg = BeamConfig(species="H-", energy=W, frequency=F, current=0.0)
    state = SimpleNamespace(lattice=lat, beam_config=cfg, results=None)
    g = lat.elements[1]

    def shown():
        phases = rt._group_rf_phases(state, g)
        return [rt._fieldmap_eacc_MV_per_m(g, phases), rt._fieldmap_vgap_MV(g, phases)]

    assert shown() == [None, None]                                       # before a run: not known
    # maps that start together, or on the line's clock, compare by their cards; not those of two P = 1 cards
    for other in (group(P_ENTRANCE, 10.0, -60.0, at=0.0), group(P_CLOCK, 10.0, -60.0)):
        assert rt._fieldmap_eacc_MV_per_m(other) > 0.0
    cards = group(P_CLOCK, 10.0, -60.0)
    cards.clock_at_start = True
    assert rt._fieldmap_eacc_MV_per_m(cards) is None
    state.results = EnvelopeSolver(lat, ReferenceParticle(H_MINUS, W, F), TWISS, record_substeps=True).run()
    # the same fields on the line's clock: the phase each map has there
    from linac_gen.tracking.matrix_tracking import reference_at
    into = reference_at(lat, ReferenceParticle(H_MINUS, W, F), 1)
    g.advance_ref(into.copy())
    on_clock = group(P_CLOCK, *(c.phase + 180.0 - c._phi_s_at_entrance for _z, c in g.children))
    want = [rt._fieldmap_eacc_MV_per_m(on_clock), rt._fieldmap_vgap_MV(on_clock)]
    before = [(c._phi_s_at_entrance, c._sync_offset_deg) for _z, c in g.children]
    assert shown() == pytest.approx(want, rel=1e-9)
    assert [(c._phi_s_at_entrance, c._sync_offset_deg) for _z, c in g.children] == before    # nothing changed


def test_the_phase_chart_asks_for_a_run(qapp):
    """Before a run the chart of a deck whose cavities have no SET_SYNC_PHASE said that there were no cavities."""
    from linac_gen_gui.interphase.state import AppState
    from linac_gen_gui.interphase.tabs.results_tab import ResultsTab
    said = []
    for maps in ([_map("A", P_ENTRANCE, 10.0)], [Drift("D", 10.0)]):
        lat = Lattice()
        for e in maps:
            lat.add(e)
        state = AppState()
        state.set_lattice(lat, path=None)
        tab = ResultsTab(state, *[lambda *a, **k: None] * 3)
        tab._open_popup("sync_phase")
        said.append(tab._popups["sync_phase"]._empty_lbl.text())
        tab._popups["sync_phase"].close()
    assert said == ["Run the lattice to see the phase its cavities work at",
                    "No RF or field-map elements in the current lattice"]


def test_the_palette_gap_is_a_gap_card(tmp_path):
    """What is added in the GUI is saved as a TraceWin card, whose gain takes |q|."""
    from linac_gen_gui.interphase.element_factory import make_default

    from linac_gen.io.tracewin_writer import write_tracewin
    gap = make_default("RFGap")
    lat = Lattice()
    lat.add(gap)
    write_tracewin(lat, str(tmp_path / "g.dat"))
    back = parse_tracewin(str(tmp_path / "g.dat"))[0].elements[-1]
    ref = ReferenceParticle(H_MINUS, 10.0, 162.5)
    for g in (gap, back):
        r = ref.copy()
        g.advance_ref(r)
        assert r.w_kin == pytest.approx(10.0 + 0.5 * np.cos(np.radians(30.0)))


def test_a_map_added_from_a_file_works_at_its_entrance_phase(tmp_path):
    from linac_gen_gui.interphase.element_factory import make_field_map_from_file
    z = np.linspace(0.0, 0.06, 61)
    (tmp_path / "cav.edz").write_text("61\n0 6\n" + "\n".join(f"{v:.6g}" for v in np.sin(np.pi * z / 0.06)) + "\n")
    assert make_field_map_from_file("FieldMap", str(tmp_path / "cav.edz")).p_flag == P_ENTRANCE


def test_the_listing_says_which_phase_it_is():
    from linac_gen_gui.interphase.panels.lattice_listing import _card_for
    shown = [_card_for(m)[1].rsplit("  ", 1)[1] for m in (_map("A", P_SYNC, -30.0), _map("B", P_ENTRANCE, 9.4),
                                                         _map("C", P_CLOCK, 20.0), _solenoid())]
    assert [s.split("=")[0] for s in shown] == ["φs", "φ(entrance)", "φ(absolute)", "φ"]
    gaps = [_card_for(RFGap("G", 0.05, 200.0, F, p_flag=p))[1].split("  ")[1] for p in (0, 1)]
    assert gaps == ["φ=200°", "φ(absolute)=200°"]
