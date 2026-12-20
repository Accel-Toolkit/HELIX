"""Bunches that lose energy in one cavity reach the next ones late.  The RF of a machine
runs on a clock, so each cavity has to find them late, whichever way its card gives the
phase; and the beam loading has to take energy from the beam, whichever way the phase
is counted."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from linac_gen.cli.common import apply_element_override, build_ref
from linac_gen.core.config import BeamConfig
from linac_gen.core.lattice import Lattice
from linac_gen.core.simulation import Simulation
from linac_gen.distributions.factory import create_beam
from linac_gen.elements.drift import Drift
from linac_gen.elements.field_map import P_CLOCK, P_ENTRANCE, P_SYNC, FieldMap
from linac_gen.elements.lattice_commands import Freq, SetBeamPhaseError, SetReferenceEnergy
from linac_gen.elements.ncells import NCells
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.elements.rf_gap import RFGap
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel
from linac_gen.pic.macrocharge import macro_charge_coulombs
from linac_gen.tracking.matrix_tracking import reference_at
from linac_gen.train import (
    FastPulseRunner,
    PulsePattern,
    TrainConfig,
    TrainPhysics,
    TrainRunner,
    run_train,
)
from linac_gen.train.replay import overrides_for_tracked_slot
from linac_gen.train.results import load_train_results

F = 162.5
PHASES = (-30.0, -40.0, -20.0)


def _cfg(species="proton", n=8):
    return BeamConfig(species=species, energy=3.0, frequency=F, current=5.0, n_particles=n, distribution="waterbag",
                      emit_nx=0.05, alpha_x=0.0, beta_x=0.4, emit_ny=0.05, alpha_y=0.0, beta_y=0.4,
                      emit_z=0.02, alpha_z=0.0, beta_z=1.2)


def _map(name, p_flag, phase, f=F, amp=6.0, **kw):
    z = np.linspace(0.0, 40.0, 41)
    return FieldMap(name, length=40.0, field_data=FieldMapData(z=z, Ez=amp * np.sin(np.pi * z / 40.0), symmetry="1d"),
                    phase=phase, frequency=f, n_steps=40, p_flag=p_flag, **kw)


def _ncells(name, p_flag, theta, sync=False, beta_g=0.081):
    return NCells(name, mode=1, n_cells=3, beta_g=beta_g, eot_v_per_m=1.5e6, theta_s_deg=theta, p_flag=p_flag,
                  sync_phase=sync, frequency_mhz=F)


def _gap(name, p_flag, phase, f=F, **kw):
    return RFGap(name, 0.15, phase, f, p_flag=p_flag, **{"abs_charge": True, **kw})


def _pair(name, p_flag, phase, at=0.0, **kw):
    """A group: an RF map that starts at ``at`` mm and a second, weaker one on the line's clock at the other end."""
    return SuperposedFieldMap(name, [(at, _map(name + "a", p_flag, phase)),
                                     (60.0 - at, _map(name + "b", P_CLOCK, 40.0, amp=1.5))], **kw)


def _line(cavities, freq=None, before=()):
    lat = Lattice()
    for el in (Drift("D0", 90.0), *before, cavities[0], Drift("D1", 1500.0), Quadrupole("Q", length=100.0, gradient=0.5),
               Drift("D2", 1400.0), *([Freq("F2", freq)] if freq else []), cavities[1], Drift("D3", 2000.0), cavities[2],
               Drift("D4", 50.0)):
        lat.add(el)
    return lat


def _cavities(lat):
    return [i for i, el in enumerate(lat.elements) if isinstance(el, (RFGap, NCells, FieldMap, SuperposedFieldMap))]


#: name -> (cavity n at phase ph, the same cavity with its phase x on the clock, sign of the clock in x)
KINDS = {
    "gap": (lambda n, ph: _gap(n, 0, ph), lambda n, x: _gap(n, 1, x)),
    "signed gap": (lambda n, ph: _gap(n, 0, ph, abs_charge=False), lambda n, x: _gap(n, 1, x, abs_charge=False)),
    "gap of twice the frequency": (lambda n, ph: _gap(n, 0, ph, f=F if n == "C1" else 2 * F),
                                   lambda n, x: _gap(n, 1, x, f=F if n == "C1" else 2 * F)),
    "NCELLS": (lambda n, ph: _ncells(n, 0, ph), lambda n, x: _ncells(n, 1, x)),
    "synchronous NCELLS": (lambda n, ph: _ncells(n, 0, ph, sync=True), lambda n, x: _ncells(n, 1, x)),
    "map": (lambda n, ph: _map(n, P_ENTRANCE, ph), lambda n, x: _map(n, P_CLOCK, x)),
    "synchronous map": (lambda n, ph: _map(n, P_SYNC, ph), lambda n, x: _map(n, P_CLOCK, x)),
    "synchronous map in a group": (lambda n, ph: _pair(n, P_SYNC, ph), lambda n, x: _pair(n, P_CLOCK, x)),
    "map that starts inside a group": (lambda n, ph: _pair(n, P_ENTRANCE, ph, at=60.0), lambda n, x: _pair(n, P_CLOCK, x, at=60.0)),
    # (its phase counts from the group's start: the flight to the map is the design bunch's)
    "P = 1 card inside a group": (lambda n, ph: _pair(n, P_CLOCK, ph, at=60.0, clock_at_start=True),
                                  lambda n, x: _pair(n, P_CLOCK, x, at=60.0)),
    "NCELLS sized to the beam": (lambda n, ph: _ncells(n, 0, ph, beta_g=0.0), lambda n, x: _ncells(n, 1, x, beta_g=0.0)),
}


def _on_the_clock(design, build, ref):
    """The cavities of ``design`` with the phase each worked at written on the RF clock."""
    out = []
    for i in _cavities(design):
        at, el = reference_at(design, ref, i), design.elements[i]
        clock = at.phi_s
        if not isinstance(el, RFGap):
            el.reset_run_state()
            el.advance_ref(at.copy())
        if isinstance(el, RFGap):                                  # clock - x, x in degrees of the beam's frequency
            x = (at.clock_scale(el.frequency) * clock - el._operating_phase(at)) * F / el.frequency
        elif isinstance(el, NCells):
            x = el._phi_s_at_gap1 - (el.theta_s_deg - (el._sync_offset_deg or 0.0))
        else:                                                      # x + clock
            m = el.children[0][1] if isinstance(el, SuperposedFieldMap) else el
            x = (math.degrees(el._child_phase_rad(m, at, clock)) if m is not el
                 else m.phase - m._sync_offset_deg if m.p_flag == P_SYNC
                 else m.phase + (180.0 if ref.species.charge < 0 else 0.0)) - clock
        out.append(build(el.name, x))
    return out


def _sidecar(tmp_path, pattern="C1", **over):
    p = tmp_path / "cav.json"
    p.write_text(json.dumps({pattern: {**dict(r_over_q=2e4, q_loaded=5e6), **over}}))
    return str(p)


def _tc(side, mode="mp", rle="1*5 0*3 1*2", **kw):
    return TrainConfig(bunch_frequency_MHz=F, pattern=PulsePattern.from_rle(rle), mode=mode,
                       physics=TrainPhysics(beam_loading=True), cavity_params=side, **kw)


def _exits(res):
    """Per bunch: the energy behind every element, MeV."""
    return np.array([[r.ref_w_kin[i] for i in r.element_exit_idx] for r in res.bunch_results])


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("species", ["proton", "H-"])
@pytest.mark.parametrize("kind", KINDS)
def test_every_cavity_finds_a_late_bunch_late(tmp_path, kind, species):
    """The train through cavities phased on the arrival of the design bunch is the train
    through the same cavities with their phases written on the RF clock."""
    build, on_clock = KINDS[kind]
    cfg = _cfg(species)
    design = _line([build(f"C{k}", ph) for k, ph in enumerate(PHASES, 1)])
    same = _line(_on_the_clock(design, on_clock, build_ref(cfg)))
    side = _sidecar(tmp_path, v_design_MV=0.15, phi_s_deg=-30.0)
    a, b = (TrainRunner(lat, cfg, _tc(side)).run() for lat in (design, same))
    np.testing.assert_allclose(_exits(a), _exits(b), rtol=1e-9)
    second = _cavities(design)[1]
    gain = np.diff(_exits(a), axis=1)[:, second - 1] - (a.design_result.ref_w_kin[a.design_result.element_exit_idx[second]]
                                                         - a.design_result.ref_w_kin[a.design_result.element_exit_idx[second - 1]])
    assert abs(gain[-1]) > 1e-4                         # MeV: the second cavity answers to the delay
    assert all(getattr(e, pin, None) is None for lat in (design, same) for el in lat.elements
               for e in [c for _z, c in getattr(el, "children", None) or ()] or [el]
               for pin in ("sync_phase_pin", "sync_clock_pin"))


# ---------------------------------------------------------------- the sign of the loading
ALONE = {
    "gap": lambda q, cl: _gap("C1", 0, -30.0),
    "signed gap": lambda q, cl: _gap("C1", 0, -30.0 if q > 0 else 150.0, abs_charge=False),
    "gap, P = 1": lambda q, cl: _gap("C1", 1, cl + 30.0),
    "signed gap, P = 1": lambda q, cl: _gap("C1", 1, cl + (30.0 if q > 0 else -150.0), abs_charge=False),
    "NCELLS": lambda q, cl: NCells("C1", mode=1, n_cells=1, beta_g=0.08, eot_v_per_m=2e6, theta_s_deg=-30.0, p_flag=0, frequency_mhz=F),
    "NCELLS, P = 1": lambda q, cl: NCells("C1", mode=1, n_cells=1, beta_g=0.08, eot_v_per_m=2e6, theta_s_deg=0.0, p_flag=1, frequency_mhz=F),
    "gap with a negative voltage": lambda q, cl: RFGap("C1", -0.15, 150.0, F, abs_charge=True),
    "signed gap with a negative voltage": lambda q, cl: RFGap("C1", -0.15, 150.0 if q > 0 else -30.0, F),
}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("mode", ["mp", "fast"])
@pytest.mark.parametrize("species", ["proton", "H-"])
@pytest.mark.parametrize("kind", ALONE)
def test_the_loading_takes_energy_from_the_beam(tmp_path, kind, species, mode):
    """A bunch loses q^2 w (R/Q)/4 to the field it leaves behind, at any phase, charge and P
    of the card, and the next ones more.  With P = 1 the clock minus the card's phase is
    what the beam sees, so what the loading adds to it has to come off the card's."""
    cfg = _cfg(species)
    ref = build_ref(cfg)
    before = Lattice()
    before.add(Drift("D0", 90.0))
    clock = reference_at(before, ref, 1).phi_s

    def line():
        lat = Lattice()
        cav = ALONE[kind](ref.species.charge, clock)
        if kind == "NCELLS, P = 1":                    # 30 deg before the crest at its gap
            at = reference_at(before, ref, 1)
            cav.advance_ref(at)
            cav.theta_s_deg = cav._phi_s_at_gap1 + 30.0
        for el in (Drift("D0", 90.0), cav, Drift("D1", 50.0)):
            lat.add(el)
        return lat

    res = run_train(line(), cfg, _tc(_sidecar(tmp_path), mode, rle="1*6"))
    if mode == "fast":
        lost = res.fast.w_design_exit_MeV - res.fast.w_exit_MeV
        assert res.fast.cavities[0].phi_s_deg == pytest.approx(-30.0)
    else:
        lost = res.design_result.ref_w_kin[-1] - _exits(res)[:, -1]
        assert res.cavity_table[0]["phi_s_deg"] == pytest.approx(-30.0)
    assert res.cavity_table[0]["dw_design_MeV"] > 0.0   # it accelerates: the same working point for all
    own = macro_charge_coulombs(cfg.current, F, 1) * 2 * math.pi * F * 1e6 * 2e4 / 4 * 1e-6
    assert lost[0] == pytest.approx(own, rel=1e-4)
    assert np.all(np.diff(lost) > 0.9 * own)


@pytest.mark.filterwarnings("ignore:Tracking a bunched beam")
@pytest.mark.parametrize("given", [None, 150.0, -30.0], ids=["derived", "the gap's own", "the synchronous phase"])
def test_the_phase_in_the_sidecar_may_be_either_one_of_a_signed_gap(tmp_path, given, recwarn):
    """H- in a gap that takes the signed charge is accelerated at 150 deg: its synchronous phase is -30."""
    lat = Lattice()
    for el in (Drift("D0", 90.0), _gap("C1", 0, 150.0, abs_charge=False), Drift("D1", 50.0)):
        lat.add(el)
    side = _sidecar(tmp_path, **({} if given is None else {"phi_s_deg": given}))
    res = run_train(lat, _cfg("H-"), _tc(side, rle="1*3"))
    lost = res.design_result.ref_w_kin[-1] - _exits(res)[:, -1]
    assert res.cavity_table[0]["dw_design_MeV"] > 0.0 and np.all(np.diff(lost, prepend=0.0) > 1e-5)
    assert math.cos(math.radians(res.cavity_table[0]["phi_s_deg"] + 30.0)) == pytest.approx(1.0)
    assert not [w for w in recwarn if "gives it energy" in str(w.message)]


def test_a_phase_in_the_sidecar_that_contradicts_the_cavity_is_said(tmp_path):
    lat = Lattice()
    for el in (Drift("D0", 90.0), _map("C1", P_SYNC, -30.0), Drift("D1", 50.0)):
        lat.add(el)
    with pytest.warns(UserWarning, match="C1 changes the energy by .* MeV on the design pass, at a synchronous phase of 150"):
        run_train(lat, _cfg(), _tc(_sidecar(tmp_path, phi_s_deg=150.0), rle="1*2"))


# ---------------------------------------------------------------- what is held, and for whom
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_an_ncells_that_sizes_its_cells_keeps_them_for_every_bunch(tmp_path):
    for beta_g in (0.0, -0.081):
        lat = _line([_gap("C1", 0, -30.0), _ncells("N", 0, -25.0, beta_g=beta_g), _ncells("M", 1, 20.0, beta_g=beta_g)])
        cells, lengths = [el for el in lat.elements if isinstance(el, NCells)], []
        runner = TrainRunner(lat, _cfg(), _tc(_sidecar(tmp_path, r_over_q=2e5), rle="1*4"))
        runner.progress_callback = lambda _i, _n, into=lengths, of=cells: into.append([el.length for el in of])
        res = runner.run()
        s = res.design_result.s[-1]
        assert lengths == [lengths[0]] * 4 and all(r.s[-1] == pytest.approx(s, abs=1e-9) for r in res.bunch_results)
        assert sum(pin.endswith(".cells_pin") for pin, _v in res.pin_overrides) == 2
        assert all(el.cells_pin is None for el in cells)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("loading", [False, True], ids=["no physics", "loading, next to none"])
def test_the_machine_of_an_error_seed_is_held_with_its_phase_correction(tmp_path, loading):
    """A SET_BEAM_PHASE_ERROR 0 card gives the cavities behind it a correction of the clock: the hold counted it twice
    (up to 5.5 keV, with no physics on 12 keV)."""
    def line():
        card = SetBeamPhaseError("PE", dphi_deg=0.0)
        card.rephase_deg, card.rephased = 3.0, True
        return _line([_gap("C1", 0, -30.0), _map("C2", P_SYNC, -40.0), _ncells("C3", 0, -20.0)], before=[card])

    tc = TrainConfig(bunch_frequency_MHz=F, pattern=PulsePattern.from_rle("1*2"), mode="mp",
                     physics=TrainPhysics(beam_loading=loading),
                     cavity_params=_sidecar(tmp_path, r_over_q=2e-6) if loading else None)
    res = TrainRunner(line(), _cfg(), tc).run()
    single = Simulation(line(), create_beam(_cfg(), seed=tc.seed), space_charge=None).run()
    for r in res.bunch_results:
        assert r.ref_w_kin[-1] == (pytest.approx(single.ref_w_kin[-1], abs=1e-9) if loading else single.ref_w_kin[-1])


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("mode", ["mp", "fast"])
def test_one_object_at_several_places_is_held_at_each(tmp_path, mode):
    """A lattice built in Python may hold the same gap three times: each place has a clock of its own (they all got the
    last one's: 241 keV).  The lattice comes back with its one gap."""
    def run(cavities):
        lat = _line(cavities)
        res = run_train(lat, _cfg(), _tc(_sidecar(tmp_path), mode))
        return lat, (res.fast.w_exit_MeV if mode == "fast" else _exits(res)[:, -1]) - res.design_result.ref_w_kin[-1]

    one = _gap("C1", 0, -30.0)
    shared, a = run([one] * 3)
    _lat, b = run([_gap("C1", 0, -30.0) for _ in range(3)])
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    assert [shared.elements[i] is one for i in _cavities(shared)] == [True] * 3
    assert one.sync_phase_pin is None and one.voltage_rel == 0.0 and one.phase_offset == 0.0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_pins_the_caller_had_set_go_into_a_replay(tmp_path, recwarn):
    """They stay on the lattice, and a replay on another one needs them (26.6 keV)."""
    def line():
        return _line([_gap("C1", 0, -30.0), _gap("C2", 0, -40.0), _map("C3", P_SYNC, -20.0)])

    lat, cfg = line(), _cfg()
    clock = [reference_at(lat, build_ref(cfg), i).phi_s for i in _cavities(lat)]
    for i, at in zip(_cavities(lat)[:2], clock, strict=False):
        lat.elements[i].sync_phase_pin = at + 15.0
    tc = _tc(_sidecar(tmp_path))
    res = TrainRunner(lat, cfg, tc).run()
    assert [lat.elements[i].sync_phase_pin for i in _cavities(lat)[:2]] == [at + 15.0 for at in clock[:2]]
    fresh = line()
    for selector, value in overrides_for_tracked_slot(res, res.slots[-1]):
        apply_element_override(fresh, selector, value)
    again = Simulation(fresh, create_beam(cfg, seed=tc.seed), space_charge=None).run()
    assert again.ref_w_kin[-1] == res.bunch_results[-1].ref_w_kin[-1]
    assert not [w for w in recwarn if "reached no cavity" in str(w.message)]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_file_with_pins_an_older_version_does_not_know_stops_its_replay(tmp_path):
    """HELIX 1.24.1 replays psi_by_index alone and refuses a file that names unindexed pins."""
    import h5py
    for kind, known in (("gap", True), ("synchronous map", False), ("map that starts inside a group", False)):
        lat = _line([KINDS[kind][0](f"C{k}", ph) for k, ph in enumerate(PHASES, 1)])
        res = TrainRunner(lat, _cfg(), _tc(_sidecar(tmp_path, v_design_MV=0.15, phi_s_deg=-30.0), rle="1*2")).run()
        path = str(tmp_path / f"{known}.h5")
        res.save_hdf5(path)
        with h5py.File(path) as f:
            assert (f["train/pins/unindexed_name"].shape[0] == 0) == known
        loaded = load_train_results(path)
        assert loaded.pins_unindexed == [] and loaded.pin_overrides == res.pin_overrides


def test_a_replay_of_an_older_versions_file_says_so(tmp_path, recwarn):
    """It read some cavity phases otherwise: the replay may not repeat what the file holds."""
    import h5py
    lat = _line([KINDS["gap"][0](f"C{k}", ph) for k, ph in enumerate(PHASES, 1)])
    res = TrainRunner(lat, _cfg(), _tc(_sidecar(tmp_path, v_design_MV=0.15, phi_s_deg=-30.0), rle="1*2")).run()
    path = str(tmp_path / "t.h5")
    res.save_hdf5(path)
    for old in (False, True):
        if old:
            with h5py.File(path, "a") as f:
                del f["train"].attrs["phase_rules"]
        recwarn.clear()
        again = overrides_for_tracked_slot(load_train_results(path), res.slots[-1])
        assert again == overrides_for_tracked_slot(res, res.slots[-1])
        assert len([w for w in recwarn if "1.24.1 or older" in str(w.message)]) == old


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_fast_mode_passes_a_curved_group(tmp_path):
    """Maps that bend the beam (SUPERPOSE_MAP_OUT) take a slower bunch over another path: its delay changes with it."""
    from linac_gen.elements.curved_field_map import CurvedFieldMapCluster
    from linac_gen.elements.field_map_3d import FieldMap3D

    def bend():
        g, z = np.linspace(-200.0, 200.0, 9), np.linspace(0.0, 400.0, 41)
        data = FieldMapData(z=z)
        data.channels.clear()
        by = np.full((9, 9, 41), 0.3)
        data.channels[Channel.STAT_B] = FieldChannel(geometry=7, x=g, y=g, z=z, Fx=0 * by, Fy=by, Fz=0 * by)
        child = FieldMap3D("B", length=400.0, field_data=data, n_steps=40, aperture=0.0)
        return CurvedFieldMapCluster("BEND", [(0.0, child)], placements=[(0.0,) * 6], exit_frame=(380.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    ratio = []
    for r_over_q in (2e3, 2e2):
        dev = []
        for mode in ("mp", "fast"):
            lat = Lattice()
            for el in (Drift("D0", 90.0), _gap("C1", 0, -30.0), Drift("D1", 50.0), bend(), Drift("D2", 50.0),
                       _gap("C2", 0, -90.0), Drift("D3", 50.0)):
                lat.add(el)
            res = run_train(lat, _cfg(n=1), _tc(_sidecar(tmp_path, r_over_q=r_over_q), mode), sc_config="off")
            out = res.fast.w_exit_MeV if mode == "fast" else _exits(res)[:, -1]
            dev.append(np.asarray(out) - res.design_result.ref_w_kin[-1])
        ratio.append(np.max(np.abs(dev[1] / dev[0] - 1.0)))
    assert max(ratio) < 1e-2 and ratio[1] < 0.3 * ratio[0] + 1e-6


# ---------------------------------------------------------------- the fast mode and the replay
FAST = {**{k: v[0] for k, v in KINDS.items()},
        "map on the clock": lambda n, ph: _map(n, P_CLOCK, ph),
        "NCELLS on the clock": lambda n, ph: _ncells(n, 1, ph)}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("pattern", ["C1", "C*"])
@pytest.mark.parametrize("species", ["proton", "H-"])
@pytest.mark.parametrize("kind", FAST)
def test_the_fast_mode_counts_the_delays(tmp_path, kind, species, pattern):
    """Its ledger gives the tracked energies: exactly for thin gaps, to first order in the
    loading for the rest (a tenth of the loading, a tenth of the relative error)."""
    cfg = _cfg(species)
    worst, off = [], []
    for r_over_q in (2e3, 2e2):
        side = _sidecar(tmp_path, pattern, v_design_MV=0.15, phi_s_deg=-30.0, r_over_q=r_over_q)
        lat = _line([FAST[kind](f"C{k}", ph) for k, ph in enumerate(PHASES, 1)], freq=2 * F if kind == "gap" else None)
        track, fast = TrainRunner(lat, cfg, _tc(side)).run(), FastPulseRunner(lat, cfg, _tc(side, "fast")).run()
        dev = _exits(track)[:, -1] - track.design_result.ref_w_kin[-1]
        ledger = np.asarray(fast.fast.w_exit_MeV) - fast.fast.w_design_exit_MeV
        off.append(np.max(np.abs(ledger - dev)))
        worst.append(off[-1] / np.max(np.abs(dev)))
        assert fast.pin_overrides == track.pin_overrides
    if "gap" in kind:
        assert max(off) < 1e-10 and worst[0] < 1e-7              # MeV: rounding
    else:
        assert worst[0] < 0.1 and worst[1] < 0.2 * worst[0] + 1e-9


def _electrostatic():
    z = np.linspace(0.0, 40.0, 41)
    data = FieldMapData(z=z)
    data.channels.clear()
    data.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=1.5 * np.sin(np.pi * z / 40.0))
    return FieldMap("ESTAT", length=40.0, field_data=data, n_steps=40)


#: What may stand between the cavities, and whether the ledger is exact for it.
BETWEEN = {
    "a phase error card": (lambda: [SetBeamPhaseError("P", dphi_deg=8.0)], True),
    "a frequency card": (lambda: [Freq("f", 325.0)], True),
    "an energy card": (lambda: [SetReferenceEnergy("E", 0.02, shift=True)], True),
    "a gap off its frequency": (lambda: [_gap("X", 0, -40.0, frequency_offset=0.01)], True),
    "an electrostatic map": (lambda: [_electrostatic()], False),
    "a map with errors": (lambda: [_map("X", P_SYNC, -35.0, voltage_rel=0.05, phase_offset=4.0, dx=1.0, tilt_deg=3.0)], False),
    "an NCELLS sized to the beam": (lambda: [_ncells("X", 0, -25.0, beta_g=0.0)], False),
    "an NCELLS sized to beta_g": (lambda: [_ncells("X", 0, -25.0, sync=True, beta_g=-0.081)], False),
}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("loaded", ["C1", "[CX]*"], ids=["first cavity loaded", "all loaded"])
@pytest.mark.parametrize("what", BETWEEN)
def test_the_fast_mode_passes_what_stands_between_the_cavities(tmp_path, what, loaded):
    build, exact = BETWEEN[what]
    f = 2 * F if what == "a frequency card" else F
    cfg, worst = _cfg("H-"), []
    for r_over_q in (2e3, 2e2):
        side = _sidecar(tmp_path, loaded, v_design_MV=0.15, phi_s_deg=-30.0, r_over_q=r_over_q, detuning_Hz=300.0)
        dev = []
        for mode in ("mp", "fast"):
            lat = Lattice()
            for el in (Drift("D0", 90.0), _gap("C1", 0, -30.0), Drift("D1", 1500.0), *build(), Drift("D2", 1200.0),
                       _gap("C2", 0, -35.0, f=f), Drift("D3", 800.0), _gap("C3", 0, -20.0, f=f), Drift("D4", 50.0)):
                lat.add(el)
            res = run_train(lat, cfg, _tc(side, mode), sc_config="off")
            out = res.fast.w_exit_MeV if mode == "fast" else _exits(res)[:, -1]
            dev.append(np.asarray(out) - res.design_result.ref_w_kin[-1])
        worst.append(np.max(np.abs(dev[1] - dev[0])) / np.max(np.abs(dev[0])))
    if exact:
        assert max(worst) < 1e-6
    else:
        assert worst[0] < 0.02 and worst[1] < 0.2 * worst[0] + 1e-9


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_fast_mode_behind_an_rfq(tmp_path):
    """The last cells of an RFQ in front of two gaps, the first one loaded.  What the RFQ loses does not load the gap
    in the tracked train; the fast mode counts the whole bunch."""
    from pathlib import Path

    from linac_gen.io.tracewin_parser import parse_tracewin
    deck = Path(__file__).resolve().parents[2] / "examples" / "rfq_demo" / "rfq_demo.dat"
    rfq = parse_tracewin(str(deck))[0]
    first = len(rfq.elements) - 20
    start = reference_at(rfq, build_ref(BeamConfig(species="H-", energy=0.03, frequency=F, current=5.0)), first)
    dev = []
    for mode in ("mp", "fast"):
        lat = parse_tracewin(str(deck))[0]
        del lat.elements[:first]
        for el in (Drift("a", 300.0), _gap("C1", 0, -30.0), Drift("b", 1500.0), _gap("C2", 0, -30.0), Drift("c", 100.0)):
            lat.add(el)
        cfg = BeamConfig(species="H-", energy=start.w_kin, frequency=F, current=5.0, n_particles=8, distribution="waterbag",
                         emit_nx=1e-4, alpha_x=0.0, beta_x=0.05, emit_ny=1e-4, alpha_y=0.0, beta_y=0.05,
                         emit_z=1e-5, alpha_z=0.0, beta_z=1.2)
        res = run_train(lat, cfg, _tc(_sidecar(tmp_path), mode, rle="1*4"), sc_config="off")
        out = res.fast.w_exit_MeV if mode == "fast" else _exits(res)[:, -1]
        dev.append(np.asarray(out) - res.design_result.ref_w_kin[-1])
    through = res.design_result.transmission[-1] / 100.0
    assert 0.2 < through <= 1.0 and np.abs(dev[0]).min() > 1e-6
    np.testing.assert_allclose(dev[1] * through, dev[0], rtol=2e-2)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("kind", ["gap", "NCELLS", "synchronous map in a group"])
def test_a_replayed_bunch_is_the_tracked_one(tmp_path, kind):
    """The pins of every cavity, of the maps in a group too, go with a bunch into its replay,
    through a results file as well."""
    cfg = _cfg()

    def line():
        return _line([KINDS[kind][0](f"C{k}", ph) for k, ph in enumerate(PHASES, 1)])

    tc = _tc(_sidecar(tmp_path, v_design_MV=0.15, phi_s_deg=-30.0))
    res = TrainRunner(line(), cfg, tc).run()
    path = str(tmp_path / "train.h5")
    res.save_hdf5(path)
    loaded = load_train_results(path)
    assert loaded.pin_overrides == res.pin_overrides and len(res.pin_overrides) >= 3
    for r in (res, loaded):
        lat = line()
        for selector, value in overrides_for_tracked_slot(r, res.slots[-1]):
            apply_element_override(lat, selector, value)
        again = Simulation(lat, create_beam(cfg, seed=tc.seed), space_charge=None).run()
        assert again.ref_w_kin[-1] == res.bunch_results[-1].ref_w_kin[-1]
        assert np.array_equal(again.sigma_x, res.bunch_results[-1].sigma_x)
