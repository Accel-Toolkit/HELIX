"""WP1 — frozen-phase pins.  Thin gap: the entrance-clock pin reproduces
the independent kinematic chain of truth.json in both brackets; None slot
bit-identical; both frequency branches; transport, reset and deepcopy.
Field map: harvest == the lazily calibrated psi of the NCells fixture.
Container children are refused."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from linac_gen.cli import common
from linac_gen.core.beam import Beam
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import H_MINUS, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.drift import Drift
from linac_gen.elements.rf_gap import RFGap
from linac_gen.reliability import PinSet, collect_pins, harvest_pins
from linac_gen.tracking.matrix_tracking import reference_at

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "examples" / "reliability_demo"


@pytest.fixture(scope="module")
def demo():
    with contextlib.redirect_stdout(io.StringIO()):
        lat, cfg, conv = common.load_input(str(DEMO / "reliability_demo.lgproj"))
    truth = json.loads((DEMO / "truth.json").read_text(encoding="utf-8"))
    return lat, cfg, conv, truth


def _pinned(lat, pins: PinSet):
    work = copy.deepcopy(lat)
    for sel, val in pins.overrides:
        common.apply_element_override(work, sel, val)
    return work


def _w_env(lat, cfg):
    return common.result_summary(common.run_envelope_sim(copy.deepcopy(lat), cfg))["ref_w_kin"]


# --------------------------------------------------------------------------
# harvest on the demo deck
# --------------------------------------------------------------------------
def test_harvest_leaves_the_live_lattice_alone_and_pins_equal_truth_clock(demo):
    lat, cfg, _, truth = demo
    pins = harvest_pins(lat, cfg)
    assert all(e.sync_phase_pin is None for e in lat.elements if isinstance(e, RFGap))
    assert set(pins.kinds.values()) == {"clock"} and len(pins) == 4
    assert pins.skipped == ()
    for name, want in truth["nominal"]["clock_at_gap_entrance_deg"].items():
        assert pins.pins[name] == pytest.approx(want, rel=1e-12)
    assert pins.overrides[0][0].startswith("@") and pins.overrides[0][0].endswith(".sync_phase_pin")


def test_pinned_nominal_is_bit_identical_to_unpinned(demo):
    """frozen == rephased on the design lattice (the pin IS the design pass)."""
    lat, cfg, conv, _ = demo
    pins = harvest_pins(lat, cfg)
    work = _pinned(lat, pins)
    a = common.result_summary(common.run_envelope_sim(copy.deepcopy(lat), cfg))
    b = common.result_summary(common.run_envelope_sim(work, cfg))
    assert a == b
    # (a zero-thickness foil: its scattering draws are unseeded until WP6)
    cfg2 = copy.deepcopy(cfg); cfg2.n_particles = 200
    sc = common.make_sc_config(cfg2, conv, {}); st = common.make_step_config(conv, {})
    la = copy.deepcopy(lat); common.apply_element_override(la, "FOIL_001.thickness_ug_cm2", 0.0)
    mp_pins = harvest_pins(lat, cfg2, mode="mp", sc_config=sc, step_config=st)
    lb = _pinned(la, mp_pins)
    rec_a, _ = common.run_mp_sim(la, cfg2, sc, st, seed=7)
    rec_b, _ = common.run_mp_sim(lb, cfg2, sc, st, seed=7)
    assert rec_a.ref_w_kin[-1] == rec_b.ref_w_kin[-1]
    assert np.array_equal(np.asarray(rec_a.sigma_x), np.asarray(rec_b.sigma_x))
    # the two engines round the clock differently: envelope pins on an MP
    # run agree only to ~1e-13 deg (why a bracket is pinned by its own engine)
    for name in pins.pins:
        assert mp_pins.pins[name] == pytest.approx(pins.pins[name], rel=1e-12)
    with pytest.raises(ValueError, match="mode"):
        harvest_pins(lat, cfg2, mode="matrix")


@pytest.mark.parametrize("gap", ["GAP_001", "GAP_002", "GAP_003", "GAP_004"])
def test_frozen_and_rephased_brackets_match_the_kinematic_truth(demo, gap):
    lat, cfg, conv, truth = demo
    pins = harvest_pins(lat, cfg)
    w0 = _w_env(lat, cfg)
    tol = truth["tolerances"]["energy_rel"]
    re = copy.deepcopy(lat); common.apply_element_override(re, f"{gap}.voltage", 0.0)
    fr = _pinned(lat, pins); common.apply_element_override(fr, f"{gap}.voltage", 0.0)
    d_re = w0 - _w_env(re, cfg)
    d_fr = w0 - _w_env(fr, cfg)
    want_re = truth["cavity_off_rephased"][gap]["d_energy_mev"]
    want_fr = truth["cavity_off_frozen"][gap]["d_energy_mev"]
    assert abs(d_re - want_re) <= tol * want_re
    assert abs(d_fr - want_fr) <= tol * want_fr
    if gap != "GAP_004":
        assert abs(d_fr - d_re) > 1e-3        # the brackets differ upstream of the last gap
    # the multiparticle reference sees the same frozen chain
    cfg2 = copy.deepcopy(cfg); cfg2.n_particles = 50
    sc = common.make_sc_config(cfg2, conv, {}); st = common.make_step_config(conv, {})
    rec, _ = common.run_mp_sim(fr, cfg2, sc, st, seed=1)
    d_mp = truth["nominal"]["w_end_mp_ref_mev"] - rec.ref_w_kin[-1]
    assert abs(d_mp - want_fr) <= tol * want_fr


# --------------------------------------------------------------------------
# the element itself
# --------------------------------------------------------------------------
def _ref(f=162.5, phi=0.0):
    return ReferenceParticle(species=PROTON, w_kin=20.0, frequency=f, phi_s=phi)


def test_operating_phase_wrap_and_frequency_jump_refused():
    g = RFGap("g", voltage=1.0, phase=-20.0, frequency=162.5)
    assert g._operating_phase(_ref(phi=123.0)) == -20.0            # unpinned: untouched
    g.sync_phase_pin = 100.0
    assert g._operating_phase(_ref(phi=110.0)) == pytest.approx(-10.0)       # f_gap == f_ref
    assert g._operating_phase(_ref(phi=100.0 + 350.0)) == pytest.approx(-30.0)   # wrap to -10
    # a gap that still has to make a frequency jump of its own: 10 deg late at
    # 162.5 MHz are 20 deg of its clock (a train pins such a gap); the harvest
    # refuses it, since the two engines make the jump at different points
    g2 = RFGap("g2", voltage=1.0, phase=-20.0, frequency=325.0)
    g2.sync_phase_pin = 100.0
    assert g2._operating_phase(_ref(f=162.5, phi=110.0)) == pytest.approx(0.0)
    lat = Lattice(); lat.add(Drift("d", length=100.0)); lat.add(g2)
    from linac_gen.core.config import BeamConfig
    with pytest.raises(NotImplementedError, match="frequency jump"):
        harvest_pins(lat, BeamConfig(species="proton", energy=20.0, frequency=162.5, current=0.0, n_particles=16))
    from linac_gen.elements.lattice_commands import Freq
    ok = Lattice(); ok.add(Drift("d", length=100.0)); ok.add(Freq("f", frequency_mhz=325.0))
    ok.add(RFGap("g3", voltage=1.0, phase=-20.0, frequency=325.0))
    ps = harvest_pins(ok, BeamConfig(species="proton", energy=20.0, frequency=162.5, current=0.0, n_particles=16))
    assert ps.kinds == {"g3": "clock"}


def test_cavities_an_older_version_gave_another_phase():
    """A campaign of HELIX 1.24.1 or older is not continued where one of these is in the line."""
    from linac_gen.elements.field_map import P_CLOCK, P_ENTRANCE, P_SYNC, FieldMap
    from linac_gen.elements.ncells import NCells
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    from linac_gen.io.field_map_data import FieldMapData
    from linac_gen.reliability.pins import cavities_read_otherwise

    def rf(name, p_flag):
        z = np.linspace(0.0, 60.0, 61)
        return FieldMap(name, length=60.0, field_data=FieldMapData(z=z, Ez=np.sin(np.pi * z / 60.0), symmetry="1d"),
                        phase=0.0, frequency=162.5, n_steps=60, p_flag=p_flag)

    lat = Lattice()
    for el in (RFGap("g0", 0.1, -30.0, 162.5, abs_charge=True), RFGap("g1", 0.1, 30.0, 162.5, p_flag=1, abs_charge=True),
               rf("s", P_SYNC), rf("e", P_ENTRANCE), rf("c", P_CLOCK), SuperposedFieldMap("one", [(0.0, rf("o", P_SYNC))]),
               SuperposedFieldMap("two", [(0.0, rf("a", P_SYNC)), (90.0, rf("b", P_SYNC))])):
        lat.add(el)
    assert cavities_read_otherwise(lat, 1) == ["g1", "e", "c", "a", "b"]
    assert cavities_read_otherwise(lat, -1) == ["g0", "g1", "e", "c", "a", "b"]
    lat = Lattice()
    for name, p_flag, sync in (("n0", 0, False), ("n1", 1, False), ("ns", 1, True)):
        lat.add(NCells(name, mode=1, n_cells=2, beta_g=0.1, eot_v_per_m=5e5, theta_s_deg=20.0, p_flag=p_flag,
                       sync_phase=sync, frequency_mhz=325.0))
    # an NCELLS with P = 1 counts its phase in the beam's degrees, where its frequency fits the beam's
    assert [cavities_read_otherwise(lat, 1, f) for f in (162.5, 325.0, 352.21)] == [["n1"], [], []]


def test_unpinned_kick_is_bit_identical_and_records_the_entry_clock():
    def run(pin):
        g = RFGap("g", voltage=1.0, phase=-20.0, frequency=162.5)
        g.sync_phase_pin = pin
        ref = _ref(phi=57.25)
        beam = Beam(ref=ref, n_particles=8, current=0.0)
        beam.particles[:] = np.linspace(-1.0, 1.0, 48).reshape(8, 6)
        g.apply_kick(beam)
        return beam.particles.copy(), ref.w_kin, g._entry_phi_s
    pa, wa, ea = run(None)
    pb, wb, eb = run(57.25)          # pinned at exactly the entry clock: slip 0
    assert np.array_equal(pa, pb) and wa == wb
    assert ea == 57.25 and eb == 57.25
    pc, wc, _ = run(37.25)           # 20 deg late -> fires on crest
    assert wc == pytest.approx(20.0 + 1.0, rel=1e-12)
    assert wa == pytest.approx(20.0 + np.cos(np.radians(-20.0)), rel=1e-12)


def test_matrix_and_advance_ref_follow_the_pin():
    g = RFGap("g", voltage=1.0, phase=-20.0, frequency=162.5)
    ref = _ref(phi=10.0)
    m_free = g.kick_matrix(ref)
    g.sync_phase_pin = 10.0
    assert np.array_equal(g.kick_matrix(ref), m_free)
    g.sync_phase_pin = -10.0             # 20 deg late -> on crest: no longitudinal shear
    m = g.kick_matrix(ref)
    assert m[5, 4] == pytest.approx(0.0, abs=1e-15)
    r = _ref(phi=10.0); g.advance_ref(r)
    assert r.w_kin == pytest.approx(21.0, rel=1e-12) and g._entry_phi_s == 10.0


def test_inverse_kick_uses_the_entrance_clock():
    g = RFGap("g", voltage=1.0, phase=-20.0, frequency=162.5)
    g.sync_phase_pin = 30.0
    ref = _ref(phi=57.0)
    entry = ref.copy()
    beam = Beam(ref=ref, n_particles=6, current=0.0)
    beam.particles[:] = np.linspace(-0.5, 0.5, 36).reshape(6, 6)
    before = beam.particles.copy()
    g.apply_kick(beam)
    g.inverse_kick(beam, entry)
    assert np.allclose(beam.particles, before, rtol=0, atol=1e-12)


def test_pin_transport_reset_and_deepcopy():
    lat = Lattice()
    lat.add(Drift("d", length=100.0))
    lat.add(RFGap("g", voltage=1.0, phase=-20.0, frequency=162.5))
    common.apply_element_override(lat, "@2.sync_phase_pin", "123.5")   # None slot -> float
    g = lat.elements[1]
    assert g.sync_phase_pin == 123.5 and isinstance(g.sync_phase_pin, float)
    if hasattr(g, "reset_run_state"):
        g.reset_run_state()
    assert g.sync_phase_pin == 123.5
    assert copy.deepcopy(lat).elements[1].sync_phase_pin == 123.5
    assert RFGap("h", 1.0, -20.0, 162.5).sync_phase_pin is None       # class default untouched


# --------------------------------------------------------------------------
# field-map branch and the container refusal
# --------------------------------------------------------------------------
def test_field_map_branch_pins_the_lazily_calibrated_psi():
    from linac_gen.core.config import BeamConfig
    from linac_gen.elements.ncells import NCells
    F, BG = 804.96, 0.456630316
    gamma = 1.0 / np.sqrt(1.0 - BG * BG)
    w = (gamma - 1.0) * H_MINUS.mass
    def nc():
        return NCells("c", mode=1, n_cells=8, beta_g=BG, eot_v_per_m=6.8e6,
                      theta_s_deg=-28.0, aperture_mm=15.0, sync_phase=True,
                      frequency_mhz=F)
    lat = Lattice(); lat.add(Drift("d", length=50.0)); lat.add(nc())
    cfg = BeamConfig(species="H-", energy=w, frequency=F, current=0.0, n_particles=16)
    pins = harvest_pins(lat, cfg)
    assert pins.kinds == {"c": "psi"} and pins.overrides[0][0] == "@2.sync_phase_pin"
    assert lat.elements[1].sync_phase_pin is None
    # the value the lazy calibration writes on a tracked pass
    ref = ReferenceParticle(species=H_MINUS, w_kin=w, frequency=F)
    beam = Beam(ref=ref, n_particles=4, current=0.0); beam.particles[:] = 0.0
    c = nc(); c.reset_run_state(); c.track_rk4(beam, c.length)
    assert pins.pins["c"] == pytest.approx(c._sync_offset_deg, rel=1e-12)


@pytest.mark.parametrize("grouped", [False, True], ids=["alone", "in a group"])
@pytest.mark.parametrize("mode", ["envelope", "mp"])
def test_a_map_at_its_entrance_phase_is_held_on_the_design_clock(mode, grouped):
    """A FIELD_MAP card with P = 0: re-phased, it works at its phase however late the beam is; frozen, the beam that
    an upstream cavity no longer accelerates finds it off by its delay, as at a thin gap.  The pin reaches a map that
    overlaps a solenoid's too."""
    from linac_gen.cli.common import apply_element_override
    from linac_gen.core.config import BeamConfig
    from linac_gen.core.particle import PROTON
    from linac_gen.elements.field_map import P_ENTRANCE, FieldMap
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    from linac_gen.io.field_map_data import FieldMapData
    F = 352.21
    z = np.linspace(0.0, 60.0, 61)
    hump = np.sin(np.pi * z / 60.0)

    def line(on=True, late_by=0.0):
        lat = Lattice()
        for name, ke, drift in (("C1", float(on), 50.0), ("C2", 1.0, 2000.0)):
            lat.add(Drift("d" + name, length=drift))
            cavity = FieldMap(name, length=60.0, field_data=FieldMapData(z=z, Ez=4.0 * hump, symmetry="1d"),
                              phase=-190.0 + (late_by if name == "C2" else 0.0), frequency=F, n_steps=60,
                              p_flag=P_ENTRANCE, ke=ke)
            solenoid = FieldMap("S", length=60.0, field_data=FieldMapData(z=z, Bz=0.1 * hump, symmetry="1d"), n_steps=60)
            lat.add(SuperposedFieldMap("G", [(0.0, solenoid), (0.0, cavity)]) if grouped and name == "C2" else cavity)
        return lat

    cfg = BeamConfig(species="proton", energy=3.0, frequency=F, current=0.0, n_particles=8)
    pins = harvest_pins(line(), cfg, mode=mode)
    assert pins.kinds == {"C1": "entrance", "C2": "entrance"} and not pins.skipped
    assert [target for target, _ in pins.overrides] == ["@2.sync_phase_pin", f"@4{'.2' * grouped}.sync_phase_pin"]

    def second(lat):
        ref = ReferenceParticle(species=PROTON, w_kin=3.0, frequency=F)
        a, b = (reference_at(lat, ref, i) for i in (3, 4))
        return a.phi_s, b.w_kin - a.w_kin

    frozen_design, frozen_fault = line(), line(on=False)
    for lat in (frozen_design, frozen_fault):
        for target, value in pins.overrides:
            apply_element_override(lat, target, value)
    clock, gain = second(line())
    assert second(frozen_design)[1] == pytest.approx(gain, abs=1e-12)
    late, rephased = second(line(on=False))
    assert rephased == pytest.approx(gain, rel=5e-3)
    slip = (late - clock + 180.0) % 360.0 - 180.0
    shifted = line(on=False, late_by=slip)             # the same thing said with the card's phase
    assert abs(slip) > 60.0
    assert second(frozen_fault)[1] == pytest.approx(second(shifted)[1], abs=1e-9) != pytest.approx(gain, rel=0.2)


@pytest.mark.parametrize("sync", [True, False], ids=["SET_SYNC_PHASE", "P = 0"])
@pytest.mark.parametrize("beta_g", [0.081, 0.0, -0.081])
def test_an_ncells_held_as_its_design_run_left_it_is_that_run(beta_g, sync):
    """Also one that sizes its cells itself (beta_g <= 0): holding its clock changed their length by 0.03 mm (80 eV).
    Held, it keeps its cells for a slower beam and with an RF error too."""
    from linac_gen.elements.ncells import NCells

    def line(**rf):
        cav = NCells("N", mode=1, n_cells=3, beta_g=beta_g, eot_v_per_m=1.2e6, theta_s_deg=-25.0, p_flag=0,
                     sync_phase=sync, frequency_mhz=162.5)
        for name, value in rf.items():
            setattr(cav, name, value)
        lat = Lattice()
        for el in (Drift("a", 700.0), cav, Drift("b", 10.0)):
            lat.add(el)
        return lat

    ref = ReferenceParticle(species=PROTON, w_kin=3.0, frequency=162.5)
    design, held = line(), line()
    w = reference_at(design, ref, 3).w_kin
    for selector, value in collect_pins(design).overrides:
        common.apply_element_override(held, selector, value)
    assert reference_at(held, ref, 3).w_kin == w
    assert held.elements[1].length == design.elements[1].length
    slow = ReferenceParticle(species=PROTON, w_kin=2.9, frequency=162.5)
    erred = line(voltage_rel=0.1, phase_offset=9.0)
    for selector, value in collect_pins(design).overrides:
        common.apply_element_override(erred, selector, value)
    for lat, r in ((held, slow), (erred, ref)):
        assert reference_at(lat, r, 3).w_kin != pytest.approx(w, abs=1e-3)
        assert lat.elements[1].length == design.elements[1].length


def test_one_map_of_a_group_is_set_by_its_number():
    """``@N.J.attr``: the J-th map, in card order, of the group that is the N-th element."""
    from linac_gen.cli.common import apply_element_override
    a, b = RFGap("a", 1.0, -20.0, 325.0), RFGap("b", 1.0, -20.0, 325.0)
    lat = SimpleNamespace(elements=[Drift("d", length=10.0), SimpleNamespace(name="S", children=[(0.0, a), (5.0, b)])])
    apply_element_override(lat, "@2.2.phase", "-35")
    assert (a.phase, b.phase) == (-20.0, -35.0)
    for selector in ("@2.3.phase", "@2.0.phase", "@1.1.phase", "@2.x.phase", "@3.1.phase"):
        with pytest.raises(ValueError, match="--set"):
            apply_element_override(lat, selector, "0")


# --------------------------------------------------------------------------
# a cavity with SET_SYNC_PHASE, frozen, stays on the RF clock (until 1.24.1 it
# followed the late beam: 59 keV in C2 below, where a thin gap gives 21)
# --------------------------------------------------------------------------
F_MAP, LENGTH = 352.21, 60.0
SYNC_KINDS = ["1-D map", "3-D map", "map in a group", "NCELLS", "NCELLS at its first gap"]


def _cavity(kind, name, phase, *, on=True, clock=None):
    """A cavity at the synchronous phase ``phase``; with ``clock`` the same one written on the RF clock."""
    from linac_gen.elements.field_map import P_CLOCK, P_SYNC, FieldMap
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.elements.ncells import NCells
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    from linac_gen.io.field_map_data import FieldChannel, FieldMapData
    from linac_gen.io.tracewin_geom import Channel
    if "NCELLS" in kind:
        sync = kind == "NCELLS"
        return NCells(name, mode=1, n_cells=2, beta_g=0.08, eot_v_per_m=1.2e6 * on, aperture_mm=20.0, frequency_mhz=F_MAP,
                      theta_s_deg=phase if clock is None else -clock, sync_phase=sync and clock is None,
                      p_flag=0 if clock is None else 1)
    z = np.linspace(0.0, LENGTH, 61)
    ez = 4.0 * np.sin(np.pi * z / LENGTH)
    kw = dict(length=LENGTH, phase=phase if clock is None else clock, frequency=F_MAP, n_steps=60, ke=float(on), kb=float(on),
              p_flag=P_SYNC if clock is None else P_CLOCK)
    if kind == "3-D map":
        g = np.linspace(-20.0, 20.0, 5)
        x, y, e = np.meshgrid(g, g, ez, indexing="ij")
        de = np.gradient(ez, z)[None, None, :]
        fd = FieldMapData(z=z, frequency=F_MAP)
        fd.channels[Channel.RF_E] = FieldChannel(geometry=7, x=g, y=g, z=z, Fx=-x / 2 * de, Fy=-y / 2 * de, Fz=e)
        return FieldMap3D(name, field_data=fd, **kw)
    cavity = FieldMap(name, field_data=FieldMapData(z=z, Ez=ez, symmetry="1d"), **kw)
    if kind != "map in a group":
        return cavity
    solenoid = FieldMap("S" + name, length=LENGTH, n_steps=60,
                        field_data=FieldMapData(z=z, Bz=0.1 * np.sin(np.pi * z / LENGTH), symmetry="1d"))
    return SuperposedFieldMap("G" + name, [(0.0, solenoid), (15.0, cavity)])


def _three(kind, *, on=True, clocks=None):
    """Three cavities 2 m apart; ``on=False``: the first one has failed."""
    lat = Lattice()
    for i, (name, phase) in enumerate((("C1", -30.0), ("C2", -35.0), ("C3", -40.0))):
        lat.add(Drift("D" + name, length=2000.0 if i else 50.0))
        lat.add(_cavity(kind, name, phase, on=on or i > 0, clock=None if clocks is None else clocks[i]))
    return lat


def _energies(lat, species):
    ref = ReferenceParticle(species=species, w_kin=3.0, frequency=F_MAP)
    return np.array([reference_at(lat, ref, i).w_kin for i in (2, 4, 6)])


def _design_run(lat, cfg, mode):
    from linac_gen.cli.common import run_envelope_sim
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    if mode == "envelope":
        return run_envelope_sim(lat, cfg)
    return Simulation(lat, create_beam(cfg, seed=42), space_charge=None).run()


def _particles_out(lat, species):
    from linac_gen.core.simulation import Simulation
    beam = Beam(ReferenceParticle(species=species, w_kin=3.0, frequency=F_MAP), 20, 0.0)
    beam.particles[:, :6] = np.random.default_rng(3).normal(size=(20, 6)) * [1.0, 1.0, 1.0, 1.0, 3.0, 0.005]
    Simulation(lat, beam, space_charge=None).run()
    return beam


@pytest.mark.parametrize("species", [PROTON, H_MINUS], ids=["proton", "H-"])
@pytest.mark.parametrize("mode", ["envelope", "mp"])
@pytest.mark.parametrize("kind", SYNC_KINDS)
def test_a_frozen_cavity_stays_on_the_rf_clock(kind, mode, species):
    from linac_gen.cli.common import apply_element_override
    from linac_gen.core.config import BeamConfig
    cfg = BeamConfig(species=species.name, energy=3.0, frequency=F_MAP, current=0.0, n_particles=8)
    pins = harvest_pins(_three(kind), cfg, mode=mode)
    assert set(pins.kinds) == {"C1", "C2", "C3"} and not pins.skipped
    assert set(pins.kinds.values()) == {"gap1" if "first gap" in kind else "psi"}

    def frozen(on):
        lat = _three(kind, on=on)
        for target, value in pins.overrides:
            apply_element_override(lat, target, value)
        return lat

    # the phase each cavity has on the clock, from what the pins hold
    held = dict(pins.overrides)
    sub = ".2" if "group" in kind else ""
    clocks = [phase - held.get(f"@{i}{sub}.sync_phase_pin", 0.0) - held[f"@{i}{sub}.sync_clock_pin"]
              for i, phase in ((2, -30.0), (4, -35.0), (6, -40.0))]

    # without a fault the frozen machine is the design run, bit for bit in the engine that took the pins
    runs = [_design_run(lat, cfg, mode) for lat in (frozen(True), _three(kind))]
    for key in ("ref_w_kin", "ref_phi_s", "sigma_x", "sigma_phi", "emit_z"):
        assert np.array_equal(*(np.asarray(getattr(r, key)) for r in runs)), key
    design = _energies(_three(kind), species)
    failed, on_clock = _energies(frozen(False), species), _energies(_three(kind, on=False, clocks=clocks), species)
    np.testing.assert_allclose(failed, on_clock, rtol=0, atol=1e-9)
    rephased = _energies(_three(kind, on=False), species)
    gains = np.diff(np.array([failed, rephased, design]), axis=1)
    assert np.all(np.abs(gains[1] - gains[2]) < 0.02 * gains[2])                        # re-phased: as designed
    assert np.abs(gains[0] - gains[2]).max() > 0.25 * gains[2].max()                    # frozen: not
    a, b = (_particles_out(lat, species) for lat in (frozen(False), _three(kind, on=False, clocks=clocks)))
    np.testing.assert_allclose(a.particles[:, :6], b.particles[:, :6], atol=1e-7)
    assert a.ref.w_kin == pytest.approx(failed[-1], abs=1e-9)


def test_a_frozen_synchronous_map_loses_what_a_thin_gap_loses():
    """Two cavities 2 m apart, the first one off: the second gives what a thin gap of its voltage gives."""
    from linac_gen.cli.common import apply_element_override
    from linac_gen.core.config import BeamConfig
    cfg = BeamConfig(species="proton", energy=3.0, frequency=F_MAP, current=0.0, n_particles=8)
    gains = {}
    for kind in ("gap", "1-D map"):
        def line(on, kind=kind):
            lat = Lattice()
            for name, length, live in (("C1", 50.0, on), ("C2", 2000.0, True)):
                lat.add(Drift("D" + name, length=length))
                lat.add(RFGap(name, 0.0678 * live, -30.0, F_MAP) if kind == "gap" else _cavity(kind, name, -30.0, on=live))
            return lat
        lat = line(False)
        for target, value in harvest_pins(line(True), cfg).overrides:
            apply_element_override(lat, target, value)
        ref = ReferenceParticle(species=PROTON, w_kin=3.0, frequency=F_MAP)
        gains[kind] = 1e3 * (reference_at(lat, ref, 4).w_kin - reference_at(lat, ref, 3).w_kin)
    assert gains["gap"] == pytest.approx(21.2, abs=0.1)
    assert gains["1-D map"] == pytest.approx(gains["gap"], rel=0.06)                    # (was 59.3)


def test_collect_pins_reaches_the_maps_of_a_group():
    child = _cavity("1-D map", "kid", -30.0)
    child._sync_offset_deg, child._phi_s_at_entrance = 1.0, 250.0
    lat = SimpleNamespace(elements=[Drift("d", length=10.0),
                                    SimpleNamespace(name="S", children=[(0.0, Drift("x", 1.0)), (0.0, child)])])
    got = collect_pins(lat)
    assert got.overrides == (("@2.2.sync_phase_pin", 1.0), ("@2.2.sync_clock_pin", 250.0))
    assert got.pins == {"kid": 1.0} and got.clocks == {"kid": 250.0} and got.kinds == {"kid": "psi"}
    lat2 = SimpleNamespace(elements=[Drift("d", length=10.0),
                                     SimpleNamespace(name="S", children=[(0.0, Drift("x", 1.0))])])
    assert collect_pins(lat2) == PinSet()


def test_collect_pins_reports_uncalibrated_cavities_as_skipped():
    from linac_gen.elements.ncells import NCells
    c = NCells("c", mode=1, n_cells=2, beta_g=0.4, eot_v_per_m=1e6,
               theta_s_deg=-30.0, aperture_mm=15.0, sync_phase=True,
               frequency_mhz=325.0)
    g = RFGap("g", 1.0, -20.0, 325.0)
    lat = SimpleNamespace(elements=[c, g])
    ps = collect_pins(lat)                    # no design pass ran
    assert ps.skipped == ("c", "g") and len(ps) == 0
