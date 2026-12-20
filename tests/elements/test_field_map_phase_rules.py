"""The three ways a field map's ``phase`` sets its RF phase (``p_flag``), in every path that tracks one.

``P_CLOCK`` adds it to the line's running clock with the signed charge, ``P_SYNC`` takes it as the synchronous phase,
``P_ENTRANCE`` as the RF phase at the map's own entrance with |q| (a TraceWin card with P = 0; the rules are pinned
against TraceWin in ``tests/io/test_tracewin_phase_rules.py``).  So a ``P_ENTRANCE`` map does not depend on the clock
it is entered at nor on the sign of the charge, and equals a ``P_CLOCK`` map whose phase has the clock taken off (and
half a turn for a negative charge): that ties it to the long-tested path, whole map and slices, 1-D and 3-D, alone and
in a group, forward and back.
"""
import copy
import warnings

import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import H_MINUS, Particle
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.core.step_config import StepConfig
from linac_gen.elements import field_map_3d
from linac_gen.elements.drift import Drift
from linac_gen.elements.field_map import (
    P_CLOCK,
    P_ENTRANCE,
    P_SYNC,
    FieldMap,
    card_p,
    p_flag_of_card,
    synchronous_phase_deg,
)
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel
from linac_gen.tracking.envelope import EnvelopeSolver

F, L, W0 = 352.21, 60.0, 3.0
TWISS = dict(alpha_x=0.0, beta_x=1.0, emit_x=0.2, alpha_y=0.0, beta_y=1.0, emit_y=0.2, alpha_z=0.0, beta_z=1.0,
             emit_z=0.2)
KINDS = ["1-D", "3-D", "3-D, dkd", "group", "group, 3-D", "group, early"]


def _ref(charge=1, phi_s=0.0, frequency=F, w=W0):
    return ReferenceParticle(Particle(H_MINUS.mass, charge, "test"), w, frequency, phi_s=phi_s)


def _map(kind, p_flag, phase, name="FM", **kw):
    z = np.linspace(0.0, L, 61)
    ez = 4.0 * np.sin(np.pi * z / L)
    args = dict(length=L, phase=phase, frequency=F, n_steps=60, p_flag=p_flag, **kw)
    if "3-D" not in kind:
        return FieldMap(name, field_data=FieldMapData(z=z, Ez=ez, symmetry="1d"), **args)
    g = np.linspace(-20.0, 20.0, 5)
    x, y, e = np.meshgrid(g, g, ez, indexing="ij")
    de = np.gradient(ez, z)[None, None, :]
    fd = FieldMapData(z=z, frequency=F)
    fd.channels[Channel.RF_E] = FieldChannel(geometry=7, x=g, y=g, z=z, Fx=-x / 2 * de, Fy=-y / 2 * de, Fz=e)
    fd.channels[Channel.RF_B] = FieldChannel(geometry=7, x=g, y=g, z=z, Fx=2e-4 * y * e, Fy=-2e-4 * x * e, Fz=0 * e)
    return FieldMap3D(name, field_data=fd, **args)


def _solenoid():
    z = np.linspace(0.0, 2 * L, 121)
    return FieldMap("SOL", length=2 * L, field_data=FieldMapData(z=z, Bz=0.2 * np.sin(np.pi * z / (2 * L)) ** 2,
                                                                  symmetry="1d"), frequency=F, n_steps=120)


def _start(kind):
    """Where the RF map starts in its element (mm): 70 mm into a group, or 10 mm before one."""
    return 0.0 if "group" not in kind else -10.0 if "early" in kind else 70.0


def _element(kind, p_flag, phase):
    """The map alone, or in a group with a solenoid map."""
    m = _map(kind, p_flag, phase)
    return SuperposedFieldMap("SUP", [(0.0, _solenoid()), (_start(kind), m)]) if "group" in kind else m


def _clock_at_the_map(kind, charge, phi_s):
    """The running clock at the start of the RF map (the energy does not change before it)."""
    r = _ref(charge, phi_s)
    return phi_s + 360.0 * _start(kind) / (r.beta * r.wavelength)


@pytest.fixture(autouse=True)
def _integrator(request, monkeypatch):
    kind = request.node.callspec.params.get("kind", "") if hasattr(request.node, "callspec") else ""
    monkeypatch.setattr(field_map_3d.FieldMap3D, "integrator_kind", "dkd" if "dkd" in kind else "kd")


def _particles(n=30):
    return np.random.default_rng(5).normal(size=(n, 6)) * np.array([2.0, 2.0, 2.0, 2.0, 5.0, 0.01])


def _track(element, charge, phi_s):
    lat = Lattice()
    lat.add(element)
    beam = Beam(_ref(charge, phi_s), 30, 0.0)
    beam.particles[:, :6] = _particles()
    Simulation(lat, beam, space_charge=None).run()
    return beam


# ------------------------------------------------------------------ the rule, whole map
@pytest.mark.parametrize("kind", KINDS)
def test_the_entrance_rule_knows_neither_the_clock_nor_the_sign_of_the_charge(kind):
    runs = []
    for charge, phi_s in ((1, 0.0), (1, 137.0), (1, 123456.7)):
        runs.append(_track(_element(kind, P_ENTRANCE, -190.0), charge, phi_s))
    for b in runs[1:]:
        np.testing.assert_allclose(b.particles[:, :6], runs[0].particles[:, :6], atol=1e-7)
        assert b.ref.w_kin == pytest.approx(runs[0].ref.w_kin, abs=1e-10)
    minus = _track(_element(kind, P_ENTRANCE, -190.0), -1, 137.0)
    assert minus.ref.w_kin == pytest.approx(runs[0].ref.w_kin, abs=1e-10)
    if "group" not in kind:                     # (the solenoid turns the two charges opposite ways)
        np.testing.assert_allclose(minus.particles[:, :6], runs[0].particles[:, :6], atol=1e-7)
    assert abs(runs[0].ref.w_kin - W0) > 0.02


@pytest.mark.parametrize("charge", [1, -1])
@pytest.mark.parametrize("kind", KINDS)
def test_it_is_the_clock_rule_with_the_clock_taken_off(kind, charge):
    phi_s = 77.0
    turn = 180.0 if charge < 0 else 0.0
    a = _track(_element(kind, P_ENTRANCE, -190.0), charge, phi_s)
    b = _track(_element(kind, P_CLOCK, -190.0 - _clock_at_the_map(kind, charge, phi_s) + turn), charge, phi_s)
    np.testing.assert_allclose(a.particles[:, :6], b.particles[:, :6], atol=1e-9)
    assert a.ref.w_kin == pytest.approx(b.ref.w_kin, abs=1e-12)


@pytest.mark.parametrize("charge", [1, -1])
@pytest.mark.parametrize("phi_s", [0.0, 170.0])
def test_a_synchronous_map_is_calibrated_beside_the_neighbour_it_has(charge, phi_s):
    """Two cavities that overlap, the second at its synchronous phase.  The first, written on the line's clock or at
    the same phase at its entrance, must give one machine: the calibration saw one on the clock as if the clock
    stood at 0."""
    out = []
    for p_flag, off in ((P_ENTRANCE, 0.0), (P_CLOCK, (180.0 if charge < 0 else 0.0) - phi_s)):
        group = SuperposedFieldMap("SUP", [(0.0, _map("1-D", p_flag, -190.0 + off)), (45.0, _map("1-D", P_SYNC, -30.0))])
        out.append(_track(group, charge, phi_s).ref.w_kin)
    assert out[0] == pytest.approx(out[1], abs=1e-9) != pytest.approx(W0, abs=0.02)


@pytest.mark.parametrize("p_flag, sign", [(P_CLOCK, -1.0), (P_ENTRANCE, 1.0)])
def test_the_clock_rule_keeps_the_signed_charge(p_flag, sign):
    """What every lattice built in Python has had (the default), and TraceWin's P = 1."""
    gain = [_track(_map("1-D", p_flag, -190.0), q, 0.0).ref.w_kin - W0 for q in (1, -1)]
    assert gain[0] > 0.05 and np.sign(gain[1]) == sign


# ------------------------------------------------------------------ the other engines
def _line(kind, p_flag=P_ENTRANCE, phase=-190.0):
    lat = Lattice()
    lat.add(Drift("D1", 83.0))
    lat.add(_element(kind, p_flag, phase))
    lat.add(Drift("D2", 41.0))
    lat.add(_element(kind, p_flag, phase))
    return lat


@pytest.mark.parametrize("charge", [1, -1])
@pytest.mark.parametrize("kind", KINDS)
def test_the_envelope_follows_the_particles(kind, charge):
    """Reference and linear map, whole elements, steps and with space charge (the sliced walks)."""
    beam = Beam(_ref(charge), 3, 0.0)
    mp = Simulation(_line(kind), beam, space_charge=None).run()
    sizes = []
    for current, steps in ((0.0, False), (0.0, True), (5.0, False), (5.0, True)):
        lat = _line(kind)
        lat.step_config = StepConfig(integration_steps_per_metre=500, sc_steps_per_metre=50)
        env = EnvelopeSolver(lat, _ref(charge), TWISS, current=current, record_substeps=steps).run()
        assert env.ref_w_kin[-1] == pytest.approx(mp.ref_w_kin[-1], abs=1e-9 if not steps and not current else 2e-4)
        sizes.append((env.sigma_x[-1], env.sigma_phi[-1]))
    np.testing.assert_allclose(sizes[0], sizes[1], rtol=1e-3)             # no current: steps change nothing
    np.testing.assert_allclose(sizes[2], sizes[3], rtol=1e-6)


@pytest.mark.parametrize("kind", ["1-D", "3-D"])
def test_a_walk_over_part_of_a_map_knows_its_entrance(kind):
    """``advance_ref_over`` from the entrance on its own, with no walk before it, then on from inside."""
    el, ref, whole = _map(kind, P_ENTRANCE, -190.0), _ref(-1, 77.0), _ref(-1, 77.0)
    _map(kind, P_ENTRANCE, -190.0).advance_ref(whole)
    el.reset_run_state()
    el.advance_ref_over(ref, 0.0, 24.0)
    el.advance_ref_over(ref, 24.0, L)
    assert ref.w_kin == pytest.approx(whole.w_kin, abs=1e-12) and ref.phi_s == pytest.approx(whole.phi_s, abs=1e-9)


@pytest.mark.parametrize("kind", ["1-D", "3-D"])
def test_a_frequency_jump_at_the_map_does_not_move_its_phase(kind):
    """The clock of a beam at half the map's frequency is doubled on entry; the entrance phase is the map's own."""
    a, b = _ref(1, 33.0, F / 2), _ref(1, 33.0, F)
    _map(kind, P_ENTRANCE, -190.0).advance_ref(a)
    _map(kind, P_ENTRANCE, -190.0).advance_ref(b)
    assert a.w_kin == pytest.approx(b.w_kin, abs=1e-12)


# ------------------------------------------------------------------ errors
def test_phase_errors_add_to_it_and_the_clock_correction_does_not():
    """ERROR_CAV's phase and SET_BEAM_PHASE_ERROR's shift move it; that card's correction is on the clock it ignores."""
    def gain(offset=0.0, shift=0.0, rephase=0.0):
        r = _ref(-1, 50.0)
        r.rf_shift, r.rf_rephase = shift, rephase
        _map("1-D", P_ENTRANCE, -190.0, phase_offset=offset).advance_ref(r)
        return r.w_kin
    moved = _ref(-1, 50.0)
    _map("1-D", P_ENTRANCE, -183.0).advance_ref(moved)
    assert gain(offset=7.0) == pytest.approx(moved.w_kin, abs=1e-12)
    assert gain(shift=7.0) == pytest.approx(moved.w_kin, abs=1e-12)
    assert gain(rephase=7.0) == gain() != pytest.approx(moved.w_kin, abs=1e-6)


# ------------------------------------------------------------------ the synchronous phase of a map
@pytest.mark.parametrize("charge", [1, -1])
@pytest.mark.parametrize("p_flag", [P_CLOCK, P_ENTRANCE, P_SYNC])
def test_the_synchronous_phase_is_the_one_set_sync_phase_needs(p_flag, charge):
    el, ref = _map("3-D", p_flag, 40.0), _ref(charge, 77.0)
    before = copy.copy(el.__dict__)
    phi_s = synchronous_phase_deg(el, ref)
    assert {k: v for k, v in el.__dict__.items() if k != "_onaxis_cache"} \
        == {k: v for k, v in before.items() if k != "_onaxis_cache"}      # nothing on the map moves
    assert (ref.w_kin, ref.phi_s) == (W0, 77.0)
    r1, r2 = ref.copy(), ref.copy()
    el.advance_ref(r1)
    _map("3-D", P_SYNC, phi_s).advance_ref(r2)
    assert r1.w_kin == pytest.approx(r2.w_kin, abs=3e-6)
    if p_flag == P_SYNC:
        assert phi_s == 40.0


def test_a_map_with_no_rf_field_has_no_synchronous_phase():
    assert synchronous_phase_deg(_solenoid(), _ref()) is None
    assert synchronous_phase_deg(_map("1-D", P_ENTRANCE, 10.0, ke=0.0), _ref()) is None


# ------------------------------------------------------------------ the card's P
def test_the_p_of_a_card_and_the_flag_of_a_map():
    assert (p_flag_of_card(0), p_flag_of_card(1)) == (P_ENTRANCE, P_CLOCK)
    assert (card_p(P_ENTRANCE), card_p(P_CLOCK)) == (0, 1)
    assert len({P_CLOCK, P_SYNC, P_ENTRANCE}) == 3 and P_CLOCK == 0 and P_SYNC == 1     # the values saved weights hold


# ------------------------------------------------------------------ SET_SYNC_PHASE in a group of several cavities
def _group_voltage(group, ref):
    """What the cavities of ``group`` give a reference that enters it: the complex sum of q E e^(i phase) along it."""
    r, n, total = ref.copy(), group.n_steps, 0j
    ds = group.length / n
    group.reset_run_state()
    group.advance_ref(r.copy())                                  # calibrates
    for k in range(n):
        z = k * ds
        mid = r.phi_s + 180.0 * ds / (r.beta * r.wavelength)
        dw = 0.0
        for _z0, m, z_file in group._active(z + ds / 2):
            ez = m._sample_Fz_on_axis(m.field_data.channels[Channel.RF_E], z_file) * r.species.charge * ds * 1e-3
            phase = group._child_phase_rad(m, r, mid)
            total += ez * np.exp(1j * phase)
            dw += ez * np.cos(phase)
        r.w_kin += dw
        r.s += ds
        r.phi_s += 360.0 * ds / (r.beta * r.wavelength)
    return total


@pytest.mark.parametrize("charge", [1, -1])
@pytest.mark.parametrize("at", [(70.0, 0.0), (0.0, 70.0)], ids=["the second cavity", "the first cavity"])
@pytest.mark.parametrize("turned", [False, True], ids=["cards in order", "cards turned round"])
def test_set_sync_phase_in_a_group_is_the_phase_of_all_its_cavities(at, turned, charge):
    """As in TraceWin (tests/io/test_tracewin_phase_rules.py has its number for one such group): the cavity with the
    card makes up for the other, whatever the order of the cards.  An RF error of the whole group comes on top: the
    cavity is not set again to make up for it."""
    maps = [(at[0], _map("1-D", P_SYNC, -40.0, "S")), (at[1], _map("1-D", P_ENTRANCE, 30.0, "O"))]
    group = SuperposedFieldMap("SUP", maps[::-1] if turned else maps)
    v = _group_voltage(group, _ref(charge, phi_s=25.0))
    assert np.degrees(np.angle(v)) == pytest.approx(-40.0, abs=0.02)
    alone = SuperposedFieldMap("SUP", [(70.0, _map("1-D", P_SYNC, -40.0, "S"))])
    assert np.degrees(np.angle(_group_voltage(alone, _ref(charge)))) == pytest.approx(-40.0, abs=0.02)
    set_to = maps[0][1]._sync_offset_deg
    group.phase_offset = 7.0
    assert np.degrees(np.angle(_group_voltage(group, _ref(charge, phi_s=25.0)))) != pytest.approx(-40.0, abs=5.0)
    assert maps[0][1]._sync_offset_deg == pytest.approx(set_to, abs=1e-9)


@pytest.mark.parametrize("phase", [60.0, 140.0], ids=["across", "against"])
def test_a_group_phase_out_of_reach_is_said(phase):
    """The other cavity has too much voltage across the phase asked for, or the other way along it: the whole field
    would be half a turn off."""
    weak, strong = _map("1-D", P_SYNC, -40.0, "WEAK", ke=0.1), _map("1-D", P_ENTRANCE, phase, "STRONG")
    with pytest.warns(UserWarning, match="-40 deg of 'WEAK' is out of reach.*comes out at"):
        _track(SuperposedFieldMap("SUP", [(0.0, strong), (70.0, weak)]), 1, 0.0)


@pytest.mark.parametrize("away, said", [(60.0, ""), (88.0, "cancel each other"), (120.0, "out of reach")])
def test_a_group_phase_where_the_cavities_cancel_is_said(away, said):
    """Two equal cavities on top of each other: asked for a phase ``away`` from the other one's, next to no voltage is
    left.  HELIX goes there; TraceWin 2.28 ended at another phase in both such groups among 16 random lines."""
    def other():
        return 0.0, _map("1-D", P_ENTRANCE, 30.0, "O", ke=0.02)
    there = np.degrees(np.angle(_group_voltage(SuperposedFieldMap("SUP", [other()]), _ref())))
    group = SuperposedFieldMap("SUP", [other(), (0.0, _map("1-D", P_SYNC, there + away, "SET", ke=0.02))])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        group.advance_ref(_ref())
    assert len(seen) == bool(said) and said in "".join(str(w.message) for w in seen)


@pytest.mark.parametrize("what", ["phase error card", "held neighbour"])
def test_the_calibration_in_a_group_sees_the_others_as_they_are_tracked(what):
    """A SET_BEAM_PHASE_ERROR card turns every cavity of the group alike, the one that SET_SYNC_PHASE sets too; and a
    neighbour held at the clock it has anyway changes nothing.  (The calibration made up for the card, and took the
    held neighbour's clock for another: 131 keV.)"""
    def group():
        return SuperposedFieldMap("SUP", [(0.0, _map("1-D", P_ENTRANCE, 30.0, "O")), (70.0, _map("1-D", P_SYNC, -40.0, "S"))])
    plain, other = group(), group()
    ref, moved = _ref(1, phi_s=170.0), _ref(1, phi_s=170.0)
    plain.advance_ref(a := ref.copy())
    if what == "phase error card":
        moved.rf_shift = 10.0
    else:
        other.children[0][1].sync_phase_pin = plain.children[0][1]._phi_s_at_entrance
    other.advance_ref(b := moved.copy())
    assert other.children[1][1]._sync_offset_deg == pytest.approx(plain.children[1][1]._sync_offset_deg, abs=1e-9)
    assert (b.w_kin == pytest.approx(a.w_kin, abs=1e-12)) == (what == "held neighbour")
