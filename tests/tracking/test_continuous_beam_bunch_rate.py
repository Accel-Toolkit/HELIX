"""The charge of a continuous beam that is bunched at another frequency than
it was created at.

The particles of a continuous beam are one period of the RF clock (±180°).
It has no bunches yet, so the RF that bunches it decides how many it makes:
one in each of its own periods, of the charge I/f_RF.  Which frequency the
beam was created at does not enter.  Until 1.26.4 the charge stayed at
I/f_created: a 162.5 MHz beam in a 325 MHz RFQ or buncher ran with twice its
charge, and in an 81.25 MHz one with half.

The same beam therefore reaches a buncher in three ways, and all three must
track alike:

* created at the buncher's frequency (nothing changes on the way: the
  reference for the other two);
* created at another one, with a FREQ card in front of the buncher;
* created at another one, no card: the buncher changes the clock itself.

Where the first RF is a harmonic buncher in front of the main RF, the
particles are one period of the main RF, with all the bunches in it.

Up to the first RF nothing changes.  Where the clock there does not tell which
period the particles are (behind an electrostatic lens, behind a cavity that is
switched off), ``Beam.unbunched`` does.

A bunched beam is the other branch: its bunches exist, so its rate stays.  So
does a rate that was stated (``BeamConfig.bunch_frequency_MHz``)."""
from __future__ import annotations

import copy
import itertools
import os
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from linac_gen.core import bunching
from linac_gen.core.beam import Beam
from linac_gen.core.bunching import BEFORE, Bunching
from linac_gen.core.config import BeamConfig, SpaceChargeConfig
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import H_MINUS, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.distributions.factory import create_beam
from linac_gen.elements.drift import Drift
from linac_gen.elements.field_map import FieldMap
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.lattice_commands import Freq
from linac_gen.elements.ncells import NCells
from linac_gen.elements.rf_gap import RFGap
from linac_gen.elements.rfq_cell import RfqCell
from linac_gen.elements.sc_grid import ScGridDirective
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel
from linac_gen.pic.macrocharge import macro_charge_for
from linac_gen.pic.pic_solver import PicSolver
from linac_gen.tracking.backtrack import BacktrackWarning, backtrack_distribution
from linac_gen.tracking.envelope import EnvelopeSolver
from linac_gen.tracking.tracker import Tracker, first_rf_step

F0, W0, CURRENT = 162.5, 0.5, 20.0
UP, DOWN = 2 * F0, F0 / 2
KINDS = ("gap", "field map", "3-D field map", "map group", "ncells")


def _map3d(channel, f, amplitude, name="MAP", length=20.0):
    x, z = np.linspace(-30.0, 30.0, 3), np.linspace(0.0, length, 21)
    fd = FieldMapData(z=z, frequency=f)
    flat = np.zeros((3, 3, 21))
    fd.channels[channel] = FieldChannel(geometry=7, x=x, y=x, z=z, Fx=flat, Fy=flat.copy(),
                                        Fz=np.full((3, 3, 21), amplitude))
    return FieldMap3D(name=name, length=length, field_data=fd, scale=1.0, phase=-90.0, frequency=f,
                      aperture=500.0, n_steps=20)


def _buncher(kind, f, volt=0.02, name="BUNCHER", **kw):
    """About 20 kV at -90 deg, 20 mm long where it has a length."""
    if kind == "gap":
        return RFGap(name, voltage=volt, phase=-90.0, frequency=f, ttf=1.0, aperture=500.0, **kw)
    if kind == "ncells":
        beta = ReferenceParticle(species=PROTON, w_kin=W0, frequency=f).beta
        return NCells(name, mode=1, n_cells=2, beta_g=beta, eot_v_per_m=1e6 * volt / 0.03, theta_s_deg=-90.0,
                      aperture_mm=500.0, frequency_mhz=f)
    if kind == "field map":
        z = np.linspace(0.0, 20.0, 41)
        ez = volt * 1e3 * np.pi / 40.0 * np.sin(np.pi * z / 20.0)
        return FieldMap(name, length=20.0, field_data=FieldMapData(z=z, Ez=ez, symmetry="1d"), scale=1.0,
                        phase=-90.0, frequency=f, aperture=500.0, n_steps=40, **kw)
    m = _map3d(Channel.RF_E, f, volt * 1e3 / 20.0, name)
    return SuperposedFieldMap(name, [(0.0, m)]) if kind == "map group" else m


def _off(kind, f, how="failed", name="OFF"):
    """A buncher that is switched off: as a failure study does it
    (``voltage_rel`` -1), or by its amplitude, "scale" or "ke"."""
    e = _buncher(kind, f, name=name)
    for one in [c for _z, c in e.children] if kind == "map group" and how != "failed" else [e]:
        setattr(one, *{"failed": ("voltage_rel", -1.0), "a failed map": ("voltage_rel", -1.0)}.get(how, (how, 0.0)))
    return e


OFF = [(kind, "failed") for kind in KINDS] + [(kind, how) for kind in ("field map", "3-D field map", "map group")
                                              for how in ("scale", "ke")] + [("map group", "a failed map")]


def _line(*elements):
    lat = Lattice()
    for e in elements:
        lat.add(e)
    return lat


def _d(length=60.0, name="D"):
    return Drift(name, length=length, aperture=500.0)


def _lattice(kind, f, card, lead=0.0, n_drift=6, front=(), behind=()):
    """[``front``] [drift ``lead``] [card] buncher [``behind``] drifts.  In a
    drift the particles at an angle fall behind by up to 0.1 deg of the clock
    that runs there, which is no difference between continuous beams but one
    between particles: no ``lead`` where these are compared one by one."""
    lat = Lattice()
    for e in front:
        lat.add(e)
    if lead:
        lat.add(Drift("D0", length=lead, aperture=500.0))
    if card:
        lat.add(Freq("CARD", frequency_mhz=f))
    lat.add(_buncher(kind, f))
    for e in behind:
        lat.add(e)
    for i in range(n_drift):
        lat.add(Drift(f"D{i + 1}", length=60.0, aperture=500.0))
    return lat


def _dc_beam(f, n=1500, current=CURRENT, species=PROTON, rate=None, seed=5):
    """A round continuous beam: the same particles whatever ``f``."""
    b = Beam(ref=ReferenceParticle(species=species, w_kin=W0, frequency=f), n_particles=n, current=current)
    rng = np.random.default_rng(seed)
    b.particles[:, 0], b.particles[:, 2] = rng.normal(0, 3.0, n), rng.normal(0, 3.0, n)
    b.particles[:, 1], b.particles[:, 3] = rng.normal(0, 4.0, n), rng.normal(0, 4.0, n)
    b.particles[:, 4] = rng.uniform(-180.0, 180.0, n)
    b.continuous = True
    if rate is not None:
        b.state_rate(rate)
    return b


def _unknown(ref):
    """A copy that says nothing of the beam it was in: as that of a file."""
    new = ref.copy()
    new.bunching = None
    return new


def _as_new(b):
    """A new beam that is told what ``b`` is: a bunch of that rate in a train."""
    one = Beam(ref=_unknown(b.ref), n_particles=b.n_particles, current=b.current)
    one.particles[:], one.lost[:] = b.particles, b.lost
    one.bunch_frequency = float(b.bunch_frequency)
    one.bunch_train, one.bunch_train_frequency = b.bunch_train, b.bunch_train_frequency
    return one


def _sc(**kw):
    return SpaceChargeConfig(nx=16, ny=16, nz=16, grid_mode="adaptive", **kw)


def _run(lat, b, sc=True, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Simulation(lat, b, space_charge=_sc(**kw) if sc else "off").run()


def _pc(b):
    """The charge of all launched particles, pC: one bunch."""
    return 1e12 * macro_charge_for(b) * b.n_particles


def _ref(f):
    return ReferenceParticle(species=PROTON, w_kin=W0, frequency=f)


# --------------------------------------------------------------------- the rule
def _rfq_cell(volt=60e3):
    return RfqCell("C1", voltage_V=volt, r0_mm=3.0, A10=0.38, modulation=1.5, length_mm=40.0, phi_s_deg=-90.0, cell_type=1)


@pytest.mark.parametrize("element, unbunched, continuous, want", [
    # what stands ahead; the beam's ``unbunched`` and ``continuous``; (part of Δφ, rate, ``unbunched`` behind, is it RF)
    (lambda: _d(), 0.0, True, (1.0, 0.0, 0.0, False)),
    (lambda: _d(), DOWN, False, (1.0, 0.0, DOWN, False)),
    (lambda: _map3d(Channel.STAT_B, UP, 0.2), 0.0, True, (1.0, 0.0, 0.0, False)),
    # the first RF: one of ITS periods
    (lambda: _buncher("gap", F0), 0.0, True, (1.0, F0, 0.0, True)),
    (lambda: _buncher("gap", UP), 0.0, True, (0.5, UP, 0.0, True)),
    (lambda: _buncher("ncells", DOWN), 0.0, True, (2.0, DOWN, 0.0, True)),
    (lambda: _buncher("3-D field map", UP), DOWN, True, (0.25, UP, 0.0, True)),
    (lambda: _buncher("map group", UP), F0, False, (0.5, UP, 0.0, True)),
    (_rfq_cell, 0.0, True, (1.0, F0, 0.0, True)),       # (it runs on the clock it finds)
    (_rfq_cell, DOWN, False, (0.5, F0, 0.0, True)),
    # in front of it: nothing but the frequency of which the particles are one period
    (lambda: _buncher("gap", UP, volt=0.0), 0.0, True, (1.0, 0.0, F0, False)),
    (lambda: _buncher("ncells", UP, volt=0.0), DOWN, False, (1.0, 0.0, DOWN, False)),
    (lambda: _off("gap", UP), 0.0, True, (1.0, F0, F0, False)),
    (lambda: _off("ncells", UP), DOWN, False, (1.0, DOWN, DOWN, False)),
    (lambda: _lens(UP), 0.0, True, (1.0, F0, F0, False)),
    (lambda: _lens(UP), DOWN, False, (1.0, DOWN, DOWN, False)),
    (lambda: Freq("CARD", UP), 0.0, True, (1.0, UP, 0.0, False)),      # Δφ stays: as many periods of the new clock
    (lambda: Freq("CARD", UP), DOWN, True, (1.0, F0, F0, False)),
    (lambda: Freq("CARD", UP), DOWN, False, (1.0, 0.0, DOWN, False)),  # Δφ is scaled: the same piece
])
def test_the_rule_in_front_of_each_kind_of_element(element, unbunched, continuous, want):
    e, ref = element(), _ref(F0)
    step = first_rf_step(e, _line(e), ref, unbunched, continuous)
    assert (step.cut, step.rate, step.unbunched, step.is_rf) == want
    # a rate that was stated otherwise: the particles are the bunch it describes
    other = first_rf_step(e, _line(e), ref, unbunched, continuous, stated=100.0)
    assert other == (type(step)(is_rf=True) if step.is_rf else step)


@pytest.mark.parametrize("kind, how", OFF)
def test_every_kind_of_cavity_that_is_switched_off_bunches_nothing(kind, how):
    e = _off(kind, UP, how)
    step = first_rf_step(e, _line(e, _buncher("gap", UP)), _ref(F0), 0.0, True)
    assert (step.cut, step.rate, step.unbunched, step.is_rf) == (1.0, F0, F0, False)


def test_a_map_group_with_one_cavity_left_is_rf():
    """Two maps, one of them failed; and a lens with a cavity that is off."""
    def group(*maps):
        return SuperposedFieldMap("GROUP", [(20.0 * i, m) for i, m in enumerate(maps)])
    left = group(_off("3-D field map", UP), _buncher("3-D field map", UP))
    none = group(_off("3-D field map", UP), _lens(UP))
    assert first_rf_step(left, _line(left), _ref(F0), 0.0, True).is_rf
    assert not first_rf_step(none, _line(none), _ref(F0), 0.0, True).is_rf


@pytest.mark.parametrize("behind, rate", [
    (lambda: [], UP),
    (lambda: [_buncher("gap", F0)], F0),                              # a harmonic buncher, then the main RF
    (lambda: [_buncher("gap", 2 * UP), _d(), _buncher("ncells", F0)], F0),
    (lambda: [_buncher("gap", F0), _buncher("map group", DOWN), _buncher("gap", F0)], DOWN),    # the lowest
    (lambda: [Freq("CARD", F0), _rfq_cell()], F0),                    # an RFQ runs on the clock it finds: a card's,
    (lambda: [_off("gap", F0), _rfq_cell()], F0),                     # or that of a cavity in front of it
    (lambda: [_rfq_cell(), Freq("CARD", F0)], UP),
    (lambda: [_rfq_cell(), _buncher("gap", F0)], UP),                 # it is the main RF: what follows does not count
    (lambda: [Freq("CARD", F0), _rfq_cell(), _buncher("gap", DOWN)], F0),
    (lambda: [Freq("CARD", F0), _rfq_cell(volt=0.0), _buncher("gap", DOWN)], DOWN),     # (one without voltage is not)
    (lambda: [Freq("CARD", F0), Freq("NONE", 0.0), _rfq_cell()], F0),
    (lambda: [_off("gap", F0), Freq("CARD", UP), _rfq_cell()], UP),   # what bunches nothing sets no rate
    (lambda: [_buncher("gap", F0, volt=0.0), _lens(F0), _map3d(Channel.STAT_B, F0, 0.2), Freq("CARD", F0)], UP),
    (lambda: [_buncher("gap", 2 * UP)], UP),
    (lambda: [_buncher("gap", 216.7)], UP),                           # 1.5 times: no harmonic
    (lambda: [_buncher("gap", 0.999 * UP)], UP),                      # (nearly the same is no other one)
    (lambda: [_buncher("gap", 162.4)], 162.4),                        # (2.001: a rounded frequency)
])
def test_which_rf_of_a_line_sets_the_rate(behind, rate):
    first = _buncher("gap", UP)
    lat = _line(_d(), first, *behind())
    step = first_rf_step(first, lat, _ref(F0), 0.0, True)
    assert step.is_rf and step.rate == rate and step.cut == F0 / rate
    assert first_rf_step(first, lat, _ref(F0), 0.0, True, stated=rate) == step
    assert first_rf_step(first, lat, _ref(F0), 0.0, True, stated=100.0) == type(step)(is_rf=True)
    # created at the first one's frequency, or its rate stated as that: one bunch of the first one, as ever
    assert first_rf_step(first, lat, _ref(UP), 0.0, True).rate == UP
    assert first_rf_step(first, lat, _ref(F0), 0.0, True, stated=UP).rate == UP
    # not an element of this line: nothing is known of what follows
    assert first_rf_step(_buncher("gap", UP), lat, _ref(F0), 0.0, True).rate == UP
    # a part of the line, tracked on its own, knows the rest where it is told
    part = _line(first)
    assert first_rf_step(first, part, _ref(F0), 0.0, True).rate == UP
    part.part_of = lat
    assert first_rf_step(first, part, _ref(F0), 0.0, True) == step


# ---------------------------------------------------------------- multiparticle
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_frequency_the_beam_was_created_at_does_not_matter(kind, card, f):
    want, got = _dc_beam(f), _dc_beam(F0)
    _run(_lattice(kind, f, False), want)
    _run(_lattice(kind, f, card), got)
    assert _pc(want) == pytest.approx(CURRENT * 1e-3 / (f * 1e6) * 1e12)
    assert _pc(got) == pytest.approx(_pc(want), rel=1e-12)
    assert got.bunch_frequency == f and got.bunch_train_frequency == f
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_behind_a_continuous_stretch_the_beam_is_the_same_too(card):
    """With 300 mm of drift in front, where the beam grows by its 2-D space
    charge: the same sizes and energy spread, 5 and 3 % off with the charge of
    the frequency the beam was created at."""
    want, got = _dc_beam(UP, n=4000), _dc_beam(F0, n=4000)
    _run(_lattice("gap", UP, False, lead=300.0), want)
    _run(_lattice("gap", UP, card, lead=300.0), got)
    for c in (0, 1, 2, 3, 5):
        assert got.particles[:, c].std() == pytest.approx(want.particles[:, c].std(), rel=2e-4)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("images", [None, False], ids=["neighbours", "one bunch"])
@pytest.mark.parametrize("fold", [False, True], ids=["no fold", "fold"])
def test_with_and_without_neighbour_bunches_and_the_phase_fold(card, images, fold):
    want, got = _dc_beam(UP), _dc_beam(F0)
    for b, c in ((want, False), (got, card)):
        b.periodic_phase = fold
        _run(_lattice("gap", UP, c), b, train_images=images)
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_h_minus(card):
    want, got = _dc_beam(UP, species=H_MINUS), _dc_beam(F0, species=H_MINUS)
    _run(_lattice("gap", UP, False), want)
    _run(_lattice("gap", UP, card), got)
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_at_zero_current_the_buncher_gets_one_full_period(card):
    """Not a matter of charge: a buncher without a card in front used to get
    the beam's old period, two of its own or half of one."""
    want, got = _dc_beam(DOWN, current=0.0), _dc_beam(F0, current=0.0)
    _run(_lattice("gap", DOWN, False), want)
    _run(_lattice("gap", DOWN, card), got)
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-10, atol=1e-10)


def test_the_charge_of_a_beam_from_the_factory():
    """Through ``BeamConfig`` as every run makes its beam."""
    cfg = BeamConfig(species="proton", energy=W0, frequency=F0, current=CURRENT, n_particles=300, emit_z=0.0,
                     continuous=True)
    b = create_beam(cfg, seed=3)
    _run(_lattice("gap", UP, True), b)
    assert _pc(b) == pytest.approx(CURRENT * 1e-3 / (UP * 1e6) * 1e12)


def test_the_clock_can_change_more_than_once_in_front_of_the_buncher():
    want, got = _dc_beam(F0), _dc_beam(F0)
    _run(_lattice("gap", F0, False), want)
    lat = _lattice("gap", F0, True, front=(Freq("A", UP), Drift("DA", length=1e-9, aperture=500.0), Freq("B", DOWN)))
    _run(lat, got)
    assert got.bunch_frequency == F0
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-8, atol=1e-8)


def test_one_frequency_everywhere_changes_nothing_at_all():
    a, b = _dc_beam(F0), _dc_beam(F0)
    _run(_lattice("gap", F0, False), a)
    _run(_lattice("gap", F0, True), b)
    assert a.bunch_frequency == b.bunch_frequency == F0
    np.testing.assert_array_equal(a.particles, b.particles)


@pytest.mark.parametrize("kind", ["1-D map", "3-D map", "map group"])
def test_a_magnetic_map_does_not_change_the_clock(kind):
    """A solenoid map of another design frequency (in a deck without a FREQ
    card it has 352.21 MHz): the beam keeps its clock and its rate."""
    def solenoid(f):
        if kind == "1-D map":
            z = np.linspace(0.0, 20.0, 41)
            return FieldMap("SOL", length=20.0, field_data=FieldMapData(z=z, Bz=0.2 * np.sin(np.pi * z / 20.0),
                                                                        symmetry="1d"),
                            scale=1.0, phase=0.0, frequency=f, aperture=500.0, n_steps=40)
        m = _map3d(Channel.STAT_B, f, 0.2, name="SOL")
        return SuperposedFieldMap("SOL", [(0.0, m)]) if kind == "map group" else m
    a, b = _dc_beam(F0), _dc_beam(F0)
    _run(_lattice("gap", F0, False, front=(solenoid(F0),)), a)
    lat = _lattice("gap", F0, False, front=(solenoid(UP),))
    res = _run(lat, b)
    assert b.bunch_frequency == F0 and set(res.ref_frequency) == {F0}
    np.testing.assert_array_equal(a.particles, b.particles)
    s, env = _env(lat, F0)
    assert s._bunch_freq == F0 and set(env.ref_frequency) == {F0}


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("rate", [UP, F0 / 4, F0], ids=["the RF's", "a sub-harmonic", "the beam's own"])
def test_a_stated_rate_is_kept(card, rate):
    """``BeamConfig.bunch_frequency_MHz``.  Stated as the RF's (how the wrong
    charge could be avoided so far), the RF gets one of its periods too.  Any
    other one: the particles are the bunch it describes, and the RF takes them
    as they come, one period of the beam's old frequency without a card."""
    b = create_beam(BeamConfig(species="proton", energy=W0, frequency=F0, current=CURRENT, n_particles=300, emit_z=0.0,
                               continuous=True, bunch_frequency_MHz=rate), seed=3)
    b.particles[:, [1, 3]] = 0.0
    before = b.particles[:, 4].copy()
    _run(_lattice("gap", UP, card, n_drift=0), b)
    assert b.bunch_frequency == rate and _pc(b) == pytest.approx(CURRENT * 1e-3 / (rate * 1e6) * 1e12)
    periods = 1.0 if card or rate == UP else 2.0
    np.testing.assert_allclose(b.particles[:, 4], periods * before, rtol=1e-12)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_a_stated_rate_that_a_clock_on_the_way_has_too(card):
    """325 MHz stated, a 325 MHz stretch, then an 81.25 MHz buncher: not taken
    for a rate that follows the clock, there and back, nor in the envelope."""
    def line():
        return _line(Freq("A", UP), _d(10.0), *([Freq("B", DOWN)] if card else []), _buncher("gap", DOWN), _d(60.0))
    b = _dc_beam(F0, n=300, rate=UP)
    behind = _there_and_back(line(), b)
    assert behind == (UP, False) and b.bunch_frequency == UP and b.continuous
    s, _ = _env(line(), F0, bunch_frequency=UP)
    assert s._bunch_freq == UP


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_a_bunched_beam_keeps_its_rate_and_its_bunch(card):
    """The other branch: the bunches exist, so behind the change of clock
    every second period of a 325 MHz RF is empty."""
    b = _dc_beam(F0, n=50)
    b.continuous = False
    b.particles[:, 4] /= 10.0
    before = b.particles[:, 4].copy()
    lat = Lattice()
    if card:
        lat.add(Freq("CARD", frequency_mhz=UP))
    lat.add(RFGap("G", voltage=0.02, phase=-90.0, frequency=UP, ttf=1.0, aperture=500.0))
    _run(lat, b)
    assert b.bunch_frequency == F0 and not b.bunch_train
    np.testing.assert_allclose(b.particles[:, 4], 2.0 * before, rtol=1e-14)


@pytest.mark.parametrize("behind", [(), (Freq("UP", UP),)], ids=["buncher", "buncher, FREQ card"])
def test_behind_the_buncher_the_rate_is_fixed(behind):
    """Bunched at 81.25 MHz, then a 325 MHz section: still 81.25 bunches/µs."""
    b = _dc_beam(F0)
    _run(_lattice("gap", DOWN, True, behind=behind), b)
    assert b.bunch_frequency == b.bunch_train_frequency == DOWN
    assert b.ref.frequency == (UP if behind else DOWN)


@pytest.mark.parametrize("rate", [None, DOWN, F0 / 4], ids=["no rate stated", "the RF's", "another one"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("kind", ["gap", "ncells"])
def test_a_cavity_switched_off_leaves_a_continuous_beam_continuous(kind, card, rate):
    """It sets the clock and scales the phases with it, as ever: the same
    piece of the beam.  The first RF behind it takes one of its own periods, a
    card in front of it (which leaves the phases) or not."""
    b = _dc_beam(F0, n=50, current=0.0, rate=rate)
    b.particles[:, [1, 3]] = 0.0
    before = b.particles[:, 4].copy()
    _run(_line(_buncher(kind, UP, volt=0.0)), b, sc=False)
    assert b.continuous and b.ref.frequency == UP and b.unbunched == F0 and b.bunch_frequency == (rate or F0)
    np.testing.assert_allclose(b.particles[:, 4], 2.0 * before, rtol=0, atol=1e-9)
    _run(_line(*([Freq("CARD", DOWN)] if card else []), _buncher("gap", DOWN, volt=1e-9)), b, sc=False)
    assert not b.continuous and not b.unbunched and b.bunch_frequency == (rate or DOWN)
    periods = 1.0 if rate in (None, DOWN) else 2.0 if card else 0.5       # (as in 1.26.4 for another stated rate)
    np.testing.assert_allclose(b.particles[:, 4], periods * before, rtol=0, atol=1e-6)


@pytest.mark.parametrize("off", [dict(volt=0.0), dict(voltage_rel=-1.0)], ids=["off", "failed"])
@pytest.mark.parametrize("lens", [False, True], ids=["", "lens"])
def test_a_detuned_cavity_that_is_off_does_not_stretch_the_beam(off, lens):
    """Its LLRF offset scales the phases by 1 + 0.2/162.5 and the buncher
    behind it scales them back: one period stays one period."""
    b = _dc_beam(F0, n=200, current=0.0)
    b.particles[:, [1, 3]] = 0.0
    before = b.particles[:, 4].copy()
    front = ([_lens(F0)] if lens else []) + [_buncher("gap", F0, name="OFF", frequency_offset=0.2, **off)]
    _run(_line(*front, _buncher("gap", F0, volt=1e-9)), b, sc=False)
    assert b.ref.frequency == b.bunch_frequency == F0
    np.testing.assert_allclose(b.particles[:, 4], before, rtol=1e-6)


def test_a_detuned_cavity_bunches_at_its_design_frequency():
    """An LLRF offset is not a change of clock: with and without a card."""
    out = []
    for f, card in ((UP, False), (F0, True), (F0, False)):
        lat = Lattice()
        if card:
            lat.add(Freq("CARD", frequency_mhz=UP))
        lat.add(_buncher("gap", UP, frequency_offset=0.3))
        b = _dc_beam(f, n=300)
        _run(lat, b)
        assert b.bunch_frequency == UP and b.ref.frequency == b.bunch_train_frequency == pytest.approx(UP + 0.3)
        out.append(b.particles.copy())
    np.testing.assert_allclose(out[1], out[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out[2], out[0], rtol=1e-10, atol=1e-10)


# ----------------------------------------------------------- electrostatic lens
@pytest.mark.parametrize("first", [_buncher, _off], ids=["on", "off"])
def test_the_train_of_a_detuned_harmonic_buncher(first):
    """Its offset is on both sides: the RF is at twice the train's frequency.
    Behind one that is off, the main RF makes the train."""
    b, seen = _dc_beam(F0, n=300), []
    e = first("gap", UP)
    e.frequency_offset = 0.6
    sim = Simulation(_behind([e]), b, space_charge="off", element_exit_hook=lambda el, i, beam: seen.append(beam.bunch_train_frequency))
    sim.run()
    assert seen[1] == pytest.approx(F0 + 0.3, rel=1e-12)
    assert b.bunch_train_frequency == (seen[1] if first is _buncher else F0)


def test_the_phase_fold_behind_a_detuned_buncher():
    """One frequency everywhere, the only buncher detuned by 0.15 %: the
    particles fold as they always did (the train has the offset too)."""
    b = _dc_beam(F0, n=600, current=0.0)
    b.particles[:, 5] = np.linspace(-0.02, 0.02, 600)
    b.periodic_phase = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Simulation(_line(_buncher("gap", F0, frequency_offset=0.25), _d(1500.0), _d(1500.0)), b, space_charge="off").run()
    assert np.abs(b.particles[:, 4]).max() <= 180.0


def _lens(f, ez=1e-9):
    return _map3d(Channel.STAT_E, f, ez, name="LENS")


def _lens_front(where, f, f0=F0):
    """An electrostatic lens in front of a buncher at ``f``, and where the
    clock changes from ``f0``, the beam's, to ``f``."""
    return {"card, lens": lambda: (Freq("CARD", f), _lens(f)),
            "lens, card": lambda: (_lens(f0), Freq("CARD", f)),
            "lens at f": lambda: (_lens(f),),
            "buncher at f": lambda: (_lens(f0),),
            "lens, card, lens": lambda: (_lens(f0), Freq("CARD", f), _lens(f)),
            "lens, cavity off": lambda: (_lens(f0), _buncher("gap", f, volt=0.0, name="OFF"))}[where]()


WHERE = ("card, lens", "lens, card", "lens at f", "buncher at f", "lens, card, lens", "lens, cavity off")


@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
@pytest.mark.parametrize("where", WHERE)
def test_an_electrostatic_lens_does_not_bunch_the_beam(where, f):
    """It ends the 2-D treatment (``Beam.continuous``).  Behind it the beam is
    a piece of one period, that of the clock in front of the lens, with the
    charge of one, as ever; a change of the clock scales its phases as those
    of any bunch.  The first RF takes one of its own periods from it, with
    that charge.  (The ends of another piece lie elsewhere: 0.1 % is left.)"""
    want, got = _dc_beam(f), _dc_beam(F0)
    _run(_lattice("gap", f, False, front=_lens_front(where, f, f)), want)
    front = _lens_front(where, f)
    before = _dc_beam(F0)
    _run(_line(*front), before, sc=False)
    period = f if where == "card, lens" else F0
    assert not before.continuous and before.unbunched == before.bunch_frequency == period
    assert np.ptp(before.particles[:, 4]) / 360.0 == pytest.approx(before.ref.frequency / period, rel=0.01)
    _run(_lattice("gap", f, False, front=front), got)
    assert not got.unbunched and got.bunch_frequency == f
    for c in range(6):
        assert got.particles[:, c].std() == pytest.approx(want.particles[:, c].std(), rel=1e-3), c


@pytest.mark.parametrize("n_lens", [1, 2])
def test_a_line_without_any_rf(n_lens):
    """Electrostatic lenses only, in a deck without a FREQ card: their maps
    carry 352.21 MHz, the beam its own frequency.  Nothing there makes bunches
    at 352.21 MHz: the beam keeps the charge of the piece it is."""
    out = {}
    for f in (F0, 352.21):
        b = _dc_beam(F0)
        lat = _line(*[e for i in range(n_lens) for e in (_d(name=f"D{i}"), _lens(f, ez=2e-3))], *[_d(name=f"E{i}") for i in range(3)])
        _run(lat, b)
        s, env = _env(lat, F0)
        assert b.bunch_frequency == s._bunch_freq == b.unbunched == F0 and b.ref.frequency == f
        out[f] = b.particles / [1, 1, 1, 1, f, 1], env.sigma_x[-1]
    np.testing.assert_allclose(out[352.21][0], out[F0][0], rtol=1e-6, atol=1e-9)
    assert out[352.21][1] == pytest.approx(out[F0][1], rel=1e-9)


def test_behind_the_rf_a_card_scales_the_phases_as_ever():
    b = _dc_beam(F0, n=100, current=0.0)
    lat = _lattice("gap", F0, False, front=(_lens(F0),), n_drift=0)
    _run(lat, b, sc=False)
    before = b.particles[:, 4].copy()
    lat = Lattice()
    lat.add(Freq("CARD", UP))
    _run(lat, b, sc=False)
    np.testing.assert_allclose(b.particles[:, 4], 2.0 * before, rtol=1e-14)
    assert b.bunch_frequency == F0


@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
@pytest.mark.parametrize("where", WHERE)
def test_envelope_behind_an_electrostatic_lens(where, f):
    s0, want = _env(_lattice("gap", f, False, front=_lens_front(where, f, f)), f)
    s1, got = _env(_lattice("gap", f, False, front=_lens_front(where, f)), F0)
    assert s0._bunch_freq == s1._bunch_freq == f and not s1._unbunched
    np.testing.assert_allclose(got.sigma_x[-6:], want.sigma_x[-6:], rtol=1e-3)
    np.testing.assert_allclose(np.asarray(got.sigma_matrix[-6:])[:, 4, 4] ** 0.5,
                               np.asarray(want.sigma_matrix[-6:])[:, 4, 4] ** 0.5, rtol=5e-3)


def test_an_electrostatic_quadrupole_leaves_the_beam_continuous():
    """Its field map carries the deck's frequency although nothing in it
    oscillates.  The clock changes there and the phases with it, at the card
    the clock alone; the RF behind them takes one of its periods."""
    b = _dc_beam(F0, n=50, current=0.0)
    b.particles[:, [1, 3]] = 0.0
    before = b.particles[:, 4].copy()
    z = np.linspace(0.0, 20.0, 21)
    fd = FieldMapData(z=z, frequency=UP)
    fd.channels[Channel.STAT_E] = FieldChannel(geometry=9, z=z, Fz=np.zeros(21))
    esq = FieldMap("ESQ", length=20.0, field_data=fd, scale=1.0, phase=0.0, frequency=UP, aperture=500.0, n_steps=20)
    _run(_line(esq, Freq("CARD", DOWN)), b, sc=False)
    assert b.continuous and b.ref.frequency == DOWN and b.bunch_frequency == b.unbunched == F0 * DOWN / UP
    np.testing.assert_allclose(b.particles[:, 4], 2.0 * before, rtol=1e-9)
    _run(_line(_buncher("gap", DOWN, volt=1e-9)), b, sc=False)
    assert b.bunch_frequency == DOWN and not b.unbunched
    np.testing.assert_allclose(b.particles[:, 4], before, rtol=1e-6)


@pytest.mark.parametrize("kind", ["RFQ cell", "VaneRFQ"])
@pytest.mark.parametrize("unbunched, cut", [(0.0, 1.0), (F0, 0.5)], ids=["", "lens"])
def test_an_rfq_is_the_main_rf_itself(unbunched, cut, kind):
    """Not a harmonic buncher of the RF behind it: one bunch of its own."""
    rfq = _rfq_cell()
    if kind == "VaneRFQ":
        from linac_gen.elements.vane_rfq import VaneRFQ
        rfq = VaneRFQ.__new__(VaneRFQ)              # (retired: only what it is and its voltage matter here)
        rfq.__dict__.update(name="RFQ", length=40.0, cells=[SimpleNamespace(voltage_V=60e3)])
    ref = _ref(F0)
    ref.switch_clock(UP)
    step = first_rf_step(rfq, _line(rfq, _d(), _buncher("gap", F0)), ref, unbunched, True)
    assert (step.cut, step.rate, step.unbunched, step.is_rf) == (cut, UP, 0.0, True)


@pytest.mark.parametrize("first", [(), (2 * UP,)], ids=["", "harmonic buncher"])
@pytest.mark.parametrize("f0", [F0, DOWN])
def test_an_rfq_with_rf_at_half_its_frequency_behind(f0, first):
    """A 162.5 MHz beam in a 325 MHz RFQ: half the charge it was created with,
    whatever follows, and with a 650 MHz buncher in front of the RFQ too; the
    beam that is created at 325 MHz."""
    def line(card):
        front = [e for f in first for e in (_buncher("gap", f, volt=0.002, name="FIRST"), _d(20.0, name="D0"), Freq("RFQ", UP))]
        return _line(*front, *([Freq("CARD", UP)] if card else []), _rfq_cell(), _d(name="D1"), _buncher("gap", F0), _d(name="D2"))
    want, got = _dc_beam(UP), _dc_beam(f0)
    _run(line(False), want)
    _run(line(True), got)
    assert got.bunch_frequency == UP and _pc(got) == pytest.approx(CURRENT * 1e3 / UP)
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-7, atol=1e-7)
    (s0, r0), (s1, r1) = _env(line(False), UP), _env(line(True), f0)
    assert s0._bunch_freq == s1._bunch_freq == UP
    np.testing.assert_allclose(np.asarray(r1.sigma_matrix[-3:]), np.asarray(r0.sigma_matrix[-3:]), rtol=1e-9, atol=1e-12)


# ---------------------------- a cavity that is switched off, a harmonic buncher
def _behind(first, card=False, volt=0.02):
    """[``first``] drifts [card] main RF, 162.5 MHz, drifts."""
    return _line(*first, _d(name="A1"), _d(name="A2"), *([Freq("MAIN", F0)] if card else []),
                 _buncher("gap", F0, volt=volt, name="MAIN RF"), _d(name="B1"), _d(name="B2"))


@pytest.mark.parametrize("kind, how", OFF)
def test_a_first_cavity_that_is_switched_off(kind, how):
    """It runs at 325 MHz and does nothing: the beam is the one of the line
    where it has the frequency of the beam and of the RF behind it.  The
    continuous-beam treatment ends there, as ever; the neighbours of the piece
    are the next pieces of the beam."""
    def off(f):
        e = _off(kind, f, how)
        if kind == "ncells":
            e.beta_g *= f / F0            # (the same length at both frequencies)
        return e
    want, got, half_way = _dc_beam(F0), _dc_beam(F0), _dc_beam(F0)
    _run(_behind([off(F0)]), want)
    _run(_behind([off(UP)]), got)
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-7, atol=1e-7)
    assert got.bunch_frequency == got.bunch_train_frequency == F0 and not got.unbunched
    assert got.bunching.first_rf[1] == "MAIN RF"
    _run(_line(off(UP), _d()), half_way)
    assert half_way.unbunched == half_way.bunch_frequency == half_way.bunch_train_frequency == F0
    assert half_way.bunch_train and not half_way.continuous and half_way.bunching.first_rf is None


@pytest.mark.parametrize("f_train, stated, f, periods", [
    (F0, None, F0, 1), (F0, None, UP, 2), (F0, None, 4 * F0, 4), (UP, None, UP, 1), (0.0, None, UP, 1),
    (F0, None, DOWN, 0.5), (F0, None, F0 / 4, 0.25), (UP, None, F0, 0.5), (F0, None, 1.5 * F0, 1.5),
    (F0, None, F0 + 0.4, 1), (F0, None, F0 - 0.4, 1), (F0 + 0.4, None, UP, 2),       # an LLRF offset is no other frequency
    (F0, F0, DOWN, 0.5), (F0 + 0.4, F0, DOWN, DOWN / (F0 + 0.4)),                    # stated as the train's
    (F0, F0 / 4, DOWN, 1), (F0, F0 / 4, 1.5 * F0, 2), (F0, F0 / 4, UP, 2),           # as another one: as in 1.26.4
])
def test_how_many_rf_periods_the_neighbours_are_away(f_train, stated, f, periods):
    """One period of the train, at the RF frequency ``f``."""
    b = _dc_beam(f_train or F0, n=2, rate=stated)
    b.ref.switch_clock(f)
    b.bunch_train_frequency = f_train
    assert PicSolver._train_spacing(b) == pytest.approx(periods, rel=1e-12)


@pytest.mark.parametrize("f, core, on", [
    (F0, 36.0, True), (F0, 34.0, False), (UP, 36.0, True), (UP, 34.0, False),    # degrees of the RF, as ever
    (DOWN, 18.0, True), (DOWN, 17.0, False),                                     # of the bunch period, where the RF is slower
])
def test_how_long_a_bunch_is_that_gets_neighbours(f, core, on):
    b = _dc_beam(F0, n=400, current=1.0)
    b.continuous, b.bunch_train, b.bunch_train_frequency = False, True, F0
    b.ref.switch_clock(f)
    b.particles[:, 4] = np.linspace(-1.0, 1.0, 400) * core / 0.68          # half of its 16-84 % span: ``core``
    solver = PicSolver(_sc())
    solver.kick(b, 1.0)
    assert solver._train_engaged is on


@pytest.mark.parametrize("f_off", [UP, DOWN, F0 / 4, 1.5 * F0])
@pytest.mark.parametrize("rate", [None, F0], ids=["", "rate stated"])
def test_the_frequency_of_a_cavity_that_is_off_does_not_matter(f_off, rate):
    """The particles' neighbours stand one period of the beam away in any
    clock, at 40 MHz too, where that period is 90 deg: less than what a bunch
    needs elsewhere to have neighbours at all."""
    want, got = _dc_beam(F0), _dc_beam(F0, rate=rate)
    _run(_behind([_off("gap", F0)]), want)
    _run(_behind([_off("gap", f_off)]), got)
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-7, atol=1e-7)


def test_one_bunch_of_a_harmonic_buncher_in_the_slower_main_rf():
    """A beam created at the buncher's own frequency: one of its bunches, and
    in the main RF the next one is half a period away.  Against the middle one
    of nine without neighbours; until 1.26.4 the next ones stood a whole period
    away: 0.8 % in x', 5 % in the energy spread."""
    n, line = 2000, _behind([_buncher("gap", UP, volt=0.002)], volt=0.002)
    nine, one = Beam(ref=_ref(UP), n_particles=9 * n, current=CURRENT), _dc_beam(UP, n=n)
    nine.particles[:] = np.tile(one.particles, (9, 1))
    nine.particles[:, 4] += 360.0 * np.repeat(np.arange(-4, 5), n)
    nine.continuous = True
    nine.bunch_frequency = UP / 9
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b, nz, images in ((nine, 9 * 20, False), (one, 20, None)):
            Simulation(line, b, space_charge=SpaceChargeConfig(nx=20, ny=20, nz=nz, grid_mode="adaptive", train_images=images)).run()
    middle = nine.particles[4 * n:5 * n]
    for c, close in ((0, 1e-3), (1, 3e-3), (2, 1e-3), (3, 3e-3), (5, 0.02)):
        assert one.particles[:, c].std() == pytest.approx(middle[:, c].std(), rel=close), c


@pytest.mark.parametrize("f0", [F0, UP, DOWN])
@pytest.mark.parametrize("f_off", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_behind_a_cavity_that_is_off_the_main_rf_takes_one_of_its_periods(f_off, f0):
    """Whatever the beam was created at.  (The pieces up to there differ in
    length, their ends lie elsewhere: 0.5 % is left.)"""
    want, got = _dc_beam(F0, n=3000), _dc_beam(f0, n=3000)
    _run(_behind([_off("gap", F0)]), want)
    _run(_behind([_off("gap", f_off)]), got)
    assert got.bunch_frequency == F0 and _pc(got) == pytest.approx(_pc(want))
    assert np.ptp(got.particles[:, 4]) == pytest.approx(np.ptp(want.particles[:, 4]), rel=0.01)
    for c in (0, 1, 2, 3, 5):
        assert got.particles[:, c].std() == pytest.approx(want.particles[:, c].std(), rel=5e-3), c


@pytest.mark.parametrize("card", [True, False], ids=["FREQ cards", "no card"])
@pytest.mark.parametrize("f0", [F0, DOWN, 100.0])
@pytest.mark.parametrize("kind", KINDS)
def test_a_harmonic_buncher_in_front_of_the_main_rf(kind, f0, card):
    """325 MHz, then 162.5 MHz: one period of the main RF, with the two
    bunches the harmonic buncher makes in it, whatever the beam was created at."""
    want, got = _dc_beam(F0), _dc_beam(f0)
    _run(_behind([_buncher(kind, UP)]), want)
    _run(_behind([*([Freq("CARD", UP)] if card else []), _buncher(kind, UP)], card=card), got)
    for b in (want, got):
        assert b.bunch_frequency == b.bunch_train_frequency == F0 and _pc(b) == pytest.approx(CURRENT * 1e3 / F0)
        assert np.ptp(b.particles[:, 4]) == pytest.approx(360.0, rel=0.05)
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("first", [_buncher, _off], ids=["harmonic buncher", "switched off"])
def test_against_a_long_piece_of_the_continuous_beam(first):
    """What is right, from five periods of the beam without any neighbours
    (``bunch_frequency_MHz`` stated, nothing is cut): the same particles in
    each, looked at in the middle one.  Two ways to get the neighbours of one
    period.  Until 1.26.4 they stood at half the distance: sizes 3 to 5 % off."""
    n, line = 3000, _behind([first("gap", UP)])
    long = Beam(ref=_ref(F0), n_particles=5 * n, current=CURRENT)
    one = _dc_beam(F0, n=n)
    long.particles[:] = np.tile(one.particles, (5, 1))
    long.particles[:, 4] += 360.0 * np.repeat(np.arange(-2, 3), n)
    long.continuous = True
    long.bunch_frequency = F0 / 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b, nz, images in ((long, 5 * 24, False), (one, 24, None)):
            Simulation(line, b, space_charge=SpaceChargeConfig(nx=20, ny=20, nz=nz, grid_mode="adaptive", train_images=images)).run()
    middle = long.particles[2 * n:3 * n]
    for c in (0, 1, 2, 3, 5):
        assert one.particles[:, c].std() == pytest.approx(middle[:, c].std(), rel=6e-3), c


def test_a_beam_created_at_the_frequency_of_the_harmonic_buncher_stays_one_bunch_of_it():
    """As ever: nothing changes for a beam that has the first RF's frequency
    (a 325 MHz linac with a 162.5 MHz cavity behind it looks the same)."""
    b = _dc_beam(UP)
    _run(_behind([_buncher("gap", UP)]), b)
    assert b.bunch_frequency == b.bunch_train_frequency == UP
    assert np.ptp(b.particles[:, 4]) < 200.0


@pytest.mark.parametrize("card", [True, False], ids=["FREQ cards", "no card"])
def test_a_harmonic_buncher_and_the_main_rf_in_two_lattices(card):
    """The whole line, named to the first one as the manual says, makes one
    line of them; without it HELIX knows of no main RF in time."""
    front = [_d(50.0), *([Freq("CARD", UP)] if card else []), _buncher("gap", UP, name="HARMONIC"), _d(150.0),
             *([Freq("BACK", F0)] if card else [])]
    rest = [_buncher("gap", F0, name="MAIN"), _d(150.0)]
    want, got, alone = (_dc_beam(F0, n=400) for _ in range(3))
    _run(_line(*front, *rest), want)
    first = _line(*front)
    first.part_of = _line(*front, *rest)
    for lat, b in ((first, got), (_line(*rest), got), (_line(*front), alone), (_line(*rest), alone)):
        _run(lat, b)
    np.testing.assert_array_equal(got.particles, want.particles)
    assert got.bunch_frequency == want.bunch_frequency == F0 and alone.bunch_frequency == UP


@pytest.mark.parametrize("card", [True, False], ids=["FREQ cards", "no card"])
@pytest.mark.parametrize("rate, periods", [(F0, 1.0), (UP, 0.5), (F0 / 4, None)], ids=["the main RF's", "the first's", "another one"])
@pytest.mark.parametrize("f0", [F0, UP])
def test_a_stated_rate_with_a_harmonic_buncher(f0, rate, periods, card):
    """Stated as the main RF's: one period of that.  As the first one's: one
    bunch of that.  Any other: the bunch it describes, as it comes."""
    b = _dc_beam(f0, n=300, current=0.0, rate=rate)
    b.particles[:, [1, 3]] = 0.0
    before = b.particles[:, 4].copy()
    front = [*([Freq("CARD", UP)] if card else []), _buncher("gap", UP, volt=1e-9)]
    _run(_behind(front, card=card, volt=1e-9), b, sc=False)
    if periods is None:
        periods = 0.5 if card or f0 == UP else 1.0
    assert b.bunch_frequency == rate and b.bunch_train_frequency == (UP if rate != F0 else F0)
    np.testing.assert_allclose(b.particles[:, 4], periods * before, rtol=0, atol=0.1)


def test_another_stated_rate_behind_a_cavity_that_is_off():
    """The rate stays; the train is that of the RF, as in any line."""
    b = _dc_beam(UP, n=200, rate=F0 / 4)
    _run(_behind([_off("gap", UP)]), b)
    assert b.bunch_frequency == F0 / 4 and b.bunch_train_frequency == F0


@pytest.mark.parametrize("first", [_buncher, _off], ids=["harmonic buncher", "switched off"])
def test_the_phase_fold_takes_the_period_of_the_main_rf(first):
    """``periodic_phase``: until 1.26.4 the fold laid the two halves of the
    period over each other and then gave up at the main RF."""
    b = _dc_beam(F0, n=600)
    b.particles[:, 5] = np.linspace(-0.02, 0.02, 600)          # (fast enough to leave the period)
    b.periodic_phase = True
    line = _behind([first("gap", UP)])
    line.elements[1].length = line.elements[-1].length = 1500.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim = Simulation(line, b, space_charge=_sc())
        sim.run()
    phase = b.particles[b.alive_mask, 4]
    assert np.abs(phase).max() <= 180.0 and np.ptp(phase) > 340.0


@pytest.mark.parametrize("card", [True, False], ids=["FREQ cards", "no card"])
@pytest.mark.parametrize("first", [_buncher, _off], ids=["harmonic buncher", "switched off"])
def test_envelope_with_both(first, card):
    s0, want = _env(_behind([first("gap", F0 if first is _off else UP)]), F0)
    for f0 in (F0, DOWN):
        front = [*([Freq("CARD", UP)] if card else []), first("gap", UP)]
        s1, got = _env(_behind(front, card=card), f0)
        assert s0._bunch_freq == s1._bunch_freq == F0 and not s1._unbunched
        close = 1e-9 if first is _buncher or f0 == F0 and not card else 0.015    # (a piece of another length up to the RF)
        np.testing.assert_allclose(np.asarray(got.sigma_matrix[-3:]), np.asarray(want.sigma_matrix[-3:]), rtol=close, atol=1e-6 if close > 1e-6 else 1e-12)
        s2, _ = _env(_behind(front, card=card), f0, bunch_frequency=F0 / 4)
        assert s2._bunch_freq == F0 / 4


@pytest.mark.parametrize("sc", [False, True], ids=["0 mA", "20 mA"])
@pytest.mark.parametrize("allow", [True, False], ids=["allow_dc_crossing", "straight from the run"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ cards", "no card"])
@pytest.mark.parametrize("first", [_buncher, _off], ids=["harmonic buncher", "switched off"])
def test_the_way_back_through_both(first, card, allow, sc):
    b = _dc_beam(F0, n=400, current=CURRENT if sc else 0.0)
    before = b.particles.copy()
    # (without permission a drift in front is undone as a bunch in a train, not as a continuous beam)
    front = [_d(name="D0")] if allow or not sc else []
    lat = _behind([*front, *([Freq("CARD", UP)] if card else []), first("gap", UP)], card=card)
    behind = _there_and_back(lat, b, sc=sc, allow=allow)
    assert behind == (F0, False) and b.continuous == allow and b.unbunched == (0.0 if allow else F0)
    assert b.bunch_frequency == b.ref.frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-7, atol=1e-7)


# ------------------------------------------------------------- one Beam object
@pytest.mark.parametrize("lens", [False, True], ids=["", "lens"])
@pytest.mark.parametrize("cut", [1, 2, 3, 4, 5])
def test_a_line_run_in_two_pieces(cut, lens):
    """The same beam object, or a copy or a pickle of it between the pieces."""
    def line():
        return [_lens(F0) if lens else _d(20.0), _d(20.0, "D1"), Freq("CARD", UP), _buncher("gap", UP), _d(60.0, "D2"), _d(60.0, "D3")]
    whole = _dc_beam(F0, n=300)
    _run(_line(*line()), whole)
    b = _dc_beam(F0, n=300)
    _run(_line(*line()[:cut]), b)
    b = pickle.loads(pickle.dumps(b))
    _run(_line(*line()[cut:]), b)
    assert b.bunch_frequency == whole.bunch_frequency == UP and b.bunching == whole.bunching
    np.testing.assert_array_equal(b.particles, whole.particles)


def _mesh_line(front, f, between=2, card=()):
    """A lens, or a cavity that is off (also one that sets another clock), or
    drifts only, in front of the first RF at ``f``."""
    first = {"lens": lambda: _lens(F0), "cavity off": lambda: _off("gap", F0), "another clock": lambda: _off("gap", 1.5 * F0),
             "drifts": lambda: _d(20.0, "D")}[front]()
    e = [_d(20.0, "D0"), first, *[_d(name=f"B{i}") for i in range(between)],
         _buncher("gap", f), *[_d(name=f"D{i}") for i in range(1, 5)]]
    if card:
        e.insert(2 + between + ["in front of the RF", "behind the RF", "a drift later"].index(card), ScGridDirective("CARD", 3.0))
    return _line(*e)


def _forward(pic, *line, b=None, **kw):
    b = b or _dc_beam(F0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Tracker(_mesh_line(*line, **kw), b, pic_solver=pic).run()
    return b


def _undo(b, pic, *line, f0=F0, dc=True, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backtrack_distribution(_mesh_line(*line, **kw), b, _ref(f0), pic_solver=pic, allow_dc_crossing=dc)
    return b


def _fixed(images=None, **kw):
    return PicSolver(SpaceChargeConfig(nx=16, ny=16, nz=16, train_images=images, **kw))


@pytest.fixture
def meshes(monkeypatch):
    """The corners of the mesh of every kick, one after the other, each once."""
    seen, fit = [], PicSolver._setup_grid

    def noted(self, coords):
        fit(self, coords)
        now = np.array([self._grid_min, self._grid_max])
        np.testing.assert_allclose(self._solver.dx, (now[1] - now[0]) / (self._n_grid - 1), rtol=1e-12)
        if not seen or not np.array_equal(seen[-1], now):
            seen.append(now)
    monkeypatch.setattr(PicSolver, "_setup_grid", noted)
    return seen


IMAGES = pytest.mark.parametrize("images", [False, True], ids=["one bunch", "with its neighbours"])
MESH = [pytest.mark.parametrize("f", [UP, DOWN, 3 * F0], ids=["twice the frequency", "half of it", "three times"]),
        pytest.mark.parametrize("front", ["lens", "cavity off", "another clock"])]


def _on(marks):
    def mark(test):
        for m in marks:
            test = m(test)
        return test
    return mark


@IMAGES
@_on(MESH)
def test_the_length_of_the_mesh_goes_with_the_cut(front, f, images, meshes):
    """The default mesh is fitted to the beam at the first kick and kept.  In
    front of the RF that is a piece of one of the beam's own periods, out of
    which the first RF cuts one of its: at once the beam is longer or shorter,
    and as wide as before.  So is the mesh; and on the way back it is again
    what it was, with a new solver as with that of the run."""
    pic, scale = _fixed(images), [1.0, 1.0, F0 / f]
    b = _forward(pic, front, f)
    assert b.bunch_frequency == b.bunching.piece == f and len(meshes) == 2
    np.testing.assert_allclose(meshes[1], meshes[0] * scale, rtol=1e-15)
    there = meshes[:]
    meshes.clear()
    _undo(copy.deepcopy(b), pic, front, f)
    np.testing.assert_array_equal(meshes, there[::-1])
    meshes.clear()
    _undo(b, _fixed(images), front, f)
    assert b.bunch_frequency == b.bunching.piece == F0 and len(meshes) == 2
    np.testing.assert_allclose(meshes[1] * scale, meshes[0], rtol=1e-15)


@pytest.mark.parametrize("f0", [UP, DOWN], ids=["created at twice the frequency", "created at half of it"])
@pytest.mark.parametrize("front", ["lens", "cavity off"])
def test_a_first_rf_at_a_sharp_waist(front, f0):
    """The beam is ten times as wide in front of the RF and behind it as in it:
    with a mesh as wide as the beam is there most of the particles would be
    outside later on (x-emittance 3.8 times too large)."""
    def width_divergence_emittance(created):
        b = _dc_beam(created, n=3000, current=10.0)
        b.particles[:, [1, 3]] = 0.05 * b.particles[:, [1, 3]] - 2.0 * b.particles[:, [0, 2]]
        line = [_d(50.0, "D0"), _lens(created) if front == "lens" else _off("gap", created), _d(225.0, "B1"), _d(225.0, "B2"),
                _buncher("gap", F0), *[_d(100.0, f"D{i}") for i in range(1, 7)]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Simulation(_line(*line), b, space_charge=SpaceChargeConfig(nx=32, ny=32, nz=32)).run()
        x, xp = b.particles[:, 0], b.particles[:, 1]
        return [x.std(), xp.std(), np.sqrt(np.linalg.det(np.cov(x, xp)))]
    np.testing.assert_allclose(width_divergence_emittance(f0), width_divergence_emittance(F0), rtol=0.02)


@pytest.mark.parametrize("between", [2, 0], ids=["drifts in front of the RF", "none"])
@IMAGES
@MESH[0]
@pytest.mark.parametrize("front", ["lens", "cavity off", "another clock", "drifts"])
def test_a_solver_that_tracks_many_times(front, f, images, between):
    """Its mesh is that of the first run, on each side of the first RF,
    however often it goes there and back."""
    pic, ends, b = _fixed(images), {}, None
    for way in ("there", "there", "back", "there", "back", "there"):
        b = _forward(pic, front, f, between) if way == "there" else _undo(copy.deepcopy(b), pic, front, f, between)
        np.testing.assert_array_equal(b.particles, ends.setdefault(way, b.particles.copy()))


@IMAGES
@_on(MESH)
def test_a_solver_that_was_used_behind_the_first_rf_before(front, f, images, meshes):
    """Where its mesh was fitted does not matter for the length: in front of
    the RF it is one of the beam's own periods, behind it one of the RF's."""
    pic = _fixed(images)
    _forward(pic, "drifts", f)                       # (in front of the RF the kicks are those of a continuous beam)
    assert len(meshes) == 1
    behind = meshes.pop()
    _forward(pic, front, f)
    assert len(meshes) == 2
    np.testing.assert_allclose(meshes[0], behind * [1.0, 1.0, f / F0], rtol=1e-15)
    np.testing.assert_array_equal(meshes[1], behind)


def test_one_solver_for_continuous_beams_of_several_frequencies(meshes):
    """The mesh is as long as one period of each, and as wide as for the first."""
    pic = _fixed()
    for f in (F0, UP, DOWN, F0):
        _forward(pic, "cavity off", f, b=_dc_beam(f))
    first, twice, half, again = meshes
    for mesh, f in ((twice, UP), (half, DOWN), (again, F0)):
        np.testing.assert_allclose(mesh, first * [1.0, 1.0, F0 / f], rtol=1e-15)


def _flagged_bunch(rate=None, f=F0, flag=True):
    """Its particles do not fill the period."""
    b = _dc_beam(f, rate=rate)
    b.particles[:, 4] = np.random.default_rng(3).normal(0.0, 50.0, b.n_particles)
    b.continuous = flag
    return b


@pytest.mark.parametrize("rate", ["the RF's", "none", "another"])
@_on(MESH)
def test_the_mesh_of_a_flagged_bunch(front, f, rate, meshes):
    """The first RF cuts one of its periods out of it only where that rate was
    stated: else it is a bunch, and the mesh stays as it was fitted."""
    pic, ends = _fixed(False), []
    for _ in range(3):
        ends.append(_forward(pic, front, f, b=_flagged_bunch({"the RF's": f, "none": None, "another": F0 / 4}[rate])).particles)
    if rate == "the RF's":
        assert len(meshes) == 6
        np.testing.assert_allclose(meshes[1], meshes[0] * [1.0, 1.0, F0 / f], rtol=1e-15)
        np.testing.assert_array_equal(meshes[2:], [*meshes[:2]] * 2)
    else:
        assert len(meshes) == 1
    np.testing.assert_array_equal(ends[1], ends[0])
    np.testing.assert_array_equal(ends[2], ends[0])


#: Beams that one solver may see one after the other, and the first RF of each.
USES = {
    "cut in two": (lambda: _dc_beam(F0), UP),
    "twice as long": (lambda: _dc_beam(F0), DOWN),
    "of the RF's frequency": (lambda: _dc_beam(UP), UP),
    "another rate stated": (lambda: _dc_beam(F0, rate=F0 / 4), UP),
    "a flagged bunch": (lambda: _flagged_bunch(f=DOWN), UP),
    "a flagged bunch, the RF's rate stated": (lambda: _flagged_bunch(UP), UP),
    "a flagged bunch, another rate stated": (lambda: _flagged_bunch(F0, DOWN), UP),
    "a bunch": (lambda: _flagged_bunch(flag=False), UP),
}


@pytest.mark.parametrize("one, other", itertools.permutations(USES, 2))
def test_one_solver_for_two_beams(one, other):
    """Whatever else the solver of a run has tracked, before it and after it,
    with it the way back ends at the start, to rounding
    (06_running/01_python_api); and each run is again what it was."""
    pic = _fixed(False)                              # (neighbours come in at 35 deg and leave at 25: not the same places on the way back)

    def there(which):
        make, f = USES[which]
        return _forward(pic, "cavity off", f, b=make())
    first = there(one)
    start, b = USES[other][0](), there(other)
    assert np.abs(b.particles - start.particles).max() > 0.1
    np.testing.assert_array_equal(there(one).particles, first.particles)
    _undo(b, pic, "cavity off", USES[other][1], f0=start.ref.frequency, dc=start.continuous)
    np.testing.assert_allclose(b.particles, start.particles, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("rate", [None, F0 / 4, UP], ids=["no rate stated", "another", "the RF's"])
def test_another_beam_between_the_parts_of_a_run(rate):
    """The mesh behind the first RF is that for the length of the bunch, also
    where the solver has just tracked a beam of another length."""
    ends = []
    for between in (False, True):
        pic, b = _fixed(), _dc_beam(F0, rate=rate)
        line = _mesh_line("cavity off", UP).elements
        for k, part in enumerate((line[:5], line[5:])):
            if k and between:
                _forward(pic, "cavity off", 3 * F0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Tracker(_line(*part), b, pic_solver=pic).run()
        ends.append(b.particles)
    np.testing.assert_array_equal(ends[0], ends[1])


@pytest.mark.parametrize("known", [True, False], ids=["the beam of the run", "a beam that HELIX has not seen"])
@IMAGES
@_on(MESH)
def test_the_way_back_to_the_exit_of_the_first_rf(front, f, images, known):
    """With the solver of the run, and only behind the first RF: exact, also
    where nothing says that the beam was continuous."""
    pic, b, line = _fixed(images), _dc_beam(F0), _mesh_line(front, f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for part in (line.elements[:5], line.elements[5:]):
            there = b.particles.copy()
            Tracker(_line(*part), b, pic_solver=pic).run()
        assert np.abs(b.particles - there).max() > 0.1
        b = b if known else _as_new(b)
        backtrack_distribution(line, b, _ref(F0), pic_solver=pic, start=5)
    np.testing.assert_allclose(b.particles, there, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("begins", ["behind the RF", "in front of it"])
@_on(MESH)
def test_the_way_back_of_a_beam_that_no_run_has_brought(front, f, begins, meshes):
    """Then the line tells how long it is, on each side of the first RF."""
    pic, line = _fixed(), _mesh_line(front, f).elements
    exits = _dc_beam(F0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Tracker(_line(*line[:3 if begins == "in front of it" else None]), exits, pic_solver=_fixed()).run()
        _forward(pic, front, UP, b=_dc_beam(UP))     # (the mesh of a beam of another length)
        fitted = meshes[-1]
        meshes.clear()
        one = _as_new(exits)
        back = _line(*line[:3]) if begins == "in front of it" else _line(*line)
        backtrack_distribution(back, one, _ref(F0), pic_solver=pic, allow_dc_crossing=True)
    in_front = fitted * [1.0, 1.0, UP / F0]
    want = [in_front] if begins == "in front of it" else [in_front * [1.0, 1.0, F0 / f], in_front]
    assert len(meshes) == len(want)
    np.testing.assert_allclose(meshes, want, rtol=1e-14)


@pytest.mark.parametrize("f", [UP, DOWN, F0], ids=["twice the frequency", "half of it", "the same"])
@pytest.mark.parametrize("front", ["lens", "cavity off", "another clock"])
def test_the_way_back_with_the_meshes_of_the_run(front, f):
    """With the solver of the run itself the default mesh undoes it exactly
    (06_running/01_python_api)."""
    start = _dc_beam(F0).particles
    pic = _fixed()
    b = _forward(pic, front, f)
    assert np.abs(b.particles - start).max() > 0.1
    _undo(b, pic, front, f)
    assert b.bunch_frequency == F0 and b.continuous
    np.testing.assert_allclose(b.particles, start, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("off", [1e-12, 1e-9, -1e-9])
def test_a_first_rf_that_is_next_to_the_frequency_of_the_beam(off):
    """No step in the results where the RF's frequency is that of the beam."""
    same, near = _forward(_fixed(), "lens", F0), _forward(_fixed(), "lens", F0 * (1.0 + off))
    np.testing.assert_allclose(near.particles.std(axis=0), same.particles.std(axis=0), rtol=1e-6)


@_on(MESH)
def test_a_mesh_card_at_the_first_rf(front, f):
    """The mesh that a card asks for is fitted at the next kick, on whichever
    side of the RF the card stands."""
    without, there, here = (_forward(_fixed(False), front, f, card=card).particles
                            for card in ("", "in front of the RF", "behind the RF"))
    np.testing.assert_array_equal(there, here)
    assert np.abs(there - without).max() > 1e-3


@_on(MESH)
def test_the_mesh_of_a_card_in_the_next_run(front, f, meshes):
    """It is kept as the first one was: in front of the RF it is as much
    longer or shorter."""
    pic = _fixed(False)
    _forward(pic, front, f, card="a drift later")
    assert len(meshes) == pic.stats()["green_builds"] == 3        # (in front of the RF, behind it, the card's)
    of_the_card = meshes[-1]
    meshes.clear()
    _forward(pic, front, f)
    assert len(meshes) == 2
    np.testing.assert_allclose(meshes, [of_the_card * [1.0, 1.0, f / F0], of_the_card], rtol=1e-15)


def test_the_mesh_of_a_card_at_the_last_kick(meshes):
    """The next beam, whose piece is half as long again, starts from it."""
    pic = _fixed(False)
    line = _line(_off("gap", F0), _d(name="D1"), _buncher("gap", UP), _d(name="D2"), ScGridDirective("CARD", 3.0), _d(1.0, "D3"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Tracker(line, _dc_beam(F0), pic_solver=pic).run()
    assert len(meshes) == 3
    of_the_card = meshes[-1]
    meshes.clear()
    _forward(pic, "cavity off", 2 * UP, b=_dc_beam(2 * UP))
    np.testing.assert_allclose(meshes, [of_the_card * [1.0, 1.0, 0.5]], rtol=1e-15)


@_on(MESH)
def test_a_field_that_is_kept_for_some_kicks_ends_at_the_first_rf(front, f):
    """The kicks behind the RF are those of a run that starts there."""
    def config():
        return SpaceChargeConfig(nx=16, ny=16, nz=16, grid_mode="adaptive", reuse_every=6)
    whole, parts = _dc_beam(F0), _dc_beam(F0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_mesh_line(front, f), whole, space_charge=config()).run()
        for part in (_mesh_line(front, f).elements[:4], _mesh_line(front, f).elements[4:]):
            Simulation(_line(*part), parts, space_charge=config()).run()
    assert whole.bunch_frequency == parts.bunch_frequency == f
    np.testing.assert_array_equal(whole.particles, parts.particles)


@pytest.mark.parametrize("split", ["in front of the lens", "behind the RF"])
@pytest.mark.parametrize("where", ("card", *WHERE))
@pytest.mark.parametrize("f", [F0, UP], ids=["the beam's frequency", "twice that"])
def test_a_run_split_at_a_file(tmp_path, f, where, split):
    """As the manual says (04_beam/04_dst_io): a ``.dst`` of the continuous
    beam in front of the first lens, restarted as continuous, or one of the
    bunch behind the first RF, restarted with its rate.  The file has neither."""
    from linac_gen.cli.common import write_final_dst
    front = (Freq("CARD", f),) if where == "card" else _lens_front(where, f)
    line = [_d(20.0, "D0"), *front, _buncher("gap", f), _d(name="D1"), _d(name="D2")]
    cut = 1 if split == "in front of the lens" else len(line) - 1
    whole, b = _dc_beam(F0, n=1000), _dc_beam(F0, n=1000)
    _run(_line(*line), whole)
    _run(_line(*line[:cut]), b)
    write_final_dst(b, str(tmp_path / "split.dst"))
    how = dict(continuous=True) if cut == 1 else dict(continuous=False, bunch_frequency_MHz=whole.bunch_frequency)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = create_beam(BeamConfig(species="proton", source="file", distribution_file=str(tmp_path / "split.dst"), current=CURRENT, **how), seed=1)
    _run(_line(*line[cut:]), b)
    assert b.bunch_frequency == whole.bunch_frequency == f and _pc(b) == pytest.approx(_pc(whole))
    for c in range(6):
        assert b.particles[:, c].std() == pytest.approx(whole.particles[:, c].std(), rel=0.02), c


@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_a_beam_put_back_to_its_start_by_hand(f):
    """A script that runs one Beam object twice, from the stored particles and
    reference: the first run leaves nothing behind, neither for a continuous
    beam nor, where the script does not set the flag again, for the bunched
    one it then is, at the rate it was created with and with its neighbours one
    period of that away."""
    lat = _line(_d(20.0), Freq("CARD", f), _buncher("gap", f), _d(60.0))
    b = _dc_beam(F0, n=300)
    start, ref = b.particles.copy(), b.ref.copy()
    _run(lat, b)
    first = b.particles.copy()
    b.particles[:], b.ref, b.continuous = start, ref.copy(), True
    _run(lat, b)
    np.testing.assert_array_equal(b.particles, first)
    b.particles[:], b.ref = start, ref.copy()
    _run(lat, b)
    bunched = _dc_beam(F0, n=300)
    bunched.continuous, bunched.bunch_train, bunched.bunch_train_frequency = False, True, F0
    _run(lat, bunched)
    assert b.bunch_frequency == bunched.bunch_frequency == b.bunch_train_frequency == F0
    np.testing.assert_array_equal(b.particles[:, :4], bunched.particles[:, :4])
    # and so it goes back: a bunch from the start, not one that the RF made
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge=_sc()).run_backtrack(entrance_ref=ref.copy())
    assert b.bunch_frequency == F0 and not b.unbunched
    np.testing.assert_allclose(b.particles, start, rtol=1e-9, atol=1e-9)


def test_put_back_by_hand_where_there_is_one_frequency():
    """Nothing is touched, the rate of a detuned buncher's train neither."""
    lat = _line(_d(20.0), _buncher("gap", F0, frequency_offset=0.3), _d(60.0))
    b = _dc_beam(F0, n=300)
    b.particles[:, 4] = (np.arange(300) + 0.5) / 300 * 360.0 - 180.0
    start, ref = b.particles.copy(), b.ref.copy()
    _run(lat, b)
    b.particles[:], b.ref = start, ref
    _run(lat, b)
    assert b.bunch_frequency == F0 and b.bunch_train_frequency == pytest.approx(F0 + 0.3)


@pytest.mark.parametrize("ref", ["the same", "a copy", "a new one"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("kick", [0.0, 0.05], ids=["", "kicked between the turns"])
def test_the_same_line_once_more_from_s_0(kick, card, ref):
    """A cell tracked turn by turn, s counted from 0 each time: its RF bunched
    the beam in the first turn, at its frequency, and the clock still has it,
    in a new reference particle too.  So also where the script does something
    to the particles between the turns."""
    lat = _line(_d(20.0), *([Freq("CARD", UP)] if card else []), _buncher("gap", UP), _d(60.0))
    b = _dc_beam(F0, n=300)
    _run(lat, b)
    if ref != "the same":
        b.ref = b.ref.copy() if ref == "a copy" else ReferenceParticle(species=PROTON, w_kin=b.ref.w_kin, frequency=UP)
    b.ref.s = 0.0
    b.particles[:, 1] += kick
    want = _as_new(b)
    for one in (b, want):
        _run(lat, one)
        assert one.bunch_frequency == UP and not one.continuous
    assert b.bunching.first_rf == (140.0, "BUNCHER")
    np.testing.assert_array_equal(b.particles, want.particles)


@pytest.mark.parametrize("ref", ["the same", "a copy", "a new one"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("kick, longer", [(0.0, 1.0), (0.05, 1.0), (0.0, 1.7)],
                         ids=["", "kicked between the turns", "made 1.7 times as long between them"])
def test_the_same_line_once_more_where_it_ends_on_the_first_clock(kick, longer, card, ref):
    """The clock at its end is the one the beam was created on.  A second and
    a third turn go on with the bunch of the first, also where the script does
    something to it between them or makes a new reference; put back by hand,
    the beam starts anew."""
    lat = _line(_d(20.0), *([Freq("CARD", UP)] if card else []), _buncher("gap", UP), _d(60.0), Freq("BACK", F0), _d(20.0))
    b = _dc_beam(F0, n=300)
    start, ref0 = b.particles.copy(), b.ref.copy()
    _run(lat, b)
    first, w_kin = b.particles.copy(), b.ref.w_kin
    for _ in range(2):
        if ref != "the same":
            b.ref = b.ref.copy() if ref == "a copy" else ReferenceParticle(species=PROTON, w_kin=w_kin, frequency=F0)
        b.ref.s = 0.0
        b.particles[:, 1] += kick
        b.particles[:, 5] += kick * 1e-3
        b.particles[:, 4] *= longer
        assert b.ref.frequency == F0
        want = _as_new(b)
        for one in (b, want):
            _run(lat, one)
            assert one.bunch_frequency == one.bunch_train_frequency == UP and not one.continuous
        np.testing.assert_array_equal(b.particles, want.particles)
    b.particles[:], b.ref, b.continuous = start, ref0.copy(), True
    _run(lat, b)
    np.testing.assert_array_equal(b.particles, first)
    b.particles[:], b.ref = start, ref0.copy()
    _run(lat, b)
    assert b.bunch_frequency == b.bunch_train_frequency == F0


def _one_period(b):
    """The rms length of a continuous beam's piece, in degrees of the clock."""
    return 360.0 / np.sqrt(12.0) * b.ref.frequency / F0


@pytest.mark.parametrize("flag", [True, False], ids=["flagged continuous", "not flagged"])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_the_particles_put_back_and_not_the_reference(f, flag):
    """A script that scans the voltage of a buncher may do so, for nothing is
    accelerated: s goes on from the end of the last run.  The clock is the
    first one again, and the phases are those of the start."""
    lat = _line(_d(20.0), Freq("CARD", f), _buncher("gap", f), _d(60.0), Freq("BACK", F0))
    b, want = _dc_beam(F0, n=300), _dc_beam(F0, n=300)
    want.continuous = flag
    if not flag:
        want.bunch_train, want.bunch_train_frequency = True, F0
    start = b.particles.copy()
    _run(lat, b)
    b.particles[:], b.continuous = start, flag
    seen = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge=_sc(), element_entry_hook=lambda e, i, beam: seen.append(beam.bunch_frequency)).run()
    _run(lat, want)
    assert seen[0] == F0 and b.bunch_frequency == want.bunch_frequency == b.bunch_train_frequency == (f if flag else F0)
    np.testing.assert_array_equal(b.particles, want.particles)


@pytest.mark.parametrize("ref", ["the same", "a new one"])
def test_on_the_clock_of_the_rf_a_beam_is_never_at_its_start(ref):
    """Whatever its length, here made that of the start."""
    lat = _line(_d(20.0), _buncher("gap", UP), _d(60.0))
    b = _dc_beam(F0, n=300)
    _run(lat, b)
    b.particles[:, 4] *= _one_period(b) / b.particles[:, 4].std()
    if ref == "a new one":
        b.ref = ReferenceParticle(species=PROTON, w_kin=b.ref.w_kin, frequency=UP)
    b.ref.s = 0.0
    _run(lat, b)
    assert b.bunch_frequency == b.bunch_train_frequency == UP


@pytest.mark.parametrize("sc", [False, True], ids=["0 mA", "20 mA"])
@pytest.mark.parametrize("apart", [False, True], ids=["", "the drift in a line of its own"])
def test_a_bunch_as_long_as_the_continuous_beam_was_at_the_start(apart, sc):
    """So long has a long drift made it at the end of the line, where the clock
    is the first one again.  The line tracked once more goes on with it; so
    also where the walk back of that pass left it so."""
    line = [_d(20.0), Freq("CARD", UP), _buncher("gap", UP), _d(1650.0), Freq("BACK", F0)]
    lat = _line(*line)
    b = _dc_beam(F0, n=300, current=CURRENT if sc else 0.0)
    b.particles[:, [1, 3]] = 0.0
    if apart:
        _run(_line(*line[:3]), b, sc=sc)
        _run(_line(*line[3:]), b, sc=sc)
    else:
        _run(lat, b, sc=sc)
    first, ref = b.particles.copy(), b.ref.copy()
    assert b.particles[:, 4].std() == pytest.approx(_one_period(b), rel=0.08)
    ref.s = 0.0
    ends = []
    for _ in range(2):
        b.ref.s = 0.0
        _run(lat, b, sc=sc)
        assert b.bunch_frequency == b.bunch_train_frequency == UP
        ends.append(b.particles.copy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Simulation(lat, b, space_charge=_sc() if sc else "off").run_backtrack(entrance_ref=ref.copy())
        np.testing.assert_allclose(b.particles, first, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(ends[1], ends[0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("anew", [False, True], ids=["the same particles", "drawn anew"])
@pytest.mark.parametrize("s_goes_on", [True, False], ids=["s goes on", "s from 0 in each"])
@pytest.mark.parametrize("back", [True, False], ids=["ends on the first clock", "on the RF's"])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_put_back_by_hand_in_front_of_a_line_in_two_lattices(f, back, s_goes_on, anew):
    """The first has no RF.  The beam, not flagged continuous again, is a
    bunch at the rate it was created with: with the first particles, and with
    others, 500 of a continuous beam."""
    end = (Freq("BACK", F0), _d(20.0)) if back else ()
    one, two = _line(_d(20.0), Freq("CARD", f)), _line(_d(20.0), _buncher("gap", f), _d(60.0), *end)
    b = _dc_beam(F0, n=500)
    start, ref = (_dc_beam(F0, n=500, seed=77) if anew else b).particles.copy(), b.ref.copy()
    if anew:
        start[:, 4] = np.random.default_rng(78).uniform(-180.0, 180.0, 500)

    def both(beam):
        _run(one, beam)
        if not s_goes_on:
            beam.ref.s = 0.0
        _run(two, beam)
    both(b)
    assert b.bunch_frequency == b.bunch_train_frequency == f
    b.particles[:], b.ref = start, ref.copy()
    bunched = _dc_beam(F0, n=500)
    bunched.continuous, bunched.bunch_train, bunched.bunch_train_frequency = False, True, F0
    bunched.particles[:] = start
    both(b)
    both(bunched)
    assert b.bunch_frequency == bunched.bunch_frequency == b.bunch_train_frequency == F0
    np.testing.assert_array_equal(b.particles, bunched.particles)


@pytest.mark.parametrize("sc", [False, True], ids=["0 mA", "20 mA"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("back", [True, False], ids=["ends on the first clock", "on the RF's"])
@pytest.mark.parametrize("f", [UP, DOWN, F0], ids=["twice the frequency", "half of it", "the beam's"])
def test_the_way_back_of_a_line_tracked_three_times(f, back, card, sc):
    """In the second and the third pass the beam was a bunch from the start:
    only on the way back of the first one the RF's period is cut out of
    nothing.  Forward again after each of them it goes the way it went."""
    lat = _line(_d(20.0), *([Freq("CARD", f)] if card else []), _buncher("gap", f), _d(60.0), *((Freq("BACK", F0), _d(20.0)) if back else ()))
    b = _dc_beam(F0, n=300, current=CURRENT if sc else 0.0)
    states, refs = [], []

    def turn(kind="run"):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            sim = Simulation(lat, b, space_charge=_sc() if sc else "off")
            sim.run() if kind == "run" else sim.run_backtrack(entrance_ref=refs[kind].copy())
        assert not [w for w in said if "RF clock changes" in str(w.message)]
        return b.particles.copy(), b.bunch_frequency, b.bunch_train_frequency
    for _ in range(3):
        b.ref.s = 0.0
        refs.append(b.ref.copy())
        states.append((b.particles.copy(), b.bunch_frequency, b.bunch_train_frequency))
        after = turn()
        assert after[1:] == (f, f)
    ends = [state[0] for state in states[1:]] + [after[0]]
    for k in (2, 1, 0):
        got = turn(k)
        assert got[1] == states[k][1] == (f if k else F0)
        # (the first pass with space charge: undone as that of a bunch, not of
        # a continuous beam, see below; as with one frequency)
        np.testing.assert_allclose(got[0], states[k][0], rtol=1e-9, atol=1e-9 if k or not sc else 0.03 * states[0][0].std())
        assert b.unbunched == (0.0 if k else F0)
        if k:
            b.ref.s = 0.0
            again = turn()
            assert again[1:] == (f, f)
            np.testing.assert_allclose(again[0], ends[k], rtol=1e-7, atol=1e-7)
            turn(k)


def test_a_line_tracked_again_after_a_new_start():
    """How far back the RF is that bunched the beam is counted from there."""
    lat = _line(_d(20.0), Freq("CARD", UP), _buncher("gap", UP), _d(60.0), Freq("BACK", F0))
    b = _dc_beam(F0, n=200, current=0.0)
    start, ref = b.particles.copy(), b.ref.copy()
    for _ in range(2):
        b.ref.s = 0.0
        _run(lat, b, sc=False)
    b.particles[:], b.ref, b.continuous = start, ref.copy(), True
    _run(lat, b, sc=False)
    assert b.bunching.first_rf == (60.0, "BUNCHER")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge="off").run_backtrack(entrance_ref=ref)
    assert b.unbunched == b.bunch_frequency == F0
    np.testing.assert_allclose(b.particles, start, rtol=1e-9, atol=1e-9)


def test_put_back_in_front_of_a_single_thin_cavity():
    """It leaves every position and phase as it was, in degrees; but the clock
    is another one, and the beam half as long in time."""
    lat = _line(_buncher("gap", UP))
    b = _dc_beam(F0, n=300, current=0.0)
    start, ref = b.particles.copy(), b.ref.copy()
    _run(lat, b)
    assert b.bunch_frequency == UP
    np.testing.assert_array_equal(b.particles[:, [0, 2, 4]], start[:, [0, 2, 4]])
    b.particles[:], b.ref = start, ref
    _run(lat, b)
    assert b.bunch_frequency == b.bunch_train_frequency == F0


def test_flagged_continuous_again_with_the_particles_of_the_end():
    """They are one bunch of the RF, whatever the flag: the space charge of a
    continuous beam up to the next cavity, but the charge of the bunch, and no
    period is cut out of it once more."""
    lat = _line(_d(20.0), _buncher("gap", UP), _d(60.0), Freq("BACK", F0))
    b, seen = _dc_beam(F0, n=300), []
    _run(lat, b)
    b.continuous, b.ref.s, length = True, 0.0, np.ptp(b.particles[:, 4])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge=_sc(), element_entry_hook=lambda e, i, beam: seen.append((beam.bunch_frequency, np.ptp(beam.particles[:, 4])))).run()
    assert [f for f, _ in seen] == [UP] * 4 and b.bunch_frequency == UP and not b.continuous
    assert [ptp / length for _, ptp in seen] == pytest.approx([1.0, 1.0, 2.0, 2.0], rel=0.02)      # (the RF sets the clock to twice the frequency)


# A script keeps the particles, a copy of the reference and the flag of a beam, and puts them back later.
def _state(b):
    return b.particles.copy(), b.ref.copy(), b.continuous


def _put(b, state, how="a copy", flag=None):
    b.particles[:] = state[0]
    if how == "a copy":
        b.ref = state[1].copy()
    elif how == "in place":
        b.ref.frequency = state[1].frequency
        b.ref.w_kin, b.ref.phi_s, b.ref.s = state[1].w_kin, state[1].phi_s, state[1].s
    b.continuous = state[2] if flag is None else flag


def _new(b):
    """A new beam, created where ``b`` is."""
    one = Beam(ref=_unknown(b.ref), n_particles=b.n_particles, current=b.current)
    one.particles[:], one.continuous = b.particles, b.continuous
    return one


def _back(lat, b, ref, sc=False, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Simulation(lat, b, space_charge=_sc() if sc else "off", should_abort=kw.pop("stop", None))
        sim.run_backtrack(entrance_ref=ref.copy(), **kw)


@pytest.mark.parametrize("how", ["a copy", "in place", "the particles"])
@pytest.mark.parametrize("off", ["gap", "failed gap", "field map", "failed field map", "lens"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_a_scan_with_one_beam_that_starts_with_the_cavity_off(f, card, off, how):
    """What the first point leaves is that of a beam no RF has bunched; put
    back, the beam is that of the start, and every point is that of a new one,
    also where the script puts back no more than the particles and the flag.
    ("lens": the first point is the line up to the cavity.)"""
    kind, amplitude = ("field map", "scale") if "map" in off else ("gap", "voltage")

    def line(on):
        cavity = _buncher(kind, f)
        if not on:
            setattr(cavity, *(("voltage_rel", -1.0) if "failed" in off else (amplitude, 0.0)))
        front = [_d(20.0), *([Freq("CARD", f)] if card else [])]
        if off == "lens":
            return _line(*front, _lens(f), *([_d(20.0), cavity, _d(60.0)] if on else []))
        return _line(*front, cavity, _d(60.0))
    sc = kind == "gap"
    b = _dc_beam(F0, n=200, current=CURRENT if sc else 0.0)
    start = _state(b)
    for on in (False, True, True, False, True):
        _put(b, start, how)
        want = _new(b)
        for one in (b, want):
            _run(line(on), one, sc=sc)
        assert b.continuous == want.continuous and b.unbunched == want.unbunched
        assert b.continuous or b.bunch_frequency == want.bunch_frequency
        np.testing.assert_array_equal(b.particles, want.particles)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("sc", [False, True], ids=["0 mA", "20 mA"])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_the_end_put_back_after_the_way_back(f, sc, card):
    """The way back has made it the beam of the start; put back to the end, it
    is the bunch of there: it goes the same way back once more, and on through
    the next line as that bunch."""
    lat = _line(_d(20.0), *([Freq("CARD", f)] if card else []), _buncher("gap", f), _d(60.0))
    b = _dc_beam(F0, n=300, current=CURRENT if sc else 0.0)
    ref = b.ref.copy()
    _run(lat, b, sc=sc)
    end, bunch = _state(b), _as_new(b)
    _back(lat, b, ref, sc=sc)
    first = b.particles.copy()
    assert b.unbunched == b.bunch_frequency == F0
    _put(b, end)
    _back(lat, b, ref, sc=sc)
    np.testing.assert_array_equal(b.particles, first)
    _put(b, end)
    lat = _line(_d(60.0, "E1"), _buncher("gap", f, name="NEXT"), _d(60.0, "E2"))
    for one in (b, bunch):
        _run(lat, one, sc=sc)
        assert one.bunch_frequency == one.bunch_train_frequency == f
    np.testing.assert_array_equal(b.particles, bunch.particles)


@pytest.mark.parametrize("how", ["a copy", "in place"])
@pytest.mark.parametrize("beam_from", ["a run", "a file"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_the_way_back_scanned_with_one_beam(f, card, beam_from, how):
    """The state at the exit put back again and again: each way back is that of
    a new beam that is made there, and so is the run through the next line.
    (Without neighbours from the second on: a way back that makes the beam
    continuous again takes the mark ``bunch_train`` off it for good.)"""
    lat = _line(_d(20.0), *([Freq("CARD", f)] if card else []), _buncher("gap", f), _d(60.0))
    b = _dc_beam(F0, n=300)
    ref = b.ref.copy()
    _run(lat, b)
    at_exit = _as_new(b)
    if beam_from == "a file":
        b = Beam(ref=_unknown(at_exit.ref), n_particles=300, current=CURRENT)
        b.particles[:] = at_exit.particles
        assert b.bunch_frequency == f
    end = _state(b)

    def new():
        one = _as_new(at_exit)
        one.bunch_train, one.bunch_train_frequency = b.bunch_train, b.bunch_train_frequency
        return one
    for _ in range(3):
        want = new()
        for one in (b, want):
            _back(lat, one, ref, sc=True, allow_dc_crossing=True)
        np.testing.assert_array_equal(b.particles, want.particles)
        assert b.continuous and b.bunch_frequency == F0
        _put(b, end, how)
    lat = _line(_d(60.0, "E1"), _buncher("gap", f, name="NEXT"), _d(60.0, "E2"))
    want = new()
    for one in (b, want):
        _run(lat, one)
        assert one.bunch_frequency == f
    np.testing.assert_array_equal(b.particles, want.particles)


@pytest.mark.parametrize("again", [False, True], ids=["tracked on", "put back"])
@pytest.mark.parametrize("front", ["card, lens", "lens, card", "lens at f", "buncher at f", "lens, card, lens"])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_the_flag_set_by_hand_behind_a_lens(f, front, again):
    """The lens has cleared it, though the beam is still continuous.  Set
    again, the beam is so up to the RF: the piece that it was, of which the RF
    takes one of its periods."""
    b, want = _dc_beam(F0, n=300), _dc_beam(F0, n=300)
    _run(_line(_d(20.0), *_lens_front(front, f)), b)
    behind = _state(b)
    rest = _line(_d(60.0), _buncher("gap", f), _d(60.0))
    if again:
        _run(rest, b)
        _put(b, behind)
    b.continuous = True
    _run(rest, b)
    # (the lens is a thin one, as good as a drift; the two differ by the kicks between it and the RF)
    _run(_line(_d(20.0), *[_d(e.length) if e.name == "LENS" else e for e in _lens_front(front, f)], *rest.elements), want)
    assert b.bunch_frequency == want.bunch_frequency == f and not b.continuous
    np.testing.assert_allclose(b.particles.std(axis=0), want.particles.std(axis=0), rtol=0.01)


@pytest.mark.parametrize("kind", ["gap", "field map"])
@pytest.mark.parametrize("back", [True, False], ids=["ends on the first clock", "on the RF's"])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
@pytest.mark.parametrize("story", ["the first turn's end put back after the second turn", "the second turn made twice", "its way back made twice",
                                   "its way back stopped and gone on with", "stopped behind the RF", "in two parts", "a turn stopped in front of the RF"])
def test_which_pass_it_is_goes_with_the_beam(story, f, back, kind):
    """A line tracked in turns, s from 0 in each, and back again: only on the
    way back of the first turn the RF's period is put back into the piece it
    was cut out of."""
    lat = _line(_d(20.0), Freq("CARD", f), _buncher(kind, f), _d(60.0), *((Freq("BACK", F0), _d(20.0)) if back else ()))
    b, last = _dc_beam(F0, n=100, current=0.0), len(lat.elements) - 1
    starts, calls = [], []

    def turn(**kw):
        b.ref.s = 0.0
        starts.append(_state(b))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Simulation(lat, b, space_charge="off", **kw).run()
        return _state(b)

    def stop_at(n):
        calls.clear()
        return lambda: calls.append(1) or len(calls) > n

    def is_start_of(k, f_there):
        np.testing.assert_allclose(b.particles, starts[k][0], rtol=1e-9, atol=1e-9)
        assert b.bunch_frequency == f_there and b.unbunched == (0.0 if k else F0)
    end = turn()
    if story == "the first turn's end put back after the second turn":
        turn()
        _put(b, end)
    elif story == "the second turn made twice":
        turn()
        _put(b, end)
        turn()
        _back(lat, b, starts[2][1])
        is_start_of(2, f)
    elif story == "its way back made twice":
        end = turn()
        for _ in range(2):
            _put(b, end)
            _back(lat, b, starts[1][1])
            is_start_of(1, f)
    elif story == "a turn stopped in front of the RF":
        turn(should_abort=stop_at(1))
        assert b.bunching.first_rf == ((80.0 if back else 60.0) + 20.0 + (0.0 if kind == "gap" else 20.0), "BUNCHER")
        _back(lat, b, starts[1][1], end=0)
        is_start_of(1, f)
    else:
        turn()
        n = {"its way back stopped and gone on with": 1, "stopped behind the RF": last - 1}.get(story)
        if n is None:
            _back(lat, b, starts[1][1], start=3)
            _back(lat, b, starts[1][1], end=2)
        else:
            _back(lat, b, starts[1][1], stop=stop_at(n))
            _back(lat, b, starts[1][1], end=last - n)
        is_start_of(1, f)
    _back(lat, b, starts[0][1])
    is_start_of(0, F0)


def test_a_line_behind_the_first_rf_scanned_with_one_beam():
    """The state at its entrance has the bunch rate, though the clock is the
    first one again there and the bunch as long as a period of that."""
    b = _dc_beam(F0, n=300)
    b.particles[:, [1, 3]] = 0.0
    _run(_line(_d(20.0), Freq("CARD", UP), _buncher("gap", UP), _d(1650.0), Freq("BACK", F0)), b)
    assert b.particles[:, 4].std() == pytest.approx(_one_period(b), rel=0.08)
    entrance, want = _state(b), _as_new(b)
    lat = _line(_d(100.0), _buncher("gap", F0, volt=0.01, name="NEXT"), _d(150.0))
    _run(lat, want)
    for _ in range(3):
        _put(b, entrance)
        _run(lat, b)
        assert b.bunch_frequency == b.bunch_train_frequency == UP
        np.testing.assert_array_equal(b.particles, want.particles)


@pytest.mark.parametrize("lens", ["lens", "failed gap", "gap of 0 V"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_a_line_from_between_the_lens_and_the_rf_scanned_with_one_beam(card, lens):
    """The state at its entrance is a piece that no RF has bunched: of the
    second and the third run too the RF cuts its period out of it."""
    first = {"lens": lambda: _lens(F0), "failed gap": lambda: _off("gap", UP), "gap of 0 V": lambda: _buncher("gap", UP, volt=0.0, name="OFF")}[lens]
    b = _dc_beam(F0, n=300)
    _run(_line(_d(20.0), first(), _d(20.0)), b)
    entrance = _state(b)
    assert b.unbunched == F0 and b.continuous == (lens == "gap of 0 V")
    lat = _line(*([Freq("CARD", UP)] if card else []), _d(20.0), _buncher("gap", UP), _d(60.0))
    whole = _dc_beam(F0, n=300)
    _run(_line(_d(20.0), first(), _d(20.0), *lat.elements), whole)
    for _ in range(3):
        _run(lat, b)
        assert b.bunch_frequency == UP and not b.unbunched
        np.testing.assert_array_equal(b.particles, whole.particles)
        _put(b, entrance)


@pytest.mark.parametrize("how", ["a copy", "in place"])
@pytest.mark.parametrize("case", ["three particles", "losses not cleared", "from the end of a line without RF", "after a lens alone"])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_put_back_and_not_flagged_continuous_it_is_the_bunch_of_1_26_4(f, case, how):
    """At the rate it was created with, whatever its particles look like."""
    lat = _line(_d(20.0), Freq("CARD", f), _buncher("gap", f), _d(60.0))
    b = _dc_beam(F0, n=3 if case == "three particles" else 300)
    if case == "from the end of a line without RF":
        b.particles[:, 5] = np.random.default_rng(8).normal(0.0, 2e-3, 300)
        _run(_line(_d(2000.0)), b)
    start = _state(b)
    _run(_line(_d(20.0), Freq("CARD", f), _lens(f)) if case == "after a lens alone" else lat, b)
    assert b.bunch_frequency == f
    if case == "losses not cleared":
        b.lost[:] = np.abs(b.particles[:, 4]) > 45.0
        assert 0 < b.n_alive < 300
    _put(b, start, how, flag=False)
    want = _as_new(b)
    want.bunch_frequency, want.bunch_train_frequency = F0, F0 if b.bunch_train else 0.0
    for one in (b, want):
        _run(lat, one)
        assert one.bunch_frequency == F0 and (one.bunching or one is want) and (one.bunching or Bunching(first_rf=BEFORE)).first_rf == BEFORE
        assert one.bunch_train_frequency == (F0 if one.bunch_train else 0.0)
    np.testing.assert_array_equal(b.particles, want.particles)


@pytest.mark.parametrize("rate, how", [(F0, "stated"), (UP, "stated"), (UP, "by hand"), (DOWN, "by hand")])
@pytest.mark.parametrize("flag", [True, False], ids=["flagged continuous", "not flagged"])
def test_a_rate_set_by_hand_between_two_runs(flag, rate, how):
    """It stays, where it is stated; as a number, if the beam has not had it by
    itself (what a script may write back, see below)."""
    lat = _line(_d(20.0), Freq("CARD", UP), _buncher("gap", UP), _d(60.0), Freq("BACK", F0))
    b = _dc_beam(F0, n=200)
    start = _state(b)
    _run(lat, b)
    _put(b, start, flag=flag)
    if how == "stated":
        b.state_rate(rate)
    else:
        b.bunch_frequency = rate
    _run(lat, b)
    assert b.bunch_frequency == rate and b.stated_rate == (0.0 if (rate, how) == (UP, "by hand") else rate)
    _run(_line(Freq("CARD", 2 * UP), _d(20.0), _buncher("gap", 2 * UP)), b)
    assert b.bunch_frequency == rate


@pytest.mark.parametrize("particles", ["of the start", "others"])
@pytest.mark.parametrize("rate", [F0, UP, DOWN])
@pytest.mark.parametrize("card", [True, False], ids=["card", "no card"])
def test_a_bunch_made_by_hand_of_the_continuous_beam_has_the_rate_written_for_it(card, rate, particles):
    """At its start, or at the end of the LEBT, the flag taken away: what the
    script writes for it is its rate, also a number that the beam has had by
    itself; but not that of the creation, which is what a script puts back."""
    lebt, line = _line(_d(20.0), *([Freq("CARD", UP)] if card else [])), _line(_d(20.0), _buncher("gap", UP), _d(60.0))
    b = _dc_beam(F0, n=200)
    _run(lebt, b)
    end = _state(b)
    _run(line, b)
    _put(b, end, flag=False)
    if particles == "others":
        b.particles[:] = np.random.default_rng(9).normal(0.0, 1.0, (200, 6)) * [1, 1, 1, 1, 30, 1e-3]
    b.bunch_frequency = rate
    _run(line, b)
    assert b.bunch_frequency == (rate if rate != F0 else UP if card else F0)


@pytest.mark.parametrize("change", [lambda b: b, copy.deepcopy, lambda b: pickle.loads(pickle.dumps(b))], ids=["the same beam", "a copy", "a pickle"])
def test_a_script_that_puts_the_rate_back_too(change):
    """The number it has kept follows the clock, as the beam had it."""
    lat = _line(_d(20.0), _buncher("gap", UP), _d(60.0), Freq("BACK", F0))
    b = _dc_beam(F0, n=200)
    start, rate, runs = _state(b), b.bunch_frequency, []
    for _ in range(3):
        _put(b, start)
        b.bunch_frequency = rate
        b = change(b)
        _run(lat, b)
        assert b.bunch_frequency == b.bunch_train_frequency == UP and b.stated_rate == 0.0
        runs.append(b.particles.copy())
    np.testing.assert_array_equal(runs[1], runs[0])
    np.testing.assert_array_equal(runs[2], runs[0])


@pytest.mark.parametrize("how, rate", [("stated", F0), ("in the settings", F0), ("stated", DOWN), ("in the settings", DOWN), ("by hand", DOWN)])
def test_a_script_that_puts_a_stated_rate_back_too(how, rate):
    """A harmonic buncher and the main RF in two lattices, and a rate that is
    stated: a loop that saves and restores everything, the rate too, leaves it
    stated, also where it is the one that the beam was created with."""
    if how == "in the settings":
        b = create_beam(BeamConfig(species="proton", energy=W0, frequency=F0, current=CURRENT, n_particles=200, continuous=True,
                                   bunch_frequency_MHz=rate), seed=3)
    else:
        b = _dc_beam(F0, n=200, rate=rate if how == "stated" else None)
    if how == "by hand":
        b.bunch_frequency = rate
    start, saved, runs = _state(b), b.bunch_frequency, []
    for turn in range(4):
        _put(b, start)
        if turn != 1:
            b.bunch_frequency = saved
        for lat in (_line(_d(50.0), _buncher("gap", UP, name="HARMONIC"), _d(150.0)), _line(_d(100.0), _buncher("gap", F0, name="MAIN"), _d(150.0))):
            _run(lat, b)
            assert b.bunch_frequency == b.stated_rate == rate
        runs.append(b.particles.copy())
    np.testing.assert_array_equal(runs[2], runs[1])      # (the first one has no neighbours in front of the buncher)
    np.testing.assert_array_equal(runs[3], runs[1])


def test_a_number_written_over_a_stated_rate_is_stated_too():
    """A scan of the bunch rate, also at the one that the beam was created with."""
    lat = _line(_d(20.0), _buncher("gap", UP), _d(60.0))
    b = _dc_beam(F0, n=100)
    start = _state(b)
    for rate in (DOWN, F0, UP, F0):
        _put(b, start)
        b.bunch_frequency = rate
        _run(lat, b)
        assert b.bunch_frequency == b.stated_rate == rate


@pytest.mark.parametrize("ref", [lambda ref: ref.copy(), lambda ref: _by_hand(ref)], ids=["a copy", "by hand"])
def test_a_beam_from_behind_a_card_is_put_back_to_the_start_by_hand(ref):
    """The second line's beam is made at the end of the first, on the clock of
    there; the loop puts it to the start of the first line, with the rate too,
    and draws its particles anew: it is as the first one was."""
    first, second = _line(_d(20.0), Freq("CARD", UP), _d(20.0)), _line(_d(20.0), _buncher("gap", UP), _d(60.0))
    b = _dc_beam(F0, n=200)
    start, rate = _state(b), b.bunch_frequency
    for turn in range(3):
        b.particles[:], b.ref, b.continuous, b.bunch_frequency = _dc_beam(F0, n=200, seed=turn).particles, _by_hand(start[1]), True, rate
        _run(first, b)
        assert b.bunch_frequency == UP and b.stated_rate == 0.0 and not b.unbunched
        if turn == 0:
            old, b = b, Beam(ref=ref(b.ref), n_particles=200, current=CURRENT)
            b.particles[:], b.continuous = old.particles, True
        _run(second, b)
        assert b.bunch_frequency == UP and np.ptp(b.particles[:, 4]) < 380.0
        want = _dc_beam(F0, n=200, seed=turn)
        want.bunch_train, want.bunch_train_frequency = turn > 1, UP if turn > 1 else 0.0     # (as the beam of the loop)
        _run(first, want)
        _run(second, want)
        np.testing.assert_array_equal(b.particles, want.particles)


def test_a_rate_set_by_hand_counts_more_than_that_of_the_other_beam():
    """But not one that this beam has had by itself: that has to be stated."""
    b = _dc_beam(F0, n=100, rate=DOWN)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    for rate, state, want in ((UP, False, UP), (100.0, False, 100.0), (F0, False, DOWN), (F0, True, F0)):
        one = _dc_beam(F0, n=100, seed=6)
        _take_over(one, b)
        if state:
            one.state_rate(rate)
        else:
            one.bunch_frequency = rate
        _run(_line(_d(20.0)), one)
        assert one.bunch_frequency == one.stated_rate == want


@pytest.mark.parametrize("rate", [DOWN, F0], ids=["a sub-harmonic", "that of the creation"])
@pytest.mark.parametrize("how", ["put in", "made with the reference", "put in, the rate too"])
def test_a_beam_takes_over_a_stated_rate(how, rate):
    """The reference particle that another beam has brought knows it."""
    b = _dc_beam(F0, n=200, rate=rate)
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b)
    one = Beam(ref=b.ref.copy(), n_particles=200, current=CURRENT) if "made" in how else _dc_beam(F0, n=200, seed=6)
    _take_over(one, b)
    if "rate" in how:
        one.bunch_frequency = b.bunch_frequency
    for beam in (one, b):
        _run(_line(_d(20.0), _buncher("gap", 2 * UP, name="NEXT"), _d(200.0)), beam)
        assert beam.bunch_frequency == beam.stated_rate == rate
    np.testing.assert_array_equal(one.particles, b.particles)


def test_the_rate_is_a_number_like_any_other():
    b = _dc_beam(F0, n=10)
    _run(_line(_d(20.0)), b)
    for rate in (b.bunch_frequency, copy.deepcopy(b).bunch_frequency, pickle.loads(pickle.dumps(b)).bunch_frequency, vars(b)["bunch_frequency"]):
        assert type(rate) is float and rate == F0


@pytest.mark.parametrize("who", ["the bunch it has brought", "one that is about the same", "another bunch", "a bunch of nobody"])
def test_a_beam_that_is_made_with_the_reference_of_another_one(who):
    """At the end of its run, behind a card: with the particles of there it is
    that bunch, with the charge of that, or of the rate it is given.  With
    others it is a bunch at the clock of there, and it says so."""
    b = _dc_beam(F0, n=200)
    _run(_line(_d(20.0), _buncher("gap", UP), _d(60.0), Freq("BACK", 2 * UP)), b)
    lat = _line(_d(20.0), _buncher("gap", 4 * F0, name="NEXT"), _d(20.0))
    known = who == "the bunch it has brought" or "about" in who
    for rate, want in ((None, UP if known else 2 * UP), (b.bunch_frequency, UP), (F0, F0)):
        one = Beam(ref=_unknown(b.ref) if "nobody" in who else b.ref.copy(), n_particles=200, current=CURRENT)
        one.particles[:] = b.particles if known else np.random.default_rng(1).normal(0.0, 1.0, (200, 6)) * [1, 1, 1, 1, 30, 1e-3]
        if "about" in who:
            one.particles[:, 4] *= 1.001
        if rate is not None:
            one.bunch_frequency = rate
        state = _state(one)
        for _ in range(2):
            said = _said(lat, one)
            assert one.bunch_frequency == want and (one.bunching is not None) == known and not one.bunch_train
            assert len(said) == (who == "another bunch" and rate is None) and all("bunch of 650 MHz" in m and "not of 325 MHz" in m for m in said)
            _put(one, state)


def test_a_continuous_beam_that_is_made_with_the_reference_of_another_one():
    """It has its own first RF; not so the bunch of the other one, which is only
    flagged continuous."""
    b = _dc_beam(F0, n=200)
    _run(_line(_d(20.0), _buncher("gap", UP), _d(60.0), Freq("BACK", 2 * UP)), b)
    for particles, rate, first_rf in ((b.particles, UP, (80.0, "BUNCHER")), (_dc_beam(F0, n=200, seed=8).particles, 2 * UP, (0.0, "NEXT"))):
        dc = Beam(ref=b.ref.copy(), n_particles=200, current=CURRENT)
        dc.particles[:], dc.continuous = particles, True
        _run(_line(_d(20.0), _buncher("gap", 2 * UP, name="NEXT")), dc)
        assert dc.bunch_frequency == rate and dc.bunching.first_rf == first_rf and not dc.continuous
    # and a beam that has been tracked is not taken in by it either
    b.ref = dc.ref.copy()
    _run(_line(_d(20.0)), b)
    assert b.bunch_frequency == UP and b.bunching.first_rf == (80.0, "BUNCHER")


def test_a_reference_that_is_used_again_for_a_new_bunch():
    """Its numbers were set back by hand: it is no longer the one from there."""
    dc = _dc_beam(F0, n=100, current=0.0)
    ref, lat = dc.ref, _line(_d(20.0), _buncher("gap", UP), _d(20.0))
    _run(lat, dc, sc=False)
    ref.s, ref.phi_s, ref.w_kin, ref.frequency = 0.0, 0.0, W0, F0
    one = Beam(ref=ref, n_particles=100, current=0.0)
    one.particles[:, 4] = np.linspace(-20.0, 20.0, 100)
    assert not _said(lat, one) and one.bunch_frequency == F0 and one.bunching is None


@pytest.mark.parametrize("hook", ["element_entry_hook", "element_exit_hook"])
@pytest.mark.parametrize("at", [0, 1], ids=["at the first element", "at the second"])
@pytest.mark.parametrize("f", [None, F0, UP], ids=["no RF", "one frequency", "twice the frequency"])
def test_a_hook_makes_a_bunch_continuous(f, at, hook):
    """A beam that was created as a bunch, given to the 2-D space charge from
    some element on: it keeps its charge, as up to 1.26.4."""
    b = Beam(ref=_ref(F0), n_particles=200, current=CURRENT)
    b.particles[:] = np.random.default_rng(1).normal(0.0, 1.0, (200, 6)) * [1, 1, 1, 1, 60, 1e-3]
    start, lat = _state(b), _line(_d(50.0), _d(200.0), _d(200.0), *([_buncher("gap", f), _d(100.0)] if f else []))

    def flag(element, i, beam):
        beam.continuous |= i == at
    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Simulation(lat, b, space_charge=_sc(), **{hook: flag}).run()
        assert b.continuous == (f is None) and b.bunch_frequency == F0 and b.bunching.first_rf == BEFORE
        length = np.ptp(b.particles[:, 4]) / np.ptp(start[0][:, 4])
        assert length > 0.95 * b.ref.frequency / F0                                      # (no period was cut out of it)
        _put(b, start, flag=False)


def test_a_hook_gives_the_beam_a_new_reference_at_the_end_of_the_line():
    """Made by hand, it says nothing of the beam; the next run knows it."""
    line, second = _line(_d(20.0), _buncher("gap", UP), _d(60.0)), _line(_d(20.0), _buncher("gap", 2 * UP, name="NEXT"), _d(60.0))
    b, want = _dc_beam(F0, n=200), _dc_beam(F0, n=200)

    def hook(element, i, beam):
        if i == 2 and beam is b:
            beam.ref = _by_hand(beam.ref)
    for one in (b, want):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Simulation(line, one, space_charge=_sc(), element_exit_hook=hook).run()
        assert one.ref.bunching.bunching.first_rf == (60.0, "BUNCHER") and bunching.here(one) in one._places.of
        _run(second, one)
        assert one.bunch_frequency == UP
    np.testing.assert_array_equal(b.particles, want.particles)


def test_what_is_said_of_particles_that_were_put_in_by_hand():
    """It holds for these particles as long as they are the same, behind a
    thin element and after a way back too: ``Bunching.told``."""
    b, told = _dc_beam(F0, n=60, current=0.0), []
    start = _state(b)
    _run(_line(_d(20.0)), b)
    _put(b, start)
    b.particles[:] = _dc_beam(F0, n=60, current=0.0, seed=8).particles
    line = _line(Freq("CARD", UP), _off("gap", UP), _d(200.0))
    Simulation(line, b, space_charge="off", element_exit_hook=lambda e, i, beam: told.append(beam.ref.copy().bunching.bunching.told)).run()
    assert told == [True, True, False] and not b.bunching.told
    _back(line, b, start[1])
    assert b.bunching.told and b.ref.bunching.bunching == b.bunching == b._places.of[bunching.here(b)]
    # those of the beam itself RF has known all the time
    _put(b, start)
    _run(line, b, sc=False)
    assert not b.bunching.told


def test_a_beam_that_is_flagged_by_hand_behind_a_detuned_cavity():
    """It is one period of the RF clock, of which an LLRF offset is no change."""
    b = _dc_beam(F0, n=100, current=0.0)
    _run(_line(_d(20.0), _buncher("gap", UP, frequency_offset=0.3), _d(20.0)), b, sc=False)
    assert b.ref.frequency == pytest.approx(UP + 0.3) and b.bunch_frequency == UP
    b.continuous = True
    _run(_line(_d(20.0)), b, sc=False)
    assert b.bunch_frequency == UP and not b.unbunched


def test_a_script_sees_the_error_of_its_own_hook():
    """Also where the hook made a bunch continuous."""
    class Own(Exception):
        pass

    def hook(element, i, beam):
        beam.continuous = True
        if i == 1:
            raise Own
    b = Beam(ref=_ref(F0), n_particles=20, current=0.0)
    with pytest.raises(Own):
        Simulation(_line(_d(), _d(), _d()), b, space_charge="off", element_exit_hook=hook).run()
    assert b.continuous and b.ref.s == 120.0


def test_the_numbers_of_the_beams_hold_for_all_processes(monkeypatch):
    """One from a worker process is not taken for the first one of this."""
    numbers = []
    for pid in (11, 12):
        monkeypatch.setattr(os, "getpid", lambda pid=pid: pid)
        monkeypatch.setattr("linac_gen.core.beam._numbers", itertools.count(1))
        numbers += [_dc_beam(F0, n=3)._number, _dc_beam(F0, n=3)._number]
    assert len(set(numbers)) == 4


@pytest.mark.parametrize("how", ["a copy", "in place"])
def test_two_places_with_the_same_particles(how):
    """Behind a thin cavity that is off and behind one that is on, the clock
    and the phases are the same; the next RF is the first one of the beam that
    comes from the former.  A copy of the reference tells which it is.
    Without one it is the place where the beam was last."""
    b = _dc_beam(F0, n=100, current=0.0)
    start, states = _state(b), {}
    for name, cavity in (("off", _off("gap", F0)), ("on", _buncher("gap", F0))):
        _put(b, start)
        _run(_line(cavity), b)
        states[name] = _state(b)
    np.testing.assert_array_equal(states["on"][0][:, 4], states["off"][0][:, 4])
    for name in ("off", "on", "off", "off", "on"):
        for line in (_line(_d(20.0)), _line(_buncher("gap", UP, name="NEXT"))):
            _put(b, states[name], how)
            _run(line, b)
        assert b.bunch_frequency == (UP if name == "off" and how == "a copy" else F0), name


@pytest.mark.parametrize("how", ["a copy", "the particles"])
def test_the_neighbours_of_the_place(how):
    """Their rate is that of the place too, where the bunch rate is the same:
    behind a cavity that is off, and behind a detuned one."""
    b = _dc_beam(F0, n=100)
    cavity = _buncher("gap", F0)
    cavity.frequency_offset = 0.5
    _run(_line(_off("gap", F0), _d(20.0)), b)
    behind_the_first = _state(b)
    _run(_line(cavity, _d(20.0)), b)
    states = {F0: behind_the_first, F0 + 0.5: _state(b)}
    for rate in (F0, F0 + 0.5, F0, F0):
        _put(b, states[rate], how)
        _run(_line(_d(20.0)), b)
        assert b.bunch_train and b.bunch_train_frequency == rate and b.bunch_frequency == F0


@pytest.mark.parametrize("behind", ["lens", "failed gap", "gap"])
def test_the_neighbours_of_a_beam_that_is_put_back(behind):
    """It keeps them, as in 1.26.4: from the next lens or cavity on they are one
    of its pieces, or bunches, away."""
    b = _dc_beam(F0, n=100)
    start = _state(b)
    _run(_line(_buncher("gap", F0), _d(20.0)), b)
    _put(b, start)
    _run(_line(Freq("CARD", UP), {"lens": _lens(UP), "failed gap": _off("gap", UP), "gap": _buncher("gap", UP)}[behind], _d(20.0)), b)
    assert b.bunch_train and b.bunch_train_frequency == b.bunch_frequency == UP


def test_no_neighbours_after_a_way_back_that_made_it_continuous():
    lat = _line(_d(20.0), _buncher("gap", UP), _d(60.0))
    b = _dc_beam(F0, n=100)
    ref = b.ref.copy()
    _run(lat, b)
    end = _state(b)
    _back(lat, b, ref, sc=True, allow_dc_crossing=True)
    _put(b, end)
    _run(_line(_d(20.0)), b)
    assert b.bunch_frequency == UP and not b.bunch_train and b.bunch_train_frequency == 0.0


@pytest.mark.parametrize("how", ["a copy", "in place"])
@pytest.mark.parametrize("n_done", [1, 2, 3, 4])
@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
def test_where_a_run_was_stopped(f, n_done, how):
    """Put back there later, the beam goes on as if it had not been stopped."""
    elements = [_d(20.0), Freq("CARD", f), _buncher("gap", f), _d(60.0), Freq("BACK", F0), _d(20.0)]
    b, want = _dc_beam(F0, n=100), _dc_beam(F0, n=100)
    _run(_line(*elements), want)
    start, calls = _state(b), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Simulation(_line(*elements), b, space_charge=_sc(), should_abort=lambda: calls.append(1) or len(calls) > n_done)
        sim.run()
    stopped = _state(b)
    _put(b, start)
    _run(_line(_d(20.0), _buncher("gap", 2 * UP, name="OTHER"), _d(20.0)), b)
    assert b.bunch_frequency == 2 * UP
    _put(b, stopped, how)
    b.bunch_train = b.bunch_train and n_done > 2
    _run(_line(*elements[n_done:]), b)
    np.testing.assert_array_equal(b.particles, want.particles)
    assert b.bunch_frequency == want.bunch_frequency == b.bunch_train_frequency == f


def test_a_beam_remembers_the_places_used_last():
    """So many that a scan does not make it large; the one that every point
    starts from is always among them."""
    b, lat = _dc_beam(F0, n=3, current=0.0), _line(_d(20.0))
    _run(lat, b)
    start = _state(b)
    for i in range(bunching.MEMORY + 50):
        _put(b, start)
        b.particles[0, 4] = 0.1 * i
        _put(b, start)
        _run(_line(_d(20.0 + i)), b, sc=False)
        assert len(b._places.of) <= bunching.MEMORY
    assert len(b._places.of) == bunching.MEMORY and bunching.here(b) in b._places.of
    _put(b, start)
    assert bunching.here(b) in b._places.of
    # copies of the beam share them: none of them changes what another one has
    places = b._places
    kept = dict(places.of)
    for one in (copy.copy(b), copy.deepcopy(b), pickle.loads(pickle.dumps(b))):
        one.ref = one.ref.copy()
        one.particles, one.lost = one.particles.copy(), one.lost.copy()
        assert one._places.of == kept
        _run(_line(_d(5.0)), one, sc=False)
        assert b._places is places and places.of == kept != one._places.of


def _by_hand(ref, **kw):
    """A new reference particle with the numbers of ``ref``, or others (``kw``)."""
    return ReferenceParticle(**{**dict(species=PROTON, w_kin=ref.w_kin, frequency=ref.frequency, phi_s=ref.phi_s, s=ref.s), **kw})


def _take_over(b, other, neighbours=True):
    """What a script takes over from a beam that was tracked elsewhere."""
    b.particles, b.lost, b.ref, b.continuous = other.particles.copy(), other.lost.copy(), other.ref.copy(), other.continuous
    if neighbours:
        b.bunch_train, b.bunch_train_frequency = other.bunch_train, other.bunch_train_frequency


@pytest.mark.parametrize("neighbours", [True, False], ids=["with the neighbours", "without"])
@pytest.mark.parametrize("who", ["a new beam", "one made with the reference", "the beam it is a copy of", "one that has run", "one of another frequency"])
@pytest.mark.parametrize("copied", [copy.deepcopy, lambda b: pickle.loads(pickle.dumps(b))], ids=["a copy", "a worker process"])
@pytest.mark.parametrize("first", ["buncher", "lens", "gap of 0 V"])
def test_a_beam_takes_over_what_another_one_has_brought(first, copied, who, neighbours):
    """The first line is tracked with a copy, or in another process; the beam
    that takes over its particles, reference and flag goes on, and back, as the
    copy itself does.  (Whether a beam has neighbouring bunches is an attribute
    of its own; where it has, they are one period of what it took over away.)"""
    line = _line(_d(100.0), {"buncher": _buncher("gap", UP), "lens": _lens(F0), "gap of 0 V": _buncher("gap", UP, volt=0.0)}[first], _d(150.0))
    second = _line(_d(20.0), _buncher("gap", UP, name="NEXT"), _d(200.0))
    b = _dc_beam(F0, n=200)
    start, work = _state(b), copied(b)
    _run(line, work, sc=False)                           # (so that the way back closes)
    if who == "one that has run":
        _run(_line(_d(20.0), _buncher("gap", DOWN), _d(20.0)), b)
    elif who == "one made with the reference":
        b = Beam(ref=work.ref.copy(), n_particles=200, current=CURRENT)
    elif who != "the beam it is a copy of":
        b = _dc_beam(F0 if who == "a new beam" else 100.0, n=200, seed=6)
    work = copied(work)
    back = copied(b)
    for one in (b, back):
        _take_over(one, work, neighbours)
    if not neighbours:
        work.bunch_train, work.bunch_train_frequency = b.bunch_train, work.bunch_frequency
    for one in (b, work):
        _run(second, one)
        assert one.bunch_frequency == UP and not one.continuous and np.ptp(one.particles[:, 4]) < 380.0
    np.testing.assert_array_equal(b.particles, work.particles)
    with warnings.catch_warnings(record=True) as said:   # it knows that the RF of this line has bunched it
        warnings.simplefilter("always")
        Simulation(line, back, space_charge="off").run_backtrack(entrance_ref=start[1].copy())
    assert not [w for w in said if "RF clock changes" in str(w.message)]
    np.testing.assert_allclose(back.particles, start[0], atol=1e-9)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("how", ["an edited copy", "a new one"])
def test_the_bunch_goes_into_the_next_line_at_s_0(how, card):
    """The reference is a copy of the start's with the energy and the clock of
    the bunch, or a new one: it is the bunch that comes from the first line."""
    b = _dc_beam(F0, n=300)
    start = _state(b)
    _run(_line(_d(100.0), *([Freq("CARD", UP)] if card else []), _buncher("gap", UP), _d(150.0)), b)
    ref = start[1].copy() if how == "an edited copy" else _by_hand(b.ref, s=0.0, phi_s=0.0)
    ref.w_kin, ref.frequency = b.ref.w_kin, b.ref.frequency
    b.ref = ref
    want = _as_new(b)
    for one in (b, want):
        _run(_line(_d(200.0), _buncher("gap", UP, name="NEXT"), _d(200.0)), one)
    assert b.bunch_frequency == UP
    np.testing.assert_array_equal(b.particles, want.particles)


def _by_script(b, state, how):
    """``b`` is put back with a copy of the reference of there, a new one with
    its numbers, or the old one with its numbers."""
    b.particles, b.lost, b.continuous = state[0].copy(), np.zeros(len(state[0]), dtype=bool), state[2]
    if how == "a new one":
        b.ref = _by_hand(state[1])
    elif how == "a copy":
        b.ref = state[1].copy()
    else:
        b.ref.frequency, b.ref.w_kin, b.ref.phi_s, b.ref.s = state[1].frequency, state[1].w_kin, state[1].phi_s, state[1].s


@pytest.mark.parametrize("how", ["a copy", "a new one", "in place"])
@pytest.mark.parametrize("edit", ["nothing", "lost ones taken out", "all but three taken out", "phases centred", "phases centred, some taken out"])
@pytest.mark.parametrize("first", ["lens", "failed gap"])
def test_a_scan_from_a_state_that_was_changed_by_hand(first, edit, how):
    """The end of the LEBT without its lost particles, or centred: not quite
    what the run has left.  Every point of the scan is as the first one, which
    goes on straight from there."""
    b = _dc_beam(F0, n=300)
    _run(_line(_d(100.0), _lens(F0) if first == "lens" else _off("gap", F0), Drift("NARROW", length=100.0, aperture=6.0)), b)
    assert 0 < b.lost.sum() < 100
    keep = np.arange(300) < 3 if "three" in edit else b.alive_mask if "taken out" in edit else np.ones(300, dtype=bool)
    b.particles, b.lost = b.particles[keep], np.zeros(keep.sum(), dtype=bool)
    if "centred" in edit:
        b.particles[:, 4] -= b.particles[:, 4].mean() + 7.0
    state, first_run = _state(b), None
    for _ in range(3):
        _run(_line(_d(20.0), _buncher("gap", UP), _d(100.0)), b)
        assert b.bunch_frequency == UP and np.ptp(b.particles[:, 4]) < 380.0
        first_run = b.particles.copy() if first_run is None else first_run
        np.testing.assert_array_equal(b.particles, first_run)
        _by_script(b, state, how)


@pytest.mark.parametrize("how", ["a copy", "a new one", "in place"])
@pytest.mark.parametrize("first", ["lens", "failed gap"])
def test_a_snapshot_from_inside_a_run(first, how):
    """Between the lens and the RF, where no run ended: gone on with from
    there, the beam comes out as from the run itself."""
    front = [_d(100.0), _lens(F0) if first == "lens" else _off("gap", F0), _d(100.0, "HERE")]
    rest = _line(_buncher("gap", UP), _d(150.0))
    whole = rest.part_of = _line(*front, *rest.elements)
    b = _dc_beam(F0, n=300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = Simulation(whole, b, space_charge=_sc(), snapshot_elements=["HERE"]).run()
    end = b.particles.copy()
    particles, ref = record.beam_at(next(iter(record._snapshots)))
    _by_script(b, (particles, ref, False), how)
    b.bunch_train = first != "lens"                      # (as it was there)
    _run(rest, b)
    assert b.bunch_frequency == UP
    np.testing.assert_array_equal(b.particles, end)


def test_a_scan_of_more_runs_than_the_beam_remembers(monkeypatch):
    """The end of the LEBT, from which every run starts, is not forgotten."""
    monkeypatch.setattr(bunching, "MEMORY", 8)
    b = _dc_beam(F0, n=60, current=0.0)
    _run(_line(_d(100.0), _lens(F0), _d(100.0)), b)
    state = _state(b)
    for i in range(30):
        _by_script(b, state, "a new one")
        _run(_line(_d(20.0), _buncher("gap", UP, volt=0.01 + 1e-6 * i), _d(50.0)), b)
        assert b.bunch_frequency == UP and np.ptp(b.particles[:, 4]) < 380.0 and len(b._places.of) <= 8


@pytest.mark.parametrize("sc", [False, True], ids=["0 mA", "20 mA"])
@pytest.mark.parametrize("s", [0.0, 5000.0, None], ids=["s = 0", "s = 5 m", "the s of the run"])
def test_the_way_back_to_an_entrance_at_another_s(s, sc):
    """The reference of the entrance is made by hand, and s is only a label:
    the RF is recognised by its distance along the line.  Without permission
    to take it for a continuous beam it is the piece that it was."""
    b = _dc_beam(F0, n=300, current=CURRENT if sc else 0.0)
    _run(_line(_d(300.0)), b)
    start = _state(b)
    lat = _line(_d(100.0), _buncher("gap", UP), _d(150.0))
    _run(lat, b)
    _back(lat, b, _by_hand(start[1], **({} if s is None else {"s": s})), sc=sc, allow_dc_crossing=sc)
    assert (b.continuous, b.bunch_frequency, b.unbunched) == (sc, F0, 0.0 if sc else F0) and b.bunching.first_rf is None
    np.testing.assert_allclose(b.particles, start[0], atol=1e-9)


@pytest.mark.parametrize("stop", [2, 3], ids=["right behind the RF", "a drift further"])
def test_the_way_back_in_two_walks(stop):
    """The first one ends behind the RF, at zero distance or not: the second
    one knows that this is where the beam was bunched."""
    b, lat = _dc_beam(F0, n=200, current=0.0), _line(_d(50.0), _buncher("gap", UP), _d(30.0, "D1"), _d(60.0, "D2"))
    start = _state(b)
    _run(lat, b, sc=False)
    sim = Simulation(lat, b, space_charge="off")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        sim.run_backtrack(entrance_ref=start[1].copy(), start=stop)
        assert b.bunching.first_rf == ((stop - 2) * 30.0, "BUNCHER") and b.bunch_frequency == UP
        sim.run_backtrack(entrance_ref=start[1].copy(), end=stop - 1)
    assert not b.continuous and b.unbunched == b.bunch_frequency == F0
    assert not [w for w in said if "RF clock changes" in str(w.message)]
    np.testing.assert_allclose(b.particles, start[0], atol=1e-9)


def test_the_way_back_of_a_later_exit_in_another_beam():
    """The RF of this line was not its first, it was a bunch in front of it as
    well: that needs no word."""
    b, lat = _dc_beam(F0, n=100, current=0.0), _line(_d(20.0), _buncher("gap", 2 * UP, name="NEXT"), _d(50.0))
    _run(_line(_d(50.0), _buncher("gap", UP), _d(50.0)), b, sc=False)
    start = _state(b)
    _run(lat, b, sc=False)
    one = _dc_beam(F0, n=100, current=0.0, seed=6)
    _take_over(one, b)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        Simulation(lat, one, space_charge="off").run_backtrack(entrance_ref=start[1].copy())
    assert not [w for w in said if "RF clock changes" in str(w.message)]
    assert one.bunch_frequency == UP and one.bunching.first_rf == (50.0, "BUNCHER")
    np.testing.assert_allclose(one.particles, start[0], atol=1e-9)


def test_the_way_back_along_another_line_without_the_rf():
    """In front of the place where it was the beam is not behind it."""
    b = _dc_beam(F0, n=50, current=0.0)
    start = _state(b)
    _run(_line(_d(50.0), _buncher("gap", F0), _d(60.0)), b, sc=False)
    _back(_line(_d(50.0), _d(60.0)), b, start[1])
    assert b.bunching.first_rf == BEFORE and not b.continuous and b.bunch_frequency == F0


def test_the_way_back_in_front_of_the_rf_and_on_from_there():
    """Without permission it is a bunch there, on this side of the RF: flagged
    continuous by hand it is one period of the clock, with its first RF ahead."""
    b, lat = _dc_beam(F0, n=200, current=0.0), _line(_d(50.0), _buncher("gap", UP), _d(60.0))
    start = _state(b)
    for _ in range(2):
        _run(lat, b, sc=False)
        assert b.bunching.first_rf == (60.0, "BUNCHER") and b.bunch_frequency == UP
        _back(lat, b, start[1])
        assert b.bunching.first_rf is None
        b.continuous = True


def test_the_way_back_of_a_beam_whose_reference_was_changed_before_its_first_run():
    """Created at 162.5 MHz, its bunches come at that rate, whatever clock the
    script gives the reference then; with permission to take it for a
    continuous beam upstream of a first RF, of which there is none here."""
    b = Beam(ref=_ref(F0), n_particles=50, current=0.0)
    b.particles[:, 4] = np.linspace(-20.0, 20.0, 50)
    b.ref.frequency = UP
    _back(_line(_d(20.0)), b, _ref(UP), allow_dc_crossing=True)
    assert b.bunch_frequency == F0 and not b.continuous


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_the_way_back_of_a_beam_created_as_a_bunch_says_nothing(card):
    """One that enters a section with another frequency: it was bunched all the
    time, and the beam knows it; no word about a continuous beam."""
    b = Beam(ref=_ref(F0), n_particles=100, current=0.0)
    b.particles[:] = np.random.default_rng(1).normal(0.0, 1.0, (100, 6)) * [1, 1, 1, 1, 5, 1e-3]
    start = _state(b)
    sim = Simulation(_line(_d(100.0), *([Freq("CARD", UP)] if card else []), _buncher("gap", UP), _d(150.0)), b, space_charge="off")
    sim.run()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        sim.run_backtrack()
    assert not [w for w in said if "RF clock" in str(w.message) or "continuous" in str(w.message)]
    assert b.bunch_frequency == F0 and b.bunching is None
    np.testing.assert_allclose(b.particles, start[0], atol=1e-9)


def _said(lat, b):
    """The run's words about what the particles are taken for."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        Simulation(lat, b, space_charge="off").run()
    return [str(w.message) for w in said if "they are taken for" in str(w.message)]


def test_a_beam_that_cannot_be_known_is_asked_for():
    """Particles that HELIX has not seen, with a reference made by hand, where
    the beam was both a piece of the continuous beam and a bunch of the RF.
    Both ways that the warning names tell which it is, and it is silent then."""
    b = _dc_beam(F0, n=200)
    _run(_line(_d(20.0), _off("gap", UP), _d(20.0)), b)
    piece = _state(b)
    _run(_line(_d(20.0), _buncher("gap", UP), _d(20.0)), b)
    bunch, lat = _state(b), _line(_d(20.0), _buncher("gap", 2 * UP, name="NEXT"), _d(20.0))
    others = np.random.default_rng(9).normal(0.0, 1.0, (200, 6)) * [1, 1, 1, 1, 30, 1e-3]

    def put(ref):
        b.particles, b.ref, b.continuous = others.copy(), ref, False
    put(_by_hand(bunch[1], s=0.0))
    said = _said(lat, b)
    assert len(said) == 1 and "that HELIX has not seen: they are taken for one bunch of 325 MHz, with the charge of that, not of 162.5 MHz" in said[0]
    assert "beam.ref.copy()" in said[0] and "beam.state_rate(MHz)" in said[0] and b.bunch_frequency == UP
    # with a copy of the reference of either place
    put(bunch[1].copy())
    assert not _said(lat, b) and b.bunch_frequency == UP and b.bunching.first_rf[1] == "BUNCHER"
    put(piece[1].copy())
    assert not _said(lat, b) and b.bunch_frequency == 2 * UP and b.bunching.first_rf[1] == "NEXT"
    # made by hand for just that place, as its s tells
    put(_by_hand(bunch[1]))
    assert not _said(lat, b) and b.bunch_frequency == UP
    # flagged continuous: the bunch that it was taken for; so are others, and this is asked for, and again at the RF, as they do
    # not look like a continuous beam; but particles that fill one period of the clock are one of that
    even = np.column_stack([others[:, :4], np.random.default_rng(9).uniform(-180.0, 180.0, 200), others[:, 5]])
    for p, rate, asked in ((others, UP, 0), (others[:, [2, 3, 0, 1, 5, 4]] * [1, 1, 1, 1, 3e4, 3e-5], UP, 2), (even, 2 * UP, 0)):
        put(_by_hand(bunch[1], s=0.0))
        b.particles, b.continuous = p.copy(), True
        assert len(_said(lat, b)) == asked and b.bunch_frequency == rate
    # with its rate
    for rate in (F0, UP):
        put(_by_hand(bunch[1], s=0.0))
        b.state_rate(rate)
        assert not _said(lat, b) and b.bunch_frequency == rate


@pytest.mark.parametrize("number, rate, asked", [
    (None, UP, True), (F0, UP, True), (UP, UP, False), (200.0, 200.0, False)], ids=["no number", "the creation's", "that of the bunch", "one of its own"])
def test_a_beam_whose_rate_a_script_has_written_is_not_asked_for(number, rate, asked):
    """Two places with one clock, energy and s, where the beam was a piece of the
    continuous beam and a bunch.  The rate of its creation tells neither."""
    b = _dc_beam(F0, n=200)
    start = _state(b)
    _run(_line(_d(20.0), _off("gap", UP), _d(20.0)), b)
    piece = bunching.here(b)
    assert b.unbunched == F0
    _put(b, start)
    _run(_line(_d(20.0), _buncher("gap", UP), _d(20.0)), b)
    assert bunching.here(b).numbers == piece.numbers and b.bunch_frequency == UP
    b.particles, b.ref, b.continuous = np.random.default_rng(9).normal(0.0, 1.0, (200, 6)) * [1, 1, 1, 1, 30, 1e-3], _by_hand(b.ref), False
    if number:
        b.bunch_frequency = number
    said = _said(_line(_d(20.0), _buncher("gap", UP, name="NEXT"), _d(20.0)), b)
    assert b.bunch_frequency == rate and len(said) == asked
    assert not asked or f"taken for one bunch of {rate:g} MHz, with the charge of that, not of 162.5 MHz" in said[0]


def test_a_bunch_with_the_reference_of_another_beam_is_asked_for():
    """It was never continuous, and its own rate counts, as ever."""
    other = _dc_beam(F0, n=200)
    _run(_line(_d(20.0), _buncher("gap", UP), _d(20.0)), other)
    lat = _line(_d(20.0), _buncher("gap", UP, name="NEXT"), _d(20.0))

    def bunch(f):
        b = Beam(ref=_ref(f), n_particles=200, current=CURRENT)
        b.particles[:] = np.random.default_rng(9).normal(0.0, 1.0, (200, 6)) * [1, 1, 1, 1, 30, 1e-3]
        b.ref = other.ref.copy()
        return b
    b = bunch(F0)
    said = _said(lat, b)
    assert len(said) == 1 and "is that of another one, its particles are not: they are taken for one bunch of 162.5 MHz" in said[0]
    assert b.bunch_frequency == F0 and b.bunching is None
    b = bunch(UP)
    assert not _said(lat, b) and b.bunch_frequency == UP
    for rate in (F0, UP):
        b = bunch(F0)
        b.state_rate(rate)
        assert not _said(lat, b) and b.bunch_frequency == rate and b.bunching is None


def test_a_continuous_beam_that_only_looks_like_a_piece_from_behind_the_lens():
    """The start of another beam, with its reference and its flag.  This one has
    taken over what that one had behind a lens, where the phases were about the
    same: they do not make a piece of the continuous beam of it."""
    b = _dc_beam(F0, n=200, current=0.0)
    start = _state(b)
    _run(_line(_d(20.0), _lens(F0), _d(100.0)), b)
    one = _dc_beam(F0, n=200, current=0.0, seed=6)
    _take_over(one, b)
    _run(_line(_d(20.0)), one)
    assert one.unbunched == F0
    _put(one, start)
    want = _new(one)
    for x in (one, want):
        _run(_line(_d(20.0), Freq("CARD", UP), _d(20.0)), x)
        assert x.continuous and not x.unbunched
    np.testing.assert_array_equal(one.particles, want.particles)


def test_a_beam_pickled_by_an_older_version():
    """It has none of the new attributes, and its rate counts as stated: it
    runs with the charge it had in that version, a continuous one and one
    from behind a lens."""
    def old(beam):
        for name in ("bunching", "tracked", "_rate_is", "_its_rates", "_created", "_number", "_places", "_place", "_left", "_by_flag"):
            beam.__dict__.pop(name, None)
        beam.ref.__dict__.pop("bunching", None)
        return pickle.loads(pickle.dumps(beam))
    b, want = old(_dc_beam(F0, n=200)), _dc_beam(F0, n=200)
    _run(_line(_lens(F0), _d(20.0)), b)
    assert b.unbunched == F0 and b.bunch_frequency == F0
    b = old(b)
    _run(_line(Freq("CARD", UP), _buncher("gap", UP)), b)
    assert b.bunch_frequency == F0
    _run(_line(_d(20.0), Freq("CARD", UP), _buncher("gap", UP)), want)
    assert want.bunch_frequency == UP
    b = old(_dc_beam(F0, n=200))
    _run(_line(_d(20.0), _buncher("gap", UP)), b)
    assert b.bunch_frequency == b.stated_rate == F0 and not b.continuous
    # its particles need not be one period of anything
    for n, deg in ((10, 180.0), (200, 60.0), (200, 400.0)):
        b = _dc_beam(F0, n=n)
        b.particles[:, 4] = np.random.default_rng(2).uniform(-deg, deg, n)
        b, sim = old(b), _line(_d(20.0), _buncher("gap", UP))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Simulation(sim, b, space_charge="off").run()
        assert b.bunch_frequency == b.stated_rate == F0 and not b.continuous


# --------------------------------------------------------------------- envelope
TWISS = dict(alpha_x=0.0, beta_x=1.0, emit_x=4.0, alpha_y=0.0, beta_y=1.0, emit_y=4.0, continuous=True,
             dc_energy_spread_keV=2.0)


def _env(lat, f, **kw):
    initial = dict(TWISS, **kw.pop("initial", {}))
    s = EnvelopeSolver(lat, ReferenceParticle(species=PROTON, w_kin=W0, frequency=f), initial,
                       current=kw.pop("current", CURRENT), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return s, s.run()


@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("kind", KINDS)
def test_envelope(kind, card, f):
    s0, want = _env(_lattice(kind, f, False, lead=60.0), f)
    s1, got = _env(_lattice(kind, f, card, lead=60.0), F0)
    assert s0._bunch_freq == s1._bunch_freq == f
    first = 3 if card else 2                       # rows behind the buncher (a card has its own)
    np.testing.assert_allclose(np.asarray(got.sigma_matrix[first:]), np.asarray(want.sigma_matrix[2:]),
                               rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(got.sigma_x[first:], want.sigma_x[2:], rtol=1e-11)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_envelope_keeps_the_rate_of_a_bunched_beam(card):
    bunched = dict(continuous=False, alpha_z=0.0, beta_z=100.0, emit_z=1.0)
    s, _ = _env(_lattice("gap", UP, card), F0, initial=bunched)
    assert s._bunch_freq == F0


@pytest.mark.parametrize("lens", [False, True], ids=["", "lens"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("rate", [UP, F0 / 4, F0], ids=["the RF's", "a sub-harmonic", "the beam's own"])
def test_envelope_keeps_a_stated_rate(rate, card, lens):
    """And the RF finds what the tracker's finds: one of its periods, or the
    bunch that was stated, as long as it comes."""
    lat = _lattice("gap", UP, card, n_drift=0, front=(_lens(F0),) if lens else ())
    s, r = _env(lat, F0, bunch_frequency=rate, current=0.0)
    assert s._bunch_freq == rate
    periods = 1.0 if rate == UP or (card and not lens) else 2.0
    assert np.asarray(r.sigma_matrix[-1])[4, 4] ** 0.5 == pytest.approx(periods * 180.0 / 3 ** 0.5, rel=1e-3)


@pytest.mark.parametrize("rate", [None, DOWN, F0 / 4], ids=["no rate stated", "the RF's", "another one"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_envelope_behind_a_cavity_that_is_off(card, rate):
    def line(f0):
        return _lattice("gap", DOWN, card, front=(_buncher("gap", f0, volt=0.0, name="OFF"), _d(name="D0")))
    s0, want = _env(line(DOWN), DOWN)
    s1, got = _env(line(UP), F0, bunch_frequency=rate)
    assert s0._bunch_freq == DOWN and s1._bunch_freq == (rate or DOWN)
    if rate in (None, DOWN):
        np.testing.assert_allclose(np.asarray(got.sigma_matrix[-6:]), np.asarray(want.sigma_matrix[-6:]), rtol=1e-9, atol=1e-12)


def test_envelope_that_keeps_an_rfq_continuous_changes_nothing():
    """``rfq_dc_envelope``: the beam stays continuous through the RFQ and its
    space charge needs the current only; no RF takes one of its periods."""
    def go(f0, card):
        s, r = _env(_line(_d(name="D0"), *([Freq("CARD", UP)] if card else []), _rfq_cell(), _d(name="D1")), f0,
                    rfq_dc_envelope=True)
        assert s._continuous and not s._unbunched and s._bunch_freq == f0
        return np.asarray(r.sigma_matrix[-1])
    np.testing.assert_allclose(go(F0, True), go(UP, False), rtol=1e-9, atol=1e-12)


def test_envelope_maps_still_hold_the_change_of_clock():
    """The element maps the phase advances are taken from: the change made in
    front of the buncher belongs to the buncher's map, as before."""
    _, one = _env(_lattice("gap", UP, False, lead=60.0), F0, phase_probe=True, current=0.0)
    _, two = _env(_lattice("gap", UP, True, lead=60.0), F0, phase_probe=True, current=0.0)
    np.testing.assert_allclose(one.element_maps_dep[1], two.element_maps_dep[2] @ two.element_maps_dep[1],
                               rtol=1e-12, atol=1e-15)
    assert np.linalg.det(np.asarray(one.element_maps_dep[1])[4:, 4:]) == pytest.approx(UP / F0)


@pytest.mark.parametrize("where", ("card", "no card", *WHERE))
def test_envelope_maps_are_the_elements_own(where):
    """The part of the beam that the first RF takes is none of its maps: the
    maps hold the changes of the clock and nothing else, one by one and as the
    product per element, and the mean phase of a piece from behind a lens goes
    with the part, as the particles' does."""
    front = {"card": (Freq("CARD", UP),), "no card": ()}.get(where)
    front = _lens_front(where, UP) if front is None else front
    lat = _lattice("gap", UP, False, front=front, n_drift=2)
    _, r = _env(lat, F0, phase_probe=True, current=0.0, initial=dict(centroid=[0.0, 0.0, 0.0, 0.0, 10.0, 0.0]))
    clock = [r.ref_frequency[0]] + [r.ref_frequency[k] for k in r.element_exit_idx]
    for i, M in enumerate(r.element_maps_dep):
        one_by_one = np.eye(6)
        for k, j in enumerate(r.probe_elem_idx):
            if j == i:
                one_by_one = r.probe_M[k] @ one_by_one
        np.testing.assert_allclose(M, one_by_one, rtol=1e-12, atol=1e-15)
        assert np.linalg.det(np.asarray(M)[4:, 4:]) == pytest.approx(clock[i + 1] / clock[i], rel=1e-6)
    # (a continuous beam has no mean phase: the lens or the RF makes it 0 in the middle of its period)
    assert r.centroid[-1][4] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("front", [(), (Freq("CARD", UP),)], ids=["no card", "FREQ card"])
def test_the_mean_phase_goes_with_the_part_the_first_rf_takes(front):
    """A piece from behind a lens (a run that starts there), 10 deg late."""
    piece = dict(continuous=False, unbunched=F0, alpha_z=0.0, beta_z=100.0, emit_z=1.0, centroid=[0.0, 0.0, 0.0, 0.0, 10.0, 0.0])
    s, r = _env(_lattice("gap", UP, False, front=front, n_drift=0), F0, current=0.0, initial=piece)
    assert s._bunch_freq == UP and r.centroid[-1][4] == pytest.approx(10.0)
    b = _dc_beam(F0, n=50, current=0.0)
    b.continuous = False
    b.particles[:, 4] += 10.0 - b.particles[:, 4].mean()
    bunching.note(b, unbunched=F0)
    _run(_lattice("gap", UP, False, front=front, n_drift=0), b, sc=False)
    assert b.particles[:, 4].mean() == pytest.approx(10.0)


# --------------------------------------------------------------------- backward
def _there_and_back(lat, b, sc=True, allow=True, **kw):
    sim = Simulation(lat, b, space_charge=_sc() if sc else "off")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.run()
        behind = b.bunch_frequency, b.continuous
        sim.run_backtrack(allow_dc_crossing=allow, **kw)
    return behind


@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("kind", KINDS)
def test_backward_tracking(kind, card, f):
    """There and back again: the same leftover as of the beam created at the
    buncher's frequency (none through a gap; the undo inside a field map and
    of NCELLS is an approximation with space charge)."""
    want, got = _dc_beam(f, n=600), _dc_beam(F0, n=600)
    before = got.particles.copy()
    _there_and_back(_lattice(kind, f, False), want)
    behind = _there_and_back(_lattice(kind, f, card), got)
    assert behind == (f, False)
    assert got.continuous and got.ref.frequency == got.bunch_frequency == F0
    np.testing.assert_allclose(got.particles, want.particles, rtol=1e-8, atol=1e-8)
    if kind == "gap":
        np.testing.assert_allclose(got.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("kind", ["gap", "field map", "3-D field map", "map group"])
def test_backward_tracking_at_zero_current_returns_the_beam(kind, card):
    b = _dc_beam(F0, n=600, current=0.0)
    before = b.particles.copy()
    _there_and_back(_lattice(kind, UP, card, lead=60.0), b, sc=False)
    assert b.continuous and b.ref.frequency == b.bunch_frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-9, atol=1e-9)


def test_the_way_back_through_a_detuned_cavity():
    """An LLRF offset is no change of clock.  A FREQ card leaves the phases of
    a continuous beam alone on the way there, and so on the way back, also
    where it takes the offset of an earlier run off the reference; and the
    neighbours of the beam stay as they are."""
    cavity = _buncher("gap", F0)
    cavity.frequency_offset = 0.01
    lat = _line(_d(20.0), Freq("CARD", F0), _d(20.0), cavity, _d(60.0))
    b = _dc_beam(F0, n=100, current=0.0)
    start = _state(b)
    _run(lat, b, sc=False)
    _put(b, start, "the particles")                      # and the reference as the run has left it
    b.ref.s = 0.0
    assert b.ref.frequency == F0 + 0.01
    ref = b.ref.copy()
    _run(lat, b, sc=False)
    _back(lat, b, ref)
    np.testing.assert_allclose(b.particles, start[0], rtol=0, atol=1e-10)
    assert b.bunch_train and b.bunch_train_frequency == F0 + 0.01 and b.bunch_frequency == F0


@pytest.mark.parametrize("allow", [True, False], ids=["allow_dc_crossing", "straight from the run"])
@pytest.mark.parametrize("exit_", ["behind the RF", "in front of it"])
@pytest.mark.parametrize("where", ("card", "no card", "cavity off", *WHERE))
def test_backward_tracking_returns_what_the_run_had_there(where, exit_, allow):
    """In front of every element up to the first RF: the particles, the clock,
    the bunch rate and which period the particles are.  (Without permission
    the walk takes a beam that is not continuous for a bunch of that period.)"""
    front = {"card": lambda: (Freq("CARD", UP),), "no card": lambda: (),
             "cavity off": lambda: (_buncher("gap", UP, volt=0.0, name="OFF"),)}.get(where, lambda: _lens_front(where, UP))()
    line = [_d(name="D0"), *front, _d(name="D1")]
    first_rf = len(line)
    if exit_ == "behind the RF":
        line += [_buncher("gap", UP), _d(name="D2")]
    for start in range(min(first_rf + 1, len(line))):
        there, b = _dc_beam(F0, n=100, current=0.0), _dc_beam(F0, n=100, current=0.0)
        if start:
            _run(_line(*line[:start]), there, sc=False)
        _, continuous = _there_and_back(_line(*line), b, sc=False, allow=allow, start=start)
        np.testing.assert_allclose(b.particles, there.particles, rtol=1e-9, atol=1e-9)
        period = there.unbunched or there.ref.frequency
        assert b.ref.frequency == there.ref.frequency
        assert (b.continuous, b.unbunched, b.bunch_frequency) == (
            (there.continuous, there.unbunched, there.bunch_frequency) if allow or continuous else (False, period, period)), start
        assert b.bunching.first_rf is None and b.bunch_train_frequency in ((0.0,) if allow else (0.0, period))


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_backward_tracking_that_stops_behind_the_buncher(card):
    """The rate goes back only where the beam becomes continuous again."""
    b = _dc_beam(F0, n=200)
    _there_and_back(_lattice("gap", UP, card, lead=60.0), b, start=4)
    assert not b.continuous and b.bunch_frequency == UP and b.ref.frequency == UP


@pytest.mark.parametrize("sc", [False, True], ids=["0 mA", "20 mA"])
@pytest.mark.parametrize("where", WHERE)
def test_backward_tracking_through_an_electrostatic_lens(where, sc):
    """The lens at zero energy change: exact with space charge too."""
    b = _dc_beam(F0, n=400, current=CURRENT if sc else 0.0)
    before = b.particles.copy()
    lat = _lattice("gap", UP, False, front=_lens_front(where, UP), lead=60.0)
    behind = _there_and_back(lat, b, sc=sc)
    assert behind == (UP, False)
    assert b.continuous and not b.unbunched and b.ref.frequency == b.bunch_frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("to_the", ["end", "drift in front of the RF"])
def test_backward_tracking_that_starts_behind_the_lens(to_the):
    """Back to between the lens and the RF, with a card on the way: the beam
    is a bunch there, one period of the clock in front of the lens."""
    b = _dc_beam(F0, n=200, current=0.0)
    lat = Lattice()
    for e in (_lens(F0), Drift("D", length=60.0, aperture=500.0)):
        lat.add(e)
    _run(lat, b, sc=False)
    half_way = b.particles.copy()
    lat = Lattice()
    for e in (_lens(F0), Drift("D", length=60.0, aperture=500.0), Freq("CARD", UP), Drift("E", length=60.0, aperture=500.0)):
        lat.add(e)
    if to_the == "end":
        lat.add(_buncher("gap", UP))
    b = _dc_beam(F0, n=200, current=0.0)
    _there_and_back(lat, b, sc=False, start=2)
    assert b.unbunched and not b.continuous and b.bunch_frequency == b.ref.frequency == F0
    np.testing.assert_allclose(b.particles, half_way, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("kind", ["gap", "field map", "3-D field map", "map group"])
def test_the_way_back_of_a_beam_straight_from_the_run(kind, card):
    """As the window's Backtrack does it, without ``allow_dc_crossing``: the
    beam is not taken for continuous, but it knows where this line's RF
    bunched it.  Without that its phases came back halved."""
    b = _dc_beam(F0, n=600, current=0.0)
    before = b.particles.copy()
    behind = _there_and_back(_lattice(kind, UP, card, lead=60.0), b, sc=False, allow=False)
    assert behind == (UP, False)
    assert b.unbunched and not b.continuous and b.bunch_frequency == b.ref.frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("where", WHERE)
def test_the_way_back_of_a_beam_straight_from_the_run_through_a_lens(where):
    b = _dc_beam(F0, n=400, current=0.0)
    before = b.particles.copy()
    lat = _lattice("gap", UP, False, front=_lens_front(where, UP), lead=60.0)
    _there_and_back(lat, b, sc=False, allow=False)
    assert b.unbunched and b.bunch_frequency == b.ref.frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("f", [UP, DOWN], ids=["twice the frequency", "half of it"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_the_way_back_with_space_charge_is_as_good_as_with_one_frequency(card, f):
    """Without permission the undo in front of the RF is that of a bunch in a
    train, not of a continuous beam: that much is left, 0.01 mm here, and no
    more.  From there the beam goes the same way again."""
    b, one = _dc_beam(F0, n=600), _dc_beam(F0, n=600)
    before = b.particles.copy()
    lat = _lattice("gap", f, card, lead=60.0)
    _run(lat, b)
    there = b.particles.copy(), b.bunch_frequency, b.bunch_train_frequency
    assert there[1:] == (f, f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge=_sc()).run_backtrack(
            entrance_ref=ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0))
    _there_and_back(_lattice("gap", F0, False, lead=60.0), one, allow=False)
    np.testing.assert_allclose(b.particles, one.particles, rtol=1e-7, atol=1e-7)
    assert 1e-3 < np.abs(b.particles - before)[:, 0].max() < 0.02
    assert b.unbunched == b.bunch_frequency == b.bunch_train_frequency == F0
    _run(lat, b)
    assert (b.bunch_frequency, b.bunch_train_frequency) == there[1:] and not b.unbunched


@pytest.mark.parametrize("cut", [1, 2, 3, 4, 5, 6])
def test_the_way_back_of_a_beam_run_in_two_pieces(cut):
    """The place where the RF bunched it is still known: also behind a piece
    that starts there, right behind the buncher or at a second cavity of no
    length."""
    line = [_d(name="D0"), Freq("CARD", UP), _buncher("gap", UP, volt=0.0, name="OFF"), _buncher("gap", UP),
            _buncher("gap", UP, volt=0.01, name="SECOND"), _d(name="D1"), _d(name="D2")]
    b = _dc_beam(F0, n=200, current=0.0)
    before = b.particles.copy()
    _run(_line(*line[:cut]), b, sc=False)
    _run(_line(*line[cut:]), b, sc=False)
    assert b.bunching.first_rf == (120.0, "BUNCHER")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(*line), b, space_charge="off").run_backtrack(
            entrance_ref=ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0))
    assert b.unbunched == b.bunch_frequency == b.ref.frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("cut", [3, 4, 5])
def test_the_way_back_of_a_beam_run_in_two_pieces_with_two_bunchers_of_one_name(cut):
    """The second one, at another place, is not the first passed again."""
    line = [_d(name="D0"), Freq("CARD", UP), _buncher("gap", UP), _d(name="D1"), _buncher("gap", UP, volt=0.01), _d(name="D2")]
    b = _dc_beam(F0, n=200, current=0.0)
    before = b.particles.copy()
    _run(_line(*line[:cut]), b, sc=False)
    _run(_line(*line[cut:]), b, sc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(_line(*line), b, space_charge="off").run_backtrack(
            entrance_ref=ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0))
    assert b.unbunched == b.bunch_frequency == b.ref.frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_the_way_back_of_a_beam_of_a_file_from_between_lens_and_rf(card, start):
    """It says nothing of the lens, and its rate is the file's frequency.  With
    permission the walk knows from the line which piece it is, and its charge
    from the first step on."""
    lat = _line(_lens(F0), _d(), *([Freq("CARD", UP)] if card else []), _d(name="E"))
    there, b = _dc_beam(F0, n=200), _dc_beam(F0, n=200)
    if start:
        _run(_line(_lens(F0)), there)
    _run(lat, b)
    loaded = Beam(ref=_unknown(b.ref), n_particles=200, current=CURRENT)
    loaded.particles[:] = b.particles
    assert loaded.bunch_frequency == (UP if card else F0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, loaded, space_charge=_sc()).run_backtrack(
            entrance_ref=ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0), allow_dc_crossing=True, start=start)
    assert loaded.bunch_frequency == F0 and loaded.unbunched == (F0 if start else 0.0) and loaded.continuous == (not start)
    np.testing.assert_allclose(loaded.particles, there.particles, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("front", ["card", "cavity off"])
def test_the_way_back_of_a_continuous_beam_of_a_file(front):
    """The exit in front of the first RF, on another clock: back at the start
    it has the clock and the rate of a beam that is created there."""
    lat = _line(_d(), Freq("CARD", UP) if front == "card" else _buncher("gap", UP, volt=0.0, name="OFF"), _d(name="E"))
    b = _dc_beam(F0, n=100, current=0.0)
    before = b.particles.copy()
    _run(lat, b, sc=False)
    loaded = Beam(ref=_unknown(b.ref), n_particles=100, current=0.0)
    loaded.particles[:], loaded.continuous = b.particles, True
    assert loaded.bunch_frequency == UP
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, loaded, space_charge="off").run_backtrack(
            entrance_ref=ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0))
    assert loaded.continuous and not loaded.unbunched and loaded.bunch_frequency == loaded.ref.frequency == F0
    np.testing.assert_allclose(loaded.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("back", [True, False], ids=["the clock back at 162.5 MHz", ""])
@pytest.mark.parametrize("s0, name, length", [(None, "BUNCHER", 60.0), (0.0, "REBUNCHER", 60.0), (0.0, "BUNCHER", 50.0)],
                         ids=["s goes on", "s from 0, RF at the same s", "s from 0, RF of the same name"])
@pytest.mark.parametrize("kick", [0.0, 0.05], ids=["", "kicked between the lines"])
def test_a_bunched_beam_in_a_later_line(kick, s0, name, length, back, card):
    """A beam that RF bunched in an earlier line is that bunch in this one,
    there and back, also where this one counts s from 0 again, on the clock
    the beam was created on: its first RF is another, on another clock.  So
    also where the script does something to the particles in between."""
    b = _dc_beam(F0, n=200, current=0.0)
    _run(_line(_d(), _buncher("gap", UP), _d(name="D1"), *([Freq("BACK", F0)] if back else [])), b, sc=False)
    assert b.bunching.first_rf == (60.0, "BUNCHER") and b.bunch_frequency == UP
    if s0 is not None:
        b.ref.s = s0
    b.particles[:, 1] += kick
    before, ref = b.particles.copy(), b.ref.copy()
    lat = _line(_d(length, name="E0"), *([Freq("CARD", F0 / 2)] if card else []), _buncher("gap", F0 / 2, name=name),
                _d(name="E1"))
    _run(lat, b, sc=False)
    assert b.bunch_frequency == UP
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge="off").run_backtrack(entrance_ref=ref)
    assert b.bunch_frequency == UP and not b.unbunched and b.bunching.first_rf == (60.0, "BUNCHER")
    np.testing.assert_allclose(b.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("case", ["file", "file, one frequency", "file, allowed", "own beam"])
def test_the_way_back_says_so_where_it_takes_the_beam_for_a_bunched_one(case):
    """Across the first RF with a change of the clock on the way, that matters
    at 0 mA too: the phases come back scaled."""
    lat = _lattice("gap", F0 if case == "file, one frequency" else UP, True)
    b = _dc_beam(F0, n=50, current=0.0)
    _run(lat, b, sc=False)
    if case != "own beam":
        loaded = Beam(ref=_unknown(b.ref), n_particles=50, current=0.0)
        loaded.particles[:] = b.particles
        b = loaded
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        Simulation(lat, b, space_charge="off").run_backtrack(
            entrance_ref=ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0), allow_dc_crossing=case == "file, allowed")
    says = [str(w.message) for w in seen if issubclass(w.category, BacktrackWarning) and "RF clock changes" in str(w.message)]
    assert len(says) == (1 if case == "file" else 0) and all("from 162.5 to 325 MHz" in m for m in says)


def test_permission_does_not_make_a_bunched_beam_continuous():
    """``allow_dc_crossing`` speaks of the beam upstream of the first bunching
    element.  With none on the way it says nothing: a bunch in front of a
    325 MHz section comes back as one."""
    lat = _line(_d(name="D0"), Freq("CARD", UP), _d(name="D1"), _buncher("gap", UP))
    b = Beam(ref=ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0), n_particles=50, current=0.0)
    b.particles[:, 4] = np.linspace(-20.0, 20.0, 50)
    before = b.particles.copy()
    _run(_line(*lat.elements[:3]), b, sc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, b, space_charge="off").run_backtrack(
            entrance_ref=ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0), allow_dc_crossing=True, end=2)
    assert not b.continuous and not b.unbunched and b.bunch_frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_the_way_back_of_a_beam_that_does_not_say_where_it_was_bunched(card):
    """Of a file, or bunched in another line: a bunched beam, as ever.  Its
    phases are times and scale at the change of the clock."""
    lat = _lattice("gap", UP, card)
    b = _dc_beam(F0, n=100, current=0.0)
    before = b.particles.copy()
    _run(lat, b, sc=False)
    loaded = Beam(ref=_unknown(b.ref), n_particles=100, current=0.0)
    loaded.particles[:] = b.particles
    entrance = ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Simulation(lat, loaded, space_charge="off").run_backtrack(entrance_ref=entrance)
    np.testing.assert_allclose(loaded.particles[:, 4], before[:, 4] / 2, rtol=1e-9, atol=1e-9)
    # one more line for the bunched beam, its RF in the same place: that one does not bunch it
    b.ref = ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0)
    b.particles[:, 4] /= 2
    before = b.particles.copy()
    _there_and_back(lat, b, sc=False, allow=False)
    np.testing.assert_allclose(b.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("allow", [True, False], ids=["allow_dc_crossing", "straight from the run"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("rate", [UP, F0 / 4], ids=["the RF's", "a sub-harmonic"])
@pytest.mark.parametrize("lens", [False, True], ids=["", "lens"])
def test_backward_tracking_keeps_a_stated_rate(rate, card, lens, allow):
    b = _dc_beam(F0, n=300, rate=rate, current=CURRENT if allow else 0.0)
    before = b.particles.copy()
    lat = _lattice("gap", UP, card, front=(_lens(F0),) if lens else (), lead=60.0)
    behind = _there_and_back(lat, b, sc=allow, allow=allow)
    assert behind == (rate, False) and b.bunch_frequency == rate and b.continuous == allow
    np.testing.assert_allclose(b.particles, before, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_backward_tracking_of_a_bunched_beam_scales_the_phases_back(card):
    b = _dc_beam(F0, n=600)
    b.continuous = False
    b.particles[:, 4] /= 10.0
    before = b.particles.copy()
    sim = Simulation(_lattice("gap", UP, card, lead=60.0), b, space_charge=_sc())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.run()
        sim.run_backtrack()
    assert b.bunch_frequency == F0
    np.testing.assert_allclose(b.particles, before, rtol=1e-7, atol=1e-7)


# --------------------------------------------------------------------- matching
def _cell(front):
    from linac_gen.elements.quadrupole import Quadrupole
    lat = Lattice()
    for e in (Drift("DF", length=20.0, aperture=500.0), *front,
              Quadrupole("Q1", length=20.0, gradient=40.0, aperture=500.0), Drift("D1", length=60.0, aperture=500.0),
              RFGap("G", voltage=0.0005, phase=-90.0, frequency=UP, ttf=1.0, aperture=500.0),
              Quadrupole("Q2", length=20.0, gradient=-40.0, aperture=500.0),
              Drift("D2", length=60.0, aperture=500.0)):
        lat.add(e)
    return lat


def _match(front, f):
    from linac_gen.matching.periodic import find_sc_matched_input_twiss
    ref = ReferenceParticle(species=PROTON, w_kin=W0, frequency=f)
    first = 1 + len(front)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return find_sc_matched_input_twiss(_cell(front), ref, first, first + 4, 5.0,
                                           dict(emit_x=4.0, emit_y=4.0, continuous=True))


def test_matched_input_of_a_cell_behind_a_frequency_card():
    """The cell is run on its own: its first RF sets the rate of a continuous
    beam, as in the whole line."""
    want, got = _match((), UP), _match((Freq("CARD", frequency_mhz=UP),), F0)
    assert want["converged"] and got["converged"]
    for key in ("alpha_x", "beta_x", "alpha_y", "beta_y"):
        assert got[key] == pytest.approx(want[key], rel=1e-6), key


def test_a_matched_cell_behind_the_rf_keeps_the_rate_of_the_rf(monkeypatch):
    """Bunched at 162.5 MHz in the front, then a 325 MHz cell, behind a card or
    without one: every second period is empty."""
    from linac_gen.tracking import envelope
    rates, real = [], envelope.EnvelopeSolver.run

    def run(self):
        out = real(self)
        rates.append((len(self.lattice.elements), self._bunch_freq))
        return out
    monkeypatch.setattr(envelope.EnvelopeSolver, "run", run)
    for card in ((Freq("CARD", UP),), ()):
        _match((RFGap("B", voltage=0.0005, phase=-90.0, frequency=F0, ttf=1.0, aperture=500.0), *card), F0)
        assert {r for n, r in rates if n == 5} == {F0}            # the cell's runs
        rates.clear()
    _match((Freq("CARD", UP),), F0)
    assert {r for n, r in rates if n == 5} == {UP}


@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("where", ["in front of the cell", "in the cell"])
def test_a_part_of_a_line_knows_the_main_rf_behind_it(where, card, monkeypatch):
    """A harmonic buncher in front of a cell or in it, the main RF behind that:
    the searches run the front and the cell each on its own."""
    from linac_gen.analysis.period_detect import PeriodicStructure
    from linac_gen.analysis.phase_advance import channel_phase_advance_matched
    from linac_gen.elements.quadrupole import Quadrupole
    from linac_gen.matching.periodic import find_sc_matched_input_twiss, make_period_sigma_map
    from linac_gen.tracking import envelope
    harmonic = [*([Freq("CARD", UP)] if card else []), _buncher("gap", UP, volt=0.0005, name="HARMONIC")]
    main = [*([Freq("MAIN", F0)] if card else []), _buncher("gap", F0, volt=0.0005)]
    front, middle, behind = [_d(20.0, "DF"), *harmonic], main, []
    if where == "in the cell":
        front, middle, behind = [_d(20.0, "DF")], harmonic, main
    cell = [Quadrupole("Q1", length=20.0, gradient=40.0, aperture=500.0), _d(name="D1"), *middle,
            Quadrupole("Q2", length=20.0, gradient=-40.0, aperture=500.0), _d(name="D2")]
    lat, start, end = _line(*front, *cell, *behind), len(front), len(front) + len(cell)
    period = PeriodicStructure(start=start, end=end, inner_period_length=len(cell), inner_slice_end=end, n_repeats=1,
                               label="cell", source="fallback", repeat_spans=((start, end),))
    rates, real = [], envelope.EnvelopeSolver.run

    def run(self):
        out = real(self)
        rates.append(self._bunch_freq)
        return out
    monkeypatch.setattr(envelope.EnvelopeSolver, "run", run)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        find_sc_matched_input_twiss(lat, _ref(F0), start, end - 1, 5.0, dict(emit_x=4.0, emit_y=4.0, continuous=True))
        assert len(rates) > 3 and set(rates) == {F0}
        rates.clear()
        sigma_map, state = make_period_sigma_map(lat, _ref(F0), period, 5.0, dict(TWISS))
        sigma_map(state["sigma_seed"])
        assert rates == [F0, F0]                         # the front, the cell
        rates.clear()
        channel_phase_advance_matched(lat, _ref(F0), period, 5.0, dict(TWISS), longitudinal="frozen")
    assert len(rates) > 3 and set(rates) == {F0}


@pytest.mark.parametrize("current", [0.0, 5.0], ids=["0 mA", "5 mA"])
def test_the_map_of_a_period_behind_a_frequency_card(current):
    """The matched period, the phase-advance and the footprint analysis take
    the state at the entry from a run through the front: a beam no RF has
    bunched yet, whose rate the first RF of the period sets."""
    from linac_gen.analysis.period_detect import PeriodicStructure
    from linac_gen.matching.periodic import make_period_sigma_map
    maps = {}
    for name, front, f in (("created", (), UP), ("card", (Freq("CARD", frequency_mhz=UP),), F0)):
        first = 1 + len(front)
        period = PeriodicStructure(start=first, end=first + 2, inner_period_length=2, inner_slice_end=first + 2,
                                   n_repeats=1, label="cell", source="fallback", repeat_spans=((first, first + 2),))
        sigma_map, state = make_period_sigma_map(
            _cell(front), ReferenceParticle(species=PROTON, w_kin=W0, frequency=f), period, current,
            dict(TWISS, continuous=True))
        assert state["continuous"] and state["bunch_frequency"] == UP and not state["unbunched"]
        maps[name] = sigma_map(state["sigma_seed"])
    np.testing.assert_allclose(maps["card"], maps["created"], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("current", [0.0, CURRENT], ids=["0 mA", "20 mA"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
def test_the_map_of_a_period_behind_an_electrostatic_lens(card, current):
    """The period holds the first RF and the change of clock: its map is what
    the run through the whole line does there."""
    from linac_gen.analysis.period_detect import PeriodicStructure
    from linac_gen.matching.periodic import make_period_sigma_map
    lat = _line(_d(20.0, "DF"), _lens(F0), _d(20.0, "DG"), *([Freq("CARD", UP)] if card else []),
                _buncher("gap", UP, volt=0.002), _d(60.0, "D1"))
    end = len(lat.elements)
    period = PeriodicStructure(start=3, end=end, inner_period_length=end - 3, inner_slice_end=end, n_repeats=1,
                               label="cell", source="fallback", repeat_spans=((3, end),))
    solver, whole = _env(lat, F0, current=current)
    sigma_map, state = make_period_sigma_map(lat, ReferenceParticle(species=PROTON, w_kin=W0, frequency=F0), period,
                                             current, dict(TWISS))
    assert state["unbunched"] == F0 and not state["continuous"] and solver._bunch_freq == UP
    want = np.asarray(whole.sigma_matrix[-1]).copy()
    want[4], want[:, 4] = want[4] * F0 / UP, want[:, 4] * F0 / UP       # (the map gives Δφ on the clock of its entrance)
    want[4, 4] = np.asarray(whole.sigma_matrix[-1])[4, 4] * (F0 / UP) ** 2
    np.testing.assert_allclose(sigma_map(state["sigma_seed"]), want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("where", ["card", "card, lens", "lens, card"])
def test_the_matched_channel_tune_behind_a_frequency_card(where):
    """The same analysis for the tune of the matched channel: it runs the
    period's own line from the state at the entry, the first RF inside.  (A
    piece from a lens in front of the card is longer up to the RF: 0.4 %; with
    the charge of that piece behind the RF too it would be 0.8 %.)"""
    from linac_gen.analysis.period_detect import PeriodicStructure
    from linac_gen.analysis.phase_advance import channel_phase_advance_matched
    out = {}
    for name, f in (("created", UP), ("card", F0)):
        front = (Freq("CARD", UP),) if where == "card" else _lens_front(where, UP, f)
        first = 1 + len(front)
        end = first + 5
        period = PeriodicStructure(start=first, end=end, inner_period_length=5, inner_slice_end=end, n_repeats=1,
                                   label="cell", source="fallback", repeat_spans=((first, end),))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = channel_phase_advance_matched(_cell(front), ReferenceParticle(species=PROTON, w_kin=W0, frequency=f), period,
                                              CURRENT, dict(TWISS), longitudinal="frozen")
        out[name] = [float(r[k][0]) for k in ("mu_x_dep_deg", "mu_y_dep_deg")]
    assert np.all(np.isfinite(out["created"])) and min(out["created"]) > 1.0
    np.testing.assert_allclose(out["card"], out["created"], rtol=0.005 if where == "lens, card" else 1e-6)
