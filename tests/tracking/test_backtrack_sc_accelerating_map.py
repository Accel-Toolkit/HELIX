"""The way back through an ACCELERATING field map with space charge.

The forward run gives each space-charge kick inside a field map at the
energy the reference particle has at that place.  The way back has to undo
it there too.  Up to 1.28.1 it took the reference of the map's exit for
every kick of the map, so a map that changes the energy was not undone
exactly: the closure of a forward and backward pass was at the per-cent
level of the beam size instead of round-off.

The cavity here is made up (a sin^2 envelope over three cells).
"""
import warnings

import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.core.config import SpaceChargeConfig
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.step_config import StepConfig
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.pic.factory import make_sc_solver
from linac_gen.tracking import backtrack as B
from linac_gen.tracking.tracker import Tracker

F_MHZ = 162.5
W_IN = 2.5           # MeV
N = 4000
CURRENT = 40.0       # mA


def _line(folder, ke):
    """One cavity of 300 mm whose cells are as long as the 2.5 MeV proton's beta*lambda/2."""
    z = np.linspace(0.0, 0.3, 301)
    cell = 0.0728 * 299.792458 / F_MHZ            # beta * lambda, m
    ez = np.sin(np.pi * z / 0.3) ** 2 * np.cos(2.0 * np.pi * z / cell)
    (folder / "cav.edz").write_text(
        "300 0.3\n1\n" + "\n".join(f"{v:.10e}" for v in ez) + "\n")
    (folder / "d.dat").write_text(
        f"FREQ {F_MHZ}\nFIELD_MAP 100 300 -30 20 0 {ke} 0 0 cav\nEND\n")
    lat, _meta = parse_tracewin(folder / "d.dat")
    lat.step_config = StepConfig(integration_steps_per_metre=1000,
                                 sc_steps_per_metre=40)
    return lat


def _beam(current):
    rng = np.random.default_rng(3)
    ref = ReferenceParticle(species=PROTON, w_kin=W_IN, frequency=F_MHZ)
    beam = Beam(ref, N, current=current)
    beam.particles[:, [0, 2]] = rng.normal(0.0, 1.0, (N, 2))
    beam.particles[:, [1, 3]] = rng.normal(0.0, 0.3, (N, 2))
    beam.particles[:, 4] = rng.normal(0.0, 5.0, N)
    beam.particles[:, 5] = rng.normal(0.0, 1e-3 * W_IN, N)
    return beam


def _there_and_back(folder, ke, mode, current=CURRENT, table=False):
    """Forward through the cavity and back: (entrance particles, exit energy,
    particles after the way back, energies of the forward kicks, energies at
    which the way back undid them).  ``table``: the cavity's map has a
    space-charge compensation table (``.scc``), which changes the strength
    of every kick along the map."""
    lat = _line(folder, ke)
    if table:
        (cavity,) = [e for e in lat.elements if getattr(e, "field_data", None) is not None]
        cavity.field_data.scc_profile = np.array([[0.0, 0.0], [150.0, 1.0], [300.0, 0.2]])
        cavity.field_data.scc_scale = 0.7
        cavity.field_data.scc_mode = 0
    beam = _beam(current)
    start, entrance = beam.particles.copy(), beam.ref.copy()
    cfg = SpaceChargeConfig(grid_mode="fixed")
    pic = make_sc_solver(cfg)

    kicked, undone = [], []
    forward_kick = Tracker._apply_sc_kick
    backward_kick = B._Backtracker._forward_sc_kick

    def spy_forward(self, ds_mm):
        kicked.append(float(self.beam.ref.w_kin))
        return forward_kick(self, ds_mm)

    def spy_backward(self, ds_mm):
        undone.append(float(self.beam.ref.w_kin))
        return backward_kick(self, ds_mm)

    Tracker._apply_sc_kick = spy_forward
    B._Backtracker._forward_sc_kick = spy_backward
    try:
        Tracker(lat, beam, pic_solver=pic).run()
        assert beam.n_alive == N
        w_out = float(beam.ref.w_kin)
        back = Beam(beam.ref.copy(), N, current=current)
        back.particles[:] = beam.particles
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            B.backtrack_distribution(lat, back, entrance.copy(), sc_config=cfg,
                                     pic_solver=pic, field_map_mode=mode)
    finally:
        Tracker._apply_sc_kick = forward_kick
        B._Backtracker._forward_sc_kick = backward_kick
    return start, w_out, back.particles.copy(), kicked, undone


@pytest.mark.parametrize("mode", ["rk4", "linear"])
def test_every_kick_is_undone_at_the_energy_it_was_given_at(tmp_path, mode):
    """The cavity takes the protons from 2.5 MeV to more than 2.8 MeV.  The
    way back undoes the kicks in reverse order, each at the reference energy
    of the forward kick."""
    _start, w_out, _end, kicked, undone = _there_and_back(tmp_path, 6.0, mode)
    assert w_out > 1.1 * W_IN                       # it does accelerate
    assert len(kicked) == len(undone) == 12         # 300 mm at 40 kicks per metre
    assert max(kicked) - min(kicked) > 0.05 * W_IN  # the kicks are at different energies
    assert np.allclose(undone, kicked[::-1], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("mode", ["rk4", "linear"])
def test_the_beam_keeps_its_reference_object_and_gets_its_state_back(tmp_path, monkeypatch, mode):
    """For the kick the beam's own reference object takes the state of the kick's place, and has the state of the
    map's exit again afterwards: what the beam knows of itself stays with it, and nothing of the kick is left."""
    seen = []
    undo = B._Backtracker._undo_kick_at

    def watched(self, ref_there, ds_mm):
        ref = self.beam.ref
        before = (float(ref.w_kin), float(ref.s), float(ref.phi_s), float(ref.frequency))
        undo(self, ref_there, ds_mm)
        seen.append((ref is self.beam.ref, ref is not ref_there,
                     before == (float(ref.w_kin), float(ref.s), float(ref.phi_s), float(ref.frequency)),
                     float(ref_there.w_kin) != before[0]))

    monkeypatch.setattr(B._Backtracker, "_undo_kick_at", watched)
    _there_and_back(tmp_path, 6.0, mode)
    assert len(seen) == 12
    assert all(same and own and restored for same, own, restored, _other in seen)
    assert sum(other for *_rest, other in seen) >= 11            # (the kick's place has another energy than the exit)


def test_the_exact_way_back_closes_to_round_off_with_space_charge(tmp_path):
    """Forward and back through the accelerating cavity at 40 mA: every
    particle returns to where it started, to round-off."""
    start, w_out, end, _k, _u = _there_and_back(tmp_path, 6.0, "rk4")
    assert w_out > 1.1 * W_IN
    err = np.abs(end - start).max(axis=0) / start.std(axis=0)
    assert err.max() < 1e-9


@pytest.mark.parametrize("mode", ["rk4", "linear"])
def test_a_map_with_a_compensation_table(tmp_path, monkeypatch, mode):
    """With a compensation table the kicks inside the map go another way through the code (each with its own
    strength): they are undone at their own energies too, and the exact way back closes."""
    strengths = []
    undo = B._Backtracker._undo_kick_at

    def watched(self, ref_there, ds_mm):
        strengths.append(float(self._sc_factor))
        return undo(self, ref_there, ds_mm)

    monkeypatch.setattr(B._Backtracker, "_undo_kick_at", watched)
    start, w_out, end, kicked, undone = _there_and_back(tmp_path, 6.0, mode, table=True)
    assert w_out > 1.1 * W_IN and len(kicked) == len(undone) == 12
    assert np.allclose(undone, kicked[::-1], rtol=1e-12, atol=0.0)
    assert len(strengths) == 12 and min(strengths) < 0.5 < max(strengths) <= 1.0     # (the table's way was taken)
    if mode == "rk4":
        assert (np.abs(end - start).max(axis=0) / start.std(axis=0)).max() < 1e-9


def test_the_linear_way_back_gains_too(tmp_path):
    """The linear way back is as approximate as its matrices are; the wrong kicks came on top of that.  At 40 mA its
    rms error in the angles was four times its own error without current (1.9 against 0.5 rms sizes) and is 1.3 times
    now (0.6)."""
    def rms_error(current):
        start, _w, end, _k, _u = _there_and_back(tmp_path, 6.0, "linear", current=current)
        return float(np.sqrt((((end - start) / start.std(axis=0))[:, [1, 3]] ** 2).mean()))
    own, with_current = rms_error(0.0), rms_error(CURRENT)
    assert 0.3 < own < 0.7
    assert with_current < 2.0 * own


def test_space_charge_matters_in_this_case(tmp_path):
    """The case is a test of the space-charge undo only if space charge does
    something in it: without the current the exit beam is another one."""
    lat = _line(tmp_path, 6.0)
    ends = []
    for current in (CURRENT, 0.0):
        beam = _beam(current)
        pic = make_sc_solver(SpaceChargeConfig(grid_mode="fixed")) if current else None
        Tracker(lat, beam, pic_solver=pic).run()
        ends.append(beam.particles.copy())
    assert np.abs(ends[0][:, 1] - ends[1][:, 1]).max() > 1e-2 * ends[1][:, 1].std()


def test_a_weak_map_closes_to_round_off_too(tmp_path):
    """With almost no field the energy changes by 1e-7 of itself inside the
    map.  Up to 1.28.1 that left 8e-7 of the beam size after the way back;
    undone at each kick's own energy it is round-off."""
    start, w_out, end, kicked, undone = _there_and_back(tmp_path, 1e-6, "rk4")
    assert abs(w_out - W_IN) < 1e-6
    assert max(kicked + undone) - min(kicked + undone) < 1e-6
    err = np.abs(end - start).max(axis=0) / start.std(axis=0)
    assert err.max() < 1e-11
