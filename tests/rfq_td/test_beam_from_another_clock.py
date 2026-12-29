"""A continuous beam created at another frequency than the RFQ's, with a FREQ
card on the way: the RFQ makes one bunch in each period of ITS clock, so the
macroparticles carry I/f_RFQ, whatever the beam was created at.  Until 1.26.4
they carried I/f_created: twice the charge for a 162.5 MHz beam in a 325 MHz
RFQ.  Here the small 162.5 MHz RFQ of ``test_chain`` and a beam created at
double and at half its frequency."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("pyamg")

from linac_gen.core.config import BeamConfig, SpaceChargeConfig
from linac_gen.core.simulation import Simulation
from linac_gen.distributions.factory import create_beam
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.lattice_commands import Freq
from linac_gen.elements.rf_gap import RFGap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel
from linac_gen.pic.macrocharge import macro_charge_for
from tests.rfq_td import test_chain
from tests.rfq_td.test_chain import _coarse_map, _lattice  # noqa: F401  (the fixture too)

F_RFQ, CURRENT, N = 162.5, 5.0, 800


@pytest.fixture(autouse=True)
def _gentle_rfq(monkeypatch):
    """10 kV instead of 50 kV between the vanes: nearly all of the beam gets through."""
    monkeypatch.setattr(test_chain, "V", 10_000.0)


def _dc_beam(f, rate=0.0, species="proton"):
    """The same particles whatever ``f``: one period of ``f``."""
    cfg = BeamConfig(species=species, energy=0.050, frequency=f, current=CURRENT, n_particles=N,
                     distribution="gaussian", cutoff=3.0, emit_nx=0.02, alpha_x=0.0, beta_x=0.05, emit_ny=0.02,
                     alpha_y=0.0, beta_y=0.05, emit_z=0.0, alpha_z=0.0, beta_z=1.0, continuous=True,
                     dc_energy_spread_keV=0.0, bunch_frequency_MHz=rate)
    return create_beam(cfg, seed=7)


def _lens(f):
    z, x, flat = np.linspace(0.0, 20.0, 21), np.linspace(-10.0, 10.0, 3), np.zeros((3, 3, 21))
    fd = FieldMapData(z=z, frequency=f)
    fd.channels[Channel.STAT_E] = FieldChannel(geometry=7, x=x, y=x, z=z, Fx=flat, Fy=flat.copy(),
                                               Fz=np.full((3, 3, 21), 1e-9))
    return FieldMap3D(name="LENS", length=20.0, field_data=fd, scale=1.0, phase=0.0, frequency=f, aperture=30.0,
                      n_steps=20)


def _track(tmp_path, front, b, solver, behind=()):
    lat = _lattice(tmp_path, solver=solver)
    lat.elements[:0] = front
    lat.elements += behind
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = Simulation(lat, b, space_charge=SpaceChargeConfig(nx=16, ny=16, nz=16, grid_mode="adaptive"),
                         rfq_geometry="off").run()
    return res


def _charge(b):
    """Of all launched particles, in units of I/f_RFQ, one bunch of the RFQ's."""
    return macro_charge_for(b) * b.n_particles / (CURRENT * 1e-3 / (F_RFQ * 1e6))


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["time_domain", "cells"])
def test_the_rfq_gets_the_charge_of_its_own_period(tmp_path, solver):
    want = _dc_beam(F_RFQ)
    _track(tmp_path, [], want, solver)
    assert want.n_alive > N // 2 and _charge(want) == pytest.approx(1.0, rel=1e-12)
    for f in (2 * F_RFQ, F_RFQ / 2):
        got = _dc_beam(f)
        _track(tmp_path, [Freq("CARD", F_RFQ)], got, solver)
        assert _charge(got) == pytest.approx(1.0, rel=1e-12) and got.bunch_frequency == F_RFQ
        np.testing.assert_array_equal(got.lost, want.lost)
        np.testing.assert_allclose(got.particles[got.alive_mask], want.particles[want.alive_mask], rtol=1e-6, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["time_domain", "cells"])
def test_with_an_electrostatic_lens_in_front(tmp_path, solver):
    """The card in front of the lens or behind it: no RF has bunched the beam
    yet, it is one of the RFQ's periods either way.  (With the card behind,
    the lens and what follows it see another period: 1-2 % of the size.)"""
    want = _dc_beam(F_RFQ)
    _track(tmp_path, [_lens(F_RFQ)], want, solver)
    for f in (2 * F_RFQ, F_RFQ / 2):
        for front in ([Freq("CARD", F_RFQ), _lens(F_RFQ)], [_lens(f), Freq("CARD", F_RFQ)]):
            got = _dc_beam(f)
            _track(tmp_path, front, got, solver)
            assert _charge(got) == pytest.approx(1.0, rel=1e-12) and not got.unbunched
            assert got.n_alive == want.n_alive == N
            for c in range(4):
                assert got.particles[got.alive_mask, c].std() == pytest.approx(
                    want.particles[want.alive_mask, c].std(), rel=0.02), (f, c)


@pytest.mark.slow
def test_the_space_charge_kick_sees_that_charge(tmp_path, monkeypatch):
    """The number the solver itself is given.  A rate that was stated
    (``BeamConfig.bunch_frequency_MHz``) still wins, the beam's own too."""
    from linac_gen.rfq_td import space_charge
    seen, real = [], space_charge.PeriodicTrainSpaceCharge.__init__

    def init(self, q, *a, **k):
        seen.append(q)
        real(self, q, *a, **k)
    monkeypatch.setattr(space_charge.PeriodicTrainSpaceCharge, "__init__", init)
    for rate, f_charge in ((0.0, F_RFQ), (F_RFQ, F_RFQ), (2 * F_RFQ, 2 * F_RFQ), (F_RFQ / 4, F_RFQ / 4)):
        seen.clear()
        b = _dc_beam(2 * F_RFQ, rate=rate)
        _track(tmp_path, [Freq("CARD", F_RFQ)], b, "time_domain")
        charge = np.array(seen) * N / (CURRENT * 1e-3 / (f_charge * 1e6))
        assert len(seen) and charge == pytest.approx(np.ones(len(seen)), rel=1e-12)


@pytest.mark.slow
def test_rf_at_half_the_frequency_behind_the_rfq(tmp_path):
    """The RFQ's bunches meet it at two phases; the RFQ is no harmonic buncher
    in front of it all the same: it gets one bunch of its own."""
    want, got = _dc_beam(F_RFQ), _dc_beam(F_RFQ / 2)
    for b, front in ((want, []), (got, [Freq("CARD", F_RFQ)])):
        _track(tmp_path, front, b, "time_domain", [RFGap("GAP", voltage=1e-4, phase=-90.0, frequency=F_RFQ / 2, ttf=1.0, aperture=30.0)])
    assert _charge(got) == _charge(want) == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_array_equal(got.lost, want.lost)
    np.testing.assert_allclose(got.particles[got.alive_mask], want.particles[want.alive_mask], rtol=1e-6, atol=1e-6)


@pytest.mark.slow
def test_h_minus(tmp_path):
    want, got = _dc_beam(F_RFQ, species="H-"), _dc_beam(2 * F_RFQ, species="H-")
    _track(tmp_path, [], want, "time_domain")
    _track(tmp_path, [Freq("CARD", F_RFQ)], got, "time_domain")
    np.testing.assert_array_equal(got.lost, want.lost)
    np.testing.assert_allclose(got.particles[got.alive_mask], want.particles[want.alive_mask], rtol=1e-6, atol=1e-6)
