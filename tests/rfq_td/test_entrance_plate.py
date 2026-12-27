"""Space charge acts on a particle from the RFQ's entrance plate on.

The beam is given AT the plate, by the line in front of the RFQ or by a
particle file, with all the space charge up to there.  The solver needs all
particles at one time: it takes them back, up to 1.25 bunch spacings in front
of the plate, and flies them to the plate again.  On that way they must not
be pushed a second time; they still belong to the train the others feel."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyamg")

from linac_gen.core.config import SpaceChargeConfig
from linac_gen.core.simulation import Simulation
from linac_gen.rfq_td import tracker as td
from linac_gen.rfq_td.space_charge import PeriodicTrainSpaceCharge

from .test_chain import _beam, _coarse_map, _lattice  # noqa: F401  (fixture)
from .test_space_charge import LAM, Q_PERIOD


def _dc_beam(n=20_000, beta=0.01, seed=3):
    """One period of a continuous beam, half of it at z < 0."""
    rng = np.random.default_rng(seed)
    P = beta * LAM
    uz = np.full(n, beta / np.sqrt(1.0 - beta ** 2))
    return [rng.normal(0, 1, n), rng.normal(0, 1, n),
            rng.uniform(-0.5 * P, 0.5 * P, n), np.zeros(n), np.zeros(n), uz]


def test_only_the_particles_behind_the_plate_are_kicked():
    """Those in front of it keep their momentum to the last bit; the others
    get what the whole period, those in front included, gives them."""
    full, cut = _dc_beam(), _dc_beam()
    n = full[0].size
    alive = np.ones(n, bool)
    alive[::7] = False                           # and lost ones stay out
    PeriodicTrainSpaceCharge(Q_PERIOD / n, LAM).kick(
        *full, alive, 1.0, 3.19e-7)
    PeriodicTrainSpaceCharge(Q_PERIOD / n, LAM, z_from=0.0).kick(
        *cut, alive, 1.0, 3.19e-7)
    before = _dc_beam()
    front = before[2] < 0.0
    assert 0.45 < front.mean() < 0.55
    for new, all_, old in zip(cut[3:], full[3:], before[3:], strict=True):
        np.testing.assert_array_equal(new[front], old[front])
        np.testing.assert_array_equal(new[~front], all_[~front])
    assert (cut[3] != before[3])[~front & alive].all()
    for a, b in zip(cut[:3], before[:3], strict=True):   # positions: never
        np.testing.assert_array_equal(a, b)


def test_a_particle_on_the_plate_is_kicked_and_the_default_is_everyone():
    a, b = _dc_beam(n=2000), _dc_beam(n=2000)
    a[2][:] = np.abs(a[2])
    b[2][:] = np.abs(b[2])
    a[2][5] = b[2][5] = 0.0
    alive = np.ones(2000, bool)
    PeriodicTrainSpaceCharge(Q_PERIOD / 2000, LAM, z_from=0.0).kick(
        *a, alive, 1.0, 3.19e-7)
    PeriodicTrainSpaceCharge(Q_PERIOD / 2000, LAM).kick(
        *b, alive, 1.0, 3.19e-7)
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)
    assert a[3][5] != 0.0


def test_the_beam_enters_the_rfq_as_it_was_delivered(tmp_path, monkeypatch):
    """Through the real run: every pass of the solver with space charge, the
    search for the bunch and the run itself, brings each particle to the
    entrance plate exactly as a pass without space charge does; right behind
    the plate (2 mm) space charge has acted."""
    real = td.TimeDomainTracker.run
    passes = []

    def run(self, X, Y, Z, ux, uy, uz, t0, planes, **kw):
        if self.sc is not None:
            seen = []
            for sc in (self.sc, None):
                probe = td.TimeDomainTracker(
                    self.map, self.el, freq_mhz=1e3 * self.f_ghz,
                    mass_mev=1e-6 * self.mc2_ev, charge=self.qsign,
                    steps_per_period=self.nstep, space_charge=sc,
                    sc_every=self.sc_every, t_max_ns=self.t_max)
                seen.append(real(probe, *(a.copy() for a in
                                          (X, Y, Z, ux, uy, uz)), t0,
                                 np.array([0.0, 2.0])).rec)
            assert (Z < 0.0).all() and Z.min() < -10.0
            passes.append((np.size(planes), *seen))
        return real(self, X, Y, Z, ux, uy, uz, t0, planes, **kw)

    monkeypatch.setattr(td.TimeDomainTracker, "run", run)
    res = Simulation(_lattice(tmp_path), _beam(n=400, current=20.0),
                     space_charge=SpaceChargeConfig(nx=32, ny=32, nz=32),
                     rfq_geometry="off").run()
    assert res.rfq_td["sc_solves"] > 0
    assert len(passes) in (2, 3)                 # one or two searches, the run
    assert passes[0][0] == 1 and passes[-1][0] > 1
    for _planes, with_sc, without in passes:
        assert np.isfinite(without[0]).all()
        np.testing.assert_array_equal(with_sc[0], without[0])
        inside = np.isfinite(with_sc[1]) & np.isfinite(without[1])
        assert np.abs(with_sc[1] - without[1])[inside].max() > 1e-4


def test_the_size_at_the_plate_does_not_depend_on_the_current(tmp_path,
                                                              monkeypatch):
    """The second push made the beam enter the RFQ larger, in proportion to
    the current: 0.3 to 0.8 % at 5 mA in a 162.5 MHz RFQ, 3 to 4 % at
    25 mA."""
    real = td.TimeDomainTracker.run
    sizes = {}

    def run(self, X, Y, Z, ux, uy, uz, t0, planes, **kw):
        if self.sc is not None and np.size(planes) > 1:
            rec = real(self, *(a.copy() for a in (X, Y, Z, ux, uy, uz)), t0,
                       np.array([0.0])).rec[0]
            sizes[current] = rec[:, 0].std(), rec[:, 2].std()
        return real(self, X, Y, Z, ux, uy, uz, t0, planes, **kw)

    monkeypatch.setattr(td.TimeDomainTracker, "run", run)
    given = {}
    for current in (1.0, 100.0):
        b = _beam(n=400, current=current)
        given[current] = b.particles[:, 0].std(), b.particles[:, 2].std()
        Simulation(_lattice(tmp_path), b,
                   space_charge=SpaceChargeConfig(nx=32, ny=32, nz=32),
                   rfq_geometry="off").run()
    # the drift in front of the RFQ is 1 um long; what is left is the RF
    # field that leaks through the hole of the plate
    for current in (1.0, 100.0):
        np.testing.assert_allclose(sizes[current], given[current], rtol=2e-3)
