"""Inside a time-domain RFQ the statistics count every particle in the RF
period around the bunch.

One period of particles stands for the whole train, and the solver's forces
repeat every period: a particle that slips into the next bucket is the
neighbouring period's particle in this one.  Counted where it is, a few
such particles make up most of the rms phase (1 m into a 162.5 MHz RFQ: 59
of 74,384 particles, 22.4 deg instead of 11.7 deg; Toutatis 11.6 deg).  The
particles themselves keep their phases."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyamg")

from linac_gen.core.beam import Beam
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.diagnostics.recorder import DiagnosticRecorder, stat_particles
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.rfq_td import tracker as td

from .test_chain import _beam, _coarse_map, _lattice  # noqa: F401  (fixture)

LONG = ("sigma_phi", "emit_z", "emit_nz", "beta_z")
REST = ("sigma_x", "sigma_y", "sigma_w", "emit_nx", "emit_ny",
        "transmission")


def _cell_rows(res, lattice):
    names = list(res.element_names)
    return [names.index(e.name) for e in lattice.elements
            if type(e).__name__ == "RfqCell"]


def _bunch(n=400, centre=0.0):
    rng = np.random.default_rng(3)
    beam = Beam(ref=ReferenceParticle(species=PROTON, w_kin=1.0,
                                      frequency=162.5),
                n_particles=n, current=0.0)
    beam.particles[:] = rng.normal(0.0, 1.0, (n, 6)) * [1, 1, 1, 1, 9, 0.01]
    beam.particles[:, 4] += centre
    return beam


@pytest.mark.parametrize("centre", [0.0, 61.0, 175.0, -260.0])
def test_particles_in_other_periods_count_in_the_bunch(centre):
    whole, split = _bunch(centre=centre), _bunch(centre=centre)
    split.particles[[3, 50, 200], 4] += [360.0, -360.0, 1080.0]
    kept = split.particles.copy()
    split.stats_one_period = True
    a, b = DiagnosticRecorder(), DiagnosticRecorder()
    a.record(whole, 0.0)
    b.record(split, 0.0)
    for key in LONG + REST:
        assert getattr(b, key)[0] == pytest.approx(getattr(a, key)[0],
                                                   rel=1e-9), key
    assert b.centroid[0][4] == pytest.approx(a.centroid[0][4], abs=1e-9)
    np.testing.assert_array_equal(split.particles, kept)


@pytest.mark.parametrize("centre", [0.0, 125.0, 178.0, -100.0])
def test_the_values_do_not_depend_on_where_the_phases_are_stored(centre):
    """Before the beam is bunched it fills most of the period and its
    centre is far from the reference: stored within +-180 deg of the
    reference (``periodic_phase``), or each particle in any period, it is
    the same beam and must give the same numbers."""
    rng = np.random.default_rng(12)
    beam = _bunch(n=3000)
    dphi = np.clip(rng.normal(0.0, 75.0, 3000), -179.0, 179.0)
    beam.particles[:, 4] = centre + dphi
    beam.particles[:, 5] += 1e-4 * dphi
    beam.stats_one_period = True
    def fold(phi):
        return (phi + 180.0) % 360.0 - 180.0
    stored = [beam.particles[:, 4].copy(), fold(beam.particles[:, 4]),
              beam.particles[:, 4] + 360.0 * rng.integers(-2, 3, 3000)]
    rows = []
    for phi in stored:
        beam.particles[:, 4] = phi
        rec = DiagnosticRecorder()
        rec.record(beam, 0.0)
        rows.append(rec)
    assert rows[0].sigma_phi[0] == pytest.approx(np.std(dphi), rel=5e-3)
    for rec in rows[1:]:
        for key in LONG + REST:
            assert getattr(rec, key)[0] == pytest.approx(
                getattr(rows[0], key)[0], rel=1e-9), key
        assert fold(rec.centroid[0][4] - rows[0].centroid[0][4]) \
            == pytest.approx(0.0, abs=1e-9)


def test_a_snapshot_shows_what_the_statistics_count():
    """The Phase Space plot reads ``stat_at``: the same particles, in the
    same period, as the rms numbers of that place."""
    split, rec = _bunch(centre=61.0), DiagnosticRecorder()
    split.particles[[3, 50], 4] += [360.0, -720.0]
    split.stats_one_period = True
    rec.record(split, 5.0)
    rec.save_snapshot(split, 5.0)
    assert np.std(rec.stat_at(5.0)[:, 4]) == pytest.approx(rec.sigma_phi[0])
    np.testing.assert_array_equal(rec.alive_at(5.0), split.particles)
    assert rec.one_period_at(5.0)
    np.testing.assert_array_equal(rec.stat_at(5.0, one_period=False),
                                  split.particles)
    split.stats_one_period = False                       # behind the RFQ
    rec.save_snapshot(split, 5.0)
    np.testing.assert_array_equal(rec.stat_at(5.0), split.particles)
    assert not rec.one_period_at(5.0)


def test_the_bunch_phase_does_not_jump_where_the_run_folds_the_beam():
    """``periodic_phase`` stores the phases within +-180 deg of the
    reference.  A bunch that passes 180 deg is recorded at 183, 181, 179
    deg, as the solver tracked it (``beam.stats_phase_near``), and so is
    its snapshot; the median of the stored phases would give -177, -179,
    then 179."""
    rec, seen = DiagnosticRecorder(), []
    for s, centre in enumerate((183.0, 181.0, 179.0, 177.0)):
        tracked, stored = _bunch(centre=centre), _bunch(centre=centre)
        stored.particles[:, 4] = (tracked.particles[:, 4] + 180.0) % 360 - 180
        stored.stats_one_period = True
        stored.stats_phase_near = float(np.median(tracked.particles[:, 4]))
        rec.record(stored, float(s))
        rec.save_snapshot(stored, float(s))
        assert rec.centroid[-1][4] == pytest.approx(
            tracked.particles[:, 4].mean(), abs=1e-9)
        np.testing.assert_allclose(rec.stat_at(float(s)), tracked.particles,
                                   rtol=0.0, atol=1e-9)
        seen.append(rec.centroid[-1][4])
    assert np.abs(np.diff(seen)).max() < 3.0


def test_a_nan_in_the_beam_is_recorded_not_raised():
    beam = _bunch()
    beam.particles[7, 4] = np.nan
    beam.stats_one_period = True
    for near in (None, 0.0, np.nan):
        beam.stats_phase_near = near
        np.testing.assert_array_equal(stat_particles(beam), beam.particles)
    rec = DiagnosticRecorder()
    with np.errstate(all="ignore"):
        rec.record(beam, 0.0)
    assert np.isnan(rec.sigma_phi[0]) and np.isfinite(rec.sigma_x[0])


def test_without_the_mark_nothing_is_folded():
    beam = _bunch()
    beam.particles[3, 4] += 360.0
    assert np.ptp(stat_particles(beam)[:, 4]) > 300.0
    beam.stats_one_period = False
    np.testing.assert_array_equal(stat_particles(beam), beam.particles)


def _late(monkeypatch, periods):
    """Some particles run ``periods`` RF periods behind the others at every
    plane of the RFQ but reach its exit with them (they are lost or caught
    up in a real one)."""
    real = td.TimeDomainTracker.run

    def run(self, *a, **k):
        res = real(self, *a, **k)
        through = np.flatnonzero(np.isfinite(res.rec[-1, :, 4]))[::7]
        res.rec[:-1, through, 4] += np.float32(periods * self.T)
        return res

    monkeypatch.setattr(td.TimeDomainTracker, "run", run)


@pytest.mark.parametrize("periodic", [False, True])
def test_rows_inside_the_rfq(tmp_path, monkeypatch, periodic):
    """Neither the period in which a particle is stored nor the beam's
    ``periodic_phase`` changes what is recorded."""
    def go(periodic=periodic):
        beam, lat = _beam(n=400), _lattice(tmp_path)
        beam.periodic_phase = periodic
        res = Simulation(lat, beam, space_charge="off",
                         rfq_geometry="off").run()
        return beam, res, _cell_rows(res, lat)

    b0, r0, _rows = go()
    _b, other, _rows = go(not periodic)
    for key in LONG:
        np.testing.assert_allclose(np.asarray(getattr(other, key))[_rows],
                                   np.asarray(getattr(r0, key))[_rows],
                                   rtol=1e-9, err_msg=key)
    np.testing.assert_allclose(np.asarray(other.centroid)[_rows, 4],
                               np.asarray(r0.centroid)[_rows, 4],
                               rtol=0.0, atol=1e-6)
    _late(monkeypatch, 3)
    b1, r1, rows = go()
    for key in REST:
        np.testing.assert_allclose(getattr(r1, key), getattr(r0, key),
                                   rtol=1e-12, err_msg=key)
    for key in LONG:                 # (the added periods are single precision)
        np.testing.assert_allclose(getattr(r1, key), getattr(r0, key),
                                   rtol=1e-4, err_msg=key)
    np.testing.assert_array_equal(b1.particles, b0.particles)
    # one period: a uniform beam has 103.9 deg, a bunch less
    assert len(rows) == 8
    assert np.asarray(r1.sigma_phi)[rows].max() < 115.0


def test_the_bunch_phase_in_a_run_that_folds_the_beam(tmp_path, monkeypatch):
    """A bunch that is 204 deg from the reference in the first cell, 181 deg
    in the second and near it at the exit: recorded so with ``periodic_phase``
    too, which stores the particles within +-180 deg."""
    real = td.TimeDomainTracker.run

    def run(self, *a, **k):
        res = real(self, *a, **k)
        for p in range(res.rec.shape[0]):
            res.rec[p, :, 4] -= np.float32(32.0 / 360.0 * self.T * p)
        return res

    monkeypatch.setattr(td.TimeDomainTracker, "run", run)
    seen = []
    for periodic in (False, True):
        beam, lat = _beam(n=400), _lattice(tmp_path)
        beam.periodic_phase = periodic
        res = Simulation(lat, beam, space_charge="off",
                         rfq_geometry="off").run()
        seen.append(np.asarray(res.centroid)[_cell_rows(res, lat), 4])
    assert seen[0][0] > 190.0 and abs(seen[0][-1]) < 60.0
    np.testing.assert_allclose(seen[1], seen[0], rtol=0.0, atol=1e-6)


def test_the_bunch_phase_where_most_particles_are_left_behind(tmp_path,
                                                              monkeypatch):
    """Two particles in three are not accelerated and end four periods
    behind: left out of the statistics (:attr:`StepConfig.
    rfq_stats_accelerated`), they do not say in which period the bunch is
    either."""
    lat = _lattice(tmp_path)
    deck = tmp_path / "syn.dat"            # the same vanes, accelerating
    deck.write_text(deck.read_text().replace(" -90 ", " -30 "))
    step, (lat, _w) = lat.step_config, parse_tracewin(str(deck))
    lat.step_config = step
    real = td.TimeDomainTracker.run

    def run(self, X, *a, w_ref, **k):
        res = real(self, X, *a, w_ref=w_ref, **k)
        p = np.arange(res.rec.shape[0])[:, None]
        slow = np.arange(res.rec.shape[1]) % 3 > 0
        res.rec[:, :, 5] = 0.0             # at the reference energy
        res.rec[:, slow, 5] = (w_ref[0] - np.asarray(w_ref))[:, None]
        res.rec[:, slow, 4] += np.float32(4.0 * self.T) * p / p[-1]
        return res

    monkeypatch.setattr(td.TimeDomainTracker, "run", run)
    seen = []
    for periodic in (False, True):
        beam = _beam(n=600)
        beam.periodic_phase = periodic
        res = Simulation(lat, beam, space_charge="off",
                         rfq_geometry="off").run()
        assert res.rfq_td["n_left_out"] > 300
        seen.append(np.asarray(res.centroid)[_cell_rows(res, lat)[-1], 4])
        if not periodic:                   # where the accelerated ones are
            own = beam.particles[::3][~beam.lost[::3], 4]
            late = beam.particles[1::3][~beam.lost[1::3], 4]
            assert abs(np.median(late) - np.median(own)) > 1000.0
            assert abs(seen[0] - np.median(own)) < 180.0
    assert seen[1] == pytest.approx(seen[0], abs=1e-6)


def test_only_inside_the_rfq(tmp_path, monkeypatch):
    """Behind the RFQ the beam is tracked with the phases it has, and they
    are what is recorded (``periodic_phase`` folds the beam itself)."""
    real = td.TimeDomainTracker.run

    def run(self, *a, **k):
        res = real(self, *a, **k)
        i = np.flatnonzero(np.isfinite(res.rec[-1, :, 4]))[0]
        res.rec[-1, i, 4] += np.float32(5.0 * self.T)
        return res

    monkeypatch.setattr(td.TimeDomainTracker, "run", run)
    beam, lat = _beam(n=200), _lattice(tmp_path)
    res = Simulation(lat, beam, space_charge="off", rfq_geometry="off").run()
    names, sp = list(res.element_names), np.asarray(res.sigma_phi)
    assert sp[_cell_rows(res, lat)].max() < 115.0
    assert names[-1].startswith("DRIFT") and sp[-1] > 200.0
    assert beam.stats_one_period is False


# ── the mark ends with the RFQ ────────────────────────────────────────────
def _marked_train():
    beam = _bunch()
    beam.particles[::9, 4] += 360.0
    beam.stats_one_period = True                 # its run ended in an RFQ
    return beam


def test_a_marked_beam_in_another_run():
    from linac_gen.core.lattice import Lattice
    from linac_gen.elements.drift import Drift
    lat = Lattice()
    lat.add(Drift("d", length=10.0, aperture=1e3))
    beam = _marked_train()
    res = Simulation(lat, beam, space_charge="off").run()
    assert min(res.sigma_phi) > 100.0 and beam.stats_one_period is False


def test_a_marked_beam_tracked_backwards():
    from linac_gen.core.lattice import Lattice
    from linac_gen.elements.drift import Drift
    from linac_gen.tracking.backtrack import backtrack_distribution
    lat = Lattice()
    lat.add(Drift("d", length=10.0, aperture=1e3))
    beam = _marked_train()
    entrance = ReferenceParticle(species=PROTON, w_kin=1.0, frequency=162.5)
    res = backtrack_distribution(lat, beam, entrance)
    assert min(res.sigma_phi) > 100.0 and beam.stats_one_period is False


def test_a_run_stopped_in_the_time_loop(tmp_path, monkeypatch):
    """The beam is then still the one in front of the RFQ."""
    def stop(self, *a, **k):
        raise td.Aborted("stopped")

    monkeypatch.setattr(td.TimeDomainTracker, "run", stop)
    beam, lat = _beam(n=50), _lattice(tmp_path)
    before = beam.particles.copy()
    Simulation(lat, beam, space_charge="off", rfq_geometry="off").run()
    assert beam.stats_one_period is False
    np.testing.assert_allclose(beam.particles[:, 5], before[:, 5])


# ── what else shows such a beam ───────────────────────────────────────────
def test_the_assistants_beam_table_is_that_of_the_statistics():
    import types

    from linac_gen.assist.tools import _summarize_beam
    beam = _marked_train()
    beam.stats_excluded = np.zeros(400, bool)
    beam.stats_excluded[5] = True
    beam.particles[5, 5] = -0.5                  # left behind by the RFQ
    rec = DiagnosticRecorder()
    rec.record(beam, 5.0)
    rec.save_snapshot(beam, 5.0)
    rec.beam = beam
    ctx = types.SimpleNamespace(results=rec, results_path="", lattice_path="")
    for s_m in (None, 0.005):                    # the exit beam, a snapshot
        out = _summarize_beam(ctx, s_m)
        rows = {r["name"]: r["value"] for r in out["data"]["rows"]}
        assert float(rows["σ_φ"]) == pytest.approx(rec.sigma_phi[0], rel=1e-4)
        assert float(rows["σ_W"]) == pytest.approx(rec.sigma_w[0], rel=1e-4)
        assert rows["macroparticles"] == "400 / 400"


def test_the_results_file_says_which_snapshots_are_counted_that_way(tmp_path):
    import h5py

    from linac_gen.io.hdf5_output import save_results_hdf5
    beam, rec = _marked_train(), DiagnosticRecorder()
    for s, mark in ((5.0, True), (9.0, False)):
        beam.stats_one_period = mark
        rec.record(beam, s)
        rec.save_snapshot(beam, s)
    save_results_hdf5(rec, str(tmp_path / "r.h5"))
    with h5py.File(tmp_path / "r.h5") as f:
        inside, behind = f["particles/s_0000"], f["particles/s_0001"]
        assert bool(inside.attrs["stats_one_rf_period"])
        assert "stats_one_rf_period" not in behind.attrs
        np.testing.assert_array_equal(inside["data"][()], beam.particles)
