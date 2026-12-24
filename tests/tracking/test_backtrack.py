# tests/tracking/test_backtrack.py
"""Backward tracking: replay table, round-trips, recorder shape, guards.

Round-trip pattern: forward-track a beam (no SC, no apertures), snapshot
the input, backtrack the exit distribution, compare.  Everything in this
file is exact algebra (thin kicks + matrix inverses), so tolerances are
tight (rtol=1e-8) — field maps and SC have their own test modules.
"""
import warnings

import numpy as np
import pytest

from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.beam import Beam
from linac_gen.core.lattice import Lattice
from linac_gen.elements.drift import Drift
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.elements.rf_gap import RFGap
from linac_gen.elements.steerer import Steerer
from linac_gen.elements.foil import Foil
from linac_gen.tracking.tracker import Tracker
from linac_gen.tracking.backtrack import (
    BacktrackWarning, backtrack_distribution, build_replay_table,
)

W_KIN = 3.0        # MeV
FREQ = 352.21      # MHz


def _make_ref():
    return ReferenceParticle(species=PROTON, w_kin=W_KIN, frequency=FREQ)


def _make_beam(n=200, seed=42, current=0.0):
    beam = Beam(ref=_make_ref(), n_particles=n, current=current)
    beam.continuous = False
    rng = np.random.default_rng(seed)
    beam.particles[:, 0] = rng.normal(0, 1.0, n)   # x mm
    beam.particles[:, 1] = rng.normal(0, 0.5, n)   # x' mrad
    beam.particles[:, 2] = rng.normal(0, 1.0, n)   # y mm
    beam.particles[:, 3] = rng.normal(0, 0.5, n)   # y' mrad
    beam.particles[:, 4] = rng.normal(0, 5.0, n)   # dphi deg
    beam.particles[:, 5] = rng.normal(0, 0.005, n)  # dW MeV
    return beam


def _fodo(aperture=0.0):
    lat = Lattice()
    lat.add(Quadrupole("QF", 50.0, gradient=5.0, aperture=aperture, n_steps=5))
    lat.add(Drift("D1", 200.0, aperture=aperture))
    lat.add(Quadrupole("QD", 50.0, gradient=-5.0, aperture=aperture,
                       n_steps=5))
    lat.add(Drift("D2", 200.0, aperture=aperture))
    return lat


def _fodo_rfgap(freq=FREQ):
    lat = _fodo()
    lat.add(RFGap("GAP", voltage=0.4, phase=-30.0, frequency=freq, ttf=0.85))
    lat.add(Drift("D3", 150.0))
    lat.add(Steerer("ST", bx_l=1e-4, by_l=-2e-4))
    lat.add(Drift("D4", 150.0))
    return lat


def _forward(lat, beam, **kw):
    return Tracker(lat, beam, **kw).run()


def _roundtrip(lat, *, start=0, end=None, seed=42):
    """Forward-track, snapshot input, backtrack exit; return the pieces."""
    beam = _make_beam(seed=seed)
    p_in = beam.particles.copy()
    _forward(lat, beam)
    rec = backtrack_distribution(lat, beam, _make_ref(), start=start, end=end)
    return p_in, beam, rec


# ---------------------------------------------------------------------------
# Replay table
# ---------------------------------------------------------------------------

def test_replay_table_matches_forward_run():
    lat = _fodo_rfgap()
    table = build_replay_table(lat, _make_ref(), end=len(lat.elements) - 1)
    assert len(table) == len(lat.elements) + 1
    # Boundaries: monotone s, entrance state exact.
    assert table[0].s == 0.0
    assert table[0].w_kin == W_KIN
    s_vals = [b.s for b in table]
    assert all(b >= a for a, b in zip(s_vals, s_vals[1:]))
    # Forward MP run must land exactly on the table's exit state.
    beam = _make_beam()
    _forward(lat, beam)
    assert beam.ref.w_kin == pytest.approx(table[-1].w_kin, rel=1e-12)
    assert beam.ref.s == pytest.approx(table[-1].s, rel=1e-12)
    # RFGap accelerated the reference:
    assert table[-1].w_kin > W_KIN


def test_replay_table_rf_seen_flag():
    lat = _fodo_rfgap()
    table = build_replay_table(lat, _make_ref(), end=len(lat.elements) - 1)
    names = [type(e).__name__ for e in lat.elements]
    i_gap = names.index("RFGap")
    assert table[i_gap].rf_seen is False       # entrance of the gap
    assert table[i_gap + 1].rf_seen is True    # exit of the gap
    assert table[-1].rf_seen is True


# ---------------------------------------------------------------------------
# Round trips (exact algebra)
# ---------------------------------------------------------------------------

def test_fodo_roundtrip_exact():
    p_in, beam, _ = _roundtrip(_fodo())
    np.testing.assert_allclose(beam.particles, p_in, rtol=1e-8, atol=1e-11)
    assert beam.ref.s == pytest.approx(0.0, abs=1e-12)
    assert beam.ref.w_kin == pytest.approx(W_KIN, rel=1e-12)


def test_fodo_rfgap_roundtrip_exact():
    """Damping, defocus, energy kick and steerer all undone exactly."""
    p_in, beam, _ = _roundtrip(_fodo_rfgap())
    np.testing.assert_allclose(beam.particles, p_in, rtol=1e-8, atol=1e-11)
    assert beam.ref.w_kin == pytest.approx(W_KIN, rel=1e-12)


def test_rfgap_freq_jump_roundtrip():
    """The gap doubles the RF frequency: forward rescales dphi by
    f_new/f_old; the inverse must rescale back exactly."""
    p_in, beam, _ = _roundtrip(_fodo_rfgap(freq=2 * FREQ))
    np.testing.assert_allclose(beam.particles, p_in, rtol=1e-8, atol=1e-11)
    assert beam.ref.frequency == pytest.approx(FREQ)


def test_subrange_backtrack_matches_forward_snapshot():
    """Backtracking [2, 4] must land on the forward state at the
    entrance of element 2."""
    lat = _fodo_rfgap()
    start, end = 2, 4
    beam = _make_beam()
    # Forward with a snapshot at the entrance of `start`:
    snap = None
    tracker = Tracker(lat, beam)
    for i, element in enumerate(lat.elements):
        if i == start:
            snap = beam.particles.copy()
        tracker._track_element(element)
        if i == end:
            break
    assert snap is not None
    backtrack_distribution(lat, beam, _make_ref(), start=start, end=end)
    np.testing.assert_allclose(beam.particles, snap, rtol=1e-8, atol=1e-11)


def test_misaligned_quad_roundtrip():
    lat = Lattice()
    lat.add(Quadrupole("QF", 50.0, gradient=5.0, n_steps=5,
                       dx=1.5, dy=-0.7, tilt_deg=3.0))
    lat.add(Drift("D1", 200.0))
    p_in, beam, _ = _roundtrip(lat)
    np.testing.assert_allclose(beam.particles, p_in, rtol=1e-8, atol=1e-11)


# ---------------------------------------------------------------------------
# Recorder shape
# ---------------------------------------------------------------------------

def test_recorder_reversed_monotone_s():
    lat = _fodo_rfgap()
    _, _, rec = _roundtrip(lat)
    assert rec.direction == "backward"
    assert rec.backtrack_range == (0, len(lat.elements) - 1)
    assert len(rec.s) == len(lat.elements) + 1
    assert all(b >= a for a, b in zip(rec.s, rec.s[1:]))
    # Index 0 = reconstructed entrance, last = the supplied exit beam.
    assert rec.s[0] == pytest.approx(0.0, abs=1e-12)
    assert rec.element_names[-1] == "INPUT"
    # Per-step series lengths all match after the in-place reversal.
    assert len(rec.sigma_x) == len(rec.s)
    assert len(rec.ref_w_kin) == len(rec.s)
    assert rec.ref_w_kin[-1] > rec.ref_w_kin[0]   # gap gain visible


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

def test_invalid_range_raises():
    lat = _fodo()
    beam = _make_beam()
    with pytest.raises(ValueError, match="invalid backtrack range"):
        backtrack_distribution(lat, beam, _make_ref(), start=3, end=1)
    with pytest.raises(ValueError, match="invalid backtrack range"):
        backtrack_distribution(lat, beam, _make_ref(), start=0, end=99)


def test_energy_mismatch_warns_then_refuses():
    lat = _fodo()
    beam = _make_beam()
    _forward(lat, beam)
    beam.ref.w_kin *= 1.01          # 1 % off design: warn + re-center
    with pytest.warns(BacktrackWarning, match="re-centring"):
        backtrack_distribution(lat, beam, _make_ref())

    beam2 = _make_beam()
    _forward(lat, beam2)
    beam2.ref.w_kin *= 1.10         # 10 % off design: refuse
    with pytest.raises(ValueError, match="energy_hard_limit"):
        backtrack_distribution(lat, beam2, _make_ref())


def test_energy_recentring_shifts_dw():
    lat = _fodo()
    beam = _make_beam()
    _forward(lat, beam)
    dw_before = beam.particles[:, 5].copy()
    offset = W_KIN * 0.005
    beam.ref.w_kin += offset
    with pytest.warns(BacktrackWarning):
        rec = backtrack_distribution(lat, beam, _make_ref(),
                                     start=3, end=3)   # single drift
    # The dW re-centring happened before the walk:
    assert rec.direction == "backward"
    # A drift leaves dW untouched, so the shift is visible at the end.
    np.testing.assert_allclose(beam.particles[:, 5], dw_before + offset,
                               rtol=1e-10)


def test_dc_flagged_beam_downstream_of_gap_refused():
    """A beam still flagged continuous downstream of a bunching element
    is inconsistent input (a forward run would have bunched it)."""
    lat = _fodo_rfgap()
    beam = _make_beam()
    _forward(lat, beam)
    beam.continuous = True            # forge the inconsistency
    with pytest.raises(ValueError, match="flagged continuous"):
        backtrack_distribution(lat, beam, _make_ref())


def test_dc_upstream_opt_in_flips_flag():
    """allow_dc_crossing asserts the forward beam was DC upstream of
    the first buncher: the walk flips beam.continuous there, mirroring
    the forward tracker's flip.  The kick algebra is unchanged (no SC
    here), so the round trip stays exact."""
    lat = _fodo_rfgap()
    beam = _make_beam()
    p_in = beam.particles.copy()
    _forward(lat, beam)
    with pytest.warns(BacktrackWarning, match="DC↔bunched"):
        backtrack_distribution(lat, beam, _make_ref(),
                               allow_dc_crossing=True)
    assert beam.continuous is True    # DC upstream of the gap
    np.testing.assert_allclose(beam.particles, p_in, rtol=1e-8, atol=1e-11)


def test_bunched_beam_crosses_gap_without_opt_in():
    """The default walk treats the beam as bunched everywhere — a range
    containing RF elements needs no flag (the forward tracker only flips
    `continuous` for DC beams, so there is no transition to undo)."""
    lat = _fodo_rfgap()
    beam = _make_beam()
    _forward(lat, beam)
    backtrack_distribution(lat, beam, _make_ref())
    assert beam.continuous is False


def test_aperture_losses_warn_survivors_only():
    lat = _fodo(aperture=2.0)       # tight: guaranteed losses
    beam = _make_beam()
    _forward(lat, beam)
    assert beam.n_alive < beam.n_particles
    with pytest.warns(BacktrackWarning, match="surviving particles only"):
        backtrack_distribution(lat, beam, _make_ref())
    # No resurrection, no further cuts:
    assert beam.n_alive < beam.n_particles


def test_foil_refused_with_clear_message():
    lat = _fodo()
    lat.add(Foil("F1", thickness_ug_cm2=100.0, seed=7))
    lat.add(Drift("D3", 100.0))
    beam = _make_beam()
    _forward(lat, beam)
    with pytest.raises(NotImplementedError, match="Foil has no inverse_kick"):
        backtrack_distribution(lat, beam, _make_ref())


# ---------------------------------------------------------------------------
# StepConfig.drift_single_push: forward and backward walk a drift the same way
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("single_push", [True, False])
def test_fodo_roundtrip_both_step_modes(single_push):
    from linac_gen.core.step_config import StepConfig
    lat = _fodo()
    lat.step_config = StepConfig(drift_single_push=single_push)
    p_in, beam, _ = _roundtrip(lat)
    np.testing.assert_allclose(beam.particles, p_in, rtol=1e-8, atol=1e-11)
    assert beam.ref.s == pytest.approx(0.0, abs=1e-12)


def test_drift_cadence_mirrors_forward(monkeypatch):
    """Per 200 mm drift at 100/50: one forward push and one inverse map with the
    option on; the historical 20 half-pushes, 20 inverse maps and 10 negated
    kicks with it off; record_substeps keeps the sub-steps on both sides."""
    from unittest.mock import patch
    from linac_gen.tracking import backtrack as bt
    from linac_gen.core.step_config import StepConfig

    from linac_gen.core import momentum

    def counts(single_push, record_substeps=False, per_particle=False):
        with momentum.setting(per_particle):
            return _counts(single_push, record_substeps, per_particle)

    def _counts(single_push, record_substeps, per_particle):
        lat = Lattice()
        lat.step_config = StepConfig(drift_single_push=single_push)
        lat.add(Drift("D1", 200.0))
        beam = _make_beam()
        fwd = {"n": 0}
        orig = Drift.track

        def spy_track(self, b, ds=None):
            fwd["n"] += 1
            return orig(self, b, ds=ds)

        with patch.object(Drift, "track", spy_track):
            Tracker(lat, beam, record_substeps=record_substeps).run()
        bwd = {"mat": 0, "kick": 0}
        # one inverse map per forward push: the matrix, or with each particle's own momentum the element's
        # exact undo (_undo_drift), counted where it is made
        name = "_undo_drift" if per_particle else "_apply_matrix"
        orig_m, orig_k = getattr(bt._Backtracker, name), bt._Backtracker._apply_sc_kick_negated

        def spy_m(self, *a):
            bwd["mat"] += 1
            return orig_m(self, *a)

        def spy_k(self, ds_mm):
            bwd["kick"] += 1
            return orig_k(self, ds_mm)

        with patch.object(bt._Backtracker, name, spy_m), \
                patch.object(bt._Backtracker, "_apply_sc_kick_negated", spy_k):
            backtrack_distribution(lat, beam, _make_ref(), record_substeps=record_substeps)
        return fwd["n"], bwd["mat"], bwd["kick"]

    for per_particle in (False, True):
        assert counts(True, per_particle=per_particle) == (1, 1, 0)
        assert counts(False, per_particle=per_particle) == (20, 20, 10)
        assert counts(True, record_substeps=True, per_particle=per_particle) == (20, 20, 10)


# ---------------------------------------------------------------------------
# A cavity that switches the clock itself
# ---------------------------------------------------------------------------
def _ncells_line(p_flag, with_card, eot=1.0e6):
    """An NCELLS at 325 MHz behind a drift, for a beam on 162.5 MHz, alone or behind a FREQ card."""
    from linac_gen.elements.lattice_commands import Freq
    from linac_gen.elements.ncells import NCells
    lat = Lattice()
    lat.add(Drift("D0", 100.0))
    if with_card:
        lat.add(Freq("F", 325.0))
    lat.add(NCells("NC", mode=1, n_cells=4, beta_g=0.2, eot_v_per_m=eot, theta_s_deg=-30.0,
                   aperture_mm=15.0, p_flag=p_flag, frequency_mhz=325.0))
    lat.add(Drift("D1", 100.0))
    return lat


def _ncells_roundtrip(lat, spread_mm=0.5):
    ref = ReferenceParticle(species=PROTON, w_kin=20.0, frequency=162.5)
    beam = Beam(ref=ref.copy(), n_particles=200, current=0.0)
    beam.continuous = False
    rng = np.random.default_rng(3)
    beam.particles[:] = rng.normal(size=(200, 6)) * [spread_mm, 0.5, spread_mm, 0.5, 2.0, 1e-4]
    p_in = beam.particles.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _forward(lat, beam)
        backtrack_distribution(lat, beam, ref.copy())
    return p_in, beam


@pytest.mark.parametrize("p_flag", [1, 2])
@pytest.mark.parametrize("spread_mm", [0.5, 12.0], ids=["all through", "half lost in the cavity"])
def test_backtrack_undoes_a_cavity_clock_jump(p_flag, spread_mm):
    """Backtracked, a cavity that switched the clock itself ends where the same cavity behind a FREQ card ends,
    lost particles included: the scale is undone on the surviving ones, as it was applied to them."""
    _, own = _ncells_roundtrip(_ncells_line(p_flag, with_card=False), spread_mm)
    _, card = _ncells_roundtrip(_ncells_line(p_flag, with_card=True), spread_mm)
    if spread_mm > 1.0:
        assert 20 < int((~own.alive_mask).sum()) < 180
    np.testing.assert_allclose(own.particles, card.particles, rtol=1e-12, atol=1e-12)


def test_backtrack_of_a_fieldless_cavity_on_another_clock_closes():
    """With no field the cavity is a drift and a change of degrees: forward then back is the identity."""
    p_in, beam = _ncells_roundtrip(_ncells_line(2, with_card=False, eot=0.0))
    np.testing.assert_allclose(beam.particles, p_in, rtol=0.0, atol=1e-12)
