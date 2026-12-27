"""A continuous beam starts in the RFQ as ONE of its bunches.

One RF period of a continuous beam stands for all of them, and where that
period is cut is a matter of bookkeeping: a particle taken one period later
is the neighbouring period's particle.  The space charge folds every
particle onto one period at the same time, so the choice shows as soon as
the period holds pieces of two bunches: the later piece is one period
behind in its transverse oscillation.  The solver therefore cuts the beam
where the RFQ cuts it."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyamg")

from linac_gen.core.config import SpaceChargeConfig
from linac_gen.core.simulation import Simulation
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.rfq_td import tracker as td
from linac_gen.rfq_td.chain import RfqTdDriver

from .test_chain import _beam, _coarse_map, _lattice  # noqa: F401  (fixture)

SC = dict(nx=32, ny=32, nz=32)


def _parse(deck, step_config):
    lat, _ = parse_tracewin(str(deck))
    lat.step_config = step_config
    return lat


def _run(tmp_path, shift=None, n=500, current=20.0, sc=True, order=None,
         species="proton"):
    """The small RFQ with a continuous beam; ``shift``: whole RF periods
    added to each particle's arrival phase (another choice of period for
    the same beam); ``order``: the particles in another order."""
    b = _beam(n=n, current=current, species=species)
    if order is not None:
        b.particles[:] = b.particles[order]
    if shift is not None:
        b.particles[:, 4] += 360.0 * shift(b.particles[:, 4])
    res = Simulation(_lattice(tmp_path), b,
                     space_charge=SpaceChargeConfig(**SC) if sc else "off",
                     rfq_geometry="off").run()
    return b, res


@pytest.mark.parametrize("shift", [
    lambda phi: np.where(phi < -80.0, 1, 0),            # another window
    lambda phi: np.where(phi > 60.0, -1, 0),
    lambda phi: np.arange(phi.size) % 3 - 1,            # any mixture
], ids=["window +100 deg", "window -120 deg", "mixed periods"])
def test_with_space_charge_the_choice_of_period_does_not_matter(tmp_path,
                                                                shift):
    """The same continuous beam, written down as another period of it: the
    same particles must be lost at the same places, and the same ones leave
    the RFQ (to rounding)."""
    a, ra = _run(tmp_path)
    b, rb = _run(tmp_path, shift)
    assert ra.rfq_td["sc_solves"] > 0
    np.testing.assert_array_equal(a.lost, b.lost)
    assert 10 < a.alive_mask.sum() < 490
    # x, x', y, y', energy: at the exit, or where a particle was lost
    np.testing.assert_allclose(b.particles[:, [0, 1, 2, 3, 5]],
                               a.particles[:, [0, 1, 2, 3, 5]],
                               rtol=0.0, atol=2e-5)
    np.testing.assert_allclose(np.sort(rb.loss_table["s"]),
                               np.sort(ra.loss_table["s"]), atol=1e-4)
    # the phases too, whole periods included: a particle left behind lags
    # by the same number of periods
    ok = a.alive_mask
    np.testing.assert_allclose(b.particles[ok, 4], a.particles[ok, 4],
                               rtol=0.0, atol=0.05)
    assert rb.rfq_td["bucket_shifted"] == ra.rfq_td["bucket_shifted"]


def _spy(monkeypatch):
    """Record every call of the time loop: number of particles, arrival
    phases at the entrance plate (deg), space charge on or off, the beam's
    charge."""
    calls = []
    real = td.TimeDomainTracker.run

    def run(self, X, Y, Z, ux, uy, uz, t0, planes, **kw):
        g = np.sqrt(1.0 + ux ** 2 + uy ** 2 + uz ** 2)
        t = t0 - Z / (299.792458 * uz / g)
        calls.append(dict(n=X.size, phi=360.0 * self.f_ghz * t,
                          sc=self.sc is not None, planes=np.size(planes),
                          charge=self.sc.qm * X.size if self.sc else 0.0))
        return real(self, X, Y, Z, ux, uy, uz, t0, planes, **kw)

    monkeypatch.setattr(td.TimeDomainTracker, "run", run)
    return calls


def test_the_tracked_beam_is_exactly_one_period(tmp_path, monkeypatch):
    """Arrival phases spread over several periods (a real LEBT delivers
    600 deg and more) enter the run within one."""
    calls = _spy(monkeypatch)
    _b, res = _run(tmp_path, lambda phi: np.arange(phi.size) % 3 - 1)
    main = calls[-1]
    assert main["n"] == 500 and main["sc"]
    start = res.rfq_td["period_start_deg"]
    assert main["phi"].min() >= start - 1e-6
    assert main["phi"].max() < start + 360.0 + 1e-6
    assert np.ptp(main["phi"]) > 340.0


def test_without_space_charge_nothing_is_changed(tmp_path, monkeypatch):
    """Every particle is on its own then: no search for the period, the
    arrival phases as given, whatever period they belong to."""
    calls = _spy(monkeypatch)
    seen = {}

    def shift(phi):
        k = np.arange(phi.size) % 3 - 1
        seen["phi"] = phi + 360.0 * k
        return k

    _b, res = _run(tmp_path, shift, sc=False)
    assert len(calls) == 1 and not calls[0]["sc"]
    np.testing.assert_allclose(calls[0]["phi"], seen["phi"], rtol=0.0,
                               atol=2e-4)
    assert res.rfq_td["period_start_deg"] is None


def test_the_search_tracks_a_sample_only(tmp_path, monkeypatch):
    from linac_gen.rfq_td import chain
    monkeypatch.setattr(chain, "START_SAMPLE", 60)
    calls = _spy(monkeypatch)
    _run(tmp_path, n=400)
    *search, main = calls
    assert len(search) in (2, 3) and main["n"] == 400 and main["sc"]
    assert [c["n"] for c in search] == [60] * len(search)
    assert [c["sc"] for c in search] == [False, True, True][:len(search)]
    assert {c["planes"] for c in search} == {1}
    # the sample carries the whole beam's charge
    assert search[1]["charge"] == pytest.approx(main["charge"], rel=1e-9)


@pytest.mark.parametrize("found, steps", [
    ([40.0, 55.0], 2),                    # space charge moved it little
    ([350.0, 5.0], 2),                    # ... across 360 deg
    ([24.0, 66.0, 72.0], 3),              # far: once more, from there
    ([5.0, 330.0, 200.0], 3),             # and never more than three steps
])
def test_a_start_that_space_charge_moves_far_is_searched_again(
        tmp_path, monkeypatch, found, steps):
    """An RFQ below its nominal voltage, or a current far above the design
    one: the second step, whose particles still started from the first
    step's start, does not have the right space charge."""
    calls = _spy(monkeypatch)
    answers = iter(found)
    monkeypatch.setattr(RfqTdDriver, "_period_start",
                        staticmethod(lambda phi, d: next(answers)))
    _b, res = _run(tmp_path, n=100)
    *search, main = calls
    assert len(search) == steps and next(answers, None) is None
    # each step, and the run, takes the period from the last start on
    for c, start in zip(calls, [0.0, *found], strict=True):
        assert start - 1e-6 <= c["phi"].min()
        assert c["phi"].max() < start + 360.0 + 1e-6
    assert res.rfq_td["period_start_deg"] == found[-1]


def test_only_accelerated_particles_decide_where_the_period_starts(
        tmp_path, monkeypatch):
    """A particle that leaves the RFQ far below the reference energy was not
    captured, whatever its phase; an RFQ below its nominal voltage lets many
    of them through."""
    lat = _lattice(tmp_path)
    deck = tmp_path / "syn.dat"            # the same vanes, accelerating
    deck.write_text(deck.read_text().replace(" -90 ", " -30 "))
    lat = _parse(deck, lat.step_config)
    slow_ones = {}
    real_run, real_start = td.TimeDomainTracker.run, RfqTdDriver._period_start

    def run(self, X, *a, **k):
        res = real_run(self, X, *a, **k)
        if res.rec.shape[0] == 1:          # a step of the search
            out = np.flatnonzero(np.isfinite(res.rec[0, :, 4]))
            res.rec[0, out[::3], 5] = 0.050            # not accelerated
            res.rec[0, np.setdiff1d(out, out[::3]), 5] = 0.070
            slow_ones[len(slow_ones)] = out[::3]
        return res

    def start(phi, d):
        i = len(seen)
        seen.append(np.isfinite(d).sum())
        assert not np.isfinite(d[slow_ones[i]]).any()
        return real_start(phi, d)

    seen = []
    monkeypatch.setattr(td.TimeDomainTracker, "run", run)
    monkeypatch.setattr(RfqTdDriver, "_period_start", staticmethod(start))
    res = Simulation(lat, _beam(n=600, current=5.0),
                     space_charge=SpaceChargeConfig(**SC),
                     rfq_geometry="off").run()
    assert res.ref_w_kin[-1] > 0.055 and len(seen) >= 2 and min(seen) >= 10


def test_the_order_of_the_particles_does_not_matter(tmp_path, monkeypatch):
    """The sample is taken evenly over the arrival phases, not over the
    order in which the beam (a file, a LEBT run) lists its particles."""
    from linac_gen.rfq_td import chain
    monkeypatch.setattr(chain, "START_SAMPLE", 150)
    order = np.random.default_rng(4).permutation(500)
    a, ra = _run(tmp_path)
    b, rb = _run(tmp_path, order=order)
    assert rb.rfq_td["period_start_deg"] == ra.rfq_td["period_start_deg"]
    np.testing.assert_array_equal(b.lost, a.lost[order])


@pytest.mark.parametrize("species, near", [("proton", 345.0), ("H-", 169.0)])
def test_the_start_found_is_the_one_that_keeps_the_bunch_whole(
        tmp_path, monkeypatch, species, near):
    """In the small RFQ: at the start that is found fewer particles leave
    in a neighbouring bunch than at any start 60 deg or more away from it
    (half a period away the beam is cut through its middle).  The other
    charge is captured half a period later."""
    def away(by):
        with monkeypatch.context() as m:
            if by:
                m.setattr(RfqTdDriver, "_bunch_start",
                          lambda self, *a, **k: (found + by) % 360.0)
            _b, res = _run(tmp_path, n=1000, current=5.0, species=species)
        info = res.rfq_td
        return info["period_start_deg"], info["bucket_shifted"]

    found, n = away(0)
    others = {by: away(by)[1] for by in (60.0, 120.0, 180.0, 240.0, 300.0)}
    assert n < 0.5 * min(others.values()), (found, n, others)
    assert abs((found - near + 180.0) % 360.0 - 180.0) < 10.0


# ── the rule itself ───────────────────────────────────────────────────────
def _exit(phi, b, rng, core=8.0, mix=0.0):
    """Exit phases (deg, about the core) of particles launched at ``phi``
    in an RFQ that cuts the beam at ``b``; ``mix``: rms blur of the cut."""
    k = np.floor((phi - b - rng.normal(0.0, mix, phi.size) if mix else
                  phi - b) / 360.0)
    return 360.0 * k + rng.normal(0.0, core, phi.size)


@pytest.mark.parametrize("b", [-170.0, -30.0, 5.0, 72.0, 179.0, 300.0])
@pytest.mark.parametrize("width", [360.0, 640.0])
def test_the_period_starts_where_the_rfq_cuts_the_beam(b, width):
    rng = np.random.default_rng(5)
    phi = rng.uniform(-0.5 * width, 0.5 * width, 4000)
    d = _exit(phi, b, rng, mix=8.0)
    lost = rng.choice(phi.size, 300, replace=False)
    d[lost] = np.nan
    late = rng.choice(np.setdiff1d(np.arange(phi.size), lost), 40,
                      replace=False)
    d[late] = 360.0 * rng.integers(150, 220, 40)          # not captured
    c = RfqTdDriver._period_start(phi, d)
    off = (c - b + 180.0) % 360.0 - 180.0
    assert abs(off) < 3.0
    # with that start (nearly) every captured particle is in one bunch
    folded = c + np.mod(phi - c, 360.0)
    k = np.round(_exit(folded, b, rng) / 360.0)
    assert np.mean(k == np.median(k)) > 0.98


def test_a_gap_in_the_captured_phases_is_cut_in_its_middle():
    """An RFQ that captures only part of the period: the start sits in the
    middle of the phases that are not captured, not at one end of them."""
    rng = np.random.default_rng(6)
    phi = rng.uniform(-180.0, 180.0, 6000)
    d = _exit(phi, 100.0, rng)
    d[(phi > 60.0) & (phi < 140.0)] = np.nan
    c = RfqTdDriver._period_start(phi, d)
    assert abs((c - 100.0 + 180.0) % 360.0 - 180.0) < 3.0


def test_a_sample_is_enough_where_the_bunches_overlap():
    """At the cut the bunches overlap (rms 40 deg here, as at 5 mA in a
    162.5 MHz RFQ).  From 2000 particles the start comes out within 3 deg
    rms; the 360 deg that hold the most particles, which only the particles
    next to the cut decide, scatter by 10 deg."""
    rng = np.random.default_rng(8)
    found = []
    for _ in range(40):
        phi = rng.uniform(0.0, 360.0, 2000)
        d = _exit(phi, 70.0, rng, mix=40.0)
        d[rng.random(phi.size) < 0.2] = np.nan
        found.append(RfqTdDriver._period_start(phi, d))
    off = (np.asarray(found) - 70.0 + 180.0) % 360.0 - 180.0
    assert np.sqrt(np.mean(off ** 2)) < 3.0


def test_nothing_captured_gives_no_start():
    phi = np.linspace(-180.0, 170.0, 36)
    assert RfqTdDriver._period_start(phi, np.full(36, np.nan)) is None
    assert RfqTdDriver._period_start(np.zeros(0), np.zeros(0)) is None
