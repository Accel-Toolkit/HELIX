"""A results file says which equation of motion its particles had in static magnetic field maps (exact in the slopes, or
the small-angle one of HELIX up to 1.26.2 and of --one-matrix), and a study or campaign does not put runs of both into
one set of results: it refuses to go on, before it deletes or runs anything, and says so when it is summarized all the
same."""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from linac_gen.core import momentum
from linac_gen.study.engine import StudyManager
from linac_gen.study.spec import ParamSpec, StudySpec

MAP = "FREQ 162.5\nDRIFT 100 40 0\nFIELD_MAP 10 300 0 40 1.0 0 0 0 sol\nDRIFT 100 40 0\nEND\n"
QUADS = "FREQ 162.5\nDRIFT 100 40 0\nQUAD 80 0.3 40 0 0 0 0 0 0\nDRIFT 100 40 0\nEND\n"


def _study(tmp_path, deck=MAP, mode="mp"):
    v = 0.1 * np.exp(-((np.linspace(0.0, 0.3, 301) - 0.15) / 0.045) ** 2)          # T: a synthetic solenoid
    (tmp_path / "sol.bsz").write_text("\n".join(["300 0.3", "1.0", *(f"{q:.9g}" for q in v)]) + "\n")
    (tmp_path / "deck.dat").write_text(deck)
    spec = StudySpec(name="s", input=str(tmp_path / "deck.dat"), mode=mode, strategy="grid",
                     parameters=[ParamSpec(selector="energy", kind="beam", values=[0.03, 0.031, 0.032])],
                     beam=dict(species="H-", current=0.0, n_particles=100, frequency=162.5), numerics={"nx": 32})
    mgr = StudyManager.create(tmp_path / "study", spec)
    mgr.run(serial=True)
    return mgr


def _results(mgr):
    return sorted((mgr.study_dir / "runs").glob("*/results.h5"))


def _as_1_26_2_wrote(path):
    with h5py.File(path, "r+") as f:
        del f["provenance"].attrs["static_map_slopes"]


def _not_yet_made(path):
    (path.parent / "status.json").unlink()


def _says(path):
    with h5py.File(path, "r") as f:
        return f["provenance"].attrs["static_map_slopes"]


def test_a_study_does_not_mix_the_two_equations(tmp_path):
    mgr = _study(tmp_path)
    files = _results(mgr)
    assert [_says(f) for f in files] == ["exact"] * 3
    assert StudyManager.load(mgr.study_dir).run(serial=True) is not None          # nothing left to run, nothing to say
    _as_1_26_2_wrote(files[0])
    with pytest.warns(UserWarning, match="1 of its finished multiparticle runs .*small-angle.* the others took the exact"):
        StudyManager.load(mgr.study_dir).summarize()
    _as_1_26_2_wrote(files[1])
    _not_yet_made(files[2])
    with pytest.raises(RuntimeError, match="2 of its finished multiparticle runs .*small-angle.* the runs to be made "
                                           "take the exact .*Force every run"):
        StudyManager.load(mgr.study_dir).run(serial=True)
    assert not (files[2].parent / "status.json").exists()                         # nothing was run
    StudyManager.load(mgr.study_dir).run(serial=True, force=True)
    assert [_says(f) for f in _results(mgr)] == ["exact"] * 3


@pytest.mark.parametrize("deck, mode", [(QUADS, "mp"), (MAP, "envelope")])
def test_where_the_equation_does_not_matter_nothing_is_said(tmp_path, deck, mode, recwarn):
    """No static map in the lattice, or an envelope (linear matrices): old results and new ones belong together."""
    mgr = _study(tmp_path, deck, mode)
    files = _results(mgr)
    _as_1_26_2_wrote(files[0])
    _not_yet_made(files[1])
    assert StudyManager.load(mgr.study_dir).run(serial=True) is not None
    assert (files[1].parent / "status.json").exists()
    assert not [w for w in recwarn if "equation of motion" in str(w.message)]


def test_one_matrix_runs_are_small_angle_runs(tmp_path):
    """--one-matrix has the small-angle equation in every version: its old and new results belong together."""
    with momentum.setting(False):
        mgr = _study(tmp_path)
        files = _results(mgr)
        assert [_says(f) for f in files] == ["small-angle"] * 3
        _as_1_26_2_wrote(files[0])
        _not_yet_made(files[1])
        assert StudyManager.load(mgr.study_dir).run(serial=True) is not None


def _campaign(tmp_path, monkeypatch, *legs, forward=None, **spec):
    """A small campaign.  Its demo deck has solenoid elements, no maps: the lattice's answer is given here."""
    from tests.reliability.test_campaign import _demo_copy, _spec
    from linac_gen.cli import common
    from linac_gen.reliability.campaign import ReliabilityCampaign
    spec = {"seeds": {"n": 0}, "compensation": {"enabled": False}} | spec
    made = ReliabilityCampaign.create(tmp_path / "run", _spec(
        _demo_copy(tmp_path), legs={leg: leg in legs for leg in ("faults", "imperfections", "foil", "availability")},
        forward=forward or {"mode": "mp", "n_particles": 100}, beam={"n_particles": 100}, **spec))
    assert common._has_static_magnetic_map(made._input_path) is False
    monkeypatch.setattr(common, "_has_static_magnetic_map", lambda _path: True)
    return made


def _multiparticle(campaign, leg):
    return [it for it in campaign.plan()[leg] if it.get("mode") == "mp" and it.get("kind") == "point"]


def test_a_campaign_does_not_mix_the_two_equations(tmp_path, monkeypatch):
    from linac_gen.cli import common
    from linac_gen.reliability.campaign import ReliabilityCampaign
    made = _campaign(tmp_path, monkeypatch, "faults")
    assert made.run(serial=True) is not None
    items = _multiparticle(made, "faults")
    assert len(items) > 2 and _says(made.item_dir(items[0]) / "results.h5") == "exact"
    _as_1_26_2_wrote(made.item_dir(items[0]) / "results.h5")
    made._status_path(items[1]).unlink()
    with pytest.raises(RuntimeError, match="the campaign: 1 of its finished multiparticle runs .*" + items[0]["id"]
                       + ".* the runs to be made take the exact .*Force the leg faults to have them made again"):
        ReliabilityCampaign.load(made.dir).run(serial=True)
    assert not made._status_path(items[1]).exists()                              # nothing was run
    with pytest.warns(UserWarning, match="equation of motion"):
        ReliabilityCampaign.load(made.dir).summarize()
    monkeypatch.setattr(common, "_has_static_magnetic_map", lambda _path: False)
    assert ReliabilityCampaign.load(made.dir).run(serial=True) is not None       # no static map: no objection
    assert made._status_path(items[1]).exists()


def test_a_forced_leg_keeps_its_results_until_it_may_be_made_again(tmp_path, monkeypatch):
    """The other leg has runs of 1.26.2: the forced one would have to be put beside them.  That is said before its results
    are deleted; the leg with the old runs can be forced alone, or both together."""
    from linac_gen.reliability.campaign import ReliabilityCampaign
    made = _campaign(tmp_path, monkeypatch, "faults", "imperfections", seeds={"n": 1})
    assert made.run(serial=True) is not None

    def results(leg):
        return {it["id"]: (made.item_dir(it) / "results.h5").read_bytes() for it in _multiparticle(made, leg)}
    before = results("faults")
    assert len(before) > 2 and len(results("imperfections")) > 1

    def old_runs(leg):
        for it in _multiparticle(made, leg):
            _as_1_26_2_wrote(made.item_dir(it) / "results.h5")
    old_runs("imperfections")
    with pytest.raises(RuntimeError, match="Force the leg imperfections as well to have them made again"):
        ReliabilityCampaign.load(made.dir).run(("faults",), serial=True, force=True)
    assert results("faults") == before
    assert ReliabilityCampaign.load(made.dir).run(("imperfections",), serial=True, force=True) is not None
    assert results("faults") == before
    assert {_says(made.item_dir(it) / "results.h5") for it in _multiparticle(made, "imperfections")} == {"exact"}


def test_a_campaign_asks_before_the_envelope_runs_that_lead_to_multiparticle_ones(tmp_path, monkeypatch):
    """The verification of the fault leg is planned when its scenarios are ranked; that it will come is known before."""
    from linac_gen.reliability.campaign import ReliabilityCampaign
    made = _campaign(tmp_path, monkeypatch, "faults", forward={"mode": "envelope", "n_particles": 100,
                                                               "mp_verify": {"top_noncritical": 1}})
    assert made.run(serial=True) is not None
    checked = _multiparticle(made, "faults")
    scenario = next(it for it in made.plan()["faults"] if it["mode"] == "envelope" and it["cls"] != "baseline")
    assert len(checked) > 1
    for it in checked:
        _as_1_26_2_wrote(made.item_dir(it) / "results.h5")
    made._status_path(scenario).unlink()
    assert ReliabilityCampaign.load(made.dir).run(serial=True) is not None        # an envelope run only: no objection
    made._status_path(scenario).unlink()
    made._status_path(checked[-1]).unlink()
    with pytest.raises(RuntimeError, match="finished multiparticle runs"):
        ReliabilityCampaign.load(made.dir).run(serial=True)
    assert not made._status_path(scenario).exists()                              # nothing was run

    def makes(leg, force=False):
        return ReliabilityCampaign.load(made.dir)._makes_multiparticle_runs((leg,), force=force, retry_failed=False)
    assert makes("faults")
    made._status_path(checked[-1]).write_text('{"status": "ok"}')
    assert not makes("faults") and makes("faults", force=True)
    (made.plan_dir / "manifest_mp.json").unlink()                                # not planned yet
    assert makes("faults") and not makes("imperfections", force=True)


def test_a_job_made_elsewhere_does_not_bring_the_other_equation(tmp_path, monkeypatch):
    from linac_gen.reliability.campaign import ReliabilityCampaign
    from linac_gen.reliability.jobs import export_job, import_results
    made = _campaign(tmp_path, monkeypatch, "faults", "imperfections", seeds={"n": 1})
    assert made.run(("faults",), serial=True) is not None
    job = export_job(made, tmp_path / "job", legs=("imperfections",))
    away = ReliabilityCampaign.load(job)
    assert away.run(("imperfections",), serial=True) is not None
    items = _multiparticle(away, "imperfections")
    texts = {it["id"]: (away.item_dir(it) / "results.h5").read_bytes() for it in items}
    assert len(items) > 1
    for it in items:
        _as_1_26_2_wrote(away.item_dir(it) / "results.h5")
    with pytest.raises(RuntimeError, match="(?s)job results refused:.*the campaign with this job: .*small-angle.*"
                                           "Run the job with the HELIX and the options that made"):
        import_results(job, ReliabilityCampaign.load(made.dir))
    assert not any(made._status_path(it).exists() for it in items)                # nothing was copied
    for it in items:
        (away.item_dir(it) / "results.h5").write_bytes(texts[it["id"]])
    assert set(texts) <= set(import_results(job, ReliabilityCampaign.load(made.dir))["imported"])
