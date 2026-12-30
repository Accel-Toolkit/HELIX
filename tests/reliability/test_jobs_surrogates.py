"""A campaign whose forward runs use surrogates, and the jobs exported from it: the job takes the choice along, its README
has the option, and an import refuses forward runs that were made another way than the campaign's own."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from linac_gen.reliability.campaign import ReliabilityCampaign
from linac_gen.reliability.jobs import (
    export_job,
    import_results,
    surrogate_model,
    surrogate_words,
    surrogates_record,
)
from linac_gen.reliability.spec import default_spec

DEMO = Path(__file__).resolve().parents[2] / "examples" / "reliability_demo"
WITH = {"use": True, "note": "surrogates used: x", "surrogates": ["weights/a", "auto"], "weights": [["GAP_001", "abc"]]}


def _campaign(tmp_path: Path) -> ReliabilityCampaign:
    deck = tmp_path / "deck"
    deck.mkdir()
    for name in ("reliability_demo.dat", "reliability_demo.lgproj", "circuits.json"):
        shutil.copy2(DEMO / name, deck / name)
    spec = default_spec(str(deck / "reliability_demo.lgproj"), preset="quick", name="t", circuits="circuits.json",
                        landmarks={"treaty_element": "BPM_003"},
                        legs={"faults": True, "availability": False, "imperfections": False, "foil": False})
    return ReliabilityCampaign.create(tmp_path / "run", spec)


def test_what_a_record_says():
    assert surrogate_model(None) == surrogate_model({}) == surrogate_model({"use": False, "weights": [["a", "b"]]}) == ()
    assert surrogate_model(WITH) == (("GAP_001", "abc"),)
    assert surrogate_words(WITH) == "with the surrogates of weights/a,auto" and surrogate_words(None) == "natively"


def test_a_record_that_cannot_be_read_is_none(tmp_path):
    assert surrogates_record(tmp_path) is None
    for text in ("{", "[1, 2]", "3", "null"):
        (tmp_path / "surrogates.json").write_text(text)
        assert surrogates_record(tmp_path) is None
    (tmp_path / "surrogates.json").write_text(json.dumps(WITH))
    assert surrogates_record(tmp_path) == WITH


def test_a_job_takes_the_campaigns_choice_along(tmp_path):
    c = _campaign(tmp_path)
    job = export_job(c, tmp_path / "plain", legs=["faults"])
    assert "--surrogates" not in (job / "README.txt").read_text() and not (job / "surrogates.json").exists()
    (c.dir / "surrogates.json").write_text(json.dumps(WITH))
    job = export_job(c, tmp_path / "with", legs=["faults"])
    text = (job / "README.txt").read_text()
    assert " --legs faults --parallel N --surrogates weights/a,auto\n" in text
    assert "Runs made without them are not imported." in text and json.loads((job / "surrogates.json").read_text()) == WITH
    # the choice of a check that failed: its runs are native
    (c.dir / "surrogates.json").write_text(json.dumps({**WITH, "use": False}))
    assert "--surrogates" not in (export_job(c, tmp_path / "not", legs=["faults"]) / "README.txt").read_text()


def test_an_import_refuses_forward_runs_made_another_way(tmp_path):
    c = _campaign(tmp_path)
    job = export_job(c, tmp_path / "job", legs=["faults"])
    ReliabilityCampaign.load(job).run(legs=["faults"], serial=True)
    (job / "surrogates.json").write_text(json.dumps(WITH))                 # (as if they had been made with them)
    # the campaign has none of these runs yet: it goes on the way the job began
    c = ReliabilityCampaign.load(tmp_path / "run")
    took = import_results(job, c)["imported"]
    assert len(took) > 3 and surrogates_record(c.dir) == WITH
    # one of them is made again elsewhere, natively
    c = ReliabilityCampaign.load(tmp_path / "run")
    item = next(it for it in c.plan()["faults"] if it["id"] in took and it.get("kind") == "point")
    kept = c._status_path(item).read_text()
    c._status_path(item).unlink()
    for theirs in ({"use": False}, None, {**WITH, "weights": [["GAP_001", "another"]]}):
        if theirs is None:
            (job / "surrogates.json").unlink()
        else:
            (job / "surrogates.json").write_text(json.dumps(theirs))
        words = "with the surrogates of weights/a,auto" if theirs and theirs["use"] else "natively"
        with pytest.raises(RuntimeError, match=f"its runs were made {words}, the campaign's own with the surrogates of"):
            import_results(job, c)
        assert surrogates_record(c.dir) == WITH and not c._status_path(item).exists()
    # made the campaign's way it comes in
    (job / "surrogates.json").write_text(json.dumps(WITH))
    assert import_results(job, c)["imported"] == [item["id"]] and c._status_path(item).read_text() == kept
    # the campaign does not go on another way itself, whoever calls it (the window, the assistant, a script)
    c = ReliabilityCampaign.load(tmp_path / "run")
    with pytest.raises(RuntimeError, match="this campaign's runs were made with the surrogates of weights/a,auto: go on"):
        c.run(legs=["faults"], serial=True)
    # nor by the command for another leg, which has nothing finished itself; and the record stays
    import argparse

    from linac_gen.cli import reliability
    parser = argparse.ArgumentParser()
    reliability.add_arguments(parser)
    assert reliability.run(parser.parse_args(["run", str(c.dir), "--legs", "imperfections", "--serial"])) == 2
    assert surrogates_record(c.dir) == WITH
    # a record that is none: said in the summary, and the campaign goes on natively
    (c.dir / "surrogates.json").write_text("[1, 2]")
    assert json.loads(c.summarize().read_text())["surrogates"] == "unreadable surrogates.json"
    assert c.run(legs=["faults"], serial=True) is not None


def test_the_run_command_leaves_what_is_in_use(tmp_path, monkeypatch):
    """What `reliability run --surrogates` registers for its campaign is not left for the runs that follow in the same
    program, and what was in use before is in use after it."""
    import argparse
    from types import SimpleNamespace

    from linac_gen.cli import reliability
    from linac_gen.surrogates import registry, transport
    c = _campaign(tmp_path)
    mine, theirs = SimpleNamespace(name="mine"), SimpleNamespace(name="the campaign's")

    def study_spec(*_a, **_k):
        registry.register_group(theirs, "THEIRS")                         # as its look for networks does
        return SimpleNamespace(use=False, note="surrogates not used"), transport.SurrogateSpec(), []

    monkeypatch.setattr(transport, "study_spec", study_spec)
    monkeypatch.setattr(ReliabilityCampaign, "run", lambda self, *a, **k: {})
    monkeypatch.setattr(ReliabilityCampaign, "summarize", lambda self: tmp_path / "summary.json")
    parser = argparse.ArgumentParser()
    reliability.add_arguments(parser)
    registry.clear()
    registry.register_group(mine, "MINE")
    try:
        assert reliability.run(parser.parse_args(["run", str(c.dir), "--surrogates", "auto", "--serial"])) == 0
        assert registry.list_groups() == {"MINE": mine}
    finally:
        registry.clear()


def test_a_campaign_with_nothing_finished_is_not_refused(tmp_path):
    """The record alone is no reason: only finished forward runs can be mixed with others."""
    c = _campaign(tmp_path)
    (c.dir / "surrogates.json").write_text(json.dumps(WITH))
    assert c._made_another_way() == ""
    assert c.run(legs=["faults"], serial=True) is not None               # (natively: what a script may do)
    assert "were made with the surrogates of weights/a,auto" in c._made_another_way()
    assert c._made_another_way(("faults",)) == ""                         # (a leg that is made again does not count)
