"""The commands with networks of groups of superposed field maps: ``surrogates.cli groups | train-groups |
compare-groups`` and ``--surrogates`` of ``run``, ``scan``, ``batch`` and ``failures``."""
from __future__ import annotations

import csv
import json
import shutil

import numpy as np
import pytest

from linac_gen.surrogates import groups as G
from linac_gen.surrogates.cli import main as surrogates
from tests.surrogates.groups_helpers import networks_folder, write_deck

#: a training of a few seconds whose network passes its test
FEW = ["--samples", "100", "--epochs", "150", "--workers", "1"]


@pytest.fixture(autouse=True)
def _outside_rule(monkeypatch):
    from linac_gen.surrogates import group_training as T
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")                       # (and what a test sets is undone after it)
    train = T.train_groups                                               # its test on 20 settings instead of 500
    monkeypatch.setattr(T, "train_groups", lambda *a, **k: train(*a, **{**k, "test_samples": 20}))


@pytest.fixture
def deck(tmp_path, monkeypatch):
    """The example with a weak quadrupole magnet between the groups; the commands run in its folder."""
    project = write_deck(tmp_path / "deck")
    monkeypatch.chdir(project.parent)
    return project.name


def _helix(*args) -> int:
    from linac_gen.__main__ import main
    return main([str(a) for a in args])


# ---- the networks' own commands ------------------------------------------------------------------------------------------------------
def test_groups_lists_them(deck, capsys):
    assert surrogates(["groups", deck]) == 0
    out = capsys.readouterr().out
    assert out.count("  network: none: train-groups") == 3 and "3 groups of superposed field maps" in out
    assert "SUPERP_001  (element 2, 360.0 mm, 4 maps)" in out
    assert "FMAP_003 (corrector)" in out and "FMAP_005 (cavity)" in out and "FMAP_001 (quadrupole)" in out
    assert surrogates(["groups", deck, "--dir", str(networks_folder()), "--groups", "SUPERP_003"]) == 0
    out = capsys.readouterr().out
    assert "network: largest error: rms size 0." in out and "SUPERP_001" not in out and "1 group of superposed field maps" in out


def test_train_groups_puts_them_where_auto_looks(deck, capsys):
    assert surrogates(["train-groups", deck, "--groups", "SUPERP_003", *FEW]) == 0
    out = capsys.readouterr().out
    assert "training networks for 1 group: SUPERP_003" in out and "1 of 1 networks can be used" in out
    (folder,) = [f for f in (G.Path("linac_gen/surrogates/weights/groups")).iterdir()]
    assert (folder / "network.npz").is_file() and (folder / "metadata.json").is_file()
    assert surrogates(["train-groups", deck, "--groups", "SUPERP_003", *FEW]) == 0
    assert "has a network already" in (out := capsys.readouterr().out) and "nothing to train" in out
    assert surrogates(["train-groups", deck, "--groups", "SUPERP_003", "--again", *FEW]) == 0
    assert len(list(G.Path("linac_gen/surrogates/weights/groups").iterdir())) == 1               # in the same folder
    assert _helix("run", deck, "--mode", "mp", "--surrogates", "auto", "--out", "r") == 0
    out = capsys.readouterr().out
    assert "[run] surrogates: networks for 1 of 1 groups" in out or "networks for 1 of 3 groups" in out


def test_train_groups_takes_ranges(deck, capsys):
    ask = ["train-groups", deck, "--groups", "SUPERP_003", *FEW]
    assert surrogates([*ask, "--magnets", "10", "--limit", "FMAP_010=0.5:1.5", "--tie", "FMAP_009,FMAP_011",
                       "--radius", "8", "--energy-range", "0.2"]) == 0
    capsys.readouterr()
    (folder,) = G.Path("linac_gen/surrogates/weights/groups").iterdir()
    meta = json.loads((folder / "metadata.json").read_text())
    assert [(tuple(s["maps"]), s["low"], s["high"]) for s in meta["settings"]] == [((0, 2), 0.9, 1.1), ((1,), 0.5, 1.5)]
    assert meta["radius_mm"] == 8.0 and meta["energy_range_MeV"] == 0.2


@pytest.mark.parametrize("options, said", [
    (["--groups", "SUPERP_009"], "SUPERP_009: no group of superposed maps of this lattice"),
    (["--limit", "FMAP_099=0.5:1.5"], "FMAP_099: no field map of the groups to train"),
    (["--groups", "SUPERP_001", "--limit", "FMAP_010=0.5:1.5"], "FMAP_010: no field map of the groups to train"),
    (["--tie", "FMAP_001,FMAP_0O4"], "FMAP_0O4: no field map of the groups to train"),
    (["--tie", "FMAP_001,FMAP_003"], "FMAP_001 and FMAP_003 cannot be tied"),
    (["--limit", "FMAP_001"], "--limit expects NAME=LOW:HIGH"),
    (["--limit", "FMAP_001=0.5:1.5", "--limit", "FMAP_001=0.6:1.4"], "--limit FMAP_001 is given twice"),
    (["--tie", "FMAP_001"], "a tie is of two maps or more"),
    (["--tie", "FMAP_001,FMAP_002", "--tie", "FMAP_002,FMAP_004"], "FMAP_002: tied twice"),
    (["--magnets", "100"], "--magnets 100: from 0.1 to 99.9 per cent"),
    (["--cavities", "0"], "--cavities 0: from 0.1 to 99.9 per cent"),
    (["--energy", "0"], "--energy 0: a number, more than zero"),
    (["--energy", "nan"], "--energy nan: a number, more than zero"),
    (["--freq", "0"], "--freq 0: a number, more than zero"),
    (["--current", "-1"], "--current -1: a number, zero or more"),
    (["--step1", "inf"], "--step1 inf: a number, more than zero"),
    (["--species", "unicorn"], "--species unicorn: one of "),
    (["--radius", "1000"], "trained to 1000 mm from the axis, but its field maps end at 15 mm"),
    (["--energy-range", "100"], "an energy range of 100 MeV at 5 MeV"),
    (["--limit", "FMAP_001=:2"], "--limit expects NAME=LOW:HIGH, got 'FMAP_001=:2'"),
    (["--groups", ","], "--groups ,: no name of a group"),
    (["--seed", "99999999999999999999"], "--seed 99999999999999999999: below 4294967296"),
    (["--samples", "5"], "--samples 5: at least 10"),
    (["--epochs", "0"], "--epochs 0: at least 1"),
    (["--seed", "-1"], "--seed -1: at least 0"),
    (["--limit", "FMAP_001=1.5:0.5"], "a range from 1.5 to 0.5"),
    (["--set", "@3.1.kb=0", "--limit", "FMAP_001=0.5:1.5"], "no range can be set for FMAP_001: it stands at zero"),
])
def test_what_cannot_be_trained_is_said_before_the_training(deck, capsys, options, said):
    assert surrogates(["train-groups", deck, *FEW, *options]) == 2
    err = capsys.readouterr().err
    assert said in err and not G.Path("linac_gen/surrogates/weights").exists()


def test_a_lattice_without_groups(tmp_path, capsys):
    (tmp_path / "line.dat").write_text("DRIFT 100 15 0\nQUAD 50 5 15\nEND\n")
    assert surrogates(["groups", str(tmp_path / "line.dat")]) == 0
    assert "no group of superposed field maps in this lattice" in capsys.readouterr().out
    assert surrogates(["train-groups", str(tmp_path / "line.dat")]) == 1


def test_compare_groups(deck, tmp_path, capsys):
    ask = ["compare-groups", deck, "--n-particles", "600", "--nx", "16"]
    assert surrogates(ask) == 1
    assert "no group of this lattice has a network" in capsys.readouterr().err
    assert surrogates([*ask, "--dir", str(networks_folder()), "--out", str(tmp_path / "c.png")]) == 0
    out = capsys.readouterr().out
    assert (tmp_path / "c.png").stat().st_size > 10_000 and "figure: " in out
    assert "%" in out and "times" in out
    assert "600 particles, " in out
    assert surrogates([*ask, "--n-particles", "250", "--dir", str(networks_folder())]) == 0
    assert "250 particles, " in capsys.readouterr().out                  # (those asked for; the deck has 600)


# ---- run, scan, batch, failures ---------------------------------------------------------------------------------------------------------
def _exit(folder):
    import h5py
    (f,) = folder.glob("*.h5")
    with h5py.File(f, "r") as h:
        return {k: float(h["envelope"][k][-1]) for k in ("sigma_x", "sigma_y", "sigma_phi")}, dict(h["provenance"].attrs)


def test_run_with_networks(deck, tmp_path, capsys):
    assert _helix("run", deck, "--mode", "mp", "--out", tmp_path / "maps") == 0
    capsys.readouterr()
    assert _helix("run", deck, "--mode", "mp", "--surrogates", networks_folder(), "--out", tmp_path / "nets") == 0
    assert "networks for 3 of 3 groups of superposed field maps" in capsys.readouterr().out
    (maps, before), (nets, after) = _exit(tmp_path / "maps"), _exit(tmp_path / "nets")
    assert "group_networks" not in before and len(json.loads(after["group_networks"])) == 3
    for k in maps:
        assert nets[k] == pytest.approx(maps[k], rel=0.01) and nets[k] != maps[k]
    from linac_gen.surrogates import registry
    assert registry.list_groups() == {}                                       # the command's own only


def test_run_says_why_a_group_keeps_its_maps(deck, tmp_path, capsys):
    assert _helix("run", deck, "--mode", "mp", "--surrogates", networks_folder(), "--set", "@3.1.kb=30",
                  "--out", tmp_path / "r") == 0
    err = capsys.readouterr().err
    assert "SUPERP_001: through its field maps: FMAP_001 (quad) is at 1.76" in err


def _table(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_scan_with_networks(deck, tmp_path, capsys):
    ask = ["scan", deck, "--mode", "mp", "--vary", "@3.1.kb=16:18:1"]
    assert _helix(*ask, "--out", tmp_path / "maps.csv") == 0
    assert _helix(*ask, "--surrogates", networks_folder(), "--out", tmp_path / "nets.csv") == 0
    assert "surrogates used: networks for 3 of 3 groups" in capsys.readouterr().out
    maps, nets = _table(tmp_path / "maps.csv"), _table(tmp_path / "nets.csv")
    assert len(maps) == len(nets) == 3 and [r["surrogate_calls"] for r in nets] == ["3", "3", "3"]
    for a, b in zip(maps, nets, strict=True):
        assert float(b["sigma_x"]) == pytest.approx(float(a["sigma_x"]), rel=0.01)
    assert np.ptp([float(r["sigma_x"]) for r in maps]) > 0.02


def test_batch_and_failures_with_networks(deck, tmp_path, capsys):
    (tmp_path / "jobs.json").write_text(json.dumps([
        {"name": "a", "input": str(G.Path(deck).resolve()), "mode": "mp"},
        {"name": "b", "input": str(G.Path(deck).resolve()), "mode": "mp", "set": {"@3.1.kb": 17.5}}]))
    assert _helix("batch", tmp_path / "jobs.json", "--out", tmp_path / "b", "--surrogates", networks_folder()) == 0
    assert [r["surrogate_calls"] for r in _table(tmp_path / "b" / "batch_summary.csv")] == ["3", "3"]
    capsys.readouterr()
    assert _helix("failures", deck, "--forward", "mp", "--surrogates", networks_folder(), "--workers", "1",
                  "--out", tmp_path / "f.csv") == 0
    assert "networks for 3 of 3 groups" in capsys.readouterr().out and (tmp_path / "f.csv").is_file()


def test_networks_in_the_working_directory_are_found(deck, tmp_path, capsys):
    shutil.copytree(networks_folder(), "linac_gen/surrogates/weights/groups")
    assert surrogates(["groups", deck]) == 0
    assert capsys.readouterr().out.count("network: largest error: rms size 0.") == 3


# ---- what the commands answer with, and what they leave behind ------------------------------------------------------------------------
def test_a_training_that_fails_leaves_the_group_as_it_was(deck, capsys, monkeypatch):
    """1 when a group is left without a network it can use; a good one it had stays, and then it is 0."""
    ask = ["train-groups", deck, "--groups", "SUPERP_003", *FEW]
    monkeypatch.setattr(G, "SIZE_LIMIT", 1e-9)
    assert surrogates(ask) == 1
    out = capsys.readouterr().out
    assert "  not used: its test after the training gave an error of" in out and "  the group keeps its field maps" in out
    assert "0 of 1 networks can be used" in out
    assert surrogates(["groups", deck, "--groups", "SUPERP_003"]) == 0
    assert "network: its test after the training gave" in capsys.readouterr().out
    monkeypatch.setattr(G, "SIZE_LIMIT", 0.01)
    assert surrogates(ask) == 0                                           # (the failed one is none: trained without --again)
    assert "1 of 1 networks can be used" in capsys.readouterr().out
    monkeypatch.setattr(G, "SIZE_LIMIT", 1e-9)
    assert surrogates([*ask, "--again"]) == 0
    out = capsys.readouterr().out
    assert "  the group has the network in " in out and "0 of 1 networks can be used" in out
    assert len(list(G.Path("linac_gen/surrogates/weights/groups").iterdir())) == 2


def test_a_training_is_told_of_a_tie_over_two_groups_and_can_be_interrupted(deck, capsys, monkeypatch):
    from linac_gen.surrogates import group_training as T
    asked = {}

    def interrupted(places, ranges, **options):
        asked.update(options, ranges=ranges, places=[p.group.name for p in places])
        raise KeyboardInterrupt

    monkeypatch.setattr(T, "train_groups", interrupted)
    assert surrogates(["train-groups", deck, "--tie", "FMAP_001,FMAP_009", "--tie", "FMAP_010,FMAP_011", "--workers", "2",
                       "--seed", "3"]) == 130
    err = capsys.readouterr().err
    assert "note: FMAP_001, FMAP_009 are in different groups, so each is varied by itself" in err
    assert "FMAP_011" not in err and "stopped; networks that were ready are kept" in err
    assert asked["places"] == ["SUPERP_001", "SUPERP_002", "SUPERP_003"] and asked["workers"] == 2 and asked["seed"] == 3
    assert asked["ranges"].tied == (("FMAP_001", "FMAP_009"), ("FMAP_010", "FMAP_011"))


def test_compare_groups_says_when_there_is_nothing_to_compare(deck, tmp_path, capsys):
    from linac_gen.surrogates import registry
    before = _in_use_before()
    ask = ["compare-groups", deck, "--nx", "16", "--dir", str(networks_folder())]
    assert surrogates([*ask, "--n-particles", "0"]) == 2
    assert "--n-particles 0: at least 100" in capsys.readouterr().err
    assert surrogates([*ask, "--n-particles", "300", "--groups", "SUPERP_009"]) == 2
    assert "SUPERP_009: no group of superposed maps of this lattice" in capsys.readouterr().err
    # a group set outside its training: no network stands for it
    assert surrogates([*ask, "--n-particles", "300", "--groups", "SUPERP_001", "--set", "@3.1.kb=30"]) == 1
    err = capsys.readouterr().err
    assert "note: SUPERP_001: through its field maps: FMAP_001" in err
    assert "no group of SUPERP_001 has a network that stands for it: train-groups" in err
    # a network that is refused when the run meets it: both runs went through the maps, and no figure is drawn
    there = next(f for f in networks_folder().iterdir() if G.load_network(f).name == "SUPERP_003")
    wrong = G.load_network(there)
    wrong.arrays = {k: v.copy() for k, v in wrong.arrays.items()}
    wrong.arrays["linear"][0, 1::G.N_OUT] += 0.5
    wrong.meta["helix_version"] = "1.0.0"
    wrong.save(tmp_path / "wrong" / there.name)
    with pytest.warns(UserWarning, match="SUPERP_003: through its field maps, not its network: HELIX 1.0.0 trained it"):
        assert surrogates(["compare-groups", deck, "--nx", "16", "--n-particles", "300", "--dir", str(tmp_path / "wrong"),
                           "--out", str(tmp_path / "c.png")]) == 1
    out = capsys.readouterr().out
    assert out.startswith("nothing to compare: no group of superposed maps used a network") and "SUPERP_003: HELIX 1.0.0" in out
    assert not (tmp_path / "c.png").exists()
    assert surrogates([*ask, "--n-particles", "300", "--groups", "SUPERP_001,SUPERP_003", "--outside-range", "network"]) == 0
    assert "networks for 2 of 3 groups" in capsys.readouterr().out
    assert registry.list_groups() == before and G.outside_rule() == "maps"


def _in_use_before():
    """A network in use before a command, under a name no lattice has: it is in use after it, and nothing else."""
    from linac_gen.surrogates import registry
    mine = G.load_network(next(networks_folder().iterdir()))
    registry.register_group(mine, "MINE")
    return {"MINE": mine}


def test_a_run_leaves_the_networks_in_use_and_the_rule_as_they_were(deck, tmp_path, capsys):
    from linac_gen.surrogates import registry
    before = _in_use_before()
    assert _helix("run", deck, "--mode", "mp", "--surrogates", networks_folder(), "--outside-range", "network",
                  "--out", tmp_path / "r") == 0
    assert registry.list_groups() == before and G.outside_rule() == "maps"
    said = json.loads(_exit(tmp_path / "r")[1]["group_networks"])
    assert [q["outside"] for q in said] == ["network"] * 3 and [q["through_maps"] for q in said] == [0, 0, 0]
    assert "no particle outside" not in capsys.readouterr().out                   # (nobody looked)
    # a folder without a network: said, and the run goes through the field maps
    assert _helix("run", deck, "--mode", "mp", "--surrogates", tmp_path, "--out", tmp_path / "none") == 0
    assert "test_a_run_leaves_the_networks0: no network for a group of superposed maps in it" in capsys.readouterr().err
    assert "group_networks" not in _exit(tmp_path / "none")[1] and registry.list_groups() == before


def test_studies_leave_the_networks_in_use_as_they_were(deck, tmp_path, capsys):
    from linac_gen.surrogates import registry
    before = _in_use_before()
    assert _helix("scan", deck, "--mode", "mp", "--vary", "@3.1.kb=16:18:2", "--surrogates", networks_folder(), "-q",
                  "--out", tmp_path / "s.csv") == 0
    said = capsys.readouterr()
    assert "surrogates used" not in said.out + said.err and registry.list_groups() == before
    assert [r["surrogate_calls"] for r in _table(tmp_path / "s.csv")] == ["3", "3"]
    assert _helix("failures", deck, "--forward", "mp", "--surrogates", networks_folder(), "--workers", "1",
                  "--out", tmp_path / "f.csv") == 0
    assert registry.list_groups() == before
    capsys.readouterr()
    # a folder without a network: the study runs through the field maps, says why, and has no column for them
    assert _helix("scan", deck, "--mode", "mp", "--vary", "@3.1.kb=16:18:2", "--surrogates", tmp_path / "nothing", "-q",
                  "--out", tmp_path / "n.csv") == 0
    said = capsys.readouterr()
    assert "nothing: does not exist\n[scan] surrogates not used: no network " in said.err
    assert "surrogate_calls" not in _table(tmp_path / "n.csv")[0] and registry.list_groups() == before
    # an element the scan cannot set is said before the check's two runs
    assert _helix("scan", deck, "--mode", "mp", "--vary", "@99.gradient=1:2:1", "--surrogates", networks_folder(),
                  "--out", tmp_path / "x.csv") == 2
    assert "error: surrogates: " in capsys.readouterr().err


def test_a_batch_checks_jobs_that_are_alike_once(deck, tmp_path, capsys, monkeypatch):
    """The check costs two runs.  Jobs with the same input, steps and reference particle share one: the networks answer
    for single particles, whatever the beam's size, current or number."""
    from linac_gen.surrogates import study_check
    checks, real = [], study_check.check_design

    def counted(lattice, beam, **options):
        checks.append((beam.energy, beam.n_particles))
        return real(lattice, beam, **options)

    monkeypatch.setattr(study_check, "check_design", counted)
    from linac_gen.surrogates import registry
    before = _in_use_before()
    here = str(G.Path(deck).resolve())
    (tmp_path / "jobs.json").write_text(json.dumps([
        {"name": "a", "input": here, "mode": "mp", "beam": {"n_particles": 300}},
        {"name": "b", "input": here, "mode": "mp", "beam": {"n_particles": 400, "current": 5.0}, "set": {"@3.1.kb": 17.5}},
        {"name": "c", "input": here, "mode": "mp", "beam": {"n_particles": 300, "energy": 5.05}}]))
    assert _helix("batch", tmp_path / "jobs.json", "--out", tmp_path / "b", "--surrogates", networks_folder()) == 0
    assert checks == [(5.0, 300), (5.05, 300)]
    rows = _table(tmp_path / "b" / "batch_summary.csv")
    assert [r["surrogate_calls"] for r in rows] == ["3", "3", "3"]
    said = capsys.readouterr()
    assert said.out.count("surrogates used: networks for 3 of 3 groups") == 2 and "[batch: line.dat, mp]" in said.out
    assert registry.list_groups() == before


def test_a_command_that_is_interrupted_before_it_trains(deck, capsys, monkeypatch):
    """Ctrl-C while the lattice is read, or in a comparison: one word and 130, no traceback."""
    from linac_gen.surrogates import cli

    def interrupted(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_load_deck", interrupted)
    for command in ("groups", "train-groups", "compare-groups"):
        assert surrogates([command, deck]) == 130
        assert capsys.readouterr().err == "stopped\n"


def test_run_with_a_rule_that_is_none(deck, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv(G.OUTSIDE_ENV, "both")
    ask = ["run", deck, "--mode", "mp", "--surrogates", networks_folder(), "--out"]
    assert _helix(*ask, tmp_path / "r") == 2
    assert "error: HELIX_GROUP_OUTSIDE='both': 'maps' or 'network'" in capsys.readouterr().err
    assert _helix(*ask, tmp_path / "r", "--outside-range", "maps") == 0   # (said on the command line: that counts)
    assert "networks for 3 of 3 groups" in capsys.readouterr().out
    assert _helix("scan", deck, "--mode", "mp", "--vary", "@3.1.kb=16:18:2", "--surrogates", networks_folder(),
                  "--out", tmp_path / "s.csv") == 2
    assert "error: surrogates: HELIX_GROUP_OUTSIDE='both'" in capsys.readouterr().err
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")
    assert _helix("run", deck, "--mode", "mp", "--outside-range", "network", "--out", tmp_path / "n") == 0
    assert "note: --outside-range does nothing without --surrogates" in capsys.readouterr().err


def test_the_design_run_of_a_scan_has_the_scans_steps(deck, tmp_path, monkeypatch):
    from linac_gen.cli import common
    seen, real = [], common.use_surrogates

    def use(points, design, *more):
        seen.append((design.step1, design.step2, {(q.step1, q.step2) for q in points}))
        return real(points, design, *more)

    monkeypatch.setattr(common, "use_surrogates", use)
    assert _helix("scan", deck, "--mode", "mp", "--vary", "@3.1.kb=16:18:2", "--surrogates", networks_folder(), "-q",
                  "--step1", "2000", "--step2", "50", "--out", tmp_path / "s.csv") == 0
    assert seen == [(2000.0, 50.0, {(2000.0, 50.0)})]
