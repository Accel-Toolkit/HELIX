"""The per-particle-momentum setting through the CLI (linac_gen.core.momentum): --one-matrix on every subcommand,
a project's per_particle_momentum, their precedence, the environment that spawned workers inherit, and the
provenance record of a run."""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from linac_gen.__main__ import main
from linac_gen.cli import common
from linac_gen.core import momentum
from linac_gen.core.config import BeamConfig
from linac_gen.io.project import write_project

_REPO = Path(__file__).resolve().parents[2]
_DAT = _REPO / "examples" / "fodo_cell.dat"


@pytest.fixture(autouse=True)
def _restore_setting():
    """main() and the apply functions change process-wide state: put it back after each test."""
    flag, env = momentum.enabled(), os.environ.get(momentum.ENV_VAR)
    cli_flag, apply_flag = common._ONE_MATRIX_FROM_CLI, common._APPLY_PROJECT_SETTINGS
    yield
    momentum._enabled = flag
    common._ONE_MATRIX_FROM_CLI, common._APPLY_PROJECT_SETTINGS = cli_flag, apply_flag
    if env is None:
        os.environ.pop(momentum.ENV_VAR, None)
    else:
        os.environ[momentum.ENV_VAR] = env


def _run(tmp_path, *extra, src=_DAT):
    out = tmp_path / ("out_" + "_".join(a.strip("-") for a in extra if a.startswith("--")) or "out")
    rc = main(["run", str(src), "--mode", "mp", "--energy", "150", "--freq", "162.5", "--species", "proton",
               "--n-particles", "300", "--write-dst", "--out", str(out), "-q", *extra])
    assert rc == 0
    (h5,) = out.glob("*_results.h5")
    with h5py.File(h5, "r") as f:
        flag = bool(f["provenance"].attrs["per_particle_momentum"])
        x = np.array(f["particles/final"][()]) if "particles/final" in f else None
    return flag, x


def test_default_is_each_particles_own_momentum(tmp_path):
    common._ONE_MATRIX_FROM_CLI = False
    momentum.set_enabled(True)
    assert _run(tmp_path)[0] is True


def test_one_matrix_flag_switches_it_off_for_the_call_only(tmp_path):
    """--one-matrix holds for the command (its provenance records it); the caller of main() -- a test, a script --
    gets its own setting, environment and flags back."""
    common._ONE_MATRIX_FROM_CLI = False
    momentum.set_enabled(True)
    assert _run(tmp_path, "--one-matrix")[0] is False
    assert momentum.enabled() is True and os.environ[momentum.ENV_VAR] == "1"
    assert common._ONE_MATRIX_FROM_CLI is False and common._APPLY_PROJECT_SETTINGS is False


@pytest.mark.parametrize("value, expected", [(False, False), ("off", False), (True, True), ("on", True)])
def test_project_key_sets_it(tmp_path, value, expected):
    common._ONE_MATRIX_FROM_CLI = False
    momentum.set_enabled(not expected)
    proj = write_project(tmp_path / "p.lgproj", lattice_path=_DAT, beam=BeamConfig(),
                         convergence={"per_particle_momentum": value})
    assert _run(tmp_path, src=proj)[0] is expected


def test_flag_wins_over_the_project(tmp_path):
    common._ONE_MATRIX_FROM_CLI = False
    momentum.set_enabled(True)
    proj = write_project(tmp_path / "p.lgproj", lattice_path=_DAT, beam=BeamConfig(),
                         convergence={"per_particle_momentum": True})
    assert _run(tmp_path, "--one-matrix", src=proj)[0] is False


def test_project_without_the_key_leaves_the_setting(tmp_path):
    common._ONE_MATRIX_FROM_CLI = False
    proj = write_project(tmp_path / "p.lgproj", lattice_path=_DAT, beam=BeamConfig(), convergence={})
    for state in (False, True):
        momentum.set_enabled(state)
        assert _run(tmp_path, src=proj)[0] is state


def test_only_the_command_line_parent_applies_a_project(tmp_path, monkeypatch):
    """A worker process (a reliability or error-seed job reloading the project) and the GUI keep the push they
    were given: there load_input reads the project but leaves the setting."""
    common._ONE_MATRIX_FROM_CLI = False
    proj = write_project(tmp_path / "p.lgproj", lattice_path=_DAT, beam=BeamConfig(),
                         convergence={"per_particle_momentum": True})
    momentum.set_enabled(False)
    common.load_input(str(proj))                       # not the command line: the setting stays
    assert momentum.enabled() is False and os.environ[momentum.ENV_VAR] == "0"
    monkeypatch.setattr(common, "_APPLY_PROJECT_SETTINGS", True)
    common.load_input(str(proj))                       # the command-line parent
    assert momentum.enabled() is True


def test_scan_point_carries_the_projects_push(tmp_path):
    """build_scan_point leaves the process alone and puts the push on the point: --one-matrix, else the project's
    key, else the setting of the process."""
    momentum.set_enabled(True)
    pts = {}
    for name, conv in (("off", {"per_particle_momentum": False}), ("on", {"per_particle_momentum": True}),
                       ("none", {})):
        proj = write_project(tmp_path / f"{name}.lgproj", lattice_path=_DAT, beam=BeamConfig(), convergence=conv)
        pts[name] = proj
    common._ONE_MATRIX_FROM_CLI = False
    assert common.build_scan_point(str(pts["off"])).per_particle_momentum is False
    assert common.build_scan_point(str(pts["on"])).per_particle_momentum is True
    assert common.build_scan_point(str(pts["none"])).per_particle_momentum is True
    assert momentum.enabled() is True and os.environ[momentum.ENV_VAR] == "1"
    with momentum.setting(False):
        assert common.build_scan_point(str(pts["none"])).per_particle_momentum is False
    common._ONE_MATRIX_FROM_CLI = True
    assert common.build_scan_point(str(pts["on"])).per_particle_momentum is False


@pytest.mark.parametrize("parallel", ["1", "2"])
def test_a_batch_runs_each_job_with_its_own_push(tmp_path, parallel):
    """Two projects in one batch, one with each push: each job gives what it gives alone (a batch used to run
    every job with the last project's push)."""
    import csv
    import json
    common._ONE_MATRIX_FROM_CLI = False
    momentum.set_enabled(True)
    beam = BeamConfig(species="proton", energy=3.0, frequency=352.21, n_particles=300, emit_z=3.0, beta_z=10.0)
    projs = {k: write_project(tmp_path / f"{k}.lgproj", lattice_path=_DAT, beam=beam,
                              convergence={"per_particle_momentum": v}) for k, v in (("A", False), ("B", True))}

    def batch(tag, names):
        jf = tmp_path / f"jobs_{tag}.json"
        jf.write_text(json.dumps([{"name": n, "input": str(projs[n]), "mode": "mp"} for n in names]))
        out = tmp_path / f"out_{tag}"
        assert main(["batch", str(jf), "--out", str(out), "--parallel", parallel, "-q"]) == 0
        return {r["name"]: (r["sigma_phi"], r["emit_z"]) for r in csv.DictReader(open(out / "batch_summary.csv"))}

    both = batch("AB", ["A", "B"])
    assert both["A"] == batch("A", ["A"])["A"]
    assert both["B"] == batch("B", ["B"])["B"]
    assert both["A"] != both["B"]


def test_match_takes_the_flag(monkeypatch):
    """`python -m linac_gen match` hands its arguments to the matcher's own parser: --one-matrix is taken first."""
    import linac_gen.matching.__main__ as matcher
    seen = {}

    def fake_main(argv):
        seen["argv"], seen["each"] = list(argv), momentum.enabled()
        return 0

    monkeypatch.setattr(matcher, "main", fake_main)
    momentum.set_enabled(True)
    assert main(["match", "x.lgproj", "--one-matrix", "--cost-solver", "mp"]) == 0
    assert seen == {"argv": ["x.lgproj", "--cost-solver", "mp"], "each": False}
    assert momentum.enabled() is True


def test_garbage_value_is_refused(tmp_path):
    common._ONE_MATRIX_FROM_CLI = False
    with pytest.raises(ValueError):
        common.apply_momentum_setting({"per_particle_momentum": "maybe"})
    with pytest.raises(ValueError):
        common.momentum_for({"per_particle_momentum": "maybe"})


@pytest.mark.parametrize("command", ["run", "scan", "batch", "backtrack", "study", "failures"])
def test_every_subcommand_takes_the_flag(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    assert "--one-matrix" in capsys.readouterr().out


def test_surrogate_settings_hold_the_push_only_where_the_matrix_follows_it():
    """Weights learn a map's linear matrix: only an accelerating 1-D or superposed map's changes with the push
    (its damping); there the key is held when the per-particle push is on.  Without it -- weights trained before
    the setting existed -- they stay valid with the one-matrix push, and for every other element."""
    import numpy as np

    from linac_gen.elements.field_map import FieldMap
    from linac_gen.elements.quadrupole import Quadrupole
    from linac_gen.io.field_map_data import FieldChannel, FieldMapData
    from linac_gen.io.tracewin_geom import Channel
    from linac_gen.surrogates.base import settings_of
    z = np.linspace(0.0, 100.0, 11)
    rf = FieldMapData(z=z, frequency=352.21)
    rf.channels[Channel.RF_E] = FieldChannel(geometry=1, z=z, Fz=np.ones_like(z))
    sol = FieldMapData(z=z, frequency=0.0)
    sol.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=np.ones_like(z))
    cav = FieldMap(name="C", length=100.0, field_data=rf, frequency=352.21)
    sln = FieldMap(name="S", length=100.0, field_data=sol, frequency=0.0)
    q = Quadrupole("Q", length=100.0, gradient=5.0)
    with momentum.setting(True):
        assert settings_of(cav, ())["per_particle_momentum"] is True
        assert "per_particle_momentum" not in settings_of(sln, ())
        assert "per_particle_momentum" not in settings_of(q, ())
    with momentum.setting(False):
        for el in (cav, sln, q):
            assert "per_particle_momentum" not in settings_of(el, ())


def test_env_var_read_at_import(tmp_path):
    """A worker process started with the variable set to 0 begins with the setting off."""
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=f"{_REPO}:{_REPO / 'gui'}", **{momentum.ENV_VAR: "0"})
    out = subprocess.run([sys.executable, "-c", "from linac_gen.core import momentum; print(momentum.enabled())"],
                         capture_output=True, text=True, env=env, cwd=tmp_path, check=True).stdout.strip()
    assert out == "False"
    env[momentum.ENV_VAR] = "1"
    out = subprocess.run([sys.executable, "-c", "from linac_gen.core import momentum; print(momentum.enabled())"],
                         capture_output=True, text=True, env=env, cwd=tmp_path, check=True).stdout.strip()
    assert out == "True"
