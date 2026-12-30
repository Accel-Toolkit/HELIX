"""Studies with the networks of groups of superposed field maps: the check on the design lattice, the processes of the
scan pool, the error study, the failure study, a match."""
from __future__ import annotations

import copy
import shutil
import warnings

import numpy as np
import pytest

from linac_gen.cli import common
from linac_gen.surrogates import groups as G
from linac_gen.surrogates import registry, transport
from linac_gen.surrogates import study_check as C
from tests.surrogates.groups_helpers import (
    BUNCHER,
    CORRECTOR,
    PLAIN,
    load,
    network,
    networks_folder,
    use,
    write_deck,
)

GOOD = 0.01


@pytest.fixture(autouse=True)
def _outside_rule(monkeypatch):
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")                       # (and what a test sets is undone after it)


# ---- the check on the design lattice ---------------------------------------------------------------------------------------------
def test_the_design_lattice_decides():
    lattice, beam, sc = load(1500)
    use(lattice)

    def state():
        groups = [e for e in lattice.elements if G.is_group(e)]
        return [(e._z_cursor, e._step_idx, len(e._z_history)) for e in groups]

    before = state()
    check = C.check_design(lattice, beam, mode="mp", sc_config=sc)
    assert check.use and set(check.groups) == {"SUPERP_001", "SUPERP_002", "SUPERP_003"}
    assert state() == before == [(0.0, 0, 0)] * 3                                # (its runs are on a copy)
    assert check.note.startswith("surrogates used: networks for 3 of 3 groups of superposed maps")
    assert set(check.diffs) == {*C.EXIT_KEYS, "left"} and 0.0 < check.worst <= C.GROUP_TOLERANCE
    # a limit no network meets
    check = C.check_design(lattice, beam, mode="mp", sc_config=sc, tolerance=1e-7)
    assert not check.use and "differs from the run through the field maps by" in check.note and check.groups == {}


def test_a_wrong_network_is_not_used_in_a_study():
    lattice, beam, _sc = load(1000, current=0.0)
    bad = network(PLAIN)
    bad.arrays["linear"] = bad.arrays["linear"].copy()
    bad.arrays["linear"][0, 6 * 1 + 4::G.N_OUT] += 0.02
    registry.register_group(bad, lattice.elements[PLAIN].name)
    check = C.check_design(lattice, beam, mode="mp")
    assert not check.use and check.worst > C.GROUP_TOLERANCE


def test_a_study_uses_only_what_the_design_lattice_used():
    """One group is set outside its training: the study goes through its maps throughout, without a word per run, and
    uses the networks of the others."""
    lattice, beam, _sc = load(1000, current=0.0)
    lattice.elements[CORRECTOR].children[0][1].kb *= 1.3
    use(lattice)
    with pytest.warns(UserWarning, match="FMAP_001"):
        check = C.check_design(lattice, beam, mode="mp")
    assert check.use and set(check.groups) == {"SUPERP_002", "SUPERP_003"}
    assert "through their field maps: SUPERP_001" in check.note
    with C.study_surrogates(check):
        assert registry.group_for(lattice.elements[BUNCHER]) is not None
        assert registry.group_for(lattice.elements[CORRECTOR]) is None
    assert registry.group_for(lattice.elements[CORRECTOR]) is not None


def test_no_check_without_networks_and_after_a_stop():
    lattice, beam, _sc = load(200, current=0.0)
    assert C.check_design(lattice, beam, mode="mp").note == ""
    registry.register_group(network(PLAIN), "ANOTHER")
    assert "no network is registered for a group" in C.check_design(lattice, beam, mode="mp").note
    use(lattice)
    check = C.check_design(lattice, beam, mode="mp", should_stop=lambda: True)
    assert not check.use and "stopped" in check.note


# ---- the scan pool ------------------------------------------------------------------------------------------------------------------
def _points(project, spec, values=(-5.0, 0.0, 5.0)):
    return [common.build_scan_point(project, element_overrides=(("@5.gradient", v),), mode="mp", notes=[],
                                    surrogates=spec) for v in values]


def _study_spec(project, folder=None):
    lattice, beam, _conv = common.load_input(str(project))
    design = common.build_scan_point(project, mode="mp", notes=[])
    return transport.study_spec(lattice, beam, common.lattice_file_of(project), [str(folder or networks_folder())],
                                mode="mp", point=design)


def _values(row):
    return np.array([row[k] for k in ("sigma_x", "sigma_y", "sigma_phi", "sigma_w", "transmission", "ref_w_kin")])


def test_the_pools_workers_give_what_a_serial_scan_gives(tmp_path):
    from linac_gen.parallel.scan_pool import run_scan_points, run_scan_points_serial
    project = write_deck(tmp_path)
    check, spec, notes = _study_spec(project)
    assert check.use and notes == [] and [e.element_name for e in spec.networks] == ["SUPERP_001", "SUPERP_002", "SUPERP_003"]
    assert spec.mode == "mp" and bool(spec)
    with registry.kept():
        serial = run_scan_points_serial(_points(project, spec))
    pooled = run_scan_points(_points(project, spec), max_workers=2)
    registry.clear()
    maps = run_scan_points_serial(_points(project, None))
    for s, p, m in zip(serial, pooled, maps, strict=True):
        assert np.array_equal(_values(s), _values(p))
        assert s["surrogate_calls"] == p["surrogate_calls"] == 3 and "surrogate_calls" not in m
        assert np.abs(_values(s) / _values(m) - 1.0).max() < GOOD
    assert np.ptp([m["sigma_x"] for m in maps]) > 0.02 * maps[0]["sigma_x"]             # the scan does something


def test_a_setting_outside_the_training_in_a_scan(tmp_path):
    """The point of the scan that leaves the trained range goes through the maps in the workers: there the same as
    without networks to the last bit in its group, and counted."""
    from linac_gen.parallel.scan_pool import run_scan_points
    project = write_deck(tmp_path, n=300)
    _check, spec, _notes = _study_spec(project)
    points = [common.build_scan_point(project, element_overrides=(("@3.1.kb", v),), mode="mp", notes=[], surrogates=spec)
              for v in (17.5, 25.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inside, outside = run_scan_points(points, max_workers=2)
    assert inside["surrogate_calls"] == 3 and outside["surrogate_calls"] == 2
    assert sum(outside["surrogate_refused"].values()) == 1


def test_a_worker_reads_only_the_studys_networks(tmp_path):
    folder = tmp_path / "networks"
    shutil.copytree(networks_folder(), folder)
    project = write_deck(tmp_path / "deck", n=200)
    _check, spec, _notes = _study_spec(project, folder)
    lattice, _beam, _conv = common.load_input(str(project))
    assert len(transport.install(spec, lattice)) == 3 and set(registry.list_groups()) == {
        "SUPERP_001", "SUPERP_002", "SUPERP_003"}
    # one is trained again while the study runs, one is gone: no points of two kinds in one study
    first, second = (transport.Path(e.folder) for e in spec.networks[:2])
    text, weights = (first / "metadata.json").read_text(), (second / "network.npz").read_bytes()
    (first / "metadata.json").write_text(text + " ")
    transport._LOADED.clear()
    with pytest.raises(RuntimeError, match="SUPERP_001: the network in .* changed since the study loaded it"):
        transport.install(spec, lattice)
    (first / "metadata.json").write_text(text)
    (second / "network.npz").unlink()
    transport._LOADED.clear()
    with pytest.raises(RuntimeError, match="SUPERP_002: .*could not be read"):
        transport.install(spec, lattice)
    (second / "network.npz").write_bytes(weights)
    transport._LOADED.clear()
    assert len(transport.install(spec, lattice)) == 3
    transport._LOADED.clear()


def test_what_load_networks_says(tmp_path):
    lattice, beam, _sc = load(100)
    (note,) = transport.load_networks(lattice, beam, [str(tmp_path / "none")])
    assert "does not exist" in note
    (note,) = transport.load_networks(lattice, beam, [str(tmp_path)])
    assert "no network for a group of superposed maps in it" in note
    lattice.elements[PLAIN].children[0][1].kb *= 1.3
    (note,) = transport.load_networks(lattice, beam, [str(networks_folder())])
    assert note.startswith("SUPERP_003: through its field maps: FMAP_009")
    assert set(registry.list_groups()) == {"SUPERP_001", "SUPERP_002"}
    lattice.elements = lattice.elements[:2]
    assert "no group of superposed field maps" in transport.load_networks(lattice, beam, ["auto"])[0]


# ---- error, failure and matching studies ------------------------------------------------------------------------------------------------
def test_an_error_study_with_networks():
    from linac_gen.errors.error_model import ErrorStudy
    lattice, beam, sc = load(800)

    def study():
        s = ErrorStudy(copy.deepcopy(lattice), beam, n_seeds=3, sc_config=sc, mode="mp")
        s.add_error("SUPERP_*", "dx", sigma=0.15)
        s.add_error("SUPERP_*", "dy", sigma=0.15)
        s.add_error("SUPERP_001", "field_rel", sigma=0.02)
        s.add_beam_error("energy", sigma=0.005)
        return s.run()

    maps = study()
    use(lattice)
    nets = study()
    assert nets.surrogates.use and nets.surrogate_calls == [3, 3, 3]
    # (the check of some seeds against native runs and the corrected exit values are an envelope study's)
    assert nets.native_check is None and nets.exit_raw is None and nets.exit_corrected is None
    assert not getattr(maps, "surrogates", None) or not maps.surrogates.use
    for a, b in zip(maps._recorders, nets._recorders, strict=True):
        assert np.abs(np.asarray(b.sigma_x) / np.asarray(a.sigma_x) - 1.0).max() < GOOD
        assert np.abs(np.asarray(b.centroid)[:, [0, 2]] - np.asarray(a.centroid)[:, [0, 2]]).max() < 0.02
        assert np.array_equal(a.ref_w_kin, b.ref_w_kin)
    centres = np.array([np.asarray(r.centroid)[-1, 0] for r in maps._recorders])
    assert np.ptp(centres) > 0.05                                                   # (mm) the errors do something


def test_an_error_study_beyond_the_training_says_so():
    from linac_gen.errors.error_model import ErrorStudy
    lattice, beam, _sc = load(200, current=0.0)
    use(lattice)
    s = ErrorStudy(lattice, beam, n_seeds=3, mode="mp")
    s.add_error("SUPERP_001", "field_rel", distribution="uniform", half_width=0.6)
    with pytest.warns(UserWarning, match="outside their trained range"):
        r = s.run()
    assert r.surrogates.use and min(r.surrogate_calls) == 2


def test_a_failure_study_with_networks(tmp_path):
    from linac_gen.failures import FailureKind, FailureStudy, enumerate_scenarios
    project = write_deck(tmp_path)
    lattice, _beam, _conv = common.load_input(str(project))
    scenarios, classes, names = enumerate_scenarios(lattice, kind=FailureKind.OFF, combination="single")
    assert [n for n in names if n.startswith("QUAD")] == ["QUAD_001", "QUAD_002"]
    _check, spec, _notes = _study_spec(project)

    def sweep(surrogates, workers):
        with registry.kept():
            s = FailureStudy(str(project), mode="mp", surrogates=surrogates)
            return s.run(scenarios, names, classes, max_workers=workers, serial=workers == 1)

    maps, pooled = sweep(None, 1), sweep(spec, 2)
    assert len(pooled.impacts) == len(maps.impacts) == len(scenarios)
    for a, b in zip(maps.impacts, pooled.impacts, strict=True):
        assert a.label == b.label and a.criticality > 0.0
        assert b.criticality == pytest.approx(a.criticality, rel=0.05, abs=0.01)
        assert b.metrics["sigma_x"] == pytest.approx(a.metrics["sigma_x"], rel=GOOD)


def test_the_windows_failure_study_checks_with_its_own_steps():
    """A failure study in memory takes the default steps, 50 space-charge kicks per metre; the networks are for 40: it
    says so and goes through the maps."""
    from linac_gen.failures import FailureStudy
    lattice, beam, _sc = load(200, current=0.0)
    use(lattice)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = FailureStudy(lattice=lattice, beam_config=beam, mode="mp").check_surrogates()
    assert not check.use and "space-charge kicks in it, the training had" in check.note


def test_a_match_goes_through_the_maps():
    from linac_gen.matching.engine import _surrogates_decided_once
    lattice, beam, _sc = load(100)
    use(lattice)
    asked = []
    _surrogates_decided_once(lambda lat, _beam: asked.append(registry.group_for(lat.elements[PLAIN])))(lattice, beam)
    assert asked == [None] and registry.group_for(lattice.elements[PLAIN]) is not None


def test_the_workers_get_the_networks_the_check_used(tmp_path):
    """A network that is in use but refused when the design run meets it (here: another version's, which fails its check
    at first use) is not one of the study's: its group goes through the maps in every run, and the workers do not get it."""
    project = write_deck(tmp_path / "deck")
    root = tmp_path / "networks"
    shutil.copytree(networks_folder(), root, ignore=shutil.ignore_patterns("*.json.tmp"))
    there = next(f for f in root.iterdir() if f.is_dir() and G.load_network(f).name == "SUPERP_003")
    wrong = G.load_network(there)
    wrong.arrays = {k: v.copy() for k, v in wrong.arrays.items()}
    wrong.arrays["linear"][0, 1::G.N_OUT] += 0.5
    wrong.meta["helix_version"] = "1.0.0"
    wrong.save(there)
    with pytest.warns(UserWarning, match="SUPERP_003: through its field maps, not its network: HELIX 1.0.0 trained it"):
        check, spec, _notes = _study_spec(project, root)
    assert check.use and sorted(check.groups) == ["SUPERP_001", "SUPERP_002"]
    assert sorted(entry.element_name for entry in spec.networks) == ["SUPERP_001", "SUPERP_002"]


def test_the_workers_get_the_rule_of_the_check(tmp_path, monkeypatch):
    monkeypatch.setenv(G.OUTSIDE_ENV, "network")
    check, spec, _notes = _study_spec(write_deck(tmp_path / "deck"))
    assert check.use and check.outside == "network" == spec.outside
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")
    check, spec, _notes = _study_spec(write_deck(tmp_path / "again"))
    assert check.use and check.outside == "maps" == spec.outside


def test_the_design_run_of_a_study_has_its_space_charge(tmp_path, monkeypatch):
    import json
    seen, real = [], C.check_design

    def check(lattice, beam, **more):
        seen.append(more.get("sc_config"))
        return real(lattice, beam, **more)

    monkeypatch.setattr(C, "check_design", check)
    project = write_deck(tmp_path / "deck")
    assert _study_spec(project)[0].use and type(seen[0]).__name__ == "SpaceChargeConfig" and seen[0].nx == 16
    # and none where the beam has no current
    values = json.loads(project.read_text())
    assert values["beam"]["current"] > 0.0
    values["beam"]["current"] = 0.0
    project.write_text(json.dumps(values))
    assert _study_spec(project)[0].use and seen[1] is None


def test_the_workers_get_the_whole_path_of_a_network(monkeypatch):
    """A folder given from where the program was started: the workers may be somewhere else."""
    from pathlib import Path
    whole = Path(network(PLAIN).folder).resolve()
    net = copy.copy(network(PLAIN))
    net.folder = whole.name
    monkeypatch.chdir(whole.parent)
    spec, notes = transport.spec_of_networks({"SUPERP_003": net})
    assert notes == [] and [(q.element_name, q.folder) for q in spec.networks] == [("SUPERP_003", str(whole))]


def test_a_worker_reads_a_network_once(tmp_path, monkeypatch):
    project = write_deck(tmp_path / "deck")
    _check, spec, _notes = _study_spec(project)
    read, real = [], transport._read_network

    def counted(entry):
        read.append(entry.element_name)
        return real(entry)

    monkeypatch.setattr(transport, "_LOADED", {})
    monkeypatch.setattr(transport, "_read_network", counted)
    lattice, _beam, _conv = common.load_input(str(project))
    for _point in range(3):
        registry.clear()
        assert len(transport.install(spec, lattice)) == 3
    assert sorted(read) == ["SUPERP_001", "SUPERP_002", "SUPERP_003"]


def test_the_design_run_of_a_study_has_the_push_of_its_points(tmp_path, monkeypatch):
    """Not that of the process that happens to make the check."""
    from linac_gen.core import momentum
    seen, real = [], C.check_design

    def check(lattice, beam, **more):
        seen.append(momentum.enabled())
        return real(lattice, beam, **more)

    monkeypatch.setattr(C, "check_design", check)
    project = write_deck(tmp_path / "deck")
    lattice, beam, _conv = common.load_input(str(project))
    design = common.build_scan_point(project, mode="mp", notes=[])
    assert design.per_particle_momentum and momentum.enabled()
    with momentum.setting(False):
        found = transport.study_spec(lattice, beam, common.lattice_file_of(project), [str(networks_folder())], mode="mp",
                                     point=design)
        assert not momentum.enabled()
    assert found[0].use and seen == [True]


def test_a_worker_has_the_steps_of_its_point(tmp_path):
    from linac_gen.parallel.scan_pool import worker_step_config
    design = common.build_scan_point(write_deck(tmp_path / "deck"), mode="mp", notes=[])
    steps = worker_step_config(design)
    assert design.step1 > 0 and design.step2 > 0
    assert (steps.integration_steps_per_metre, steps.sc_steps_per_metre) == (float(design.step1), float(design.step2))


def test_a_campaigns_run_in_the_other_mode_takes_no_networks(tmp_path):
    from types import SimpleNamespace

    from linac_gen.reliability.points import make_point
    project = write_deck(tmp_path / "deck")
    _check, spec, _notes = _study_spec(project)
    campaign = SimpleNamespace(beam={}, sc={}, numerics={}, forward={})
    assert spec.mode == "mp" and make_point(campaign, str(project), mode="mp", surrogates=spec).surrogates == spec
    assert make_point(campaign, str(project), mode="envelope", surrogates=spec).surrogates is None
