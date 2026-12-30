"""The networks of groups of superposed field maps that a run, a study or a comparison finds in use at its start are its own
to its end, and so is the rule for particles outside the trained range, whatever another part of the program registers,
removes or sets meanwhile; and the calculations that go through the field maps whatever is in use."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from linac_gen.surrogates import groups as G
from linac_gen.surrogates import registry
from linac_gen.surrogates import study_check as C
from linac_gen.surrogates.compare import compare_groups
from tests.surrogates.groups_helpers import (
    BUNCHER,
    CORRECTOR,
    EXAMPLE,
    PLAIN,
    load,
    network,
    run,
    use,
    write_deck,
)


@pytest.fixture(autouse=True)
def _outside_rule(monkeypatch):
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")                       # (and what a test sets is undone after it)


def _another(index):
    """The group's network, turning the beam by half a mrad too much in every slice."""
    net = network(index)
    net.arrays["linear"] = net.arrays["linear"].copy()
    net.arrays["linear"][0, 1::G.N_OUT] += 0.5
    return net


#: what the rest of the program may do while a run goes on
CHANGES = {"all are taken out of use": registry.clear,
           "another one takes the place of one": lambda: registry.register_group(_another(PLAIN), "SUPERP_003"),
           "another rule for particles outside": lambda: G.set_outside("network")}


def _start(n: int = 400) -> np.ndarray:
    """A beam with 20 particles outside the trained range in every group: their energy is 0.5 MeV off (trained: 0.35)."""
    start = np.random.default_rng(4).standard_normal((n, 6)) * [1.5, 2.0, 1.5, 2.0, 5.0, 0.01]
    start[:20, 5] = 0.5
    return start


def _same(a, b) -> bool:
    return np.array_equal(a.particles, b.particles) and np.array_equal(a.lost, b.lost)


def _line():
    lattice, beam, _sc = load(400, current=0.0)
    return lattice, beam


@pytest.mark.parametrize("change", CHANGES)
def test_a_run_keeps_what_it_started_with(change):
    lattice, beam = _line()
    use(lattice)
    _r, alone = run(lattice, beam, None, start=_start())
    behind = []

    def meanwhile(_s, i, _n):
        if i == CORRECTOR + 1:                                          # behind the first group
            behind.append(i)
            CHANGES[change]()

    r, end = run(lattice, beam, None, start=_start(), progress_callback=meanwhile)
    assert behind and [q["used"] for q in r.group_networks] == [True] * 3 and _same(end, alone)
    assert [q["through_maps"] for q in r.group_networks] == [20] * 3             # (so the rule matters in each)
    _r, after = run(lattice, beam, None, start=_start())                        # the next one takes what is there then
    assert not _same(after, alone)


@pytest.mark.parametrize("change", CHANGES)
def test_a_study_keeps_the_networks_its_check_saw(change):
    lattice, beam = _line()
    use(lattice)
    check = C.check_design(lattice, beam, mode="mp")
    assert check.use and check.outside == "maps" and set(check.groups) == {"SUPERP_001", "SUPERP_002", "SUPERP_003"}
    with C.study_surrogates(check):
        _r, first = run(lattice, beam, None, start=_start())
        CHANGES[change]()
        r, second = run(lattice, beam, None, start=_start())
    assert _same(first, second) and len(r.group_networks) == 3
    _r, after = run(lattice, beam, None, start=_start())
    assert not _same(after, first)


class _Numbered:
    """As much of a beam as ``_part_of`` asks: particles numbered in their order, every other one lost."""

    def __init__(self, n: int):
        self.particles = np.arange(n, dtype=float)[:, None] * np.ones(6)
        self.lost = np.arange(n) % 2 == 1

    @property
    def n_particles(self) -> int:
        return len(self.particles)


def test_the_check_takes_part_of_a_beam_from_a_file(tmp_path, monkeypatch):
    """A beam from a file has as many particles as the file, whatever the configuration says: the check tracks 10,000 of
    them, the same ones in both of its runs."""
    from linac_gen.io.tracewin_dst import write_dst
    lattice, beam = _line()
    start = np.random.default_rng(2).standard_normal((900, 6)) * [1.5, 2.0, 1.5, 2.0, 5.0, 0.01]
    write_dst(str(tmp_path / "beam.dst"), start, current_mA=0.0, frequency_MHz=350.0, mass_MeV=938.272, w_kin_ref=5.0)
    beam.source, beam.distribution_file = "file", str(tmp_path / "beam.dst")
    use(lattice)
    seen = []

    def track(design, tracked):
        seen.append(tracked.particles.copy())
        from linac_gen.core.simulation import Simulation
        return Simulation(design, tracked, space_charge="off").run()

    monkeypatch.setattr(C, "CHECK_PARTICLES", 250)
    check = C.check_design(lattice, beam, mode="mp", track=track)
    assert check.use and [len(p) for p in seen] == [250, 250] and np.array_equal(*seen)
    monkeypatch.setattr(C, "CHECK_PARTICLES", 10_000)
    seen.clear()
    assert C.check_design(lattice, beam, mode="mp", track=track).use and [len(p) for p in seen] == [900, 900]
    # the part itself: the same particles every time, in their order, with what is lost of them
    b = _Numbered(40)
    part = C._part_of(b, 10)
    again = C._part_of(_Numbered(40), 10)
    assert part is b and len(part.particles) == 10 == len(part.lost) and np.array_equal(part.particles, again.particles)
    assert np.all(np.diff(part.particles[:, 0]) > 0) and np.array_equal(part.lost, part.particles[:, 0] % 2 == 1)
    assert C._part_of(_Numbered(8), 10).n_particles == 8


def test_a_point_of_a_study_has_the_studys_rule():
    """What goes to the workers of a pool with the networks: the rule of the design check, which every point then has."""
    from linac_gen.surrogates import transport
    lattice, _beam = _line()
    use(lattice)
    spec, notes = transport.spec_of_networks(registry.networks_in_use(), "network")
    assert notes == [] and spec.outside == "network" and len(spec.networks) == 3
    registry.clear()
    assert len(transport.install(spec, lattice)) == 3
    G.set_outside("maps")
    registry.register_group(network(PLAIN), "OF_ANOTHER_STUDY")           # (in use in this process, not the study's)
    with transport.as_studied(spec):
        assert G.outside_rule() == "network" and sorted(registry.networks_in_use()) == [f"SUPERP_00{k}" for k in (1, 2, 3)]
    assert G.outside_rule() == "maps"
    nothing, _notes = transport.spec_of_networks({}, "network")
    assert nothing.outside is None and not nothing


def test_a_comparison_keeps_its_networks():
    lattice, beam = _line()
    use(lattice)
    want = compare_groups(lattice, beam)
    seen = []

    def meanwhile(n, i, _total):
        seen.append((n, i))
        if (n, i) == (0, 1):                                            # in the run through the maps
            registry.clear()

    got = compare_groups(lattice, beam, progress_callback=meanwhile)
    assert got.used() == want.used() == 3 and {n for n, _i in seen} == {0, 1}
    assert np.array_equal(got.networks["sigma_x"], want.networks["sigma_x"]) and np.nanmax(np.abs(got.difference("sigma_x"))) > 0.0
    assert registry.list_groups() == {}                                       # and they do not come back
    # two runs through the maps are no comparison
    nothing = compare_groups(lattice, beam)
    assert nothing.used() == 0 and nothing.summary_text().startswith("nothing to compare: no group of superposed maps used")


def test_the_centre_of_the_beam_is_compared_too():
    """A network that steers the beam wrongly has the right sizes."""
    lattice, beam = _line()
    registry.register_group(_another(PLAIN), "SUPERP_003")
    report = compare_groups(lattice, beam)
    assert abs(report.largest("sigma_x")[0]) < 1.0 < 20.0 < abs(report.largest("mean_x")[0]) < 500.0
    assert np.isfinite(report.difference("mean_x")).all()                         # (against the width, not against itself)
    assert "centre x / rms size x" in report.summary_text() and "no space charge" in report.summary_text()


def test_comparing_a_single_maps_weights_leaves_them_alone(monkeypatch):
    """The comparisons of single maps' weights clear those for their first run: the networks of groups stay registered, and
    one that is taken out of use meanwhile does not come back."""
    from linac_gen.surrogates import compare
    seen = []

    def in_a_run(*_a, **_k):
        seen.append((set(registry.list_groups()), registry.networks_in_use()))
        registry.unregister_group("A" if len(seen) % 2 else "B")
        return SimpleRun()

    class SimpleRun:
        s = np.array([0.0, 1.0])
        sigma_x = sigma_y = sigma_phi = sigma_w = np.array([1.0, 1.0])

    monkeypatch.setattr(compare, "_envelope_run", in_a_run)
    monkeypatch.setattr(compare, "_mp_run", in_a_run)
    ones = np.array([1.0, 1.0])
    monkeypatch.setattr(compare, "_extract_mp", lambda res: (np.array([0.0, 1.0]), dict.fromkeys(("x", "y", "z"), ones),
                                                             dict.fromkeys(("nx", "ny"), ones), 100.0 * ones))
    for go in (lambda: compare.compare_envelope(lattice=None, ref=None, init_twiss={}, current=0.0),
               lambda: compare.compare_mp(lattice=None, beam=None)):
        seen.clear()
        for name in "ABC":
            registry.register_group(network(PLAIN), name)
        go()
        assert [q[0] for q in seen] == [{"A", "B", "C"}, {"B", "C"}] and set(registry.list_groups()) == {"C"}
    assert [q[1] for q in seen] == [{}, {}]                              # (and act in neither run of particles)


# ---- through the field maps, whatever is in use ------------------------------------------------------------------------------------
def test_through_the_field_maps(monkeypatch):
    from linac_gen.tracking.tracker import through_field_maps
    lattice, beam = _line()
    _r, maps = run(lattice, beam, None)
    use(lattice)
    _r, nets = run(lattice, beam, None)
    assert not _same(nets, maps)
    for _twice in range(2):
        with through_field_maps():
            r, end = run(lattice, beam, None)
            assert registry.networks_in_use() == {}
        assert _same(end, maps) and r.group_networks == ()
    _r, end = run(lattice, beam, None)
    assert _same(end, nets)
    # nothing is loaded for it
    monkeypatch.delitem(sys.modules, "linac_gen.surrogates.registry")
    with through_field_maps():
        assert "linac_gen.surrogates.registry" not in sys.modules


class _Reached(Exception):
    pass


def test_a_tune_footprint_and_an_orbit_correction_go_through_the_maps(monkeypatch):
    """No design check covers them, and their answers do not say what was used."""
    from linac_gen.analysis.footprint import tune_footprint
    from linac_gen.errors.correction import apply_correction
    from linac_gen.matching import periodic
    lattice, _beam = _line()
    use(lattice)

    def tracked(*_a, **_k):
        raise _Reached(registry.networks_in_use())

    monkeypatch.setattr(periodic, "find_matched_period_sigma", tracked)
    for _twice in range(2):
        with pytest.raises(_Reached) as found:
            tune_footprint(lattice, None, None, {}, 1.0)
        assert found.value.args == ({},)
    from linac_gen.elements.marker import Marker
    from linac_gen.elements.steerer import Steerer
    steerer, monitor = Steerer("STEER_1"), Marker("BPM_1")
    lattice.elements = [steerer, *lattice.elements, monitor]
    with pytest.raises(_Reached) as found:
        apply_correction(lattice, tracked, steerers=[steerer], bpms=[monitor])
    assert found.value.args == ({},) and len(registry.networks_in_use()) == 3


def test_a_parameter_study_in_this_process_goes_through_the_maps(tmp_path):
    """Its points in a pool know no networks; run one after the other in this process they are the same points, whatever
    is registered here.  (No design check stands behind a parameter study.)"""
    from linac_gen.study import ParamSpec, StudyManager, StudySpec
    project = write_deck(tmp_path / "deck", n=300)
    rows = {}
    for name in ("plain", "with"):
        registry.clear()
        if name == "with":
            for group, index in (("SUPERP_001", CORRECTOR), ("SUPERP_002", BUNCHER), ("SUPERP_003", PLAIN)):
                registry.register_group(network(index), group)
        spec = StudySpec(name=name, input=str(project), mode="mp", strategy="grid",
                         parameters=[ParamSpec(selector="@5.gradient", values=[0.6, 1.0])])
        StudyManager.create(tmp_path / name, spec).run(serial=True)
        rows[name] = [json.loads(f.read_text())["metrics"]["sigma_x"]
                      for f in sorted((tmp_path / name / "runs").glob("*/status.json"))]
    assert rows["with"] == rows["plain"] and len(set(rows["plain"])) == 2 and len(registry.list_groups()) == 3


def test_a_campaign_in_this_process_without_networks_of_its_own(tmp_path, monkeypatch):
    """A campaign's runs have the networks its command checked (``surrogates``); without, they go through the field maps
    here as in a pool's workers."""
    import shutil

    from linac_gen.parallel import scan_pool
    from linac_gen.reliability.campaign import ReliabilityCampaign
    from linac_gen.reliability.spec import default_spec
    from linac_gen.surrogates import transport
    demo = EXAMPLE.parent / "reliability_demo"
    for name in ("reliability_demo.dat", "reliability_demo.lgproj", "circuits.json"):
        shutil.copy2(demo / name, tmp_path / name)
    c = ReliabilityCampaign.create(tmp_path / "campaign", default_spec(
        str(tmp_path / "reliability_demo.lgproj"), preset="quick", name="t", circuits="circuits.json",
        landmarks={"treaty_element": "BPM_003"}))
    registry.register_group(network(PLAIN), "SUPERP_003")
    seen = []
    monkeypatch.setattr(scan_pool, "run_scan_points_serial", lambda points, **_k: seen.append(sorted(registry.networks_in_use())))
    item = {"id": "x", "leg": "faults", "kind": "fault", "case_id": "x", "mode": "mp", "seed": 42, "overrides": []}
    ask = {"max_workers": 1, "serial": True, "progress_cb": None, "should_stop": None, "leg": "faults", "phase": "x",
           "counters": {"done": 0, "failed": 0, "total": 1}}
    assert c._run_points([item], **ask) and seen == [[]]
    c.surrogates, _notes = transport.spec_of_networks(registry.networks_in_use())
    assert c._run_points([item], **ask) and seen == [[], ["SUPERP_003"]]


# ---- bunch trains --------------------------------------------------------------------------------------------------------------------
def test_the_bunches_of_a_train_have_the_same_networks(tmp_path, monkeypatch):
    """A train's bunches one by one, in this process or in workers: the same, with the networks in use when it started.  The
    second group is loaded by the beam: its cavity has another amplitude and phase for every bunch."""
    from linac_gen.cli import common
    from linac_gen.train.config import PulsePattern, TrainConfig, TrainPhysics
    from linac_gen.train.driver import run_train
    monkeypatch.setenv("LINAC_GEN_FFT_WORKERS", "1")                     # (as in the workers)
    project = write_deck(tmp_path, n=200)
    side = tmp_path / "cavities.json"
    side.write_text(json.dumps({"SUPERP_002": {"r_over_q": 2.0e4, "q_loaded": 1.0e6, "v_design_MV": 0.1, "phi_s_deg": -90.0}}))
    names = {"SUPERP_001": CORRECTOR, "SUPERP_002": BUNCHER, "SUPERP_003": PLAIN}

    def train(networks, meanwhile=None, **options):
        lattice, beam, conv = common.load_input(str(project))
        lattice.step_config = common.make_step_config(conv, {})
        registry.clear()
        for name in networks:
            registry.register_group(network(names[name]), name)
        what = TrainConfig(bunch_frequency_MHz=350.0, pattern=PulsePattern.from_rle("1*8"), mode="hybrid",
                           physics=TrainPhysics(beam_loading=True), cavity_params=str(side), select_bunches=[0, 7])
        res = run_train(lattice, beam, what, sc_config=common.make_sc_config(beam, conv, {"nx": 16}),
                        lattice_path=str(tmp_path / "line.dat"), progress_callback=meanwhile, **options)
        return {slot: [np.asarray(getattr(r, k), dtype=float) for k in ("sigma_x", "sigma_y", "sigma_phi", "ref_w_kin")]
                for slot, r in res.replay_bunches.items()}

    here = train(names)
    changed = train(names, meanwhile=lambda *_a: registry.clear())
    workers = train(names, replay_parallel=True, max_workers=2)
    maps = train(())
    assert sorted(here) == sorted(changed) == sorted(workers) == sorted(maps) == [0, 7]
    for slot in here:
        for a, b, c, m in zip(here[slot], changed[slot], workers[slot], maps[slot], strict=True):
            assert np.array_equal(a, b) and np.array_equal(a, c)
            assert np.allclose(a, m, rtol=0.01)
        assert not np.array_equal(here[slot][0], maps[slot][0])
    assert abs(here[7][3][-1] - here[0][3][-1]) > 1e-4                         # (MeV) the loading is seen


# ---- what comes in use while a calculation goes on -----------------------------------------------------------------------------------
def test_through_the_field_maps_whatever_comes_in_use(monkeypatch):
    """Nothing is in use when it starts, and the registry may not even be loaded: what another part of the program puts in
    use while it goes on is not its runs' either."""
    from linac_gen.tracking.tracker import through_field_maps
    lattice, beam = _line()
    _r, maps = run(lattice, beam, None, start=_start())
    for loaded in (True, False):
        registry.clear()
        if not loaded:
            monkeypatch.delitem(sys.modules, "linac_gen.surrogates.registry")
        with through_field_maps():
            if not loaded:                                                # (as its first run would have loaded it)
                monkeypatch.setitem(sys.modules, "linac_gen.surrogates.registry", registry)
            use(lattice)
            r, end = run(lattice, beam, None, start=_start())
            assert _same(end, maps) and r.group_networks == ()
        r, end = run(lattice, beam, None, start=_start())
        assert not _same(end, maps) and len(r.group_networks) == 3


def test_through_the_field_maps_costs_nothing_where_no_network_can_be():
    """A tune footprint or an orbit correction in a program that has no networks does not load them, nor torch."""
    import os
    import subprocess
    code = ("import sys\n"
            "from linac_gen.tracking.tracker import through_field_maps\n"
            "with through_field_maps():\n"
            "    pass\n"
            "assert 'linac_gen.surrogates.registry' not in sys.modules and 'torch' not in sys.modules\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=os.pathsep.join(q for q in sys.path if q)))
    assert done.returncode == 0, done.stderr[-600:]


def test_a_study_has_the_rule_and_the_networks_of_its_check_and_nothing_else():
    lattice, beam = _line()
    use(lattice)
    G.set_outside("network")
    check = C.check_design(lattice, beam, mode="mp")
    assert check.use and check.outside == "network"
    G.set_outside("maps")
    registry.unregister_group("SUPERP_002")
    assert not registry.is_suspended()
    with C.study_surrogates(check):
        assert G.outside_rule() == "network" and len(registry.networks_in_use()) == 3
        assert registry.is_suspended()                                    # (the weights of single maps: none in such a study)
    assert G.outside_rule() == "maps" and len(registry.networks_in_use()) == 2 and not registry.is_suspended()


def test_a_choice_inside_a_choice_cannot_widen_it():
    lattice, _beam = _line()
    use(lattice)
    with registry.groups_only(("SUPERP_001",)):
        with registry.groups_only(("SUPERP_001", "SUPERP_003")):          # (by names)
            assert list(registry.networks_in_use()) == ["SUPERP_001"]
        with registry.groups_only(dict(registry.list_groups())):          # (by networks)
            assert list(registry.networks_in_use()) == ["SUPERP_001"]
        assert list(registry.networks_in_use()) == ["SUPERP_001"]
    assert len(registry.networks_in_use()) == 3


def test_a_match_goes_through_the_field_maps_whatever_comes_in_use():
    from linac_gen.matching.engine import _surrogates_decided_once
    lattice, beam = _line()
    seen = []

    def matching(_lattice, _beam):
        registry.register_group(network(PLAIN), "SUPERP_003")             # (as another thread does, while it runs)
        seen.append(dict(registry.networks_in_use()))
        return "its result"

    assert _surrogates_decided_once(matching)(lattice, beam) == "its result" and seen == [{}]
    assert list(registry.networks_in_use()) == ["SUPERP_003"]


def test_a_failure_study_of_a_file_without_networks_of_its_own(tmp_path):
    """Run in this process it is the study its pool would make, which knows no networks."""
    from linac_gen.cli import common
    from linac_gen.failures import FailureKind, FailureStudy, enumerate_scenarios
    project = write_deck(tmp_path, n=300)
    scenarios, classes, names = enumerate_scenarios(common.load_input(str(project))[0], kind=FailureKind.OFF,
                                                    combination="single")
    rows = []
    for used in (False, True):
        registry.clear()
        if used:
            for group, index in (("SUPERP_001", CORRECTOR), ("SUPERP_002", BUNCHER), ("SUPERP_003", PLAIN)):
                registry.register_group(network(index), group)
        r = FailureStudy(str(project), mode="mp").run(scenarios[:1], names, classes, serial=True)
        rows.append([r.baseline["sigma_x"], r.impacts[0].metrics["sigma_x"]])
    assert rows[0] == rows[1] and rows[0][0] != rows[0][1] and len(registry.list_groups()) == 3


def test_an_error_study_started_before_the_registry_was_loaded(monkeypatch):
    """Nothing can be in use then, and no check is made: what comes in use while its seeds run is not theirs."""
    from linac_gen.errors.error_model import ErrorStudy
    lattice, beam = _line()
    real = ErrorStudy._seed_loop

    def study(early: bool):
        s = ErrorStudy(G.copy_lattice(lattice), beam, n_seeds=2, mode="mp")
        s.add_error("SUPERP_*", "dx", sigma=0.15)
        if early:
            def loop(self, *args, **kwargs):                              # (its first run would have loaded it)
                monkeypatch.setitem(sys.modules, "linac_gen.surrogates.registry", registry)
                use(lattice)
                return real(self, *args, **kwargs)
            monkeypatch.setattr(ErrorStudy, "_seed_loop", loop)
            monkeypatch.delitem(sys.modules, "linac_gen.surrogates.registry")
        return [np.asarray(r.sigma_x) for r in s.run()._recorders]

    maps = study(False)
    early = study(True)
    assert len(registry.list_groups()) == 3 and all(np.array_equal(a, b) for a, b in zip(maps, early, strict=True))


def test_the_rule_is_the_one_a_comparison_and_a_check_start_with():
    lattice, beam = _line()
    use(lattice)
    report = compare_groups(lattice, beam, progress_callback=lambda _run, _i, _n: G.set_outside("network"))
    assert [q["outside"] for q in report.said] == ["maps"] * 3
    G.set_outside("maps")

    made = []

    def track(design, tracked):
        from linac_gen.core.simulation import Simulation
        G.set_outside("network")
        made.append(Simulation(design, tracked, space_charge="off").run())
        return made[-1]

    check = C.check_design(lattice, beam, mode="mp", track=track)
    assert check.use and check.outside == "maps" and [q["outside"] for q in made[1].group_networks] == ["maps"] * 3
    with registry.groups_only(()):                                        # (inside a calculation that goes through the maps)
        assert "this calculation goes through the field maps" in C.check_design(lattice, beam, mode="mp").note


def test_a_difference_is_the_networks_against_the_maps():
    from linac_gen.surrogates.compare import CompareGroupsReport
    maps = {"sigma_x": np.array([1.0, 2.0, 0.0]), "mean_x": np.array([0.0, 0.1, 0.0])}
    nets = {"sigma_x": np.array([1.01, 1.94, 0.0]), "mean_x": np.array([0.02, 0.1, 0.0])}
    report = CompareGroupsReport(s=np.arange(3.0), names=["a", "b", "c"], maps=maps, networks=nets, wall_maps_s=2.0,
                                 wall_networks_s=1.0, particles=10, current_mA=0.0)
    size, centre = report.difference("sigma_x"), report.difference("mean_x")
    assert size[:2] == pytest.approx([1.0, -3.0]) and np.isnan(size[2])              # (per cent; nothing left: nothing)
    # the largest: in size, whichever way; where, and in which element
    assert report.largest("sigma_x") == (pytest.approx(-3.0), 1.0, "b") and report.largest("mean_x")[1:] == (0.0, "a")
    assert centre[:2] == pytest.approx([2.0, 0.0]) and np.isnan(centre[2])           # (per cent of the rms size there)


def test_a_comparison_has_the_space_charge_it_is_given():
    lattice, beam, sc = load(300)
    use(lattice)
    with_it, without = compare_groups(lattice, beam, sc_config=sc), compare_groups(lattice, beam)
    assert with_it.space_charge and not without.space_charge and with_it.used() == without.used() == 3
    for report in (with_it, without):                                    # the same particles both ways
        assert all(report.maps[key][0] == report.networks[key][0] for key in ("sigma_x", "sigma_y", "sigma_phi", "mean_x"))
    for runs in ("maps", "networks"):
        a, b = getattr(with_it, runs)["sigma_x"][-1], getattr(without, runs)["sigma_x"][-1]
        assert abs(a / b - 1.0) > 0.02, (runs, a, b)


def test_a_design_that_loses_the_whole_beam():
    lattice, beam = _line()
    use(lattice)
    lattice.elements[-1].aperture = 1e-6
    check = C.check_design(lattice, beam, mode="mp")
    assert not check.use and check.note == "surrogates not used: the design lattice loses the whole beam"


def test_suspended_is_for_the_networks_and_for_the_weights_of_single_maps():
    lattice, _beam = _line()
    use(lattice)
    assert not registry.is_suspended() and len(registry.networks_in_use()) == 3
    with registry.suspended():
        assert registry.is_suspended() and not registry.networks_in_use()
    assert not registry.is_suspended() and len(registry.networks_in_use()) == 3


def test_a_check_that_is_stopped_in_its_second_run(monkeypatch):
    lattice, beam = _line()
    use(lattice)
    state, real = {"stop": False}, registry.networks_only

    def only(*a, **k):                                                    # the stop comes as the run with the networks begins
        state["stop"] = True
        return real(*a, **k)

    monkeypatch.setattr(registry, "networks_only", only)
    check = C.check_design(lattice, beam, mode="mp", should_stop=lambda: state["stop"])
    assert state["stop"] and not check.use and check.note == "surrogates not used: the study was stopped"


def test_a_check_makes_no_more_particles_than_it_tracks(monkeypatch):
    from linac_gen.distributions import factory
    lattice, beam = _line()
    use(lattice)
    made, real, tracked = [], factory.create_beam, []

    def create(config, **more):
        made.append(int(config.n_particles))
        return real(config, **more)

    def track(design, particles):
        from linac_gen.core.simulation import Simulation
        tracked.append(particles.n_particles)
        return Simulation(design, particles, space_charge="off").run()

    monkeypatch.setattr(factory, "create_beam", create)
    monkeypatch.setattr(C, "CHECK_PARTICLES", 150)
    assert beam.n_particles == 400 and C.check_design(lattice, beam, mode="mp", track=track).use
    assert made == [150, 150] and tracked == [150, 150] and beam.n_particles == 400


def test_a_check_compares_how_much_of_the_beam_is_left(monkeypatch):
    lattice, beam = _line()
    use(lattice)
    values, real = [], C._mp_exit_values

    def exit_values(recorder):
        values.append(dict(real(recorder)))
        if len(values) == 2:               # with the networks: every size as through the maps, a fifth of the beam less
            return {**values[0], "left": values[0]["left"] - 0.2}
        return values[-1]

    monkeypatch.setattr(C, "_mp_exit_values", exit_values)
    check = C.check_design(lattice, beam, mode="mp")
    assert len(values) == 2 and not check.use
    assert ("the exit left with the networks of 3 groups of superposed maps differs from the run through the field maps by "
            "0.2 (limit ") in check.note


def test_a_number_that_is_none_is_no_agreement(monkeypatch):
    import math
    assert C._apart(2.0, 2.2) == pytest.approx(0.1) and C._apart(0.0, 0.0) == 0.0 and C._apart(0.0, 1e-3) == math.inf
    assert C._apart(1.0, math.nan) == math.inf and C._apart(math.nan, 1.0) == math.inf
    lattice, beam = _line()
    use(lattice)
    values, real = [], C._mp_exit_values

    def exit_values(recorder):
        values.append(dict(real(recorder)))
        return {**values[-1], "sigma_x": math.nan} if len(values) == 2 else values[-1]

    monkeypatch.setattr(C, "_mp_exit_values", exit_values)
    check = C.check_design(lattice, beam, mode="mp")
    assert len(values) == 2 and not check.use and "the exit sigma_x with the networks" in check.note
