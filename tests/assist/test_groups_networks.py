"""The assistant's tools on a lattice with groups of superposed field maps whose networks are in use: a multiparticle run
says what they did; a study the assistant runs goes through the field maps, in this process as in its workers, and says
so."""
from __future__ import annotations

import pytest

from linac_gen.assist.tools import TOOLS, WorkContext, _through_maps
from linac_gen.cli import common
from linac_gen.surrogates import groups as G
from linac_gen.surrogates import registry
from tests.surrogates.groups_helpers import BUNCHER, CORRECTOR, PLAIN, network, write_deck

#: the groups, and where the example without the deck's extra magnets has them
GROUPS = {"SUPERP_001": CORRECTOR, "SUPERP_002": BUNCHER, "SUPERP_003": PLAIN}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")
    registry.clear()
    yield
    registry.clear()


@pytest.fixture
def ctx(tmp_path):
    project = write_deck(tmp_path, n=300)
    lattice, beam, conv = common.load_input(str(project))
    lattice.step_config = common.make_step_config(conv, {})
    beam.current = 0.0
    c = WorkContext()
    c.lattice, c.beam_config, c.lattice_path = lattice, beam, str(tmp_path / "line.dat")
    return c


def _use(*names) -> None:
    for name in names or GROUPS:
        registry.register_group(network(GROUPS[name]), name)


def test_a_run_says_what_the_networks_did(ctx):
    plain = TOOLS["run_mp"].fn(ctx, space_charge=False)
    assert plain["status"] == "ok" and "surrogates" not in plain["data"]
    _use("SUPERP_001", "SUPERP_003")
    res = TOOLS["run_mp"].fn(ctx, space_charge=False)
    assert res["status"] == "ok", res
    assert res["data"]["surrogates"] == ("networks for 2 of 3 groups of superposed field maps; no particle outside their "
                                         "trained range; SUPERP_002 through its field maps: no network is in use for it")
    assert res["data"]["summary"] != plain["data"]["summary"]


@pytest.mark.parametrize("mode", ["mp", "envelope"])
def test_a_scan_goes_through_the_field_maps(ctx, mode):
    """Its points are what the workers of a pool would make of them, which know no networks; said where it matters."""
    ask = {"element": "QUAD_001", "attribute": "gradient", "start": 0.6, "stop": 1.0, "n_points": 2, "mode": mode}
    plain = TOOLS["parameter_scan"].fn(ctx, **ask)
    assert plain["status"] == "ok", plain
    _use()
    res = TOOLS["parameter_scan"].fn(ctx, **ask)
    numbers = [[{k: v for k, v in point.items() if k != "elapsed"} for point in answer["data"]["points"]]
               for answer in (res, plain)]
    assert res["status"] == "ok" and numbers[0] == numbers[1] and len(numbers[0]) == 2
    assert numbers[0][0]["sigma_x"] != numbers[0][1]["sigma_x"]
    said = [w for w in res.get("warnings", []) if "networks in use for groups of superposed field maps" in w]
    assert len(said) == (mode == "mp") and len(registry.list_groups()) == 3
    if said:
        assert "(SUPERP_001, SUPERP_002, SUPERP_003) were not used: every run went through the field maps" in said[0]
    assert not any("networks in use" in w for w in plain.get("warnings", []))


def test_a_study_goes_through_the_field_maps(ctx, tmp_path):
    """A study with one worker runs its points in this process, where the networks in use would act: it goes through the
    field maps as its points in a pool do, and says so."""
    ctx.calc_dir = str(tmp_path)
    ask = {"action": "run", "lattice_path": ctx.lattice_path, "mode": "mp", "observables": [{"quantity": "sigma_x"}],
           "parameters": [{"selector": "@5.gradient", "values": [0.6, 1.0]}]}
    rows = {}
    for name in ("plain", "with"):
        if name == "with":
            _use()
        res = TOOLS["run_study"].fn(ctx, name=name, **ask)
        assert res["status"] == "ok" and res["data"]["completed"] == 2, res
        table = (tmp_path / "studies" / name / "summary" / "summary.csv").read_text().splitlines()
        column = table[0].split(",").index("sigma_x")
        rows[name] = [line.split(",")[column] for line in table[1:]]
        said = [w for w in res.get("warnings", []) if "networks in use for groups of superposed field maps" in w]
        assert len(said) == (name == "with")
    assert rows["with"] == rows["plain"] and len(set(rows["plain"])) == 2 and len(registry.list_groups()) == 3


def test_through_the_maps_whatever_is_in_use(ctx):
    context, warnings = _through_maps(True)
    with context():
        _use("SUPERP_003")                                                # (put in use while the study runs)
        assert registry.networks_in_use() == {}
    assert warnings == [] and list(registry.networks_in_use()) == ["SUPERP_003"]
    for some_mp in (True, False):
        context, warnings = _through_maps(some_mp)
        assert len(warnings) == some_mp
        for _twice in range(2):                                           # (a context of its own each time)
            with context():
                assert registry.networks_in_use() == {}
            assert list(registry.networks_in_use()) == ["SUPERP_003"]
    # the warning is of the groups of the study's lattice
    registry.clear()
    registry.register_group(network(PLAIN), "OF_ANOTHER_LATTICE")
    assert _through_maps(True, ctx.lattice)[1] == [] and len(_through_maps(True)[1]) == 1


def test_a_tuning_plan_says_what_the_networks_did(ctx):
    import json
    _use()
    knobs = json.dumps([{"element_name": "QUAD_001", "param": "gradient", "value": 0.9}])
    res = TOOLS["tuning_plan"].fn(ctx, knobs_json=knobs, objective="sigma_x", mode="mp", success_below=100.0)
    assert res["status"] == "ok", res
    assert res["data"]["surrogates"].startswith("networks for 3 of 3 groups of superposed field maps")
