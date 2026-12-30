"""The networks of groups of superposed field maps as files: damaged ones, the record of their first use, where a training
saves; and what makes a group the one a network was trained for."""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from linac_gen import __version__
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.surrogates import group_training as T
from linac_gen.surrogates import groups as G
from linac_gen.surrogates import registry
from tests.surrogates.groups_helpers import (
    BUNCHER,
    PLAIN,
    load,
    network,
    places,
    run,
    said_of,
)


def _place(index=PLAIN):
    lattice, beam, _sc = load()
    return next(p for p in places(lattice, beam) if p.index == index)


@pytest.fixture
def folder(tmp_path) -> Path:
    """The folder of a network of three quadrupoles, for the test to damage."""
    there = Path(network(PLAIN).folder)
    return Path(shutil.copytree(there, tmp_path / "networks" / there.name))


def _change(folder, change) -> None:
    """``change(meta)`` of the metadata in ``folder``, or what it returns in their place."""
    file = folder / "metadata.json"
    meta = json.loads(file.read_text())
    other = change(meta)
    file.write_text(json.dumps(meta if other is None else other))


# ---- damaged ones -----------------------------------------------------------------------------------------------------------------
METADATA = {
    "no energy range": lambda m: m.update(energy_range_MeV=None),
    "an energy range of nothing": lambda m: m.update(energy_range_MeV=0.0),
    "no settings": lambda m: m.update(settings=None),
    "a setting of no map": lambda m: m["settings"][0].update(maps=[]),
    "no RF clock": lambda m: m.update(wavelength_mm=0.0),
    "a limit that is none": lambda m: m["settings"][0].update(low=None),
    "a limit that is no number": lambda m: m["settings"][0].update(high=float("nan")),
    "a setting with something else in it": lambda m: m["settings"][0].update(colour="red"),
    "a setting of a map it has not": lambda m: m["settings"][0].update(maps=[7]),
    "a map too few": lambda m: m["nominal"].pop() and None,
    "no factors": lambda m: m.update(nominal=None),
    "no mass": lambda m: m.pop("mass_MeV") and None,
    "a mass that is none": lambda m: m.update(mass_MeV=None),
    "a wavelength that is no number": lambda m: m.update(wavelength_mm=float("inf")),
    "another format": lambda m: m.update(format=G.FORMAT + 1),
    "something else": lambda m: [m],
}


@pytest.mark.parametrize("what", METADATA)
def test_damaged_metadata(folder, what):
    """A ValueError that names the folder; a search goes on to the next network, and says of the one it could not read."""
    good = folder.with_name("good")
    shutil.copytree(folder, good)
    _change(folder, METADATA[what])
    with pytest.raises(ValueError, match=re.escape(str(folder))):
        G.load_network(folder)
    place = _place()
    found, why = T.find_network(place, folder.parent)
    assert why == "" and found.folder == str(good)
    shutil.move(good, folder.parent.parent / "away")
    found, why = T.find_network(place, folder.parent)
    assert found is None and (f"{folder.name} cannot be read" in why or what == "something else")


def test_a_torn_file(folder):
    place = _place()
    text, data = (folder / "metadata.json").read_text(), (folder / "network.npz").read_bytes()
    (folder / "network.npz").write_bytes(data[:-100])
    with pytest.raises(ValueError, match="is not the file its metadata.json was written with"):
        G.load_network(folder)
    assert T.find_network(place, folder.parent)[0] is None
    (folder / "network.npz").write_bytes(data)
    (folder / "metadata.json").write_text(text[:200])
    with pytest.raises(ValueError):
        G.load_network(folder)
    assert T.kept_networks(folder.parent) == [] and T.find_network(place, folder.parent) == (None, "")
    (folder / "metadata.json").write_text(text)
    assert T.find_network(place, folder.parent)[0] is not None
    with pytest.raises(FileNotFoundError):
        G.load_network(folder.parent / "none")


ARRAYS = {
    "a weight that is no number": (lambda a: a["w0"].__setitem__((0, 0), np.nan), "a number in it is none"),
    "slices missing": (lambda a: a.update(edges=a["edges"][:-2]), r"its parts do not belong together \(rf, radius"),
    "a wrong layer": (lambda a: a.update(w2=a["w2"][:, :-1]), r"its parts do not belong together \(w2"),
    "the last layer missing": (lambda a: (a.pop("w4"), a.pop("w5")), "its parts do not belong together"),
    "no trained distance": (lambda a: a.pop("radius"), "KeyError: 'radius'"),
    "a reference that stands": (lambda a: a["ref_w"].__setitem__(3, 0.0), "it has no energy range"),
}


@pytest.mark.parametrize("what", ARRAYS)
def test_damaged_arrays(folder, what):
    change, why = ARRAYS[what]
    net = G.load_network(folder)
    net.arrays = {k: v.copy() for k, v in net.arrays.items()}
    change(net.arrays)
    net.save(folder)                                                                       # (whole: the hashes fit)
    with pytest.raises(ValueError, match=f"{re.escape(str(folder))}: {why}"):
        G.load_network(folder)


def test_a_network_that_failed_with_no_numbers_can_be_read(folder):
    """It is there to say so."""
    net = G.load_network(folder)
    net.arrays = {k: v * np.nan if k[0] == "w" else v for k, v in net.arrays.items()}
    net.meta["failed"] = "its test after the training gave no number"
    net.save(folder)
    place = _place()
    found, why = T.find_network(place, folder.parent)
    assert found is None and why == "its test after the training gave no number"


# ---- the first use of another version's network -----------------------------------------------------------------------------------
def test_the_first_use_is_recorded(folder, monkeypatch):
    """A network another version of HELIX trained is checked against the field maps once; whatever stands in its
    ``checked.json`` that is not the record of this very network counts for nothing, and does no harm."""
    place, checks, real = _place(), [], G.beam_errors
    monkeypatch.setattr(G, "beam_errors", lambda *a: checks.append(1) or real(*a))
    record = folder / "checked.json"

    def first_use():
        checks.clear()
        net = G.load_network(folder)
        G.first_use(net, place.group, place.ref, place.steps, place.ds)
        return len(checks)

    assert first_use() == 0 and not record.exists()                       # this version's own, and tested
    _change(folder, lambda m: m.update(helix_version="1.0.0"))
    assert first_use() == 1 and first_use() == 0
    good = json.loads(record.read_text())
    assert set(good) == {__version__} and good[__version__]["network"] == G.load_network(folder).stamp
    mine = good[__version__]
    for wrong in (None, 5, [1, 2], {}, {__version__: None}, {__version__: {}}, {__version__: 3}, {"1.0.0": mine},
                  {__version__: {**mine, "network": "another's"}},
                  {__version__: {k: v for k, v in mine.items() if k != "network"}},
                  {__version__: {**mine, "size_x": None}}, {__version__: {**mine, "centre": "small"}}):
        record.write_text(json.dumps(wrong))
        assert first_use() == 1, wrong
        assert json.loads(record.read_text())[__version__] == mine
    record.write_text('{"1.2')
    assert first_use() == 1 and first_use() == 0
    # another network in its place, by a version that kept the record: it is not this one's
    bad = G.load_network(folder)
    bad.arrays["linear"] = bad.arrays["linear"].copy()
    bad.arrays["linear"][0, 1::G.N_OUT] += 0.5
    bad.save(folder)
    for checked in (1, 0):                                                # (and the second time from the record)
        with pytest.raises(G.NotTrained, match=r"HELIX 1.0.0 trained it, and its check against the field maps of this "
                                               r"version gave an error of the beam's centre .*: train it again"):
            first_use()
        assert len(checks) == checked


# ---- where a training saves --------------------------------------------------------------------------------------------------------
@functools.cache
def _short_training(magnets: float):
    return T.GroupTraining(_place(), T.Ranges(magnets=magnets), samples=40, test_samples=0, epochs=1).run()


def _made(number=1, failed="", magnets=0.2):
    """The ``number``-th network of trainings alike but for the numbers they end with."""
    net = _short_training(magnets)
    net = G.GroupNetwork(net.meta, {k: v.copy() for k, v in net.arrays.items()})
    net.arrays["w0"][0, 0] += 0.001 * number
    if failed:
        net.meta["failed"] = failed
    return net


def test_a_network_that_can_be_used_is_not_replaced_by_one_that_cannot(tmp_path):
    place, first = _place(), _made()
    stem = place.stem()

    def saved(net):
        T._save(net, place, tmp_path)
        return Path(net.folder).name

    assert saved(_made(failed="it failed")) == stem
    assert saved(first) == stem                                           # in the place of the one that failed
    assert saved(_made(2)) == stem                                        # the same training again
    assert saved(_made(3, failed="it failed")) == f"{stem}-2"             # the good one stays
    assert saved(_made(4, failed="it failed")) == f"{stem}-2"
    assert saved(_made(magnets=0.1)) == f"{stem}-3"                         # trained over other ranges: both stay
    assert saved(_made(5)) == stem
    (tmp_path / stem / "metadata.json").write_text("{}")                  # what cannot be read is somebody's: it stays
    assert saved(_made(6)) == f"{stem}-2" and (tmp_path / stem / "metadata.json").read_text() == "{}"
    assert sorted(f.name for f in tmp_path.iterdir()) == [stem, f"{stem}-2", f"{stem}-3"]


def test_two_programs_that_save_into_one_folder(tmp_path, monkeypatch):
    """Each has its own whole network there, or tries again; never one's weights beside the other's metadata."""
    place, mine, other, saves = _place(), _made(1), _made(2), []
    real = G.GroupNetwork.save

    def save(self, folder):
        real(self, folder)
        saves.append(folder)
        if len(saves) <= meets:
            real(other, folder)                                           # the other program, at the same moment
        return folder

    monkeypatch.setattr(G.GroupNetwork, "save", save)
    monkeypatch.setattr(T.time, "sleep", lambda _s: None)
    meets = 1
    T._save(mine, place, tmp_path)
    assert len(saves) == 2 and G.load_network(mine.folder).sha256 == mine.sha256 != other.sha256
    meets = 99
    with pytest.raises(OSError, match="another program writes there"):
        T._save(mine, place, tmp_path)


# ---- what a group is ------------------------------------------------------------------------------------------------------------------
def test_what_else_makes_a_group_another():
    """Besides the values of its maps: where a map stands, how long it is and where a cut one starts, how it is read
    between its points, what field it is, the norm of its file, and a cavity's frequency."""
    from types import SimpleNamespace

    from linac_gen.io.tracewin_geom import Channel
    seen = set()
    for index, changes in ((PLAIN, ("place", "length", "start", "method", "field", "norm")), (BUNCHER, ("frequency",))):
        group = G.copy_group(_place(index).group)
        child = group.children[0][1]
        child.field_data = copy.copy(child.field_data)
        child.field_data.channels = {key: copy.copy(ch) for key, ch in child.field_data.channels.items()}
        (key, channel), = child.field_data.channels.items()
        before = G.identity(group)
        seen.add(before)
        for change in changes:
            if change == "place":
                group.children[0] = (group.children[0][0] + 1.0, child)
            elif change == "length":
                child.length += 1.0
            elif change == "start":
                child._z_map_start += 1.0
            elif change == "method":
                assert G._interpolation(child) == "linear" and child._interpolators
                other = SimpleNamespace(method="cubic")              # (its own: the copies of a group share theirs)
                child._interpolators = {q: dict.fromkeys(parts, other) for q, parts in child._interpolators.items()}
            elif change == "field":
                child.field_data.channels = {Channel.STAT_E if key is Channel.STAT_B else Channel.STAT_B: channel}
            elif change == "norm":
                channel.norm_factor = 2.0 * channel.norm_factor
            else:
                assert G._is_rf(child)
                child.frequency *= 2.0
            now = G.identity(group)
            assert now not in seen, change
            seen.add(now)
    assert len(seen) == 9


def test_the_maps_values_make_the_group():
    """Arrays read from a file cannot be changed and are hashed once; ones that can are hashed every time, also behind a
    view that cannot."""
    group = G.copy_group(_place().group)
    before = G.identity(group)
    channel = next(iter(group.children[0][1].field_data.channels.values()))
    kept = channel._content_hash
    assert not channel.Fx.flags.writeable and G.identity(group) == before and channel._content_hash is kept
    child = group.children[0][1]
    child.field_data = copy.deepcopy(child.field_data)
    (own,) = child.field_data.channels.values()
    own.Fx = np.array(own.Fx)
    assert G.identity(group) == before                                    # the same values: the same group
    own.Fx[3, 4, 5] *= 1.001
    second = G.identity(group)
    assert second != before
    field = own.Fx
    own.Fx = field.view()
    own.Fx.flags.writeable = False
    assert G.identity(group) == second
    field[3, 4, 5] *= 1.001
    assert G.identity(group) not in (before, second)
    # arrays that cannot be changed, and others in their place
    for name in ("x", "y", "z", "Fx", "Fy", "Fz"):
        fixed = np.array(getattr(own, name))
        fixed.flags.writeable = False
        setattr(own, name, fixed)
    third = G.identity(group)
    assert G.identity(group) == third and own._content_hash[1]
    other = own.Fy * 1.001
    other.flags.writeable = False
    own.Fy = other
    assert G.identity(group) != third
    # a view that cannot be written, of an array that can: its values may change all the same
    base = np.array(own.Fz)
    own.Fz = base.view()
    own.Fz.flags.writeable = False
    fourth = G.identity(group)
    base[3, 4, 5] *= 1.001
    assert G.identity(group) != fourth
    # the network is for the ones it was trained with
    with pytest.raises(G.NotTrained, match="its field maps, their places or their frequency are not those of the training"):
        network(PLAIN).check(group, _place().ref, _place().edges, int(sum(_place().steps)))


def _both_fields(ke: float, kb: float):
    """The example with a cavity of an RF electric and an RF magnetic field in one map, ``FIELD_MAP`` factors ``ke`` and
    ``kb``, in the place of its buncher; ``(lattice, beam config, the map)``."""
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.io.field_map_data import FieldChannel, FieldMapData
    from linac_gen.io.tracewin_geom import Channel
    lattice, beam, _sc = load(300, current=0.0)
    old = lattice.elements[BUNCHER]
    gap = old.children[0][1]
    z = np.asarray(gap.field_data.channels[Channel.RF_E].z, dtype=float)
    along = np.asarray(gap.field_data.channels[Channel.RF_E].Fz, dtype=float)
    x = np.linspace(-15.0, 15.0, 7)
    X, Y, _Z = np.meshgrid(x, x, z, indexing="ij")
    slope, whole, nothing = np.gradient(along, z), np.broadcast_to(along, X.shape).copy(), np.zeros(X.shape)
    data = FieldMapData(z=z, channels={
        Channel.RF_E: FieldChannel(geometry=7, x=x, y=x, z=z, Fx=-0.5 * X * slope, Fy=-0.5 * Y * slope, Fz=whole),
        Channel.RF_B: FieldChannel(geometry=7, x=x, y=x, z=z, Fx=nothing, Fy=whole, Fz=nothing)})
    cavity = FieldMap3D("CAVITY", gap.length, data, ke=ke, kb=kb, phase=gap.phase, frequency=350.0, aperture=15.0,
                        n_steps=gap.n_steps, p_flag=gap.p_flag)
    lattice.elements[BUNCHER] = SuperposedFieldMap(old.name, [(0.0, cavity), *old.children[1:]], clock_at_start=True)
    return lattice, beam, cavity


def test_a_field_that_stood_at_zero_in_the_training():
    """A map with an electric and a magnetic field is one setting; the one that was at zero then has no factor to compare
    with, and is not passed over when it is no longer at zero."""
    lattice, beam, cavity = _both_fields(4.0, 0.0)
    place = next(p for p in places(lattice, beam) if p.index == BUNCHER)
    net = T.GroupTraining(place, samples=40, test_samples=0, epochs=1).run()
    assert net.nominal[0] == (4.0, 0.0) and np.allclose(net.values(place.group), [1.0, 1.0, 1.0, 1.0])
    group = lattice.elements[BUNCHER]
    cavity.ke = 4.4
    assert np.allclose(net.values(group), [1.1, 1.0, 1.0, 1.0])
    cavity.kb = 1e-3
    with pytest.raises(G.NotTrained, match="the magnetic field of CAVITY stood at zero in the training"):
        net.values(group)
    # both on in the training: they are set together
    lattice, beam, cavity = _both_fields(4.0, 1e-3)
    place = next(p for p in places(lattice, beam) if p.index == BUNCHER)
    net = T.GroupTraining(place, samples=40, test_samples=0, epochs=1).run()
    cavity.ke = 4.4
    with pytest.raises(G.NotTrained, match="the fields of CAVITY are not set together"):
        net.values(lattice.elements[BUNCHER])
    cavity.kb = 1.1e-3
    assert np.allclose(net.values(lattice.elements[BUNCHER]), [1.1, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("kind", ["a curved group", "a single map"])
def test_something_else_under_the_groups_name(kind):
    """A network in use for a name goes with a straight group of maps only: anything else is tracked as without it, and
    the results say so."""
    lattice, beam, _sc = load(300, current=0.0)
    group = lattice.elements[PLAIN]
    if kind == "a curved group":
        from linac_gen.elements.curved_field_map import CurvedFieldMapCluster
        lattice.elements[PLAIN] = CurvedFieldMapCluster(
            group.name, group.children, placements=[(z0, 0.0, 0.0, 0.0, 0.0, 0.0) for z0, _c in group.children],
            exit_frame=(group.length, 0.0, 0.0, 0.0, 0.0, 0.0))
    else:
        lattice.elements[PLAIN] = copy.copy(group.children[0][1])
        lattice.elements[PLAIN].name = group.name
    _r, maps = run(lattice, beam, None)
    registry.register_group(network(PLAIN), group.name)
    with pytest.warns(UserWarning, match="it is not a group of superposed maps on a straight axis"):
        r, end = run(lattice, beam, None)
    assert np.array_equal(maps.particles, end.particles) and not said_of(r, group.name)["used"]
    with pytest.raises(G.NotTrained, match="on a straight axis"):
        network(PLAIN).check(lattice.elements[PLAIN], None, [], 0)


def test_files_that_are_something_else(folder):
    """The names are a network's, the contents are not: refused like damaged ones, and a search goes on."""
    place = _place()
    text = (folder / "metadata.json").read_text()
    data = b"PK\x03\x04" + bytes(64)                                    # the start of a zip file, and nothing of one
    (folder / "network.npz").write_bytes(data)
    _change(folder, lambda m: m.update(network_sha256=hashlib.sha256(data).hexdigest()))
    with pytest.raises(ValueError, match=folder.name):
        G.load_network(folder)
    found, why = T.find_network(place, folder.parent)
    assert found is None and "cannot be read" in why
    (folder / "metadata.json").write_text("[" * 100_000 + "]" * 100_000)   # nested deeper than can be read
    assert T.kept_networks(folder.parent) == [] and T.find_network(place, folder.parent) == (None, "")
    (folder / "metadata.json").write_text(text)


def test_a_check_record_with_numbers_that_are_none(folder):
    net = G.load_network(folder)
    for value in (10 ** 400, True, "0.001"):
        net.checked = {__version__: {"network": net.stamp, "size_x": value, "size_y": 0.0, "centre": 0.0}}
        assert G._found_before(net, __version__) is None
    net.checked = {__version__: {"network": net.stamp, "size_x": 1, "size_y": 0.0, "centre": 0.0}}
    assert G._found_before(net, __version__) == {"size_x": 1.0, "size_y": 0.0, "bunch_length": None,
                                                 "energy_spread": None, "centre": 0.0}


def test_the_network_trained_at_the_beams_energy_comes_first(folder):
    """Of two for the same settings, both of which stand for the group; then the newest."""
    place = _place()
    other = folder.with_name(folder.name + "-2")
    shutil.copytree(folder, other)
    _change(other, lambda m: m.update(energy_MeV=5.3))                    # as if trained with a beam of 5.3 MeV, and later
    later = time.time() + 60.0
    os.utime(other / "metadata.json", (later, later))
    assert [f.name for f, _meta in T.kept_networks(folder.parent)] == [other.name, folder.name]
    assert T.find_network(place, folder.parent)[0].folder == str(folder)
    _change(other, lambda m: m.update(energy_MeV=5.0))
    os.utime(other / "metadata.json", (later, later))
    assert T.find_network(place, folder.parent)[0].folder == str(other)


def test_the_centre_is_judged_in_parts_of_the_beams_width():
    """Down to a beam of 1 % of the trained range; a narrower one counts as that wide."""
    net = network(BUNCHER)
    truth = np.random.default_rng(1).standard_normal((4000, 6)) * [1.5, 2.0, 1.5, 2.0, 10.0, 0.009]   # 9 keV rms
    found = G.beam_errors(net, truth + [0, 0, 0, 0, 0, 0.0006], truth)
    assert found["centre"] == pytest.approx(0.0006 / truth[:, 5].std())
    assert "the beam's centre of 6." in G.failure(net, found)
    narrow = truth * [1, 1, 1, 1, 1, 0.1]                                 # 0.9 keV: less than 1 % of the trained 0.35 MeV
    found = G.beam_errors(net, narrow + [0, 0, 0, 0, 0, 0.0001], narrow)
    assert found["centre"] == pytest.approx(0.0001 / (0.01 * net.energy_range)) and G.failure(net, found) == ""
    # behind magnets alone the bunch's centre in phase and energy is not the network's: only x and y count
    magnets = network(PLAIN)
    found = G.beam_errors(magnets, truth + [0, 0, 0, 0, 30.0, 0.05], truth)
    assert found["centre"] == 0.0 and G.failure(magnets, found) == ""
    found = G.beam_errors(magnets, truth + [0, 0, 0.3, 0, 30.0, 0.05], truth)
    assert found["centre"] == pytest.approx(0.3 / truth[:, 2].std())
    # nor do the bunch length and the energy spread there; behind a cavity they do
    found = {"size_x": 0.001, "size_y": 0.002, "bunch_length": 0.5, "energy_spread": 0.5, "centre": 0.0}
    assert G.failure(magnets, found) == ""
    assert G.failure(net, found) == "an error of 50.0 % in the bunch length, more than 1 %"
    assert G.failure(magnets, {**found, "size_y": 0.02}) == "an error of 2.0 % in the rms beam size, more than 1 %"


def test_a_network_of_other_maps_is_none_of_the_groups(tmp_path):
    """Not one that "does not stand for it": the group simply has none, and the commands say train-groups."""
    shutil.copytree(network(BUNCHER).folder, tmp_path / "of the buncher")
    assert len(T.kept_networks(tmp_path)) == 1 and T.find_network(_place(PLAIN), tmp_path) == (None, "")
