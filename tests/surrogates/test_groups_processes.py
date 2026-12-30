"""``train_groups`` in processes: more groups than processes, a stop while some still wait, a stop in the middle of a group, a
process that dies, processes that die as they begin."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from linac_gen.core.cancelled import OperationCancelled
from linac_gen.surrogates import group_training as T
from linac_gen.surrogates import groups as G
from tests.surrogates.groups_helpers import PLAIN, load, places

SHORT = {"samples": 60, "test_samples": 5, "epochs": 3}


def _many(n: int) -> list:
    """The places of ``n`` triplets of quadrupoles, each a little different, one behind the other."""
    lattice, beam, _sc = load(300)
    start, triplet, drift = lattice.elements[:2], lattice.elements[PLAIN], lattice.elements[PLAIN - 1]
    lattice.elements = list(start)
    for k in range(n):
        group = G.copy_group(triplet)
        group.name = f"TRIPLET_{k + 1}"
        for letter, (_z, child) in zip("abc", group.children, strict=True):
            child.kb *= 1.0 - 0.01 * k
            child.name = f"Q{k + 1}{letter}"
        lattice.elements += [group, drift]
    there = places(lattice, beam)
    assert len(there) == n
    return there


def test_a_stop_in_the_middle_of_a_group(tmp_path):
    """Where it is and whether to stop is asked while the samples are tracked too, which takes most of the time."""
    (place,), told = _many(1), []

    def stop():
        return len(told) >= 3

    options = {"samples": 2000, "test_samples": 100, "epochs": 50}
    with pytest.raises(OperationCancelled, match="TRIPLET_1"):
        T.GroupTraining(place, progress=told.append, should_stop=stop, **options).run()
    assert len(told) == 3 and 0.0 < told[0] < told[1] < told[2] < 0.55                     # (0.55: the samples are done)
    told.clear()
    with pytest.raises(OperationCancelled):
        T.train_groups([place], workers=1, root=tmp_path, progress=told.append, should_stop=stop, **options)
    assert len(told) == 3 and list(tmp_path.iterdir()) == []


def test_a_stop_while_groups_wait_for_a_process(tmp_path):
    """Five groups, two processes: the two that are being trained stop at once, the others do not start, and what was ready
    stays."""
    there, seen, asked = _many(5), [], []

    def stop():
        if seen and seen[-1][:2] != [0.0, 0.0]:
            asked.append(time.monotonic())
        return bool(asked)

    t0 = time.monotonic()
    with pytest.raises(OperationCancelled, match="the training was stopped"):
        T.train_groups(there, workers=2, root=tmp_path, progress=seen.append, should_stop=stop, samples=3000, test_samples=100,
                       epochs=300)
    assert time.monotonic() - asked[0] < 10.0 and asked[0] - t0 < 60.0
    assert max(seen[-1]) < 0.9 and seen[-1][-2:] == [0.0, 0.0] and T.kept_networks(tmp_path) == []


def test_more_groups_than_processes(tmp_path):
    there, seen = _many(4), []
    done = T.train_groups(there, workers=2, root=tmp_path, progress=seen.append, **SHORT)
    assert [p.group.name for p, _n, _w in done] == [f"TRIPLET_{k}" for k in (1, 2, 3, 4)]
    assert all(n is not None and why == "" for _p, n, why in done) and seen[-1] == [1.0] * 4
    # the same maps, set differently: every network stands for every group, and each finds its own, whichever is the newest
    kept = T.kept_networks(tmp_path)
    assert len(kept) == 4
    for order in (kept, kept[::-1]):
        for place, net, _why in done:
            found, _reason = T.find_network(place, kept=order)
            assert found.nominal == net.nominal == [tuple(q) for q in G.settings_record(place.group)]
            assert not any(T.stands_for(found, other) for other in there)
    # what is said of a group names its own maps, whichever group the network was trained for
    last = G.copy_group(there[3].group)
    last.children[1][1].kb *= 2.0
    with pytest.raises(G.NotTrained, match=r"^Q4b \(quad\) is at 1\.94 of the training lattice's"):
        done[0][1].values(last)
    assert done[0][1].settings[1].name == "Q1b (quad)" and G.named(done[0][1].settings[1], last) == "Q4b (quad)"
    # set as none of them was trained: the newest
    for _z, child in there[0].group.children:
        child.kb *= 1.05
    assert T.find_network(there[0], kept=kept)[0].folder == str(kept[0][0])


class _Deadly:
    """In a place's ``sigma``: ends the process that is given the place, ``times`` times, once ``folder``/go is there."""

    def __init__(self, folder: Path, times: int):
        self.folder, self.times = folder, times

    def __reduce__(self):
        return _die, (str(self.folder), self.times)


def _die(folder: str, times: int):
    end = time.monotonic() + 120.0
    while not (Path(folder) / "go").exists() and time.monotonic() < end:
        time.sleep(0.02)
    for n in range(times):
        try:
            (Path(folder) / f"died_{n}").mkdir()
        except FileExistsError:
            continue
        os._exit(1)
    return None                                                        # (no moments known: the test takes its own beam)


def test_a_process_that_dies(tmp_path, monkeypatch):
    """Killed, or out of memory: what was ready is kept and not trained again; the rest starts once more."""
    there, saved, real = _many(3), [], T._save
    monkeypatch.setattr(T, "_save", lambda network, place, root: (saved.append(place.group.name), real(network, place, root)))
    marks, root = tmp_path / "marks", tmp_path / "networks"
    marks.mkdir()
    there[2].sigma = _Deadly(marks, 1)

    def progress(parts):
        if saved:                                                      # one is ready: now the other process dies
            (marks / "go").touch()

    done = T.train_groups(there, workers=2, root=root, progress=progress, **SHORT)
    assert (marks / "died_0").is_dir() and sorted(saved) == ["TRIPLET_1", "TRIPLET_2", "TRIPLET_3"]
    assert all(n is not None and why == "" for _p, n, why in done) and len(T.kept_networks(root)) == 3


def test_a_group_whose_process_always_dies(tmp_path):
    there = _many(2)
    marks = tmp_path / "marks"
    marks.mkdir()
    there[1].sigma = _Deadly(marks, 99)

    def progress(parts):
        if parts[0] == 1.0:
            (marks / "go").touch()

    done = T.train_groups(there, workers=2, root=tmp_path / "networks", progress=progress, **SHORT)
    assert done[0][1] is not None and done[1][1] is None and done[1][2] == "its training process died, three times"
    assert len(list(marks.glob("died_*"))) == 3


def test_processes_that_die_as_they_begin(tmp_path):
    """As those of a script without the guard Python asks for around the start of processes: said once, not tried again."""
    there = _many(2)
    (tmp_path / "go").touch()
    for place in there:
        place.sigma = _Deadly(tmp_path, 99)
    with pytest.raises(RuntimeError, match='if __name__ == "__main__":'):
        T.train_groups(there, workers=2, root=tmp_path / "networks", **SHORT)
    assert T.kept_networks(tmp_path / "networks") == []


def test_a_group_that_always_dies_does_not_take_the_others_with_it(tmp_path):
    """Also when it is the first in line and the pool breaks under the others' trainings."""
    there = _many(3)
    marks = tmp_path / "marks"
    marks.mkdir()
    there[0].sigma = _Deadly(marks, 99)

    def progress(parts):
        if parts[1] > 0.05:                                               # the second is on its way: now the first dies
            (marks / "go").touch()

    done = T.train_groups(there, workers=2, root=tmp_path / "networks", progress=progress, **SHORT)
    assert done[0][1] is None and done[0][2] == "its training process died, three times"
    assert done[1][1] is not None and done[2][1] is not None and len(list(marks.glob("died_*"))) == 3
    assert len(T.kept_networks(tmp_path / "networks")) == 2


def test_an_error_in_one_group_leaves_the_others(tmp_path, monkeypatch):
    there, real = _many(3), T.GroupTraining.run

    def run(self):
        if self.place.group.name == "TRIPLET_2":
            raise MemoryError("no room for its samples")
        return real(self)

    monkeypatch.setattr(T.GroupTraining, "run", run)
    done = T.train_groups(there, workers=1, root=tmp_path, **SHORT)
    assert [n is not None for _p, n, _why in done] == [True, False, True]
    assert done[1][2] == "MemoryError: no room for its samples" and len(T.kept_networks(tmp_path)) == 2


def test_a_group_that_cannot_be_trained_among_others_in_processes(tmp_path):
    there = _many(3)
    for _z, child in there[1].group.children:
        child.kb = 0.0
    done = T.train_groups(there, workers=2, root=tmp_path, **SHORT)
    assert [n is not None for _p, n, _why in done] == [True, False, True]
    assert done[1][2] == "TRIPLET_2: no network can be trained: every map of it stands at zero"
