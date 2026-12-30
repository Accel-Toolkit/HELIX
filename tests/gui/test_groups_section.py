"""The window's section "Groups of superposed field maps" (tabs/surrogate_groups.py) on the public example: looking up
networks, use, training, the ranges dialog, the comparison, stopping, another lattice."""
from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from linac_gen.surrogates import groups as G
from linac_gen.surrogates import registry
from tests.surrogates.groups_helpers import CORRECTOR, PLAIN, load, networks_folder


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")              # (and what a test sets is undone after it)
    monkeypatch.chdir(tmp_path)                            # (the networks are kept under the working directory)
    registry.clear()
    yield
    registry.clear()


def _until(qapp, done, seconds=60.0):
    from PyQt6.QtTest import QTest
    end = time.time() + seconds
    while not done():
        assert time.time() < end, "waited too long"
        QTest.qWait(20)


def _idle(qapp, s, seconds=60.0):
    """Until the threads of a training or a comparison have ended and what they said has arrived."""
    _until(qapp, lambda: not s._busy(), seconds)
    qapp.processEvents()


@pytest.fixture
def section(qapp):
    """The section with the example loaded and looked at."""
    from linac_gen_gui.interphase.state import AppState
    from linac_gen_gui.interphase.tabs.surrogate_groups import GroupsSection
    lattice, beam, sc = load(400)
    state = AppState()
    s = GroupsSection(state)
    s.step_config_provider = lambda: lattice.step_config
    s.sc_config_provider = lambda current, continuous=False: sc
    state.set_beam_config(beam)
    state.set_lattice(lattice, path=None)
    s.start_over()
    _until(qapp, lambda: len(s._states) == 3)
    yield s
    for w in s.shutdown_begin():
        assert w.wait(30_000)


def _keep_networks():
    import shutil
    shutil.copytree(networks_folder(), "linac_gen/surrogates/weights/groups")


def _look(qapp, s):
    s._states = []
    s.refresh()
    _until(qapp, lambda: len(s._states) == 3)


def _box(s, row):
    return s._table.cellWidget(row, s.USE)


def test_nothing_to_show_without_groups(qapp):
    from linac_gen_gui.interphase.state import AppState
    from linac_gen_gui.interphase.tabs.surrogate_groups import GroupsSection

    from linac_gen.core.lattice import Lattice
    state = AppState()
    s = GroupsSection(state)
    assert not s._body.isVisibleTo(s) and s._none.isVisibleTo(s)
    state.set_lattice(Lattice(), path=None)
    s.refresh()
    assert not s._body.isVisibleTo(s) and s._states == []


def test_the_table_and_use(qapp, section):
    s = section
    assert [s._table.item(r, s.GROUP).text() for r in range(3)] == ["SUPERP_001", "SUPERP_002", "SUPERP_003"]
    assert s._table.item(0, s.MAPS).text() == "3 quadrupoles, 1 corrector"
    assert s._table.item(1, s.NETWORK).text() == "not trained" and not _box(s, 1).isEnabled()
    assert not s._use_all_btn.isEnabled() and not s._compare_btn.isEnabled() and s._train_all_btn.isEnabled()
    _keep_networks()
    _look(qapp, s)
    assert [s._table.item(r, s.NETWORK).text() for r in range(3)] == ["trained"] * 3
    assert "3 with a network" in s._status.text() and s._table.item(0, s.ERROR).text().endswith(" %, rms beam size")
    _box(s, 2).setChecked(True)
    assert list(registry.list_groups()) == ["SUPERP_003"]
    s._use_all_btn.click()
    assert len(registry.list_groups()) == 3 and all(_box(s, r).isChecked() for r in range(3))
    _box(s, 0).setChecked(False)
    assert len(registry.list_groups()) == 2
    s._use_none_btn.click()
    assert registry.list_groups() == {}


def test_a_setting_outside_the_range_is_said_and_the_network_comes_back(qapp, section):
    s = section
    _keep_networks()
    _look(qapp, s)
    s._use_all_btn.click()
    child = s.state.lattice.elements[CORRECTOR].children[0][1]
    child.kb *= 1.3
    _look(qapp, s)
    text = s._table.item(0, s.NETWORK).text()
    assert text.startswith("field maps: ") and "FMAP_001" in text and _box(s, 0).isChecked()
    child.kb /= 1.3
    _look(qapp, s)
    assert s._table.item(0, s.NETWORK).text() == "trained" and len(registry.list_groups()) == 3
    # a group that left the lattice is no longer in use
    del s.state.lattice.elements[PLAIN]
    s._states = []
    s.refresh()
    _until(qapp, lambda: len(s._states) == 2)
    assert set(registry.list_groups()) == {"SUPERP_001", "SUPERP_002"}


def test_a_network_trained_again_replaces_the_one_in_use(qapp, section):
    s = section
    _keep_networks()
    _look(qapp, s)
    s._use_all_btn.click()
    before = registry.list_groups()["SUPERP_003"]
    again = G.load_network(before.folder)
    again.meta["seed"] = 5
    again.save(before.folder)
    _look(qapp, s)
    after = registry.list_groups()["SUPERP_003"]
    assert after is not before and after.meta["seed"] == 5 and after.stamp != before.stamp
    assert registry.list_groups()["SUPERP_001"] is not None


def test_the_rule_for_particles_outside(qapp, section):
    s = section
    assert G.outside_rule() == "maps" and s._outside.currentData() == "maps"
    s._outside.setCurrentIndex(s._outside.findData("network"))
    assert G.outside_rule() == "network"
    s._outside.setCurrentIndex(s._outside.findData("maps"))
    assert G.outside_rule() == "maps"


def test_training_one_group(qapp, section, monkeypatch):
    """Train selected…, the dialog, the training in its thread, the table after it."""
    from linac_gen_gui.interphase.tabs import surrogate_groups as W
    from PyQt6.QtWidgets import QDialog

    from linac_gen.surrogates import group_training as T
    train = T.train_groups
    monkeypatch.setattr(T, "train_groups", lambda *a, **k: train(*a, **{**k, "workers": 1}, samples=60, test_samples=5, epochs=3))
    asked = []

    def answer(dialog):
        asked.append((dialog.windowTitle(), [p.group.name for p, _s in dialog._rows]))
        dialog._magnets.setValue(10.0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(W.TrainGroupsDialog, "exec", answer)
    s = section
    assert not s._train_btn.isEnabled()
    s._table.selectRow(2)
    assert s._train_btn.isEnabled()
    s._train_btn.click()
    assert s._busy() and not s._train_all_btn.isEnabled() and s._cancel_btn.isVisibleTo(s)
    _idle(qapp, s)
    _until(qapp, lambda: s._states and s._states[2].network is not None)
    assert asked[0][1] == ["SUPERP_003"] * 3
    network = s._states[2].network
    assert [(q.low, q.high) for q in network.settings] == [(0.9, 1.1)] * 3
    assert s._status.text().startswith("The network can be used") or "No network can be used" in s._status.text()
    assert not s._cancel_btn.isVisibleTo(s) and s._train_all_btn.isEnabled()
    assert s._train_worker._lattice is None                               # (the thread stays; the lattice is let go)
    assert registry.list_groups() == {}                                   # (used only when ticked)


def test_a_training_can_be_stopped(qapp, section, monkeypatch):
    from linac_gen.surrogates import group_training as T
    train = T.train_groups
    monkeypatch.setattr(T, "train_groups", lambda *a, **k: train(*a, **{**k, "workers": 1}))
    s = section
    s.train(["SUPERP_003"], T.Ranges(), 1)
    _until(qapp, lambda: any(p > 0.0 for p in s._parts.values()))
    s._cancel_btn.click()
    _idle(qapp, s, 20.0)
    assert "stopped" in s._status.text() and s._parts == {}
    kept = "linac_gen/surrogates/weights/groups"
    assert not os.path.exists(kept) or not os.listdir(kept)


def test_a_training_that_fails_says_why(qapp, section, monkeypatch):
    from linac_gen.surrogates import group_training as T
    monkeypatch.setattr(T, "train_groups", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no memory")))
    s = section
    s.train(["SUPERP_003"], T.Ranges(), 1)
    _until(qapp, lambda: "The training failed" in s._status.text())
    assert "no memory" in s._status.text()
    _until(qapp, lambda: not s._busy() and s._train_all_btn.isEnabled())


def test_another_lattice_during_a_training(qapp, section, monkeypatch):
    """The training goes on and says at its end that it was for the lattice before; the new lattice's table is its own,
    also where a group of it has the same name."""
    import threading

    from linac_gen.surrogates import group_training as T
    go = threading.Event()
    monkeypatch.setattr(T, "train_groups", lambda places, *a, **k: [(q, None, "a stub") for q in places if go.wait(60.0)])
    s = section
    s.train(["SUPERP_001", "SUPERP_003"], T.Ranges(), 1)
    assert s._table.item(0, s.NETWORK).text() == "training 0 %"
    other, _beam, _sc = load(100)
    del other.elements[PLAIN]
    other.elements[CORRECTOR].children.pop()                       # another group SUPERP_001
    s.state.set_lattice(other, path=None)
    s.start_over()
    assert s._status.text() == "Training…" and s._busy()
    _until(qapp, lambda: len(s._states) == 2)
    assert [s._table.item(r, s.NETWORK).text() for r in range(2)] == ["not trained"] * 2
    go.set()
    _until(qapp, lambda: not s._busy() and "finished" in s._status.text())
    assert s._status.text().startswith("The training for the lattice before is finished: 0 of 2 networks can be used.")


def test_the_comparison(qapp, section, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QFileDialog
    s = section
    _keep_networks()
    _look(qapp, s)
    s._use_all_btn.click()
    s._particles.setValue(500)
    s._compare_btn.click()
    assert s.state.running and s._busy()
    _until(qapp, lambda: s._compare_dialog is not None)
    _idle(qapp, s)
    assert not s.state.running and "Largest difference of the rms size" in s._status.text()
    assert s._compare_worker._lattice is None
    dialog = s._compare_dialog
    for i in range(dialog._quantity.count()):
        dialog._quantity.setCurrentIndex(i)
        assert dialog._top.listDataItems() and dialog._below.listDataItems()
    dialog._quantity.setCurrentIndex(0)
    # with the particles asked for (the beam has 400); and the curves are what their names say
    import numpy as np
    report, top, below = dialog._report, dialog._top.listDataItems(), dialog._below.listDataItems()
    assert report.particles == 500 and not np.array_equal(report.maps["sigma_x"], report.networks["sigma_x"])
    shown = {curve.name(): curve.getData()[1] for curve in (*top, *below)}
    assert list(shown) == ["rms size x, field maps", "rms size x, networks", "rms size y, field maps", "rms size y, networks",
                           "rms size x, difference in per cent", "rms size y, difference in per cent"]
    for plane in "xy":
        assert np.array_equal(shown[f"rms size {plane}, field maps"], report.maps[f"sigma_{plane}"])
        assert np.array_equal(shown[f"rms size {plane}, networks"], report.networks[f"sigma_{plane}"])
        assert np.array_equal(shown[f"rms size {plane}, difference in per cent"], report.difference(f"sigma_{plane}"),
                              equal_nan=True)
    dialog.show_row(len(dialog._s) - 1)
    assert dialog._readout.text().startswith("s = 1.") and "field maps" in dialog._readout.text()
    # the figure, and the numbers of the plot (Ctrl+S)
    for name, save in (("a.png", dialog._on_save), ("a.csv", dialog._save_plot_data)):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, name=name, **k: (str(tmp_path / name), ""))
        save()
    assert (tmp_path / "a.png").stat().st_size > 10_000
    text = (tmp_path / "a.csv").read_text()
    assert "x, field maps" in text and "x, networks" in text and "x, difference in per cent" in text
    assert text.count("\n") >= len(dialog._s)
    dialog.refresh(None)
    dialog.close()


def test_the_toolbars_stop_ends_the_comparison(qapp, section):
    s = section
    _keep_networks()
    _look(qapp, s)
    s._use_all_btn.click()
    s._particles.setValue(20_000)
    s._compare_btn.click()
    _until(qapp, lambda: "Tracking through" in s._status.text())
    s.state.set_running(False)                            # what the toolbar's Stop does
    assert s._status.text() == "Stopping…"
    _idle(qapp, s)
    assert s._compare_dialog is None and s._status.text() == "Comparison stopped."
    assert not s.state.running


def _edit(qapp, s, elements) -> None:
    """An edit of the lattice, as the tab hands it on, and the look that follows it."""
    s.state.lattice.elements = list(elements)
    n = sum(hasattr(e, "children") for e in elements)
    assert n != len(s._states)
    s.refresh()
    _until(qapp, lambda: len(s._states) == n and s._look_worker is None)


def test_a_group_that_comes_back_is_in_use_again(qapp, section):
    """An undo brings back a group that an edit took out of the lattice: its network is in use again.  Not after "Use none",
    and not for another group that has its name."""
    s = section
    _keep_networks()
    _look(qapp, s)
    s._use_all_btn.click()
    whole = list(s.state.lattice.elements)
    without = whole[:PLAIN] + whole[PLAIN + 1:]
    _edit(qapp, s, without)
    assert set(registry.list_groups()) == {"SUPERP_001", "SUPERP_002"}
    _edit(qapp, s, whole)
    assert len(registry.list_groups()) == 3 and _box(s, 2).isChecked()
    _edit(qapp, s, without)
    s._use_none_btn.click()
    _edit(qapp, s, whole)
    assert registry.list_groups() == {} and not _box(s, 2).isChecked() and _box(s, 2).isEnabled()
    s._use_all_btn.click()
    _edit(qapp, s, without)
    other = G.copy_group(whole[PLAIN])
    other.children.pop()
    _edit(qapp, s, [*whole[:PLAIN], other, *whole[PLAIN + 1:]])
    assert set(registry.list_groups()) == {"SUPERP_001", "SUPERP_002"}
    assert s._table.item(2, s.NETWORK).text() == "not trained" and not _box(s, 2).isEnabled()


def test_a_network_trained_during_a_run_can_be_used_at_once(qapp, section, monkeypatch):
    """The look that follows a training waits for a run of the window to end; the row is ready before."""
    import threading

    from linac_gen_gui.interphase.workers import WALK_LOCK

    from linac_gen.surrogates import group_training as T
    began, go = threading.Event(), threading.Event()

    def train(places, *_a, **_k):
        began.set()
        assert go.wait(60.0)
        _keep_networks()
        return [(place, T.find_network(place)[0], "") for place in places]

    monkeypatch.setattr(T, "train_groups", train)
    s = section
    s.train(["SUPERP_003"], T.Ranges(), 1)
    _until(qapp, began.is_set)
    assert WALK_LOCK.acquire(timeout=30.0)                               # a run of the window begins
    try:
        go.set()
        _until(qapp, lambda: "The network can be used" in s._status.text())
        assert s._states[2].network is not None and s._states[0].network is None
        assert _box(s, 2).isEnabled() and not _box(s, 0).isEnabled()
        _box(s, 2).setChecked(True)
        assert list(registry.list_groups()) == ["SUPERP_003"]
        _until(qapp, lambda: s._look_worker is not None, 10.0)            # ... and it waits
        qapp.processEvents()
        assert s._states[0].network is None
    finally:
        WALK_LOCK.release()
    _until(qapp, lambda: s._look_worker is None and s._states[0].network is not None)
    assert list(registry.list_groups()) == ["SUPERP_003"] and _box(s, 2).isChecked() and _box(s, 0).isEnabled()


def test_a_lattice_before_is_let_go(qapp):
    """Its threads end, and nothing of the section holds a lattice that is no longer the window's."""
    import gc
    import weakref

    from linac_gen_gui.interphase.state import AppState
    from linac_gen_gui.interphase.tabs.surrogate_groups import GroupsSection
    state = AppState()
    s = GroupsSection(state)

    def show(n: int):
        lattice, beam, _sc = load(n)
        state.set_beam_config(beam)
        state.set_lattice(lattice, path=None)
        s.start_over()
        _until(qapp, lambda: len(s._states) == 3 and s._look_worker is None)
        return weakref.ref(lattice)

    first = show(200)
    assert first() is not None
    second = show(300)
    qapp.processEvents()                                                  # (the thread of the look is deleted)
    gc.collect()
    assert first() is None and second() is state.lattice
    for w in s.shutdown_begin():
        assert w.wait(30_000)


# ---- other parts of the window that track ------------------------------------------------------------------------------------------------
def test_a_parameter_scan_stopped_during_its_check(qapp, monkeypatch):
    """The check of the design lattice takes two runs: Stop ends it between them, and no point is run."""
    from linac_gen_gui.interphase.dialogs.parameter_scan import _ScanWorker
    from linac_gen_gui.interphase.state import AppState

    from linac_gen.core import simulation
    lattice, beam, _sc = load(300, current=0.0)
    state = AppState()
    state.set_beam_config(beam)
    state.set_lattice(lattice, path=None)
    _keep_networks()
    for q in (CORRECTOR, PLAIN):
        registry.register_group(G.load_network(str(next(f for f in networks_folder().iterdir()
                                                        if G.load_network(f).name == lattice.elements[q].name))),
                                lattice.elements[q].name)
    child = lattice.elements[CORRECTOR].children[0][1]
    w = _ScanWorker(state, lattice.elements[CORRECTOR], "voltage_rel", [0.0, 0.01], "mp", "sigma_x", "last")
    runs, real = [], simulation.Simulation.run

    def run(self, *a, **k):
        runs.append(1)
        w.request_stop()                                                  # Stop, during the first run of the check
        return real(self, *a, **k)

    monkeypatch.setattr(simulation.Simulation, "run", run)
    done = []
    w.finished_ok.connect(lambda values, scalars: done.append(scalars))
    w.run()                                                               # (in this thread)
    assert len(runs) == 1 and not w.surrogates.use and w.surrogates.note == "surrogates not used: the study was stopped"
    assert len(done) == 1 and all(v != v for v in done[0]) and child.kb == 17.0


def test_the_scan_of_the_steps_goes_through_the_field_maps(qapp):
    """The Numerics tab's scan asks how the result changes with steps and mesh: with other steps than its training's a
    network does not stand for its group anyway, and a scan that has some points with and some without is no scan."""
    from linac_gen_gui.interphase.tabs.convergence_tab import AXIS_GRID, _ScanWorker
    lattice, beam, _sc = load(300)
    kept = lattice.step_config
    rows = {}
    for used in (False, True):
        registry.clear()
        if used:
            for f in networks_folder().iterdir():
                registry.register_group(G.load_network(f))
        w = _ScanWorker(lattice, beam, AXIS_GRID, [16], fixed_nx=16, fixed_extent=5.0,
                        fixed_step1=float(kept.integration_steps_per_metre), fixed_step2=float(kept.sc_steps_per_metre),
                        scan_n_particles=300, parallel_workers=0)
        out, failed = [], []
        w.row_done.connect(lambda i, d, out=out: out.append(d))
        w.failed.connect(failed.append)
        w.run()
        assert failed == [] and len(out) == 1
        rows[used] = out[0]
    assert len(registry.list_groups()) == 3 and lattice.step_config is kept
    same = [k for k, v in rows[False].items() if isinstance(v, float) and k != "elapsed"]
    assert len(same) >= 5 and all(rows[True][k] == rows[False][k] for k in same)


# ---- the dialog --------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def dialog(qapp, section):
    from linac_gen_gui.interphase.tabs.surrogate_groups import TrainGroupsDialog
    d = TrainGroupsDialog([q.place for q in section._states], ["SUPERP_001", "SUPERP_003"])
    yield d
    d.deleteLater()


def _row(d, name):
    return next(r for r, (_p, s) in enumerate(d._rows) if name in s.name)


def test_the_dialogs_ranges(dialog):
    from linac_gen.surrogates.group_training import Ranges, available_workers, settings_of
    d = dialog
    assert [p.group.name for p, _s in d._rows] == ["SUPERP_001"] * 4 + ["SUPERP_003"] * 3
    assert d.ranges() == Ranges() and d._ok.isEnabled()
    assert d.processes() == min(2, available_workers())                       # one for each group
    assert d._table.item(0, d.LOW).text() == "80 %" and d._table.item(0, d.HIGH).text() == "120 %"
    d._magnets.setValue(15.0)
    assert d._table.item(0, d.LOW).text() == "85 %"
    row = _row(d, "FMAP_003")
    before = float(d._table.item(row, d.HIGH).text())
    d._correctors.setValue(8.0)
    assert 1.8 * before < float(d._table.item(row, d.HIGH).text()) < 2.2 * before
    # one setting typed in, kept when the general part changes
    row = _row(d, "FMAP_010")
    d._table.item(row, d.HIGH).setText("150 %")
    assert d.ranges().limits == {"FMAP_010": (0.85, 1.5)}
    d._magnets.setValue(10.0)
    row = _row(d, "FMAP_010")
    assert d._table.item(row, d.HIGH).text() == "150 %" and d._table.item(0, d.HIGH).text() == "110 %"
    made = {s.name.split(" ")[0]: (s.low, s.high) for p in d._places if p.group.name == "SUPERP_003"
            for s in settings_of(p, d.ranges())}
    assert made == {"FMAP_009": (0.9, 1.1), "FMAP_010": (0.85, 1.5), "FMAP_011": (0.9, 1.1)}


def test_the_dialog_says_what_is_wrong(dialog):
    d = dialog
    row = _row(d, "FMAP_010")
    d._table.item(row, d.HIGH).setText("wide")
    assert "is not a number" in d._problem.text() and not d._ok.isEnabled()
    d._table.item(row, d.HIGH).setText("50 %")
    assert "a range from 0.8 to 0.5" in d._problem.text() and not d._ok.isEnabled()
    d._table.item(row, d.HIGH).setText("130")
    assert d._problem.text() == "" and d._ok.isEnabled() and d.ranges().limits["FMAP_010"] == (0.8, 1.3)


def test_magnets_on_one_supply(dialog):
    from PyQt6.QtCore import QItemSelectionModel
    d = dialog
    assert not d._tie_btn.isEnabled() and not d._untie_btn.isEnabled()

    def select(*names):
        d._table.clearSelection()
        model = d._table.selectionModel()
        for name in names:
            model.select(d._table.model().index(_row(d, name), 0),
                         QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)

    select("FMAP_009", "FMAP_004")                         # two groups
    assert not d._tie_btn.isEnabled()
    select("FMAP_001", "FMAP_003")                         # a corrector
    assert not d._tie_btn.isEnabled()
    select("FMAP_009", "FMAP_011")
    assert d._tie_btn.isEnabled()
    d._tie_btn.click()
    assert d.ranges().tied == (("FMAP_009", "FMAP_011"),)
    assert [s.maps for p, s in d._rows if p.group.name == "SUPERP_003"] == [(0, 2), (1,)]
    select("FMAP_009", "FMAP_010")                         # the two and the third: one tie of three, not two ties
    d._tie_btn.click()
    assert len(d.ranges().tied) == 1 and set(d.ranges().tied[0]) == {"FMAP_009", "FMAP_010", "FMAP_011"}
    assert [s.maps for p, s in d._rows if p.group.name == "SUPERP_003"] == [(0, 1, 2)]
    select("FMAP_009")
    assert d._untie_btn.isEnabled()
    d._untie_btn.click()
    assert d.ranges().tied == () and len([1 for p, _s in d._rows if p.group.name == "SUPERP_003"]) == 3


# ---- in the window -------------------------------------------------------------------------------------------------------------------------
def test_the_tab_has_the_section(qapp):
    from linac_gen_gui.interphase.state import AppState
    from linac_gen_gui.interphase.tabs.surrogate_groups import GroupsSection
    from linac_gen_gui.interphase.tabs.surrogates_tab import SurrogatesTab
    tab = SurrogatesTab(AppState())
    (s,) = tab.findChildren(GroupsSection)
    lattice, beam, _sc = load(100)
    tab.state.set_beam_config(beam)
    tab.state.set_lattice(lattice, path=None)
    _until(qapp, lambda: len(s._states) == 3)
    for w in s.shutdown_begin():
        w.wait(30_000)


def test_the_dialog_refuses_what_a_training_would(dialog):
    d = dialog
    d._energy.setValue(100.0)
    assert "an energy range of 100 MeV at 5 MeV" in d._problem.text() and not d._ok.isEnabled()
    d._energy.setValue(0.0)
    d._radius.setValue(150.0)
    assert "its field maps end at 15 mm" in d._problem.text() and not d._ok.isEnabled()
    d._radius.setValue(0.0)
    assert d._problem.text() == "" and d._ok.isEnabled()



# ---- the threads, Train all, closing ------------------------------------------------------------------------------------------------
def test_a_thread_works_on_a_copy_with_the_windows_steps(qapp):
    from dataclasses import replace

    from linac_gen_gui.interphase.tabs import surrogate_groups as W
    lattice, beam, _sc = load(100)
    before = lattice.step_config
    steps = replace(before, integration_steps_per_metre=2.0 * before.integration_steps_per_metre)
    own = W._Worker(lattice, beam, steps)._own_lattice()
    assert own is not lattice and own.elements[PLAIN] is not lattice.elements[PLAIN]
    assert own.step_config is steps and lattice.step_config is before
    assert W._Worker(lattice, beam, None)._own_lattice().step_config == before


def test_train_all_takes_the_groups_without_a_network_or_else_all(qapp, section, monkeypatch):
    s, asked = section, []
    monkeypatch.setattr(s, "_open_training", asked.append)
    s._train_all_btn.click()                               # none has a network
    _keep_networks()
    _look(qapp, s)
    assert all(q.network is not None for q in s._states)
    s._train_all_btn.click()                               # every one has: all of them again
    s._states[1].network = None
    s._train_all_btn.click()                               # one has none
    every = ["SUPERP_001", "SUPERP_002", "SUPERP_003"]
    assert asked == [every, every, ["SUPERP_002"]]


def test_closing_stops_a_training(qapp, section, monkeypatch):
    import threading

    from linac_gen.core.cancelled import OperationCancelled
    from linac_gen.surrogates import group_training as T
    began, seen = threading.Event(), []

    def train(places, *a, should_stop=None, **k):
        began.set()
        end = time.time() + 40.0
        while not should_stop() and time.time() < end:
            time.sleep(0.02)
        seen.append(bool(should_stop()))
        raise OperationCancelled("stopped")

    monkeypatch.setattr(T, "train_groups", train)
    s = section
    s.train(["SUPERP_003"], T.Ranges(), 1)
    _until(qapp, began.is_set)
    busy = s.shutdown_begin()
    assert busy == [s._train_worker] and busy[0].wait(15_000) and seen == [True]


def test_an_answer_of_another_look_is_left_out(qapp, section):
    """What a thread that is not the one looking now has found (a look before it, for the lattice before)."""
    from linac_gen_gui.interphase.tabs import surrogate_groups as W
    s = section
    assert len(s._states) == 3 and s._table.rowCount() == 3
    old = W._LookWorker(s.state.lattice, s.state.beam_config, None)
    old.found.connect(s._on_found)
    old.found.emit([])
    qapp.processEvents()
    assert old is not s._look_worker and len(s._states) == 3 and s._table.rowCount() == 3
