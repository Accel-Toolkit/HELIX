"""The Surrogates tab's section "Groups of superposed field maps": their networks (``linac_gen.surrogates.groups``),
trained from the field maps (``group_training``), used in multiparticle runs and compared with the field maps.

``GroupsSection`` lists every group of the lattice with the network that stands for it as the lattice is set.  A tick
under Use puts the network into ``surrogates.registry``, which the next multiparticle run asks; the ticks show what is
in there.  All that takes time runs in a thread of its own, on a copy of the lattice made while no run walks it
(``workers.WALK_LOCK``) and with the steps a run of the window takes (``step_config_provider``).
"""
from __future__ import annotations

import contextlib
import copy
import threading
from collections import Counter

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from linac_gen.core.cancelled import OperationCancelled
from linac_gen_gui.interphase import theme
from linac_gen_gui.interphase.plots.plot_style import cursor_pen, curve_pen, style_plot
from linac_gen_gui.interphase.tabs.results_tab import _PopupPlot
from linac_gen_gui.interphase.workers import WALK_LOCK, acquire_walk_lock

#: what a map is, in words: one, several
KINDS = {"quadrupole": ("quadrupole", "quadrupoles"), "solenoid": ("solenoid", "solenoids"),
         "corrector": ("corrector", "correctors"), "cavity": ("cavity", "cavities"),
         "electrostatic": ("electrostatic map", "electrostatic maps"), "mixed": ("mixed map", "mixed maps"),
         "": ("map without a field", "maps without a field")}
COLOURS = (theme.ACCENT, "#a3e635")
_NOTE = f"color:{theme.TEXT_2}; font-size:12px;"
#: the theme draws a disabled button like any other
_BUTTON = f"QPushButton:disabled {{ color:{theme.TEXT_DIM}; background:{theme.BG_1}; }}"


# ---- in threads of their own -------------------------------------------------------------------------------------------------------
class _Worker(QThread):
    """A thread for work on a copy of the lattice, which ``request_stop`` ends early."""
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, lattice, beam_config, step_config, parent=None):
        super().__init__(parent)
        self._lattice, self._beam_config, self._steps = lattice, copy.deepcopy(beam_config), step_config
        self._stop_event = threading.Event()
        self.setStackSize(16 * 1024 * 1024)                 # (numpy's threaded linear algebra needs more than Qt gives)

    def request_stop(self) -> None:
        self._stop_event.set()

    def _stopping(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def _own_lattice(self):
        from linac_gen.surrogates.groups import copy_lattice
        if not acquire_walk_lock(self._stopping):
            raise OperationCancelled("stopped")
        try:
            lattice = copy_lattice(self._lattice)
        finally:
            WALK_LOCK.release()
        if self._steps is not None:
            lattice.step_config = self._steps
        return lattice

    def run(self) -> None:
        try:
            self._work()
        except OperationCancelled:
            self.cancelled.emit()
        except Exception as error:                                          # noqa: BLE001
            self.failed.emit(f"{type(error).__name__}: {error}")
        finally:
            self._lattice = None                            # (Qt keeps the thread as long as the section)

    def _work(self) -> None:
        raise NotImplementedError


class _LookWorker(_Worker):
    """The groups of the lattice, each with the network that stands for it (``group_training.states_of``)."""
    found = pyqtSignal(object)

    def _work(self) -> None:
        from linac_gen.cli.common import build_ref
        from linac_gen.surrogates.group_training import states_of
        self.found.emit(states_of(self._own_lattice(), build_ref(self._beam_config)))


class _TrainWorker(_Worker):
    """Networks for the groups ``names`` (``group_training.train_groups``)."""
    progress = pyqtSignal(object)                           # {name of the group: how far it is, 0..1}
    trained = pyqtSignal(object, str)                       # [(name, network or None, why not)], a note

    def __init__(self, *args, names, ranges, processes, parent=None):
        super().__init__(*args, parent=parent)
        self._names, self._ranges, self._processes = list(names), ranges, int(processes)

    def _work(self) -> None:
        from linac_gen.cli.common import build_ref
        from linac_gen.surrogates.group_training import add_beam, places_of, train_groups
        lattice = self._own_lattice()
        places = places_of(lattice, build_ref(self._beam_config), self._names)
        names = [p.group.name for p in places]
        problem = add_beam(places, lattice, self._beam_config, should_stop=self._stopping)
        out = train_groups(places, self._ranges, workers=self._processes, should_stop=self._stopping,
                           progress=lambda parts: self.progress.emit(dict(zip(names, parts, strict=True))))
        note = f"tested with a round beam, as the envelope run gave none ({problem})" if problem else ""
        self.trained.emit([(place.group.name, network, why) for place, network, why in out], note)


class _CompareWorker(_Worker):
    """A run through the field maps and one with the networks in use (``compare.compare_groups``)."""
    progress = pyqtSignal(int, int, int)                    # run (0, 1), element, elements
    compared = pyqtSignal(object)

    def __init__(self, *args, sc_config, parent=None):
        super().__init__(*args, parent=parent)
        self._sc = sc_config

    def _work(self) -> None:
        from linac_gen.surrogates.compare import compare_groups
        self.compared.emit(compare_groups(
            self._own_lattice(), self._beam_config, sc_config=self._sc, should_abort=self._stopping,
            progress_callback=self.progress.emit))


# ---- the section -------------------------------------------------------------------------------------------------------------------
def maps_in_words(group) -> str:
    """``3 quadrupoles, 1 corrector``."""
    from linac_gen.surrogates.group_training import kind_of
    kinds = Counter(kind_of(c) for _z, c in group.children)
    return ", ".join(f"{n} {KINDS[kind][n > 1]}" for kind, n in kinds.items())


def _file(child) -> str:
    return str(getattr(child, "field_file", "") or "").replace("\\", "/").rsplit("/", 1)[-1]


def _key(group) -> tuple:
    """What tells a group from one of the same name in another lattice."""
    return group.name, group.length, tuple((z0, _file(c)) for z0, c in group.children)


class _Text(QLabel):
    """Wrapped text that keeps the height it needs: a layout under pressure gives a wrapped label one line only."""

    def __init__(self, text: str = "", style: str = _NOTE):
        super().__init__(text)
        self.setWordWrap(True)
        self.setStyleSheet(style)

    def setText(self, text: str) -> None:                                   # noqa: N802 (Qt)
        super().setText(text)
        self._fit()

    def resizeEvent(self, event) -> None:                                   # noqa: N802 (Qt)
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        height = self.heightForWidth(self.width())
        if height > 0 and height != self.minimumHeight():
            self.setMinimumHeight(height)


class GroupsSection(QGroupBox):
    """The table of the groups, their training, use and comparison."""

    GROUP, MAPS, NETWORK, ERROR, USE = range(5)

    def __init__(self, state, parent=None):
        super().__init__("Groups of superposed field maps", parent)
        self.state = state
        #: the settings a run of the window takes: ``() -> StepConfig``, ``(current, continuous=) -> SpaceChargeConfig``
        self.step_config_provider = None
        self.sc_config_provider = None
        self._states: list = []                             # GroupState, as last looked at
        self._left: dict = {}                               # in use when they left the lattice: {name: (_key, network)}
        self._parts: dict = {}                              # of the training: {_key of a group: how far, 0..1}
        self._keys: dict = {}                               # of the training: {name: _key}
        self._look_worker = self._train_worker = self._compare_worker = None
        self._look_again = False
        self._compare_dialog = None
        self._compare_runs = False                          # the run the window shows as going on is the comparison
        self._said = ""                                     # the last result, which a look leaves on the status line

        v = QVBoxLayout(self)
        v.setSpacing(8)
        self._none = _Text("This lattice has no groups of superposed field maps.")
        v.addWidget(self._none)
        self._body = QWidget()
        v.addWidget(self._body)
        b = QVBoxLayout(self._body)
        b.setContentsMargins(0, 0, 0, 0)
        b.setSpacing(8)

        b.addWidget(_Text(
            "A trained network replaces a group's field maps in multiparticle runs with space charge.  It holds as long as "
            "the settings stay inside its trained range; outside, the group goes through its field maps and the run says "
            "so.  Envelope runs and matching always use the field maps."))

        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(["Group", "Maps", "Network", "Largest error", "Use"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        head = self._table.horizontalHeader()
        for column in range(5):
            head.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch if column == self.NETWORK
                                      else QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemSelectionChanged.connect(self._set_enabled)
        b.addWidget(self._table)

        def button(text, tip, slot, main=False):
            q = QPushButton(text)
            q.setToolTip(tip)
            q.setStyleSheet(_BUTTON if not main else (
                f"QPushButton {{ background:{theme.ACCENT}; color:#00161c; border:0; border-radius:3px; padding:6px 14px; "
                f"font-weight:600; }} {_BUTTON}"))
            q.clicked.connect(slot)
            return q

        row = QHBoxLayout()
        self._train_btn = button("Train selected…", "Train networks for the selected rows of the table", self._on_train,
                                 main=True)
        self._train_all_btn = button("Train all…", "Train every group that has no network for its settings (all of them "
                                     "again when each has one)", self._on_train_all)
        self._use_all_btn = button("Use all", "Use every network of the table in multiparticle runs", self._on_use_all)
        self._use_none_btn = button("Use none", "Track through the field maps", self._on_use_none)
        self._compare_btn = button("Compare with the field maps", "Track the beam twice, through the field maps and with "
                                   "the networks in use, and show both along the line", self._on_compare)
        self._particles = QSpinBox()
        self._particles.setRange(100, 10_000_000)
        self._particles.setSingleStep(1000)
        self._particles.setValue(10_000)
        self._particles.setGroupSeparatorShown(True)
        self._cancel_btn = button("Cancel", "Stop the training or the comparison", self._on_cancel)
        for q in (self._train_btn, self._train_all_btn, self._use_all_btn, self._use_none_btn):
            row.addWidget(q)
        row.addSpacing(16)
        row.addWidget(self._compare_btn)
        row.addWidget(QLabel("particles:"))
        row.addWidget(self._particles)
        row.addStretch(1)
        row.addWidget(self._cancel_btn)
        b.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Particles outside the trained range:"))
        self._outside = QComboBox()
        self._outside.addItem("through the field maps", "maps")
        self._outside.addItem("with the network", "network")
        self._outside.setToolTip("Mostly particles far from the axis.  Through the field maps is exact; with the network is "
                                 "a little faster, and those particles are less accurate.")
        from linac_gen.surrogates import groups
        try:
            self._outside.setCurrentIndex(max(self._outside.findData(groups.outside_rule()), 0))
        except ValueError:                                  # a wrong value in the environment: the default
            groups.set_outside("maps")
        self._outside.currentIndexChanged.connect(self._on_outside)
        row.addWidget(self._outside)
        row.addStretch(1)
        b.addLayout(row)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        b.addWidget(self._bar)
        self._status = _Text(style=f"color:{theme.TEXT_1}; font-size:12px;")
        self._status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        b.addWidget(self._status)

        # several changes in a row (a loaded project, an undo of many) are one look
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._look)
        self._timer_fill = QTimer(self)
        self._timer_fill.setSingleShot(True)
        self._timer_fill.timeout.connect(self._fill)
        state.beam_config_changed.connect(self._on_beam_changed)
        state.running_changed.connect(self._on_running_changed)
        self._set_enabled()
        self.refresh()

    # -- what the lattice has ---------------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """Look again, soon: the lattice, the beam or the steps may have changed."""
        from linac_gen.elements.superposed_field_map import SuperposedFieldMap
        lattice = self.state.lattice
        some = lattice is not None and any(isinstance(e, SuperposedFieldMap) for e in lattice.elements)
        self._none.setVisible(not some)
        self._body.setVisible(some)
        if some:
            self._timer.start()
            return
        self._timer.stop()
        self._states = []
        self._fill()

    def start_over(self) -> None:
        """Another lattice was loaded (the tab has emptied the registry)."""
        self._states, self._left, self._said = [], {}, ""
        self._status.setText("Training…" if _runs(self._train_worker) else "")
        self._fill()
        self.refresh()

    def _on_beam_changed(self, _config) -> None:
        self.refresh()

    def _on_running_changed(self, running: bool) -> None:
        if not running and self._compare_runs:              # the toolbar's Stop
            self._compare_runs = False
            self._compare_worker.request_stop()
            self._status.setText("Stopping…")
        self._set_enabled()

    def showEvent(self, event) -> None:                                     # noqa: N802 (Qt)
        if self._body.isVisibleTo(self):                    # the steps of the Numerics tab may have changed
            self._timer.start()
        super().showEvent(event)

    def _setup(self) -> tuple:
        steps = self.step_config_provider() if self.step_config_provider else None
        return self.state.lattice, self.state.beam_config, steps

    def _look(self) -> None:
        if self.state.lattice is None:
            return
        if self.state.beam_config is None:
            self._status.setText("Set the beam first (Beam tab): a network is trained at the beam's energy.")
            return
        if _runs(self._look_worker):
            self._look_again = True
            return
        self._look_again = False
        self._look_worker = w = _LookWorker(*self._setup(), parent=self)
        w.found.connect(self._on_found)
        w.failed.connect(self._on_look_failed)
        w.finished.connect(self._on_look_finished)
        w.start()

    def _on_look_finished(self) -> None:
        w = self.sender()
        if w is self._look_worker:
            self._look_worker = None
        w.deleteLater()
        if self._look_again:
            self._timer.start()

    def _on_look_failed(self, why: str) -> None:
        if self.sender() is self._look_worker:
            self._status.setText(f"The groups could not be read: {why}")

    def _on_found(self, states) -> None:
        if self.sender() is not self._look_worker or self._look_again:
            return
        self.show_states(states)

    def show_states(self, states) -> None:
        """Take over what a look found.  A group in use gets the network that stands for it now; one that left the
        lattice is no longer in use, until it comes back (an undo)."""
        from linac_gen.surrogates import registry
        before = {q.group.name: _key(q.group) for q in self._states}
        self._states = list(states)
        by_name = {q.group.name: q for q in self._states}
        for name, network in registry.list_groups().items():
            now = by_name.get(name)
            if now is None:
                registry.unregister_group(name)
                self._left[name] = before.get(name), network
            elif now.network is not None and now.network.stamp != network.stamp:    # trained again
                registry.register_group(now.network, name)
        for name in [n for n in self._left if n in by_name]:
            key, network = self._left.pop(name)
            if _key(by_name[name].group) == key:
                registry.register_group(by_name[name].network or network, name)
        self._fill()
        if not self._said and not self._busy():
            ready = sum(q.network is not None for q in self._states)
            self._status.setText(f"{len(self._states)} group{'s' * (len(self._states) != 1)}, {ready} with a network for "
                                 "its settings.")

    def _fill(self) -> None:
        from linac_gen.surrogates import registry
        used, chosen = registry.list_groups(), set(self._selected())
        self._table.blockSignals(True)
        try:
            self._table.setRowCount(len(self._states))
            for row, q in enumerate(self._states):
                for column, (text, tip, colour) in enumerate(self._cells(q, q.group.name in used)):
                    item = QTableWidgetItem(text)
                    item.setToolTip(tip)
                    if colour:
                        item.setForeground(QColor(colour))
                    self._table.setItem(row, column, item)
                can = q.network is not None or q.group.name in used
                box = QCheckBox()
                box.setObjectName(q.group.name)
                box.setChecked(q.group.name in used)
                box.setEnabled(can)
                box.setToolTip("Use the network in multiparticle runs" if can else "Train a network first")
                box.toggled.connect(self._on_use_toggled)
                self._table.setCellWidget(row, self.USE, box)
            for row, q in enumerate(self._states):
                if q.group.name in chosen:
                    for column in range(self.USE):
                        self._table.item(row, column).setSelected(True)
            rows = min(max(len(self._states), 1), 15)
            self._table.setFixedHeight(self._table.horizontalHeader().sizeHint().height() + 6
                                       + rows * self._table.verticalHeader().defaultSectionSize())
        finally:
            self._table.blockSignals(False)
        self._set_enabled()

    def _cells(self, q, used: bool):
        """(text, tooltip, colour) of a group's name, maps, network and error."""
        from linac_gen.surrogates.group_training import kind_of
        yield q.group.name, f"element {q.index + 1} of the lattice, {q.group.length:g} mm long", ""
        yield (maps_in_words(q.group), "\n".join(
            f"{c.name}: {KINDS[kind_of(c)][0]}, {_file(c)}, from {z0:g} to {z0 + c.length:g} mm"
            for z0, c in q.group.children), "")
        if _key(q.group) in self._parts:
            yield f"training {100 * self._parts[_key(q.group)]:.0f} %", "", theme.ACCENT
        elif q.place is None:
            yield f"none possible: {q.why}", q.why, theme.TEXT_DIM
        elif q.network is not None:
            from linac_gen.surrogates.groups import named
            m = q.network.meta
            yield "trained", (f"trained {m.get('created', '')[:16].replace('T', ' ')} with HELIX {m.get('helix_version', '?')}, "
                              f"{m.get('samples', '?')} random settings\n" + "\n".join(
                                  f"{named(s, q.group)}: {_range_text(s)}" for s in q.network.settings)
                              + f"\nenergy: ±{q.network.energy_range:g} MeV\ndistance from the axis: "
                              f"{float(q.network.radius.min()):g} mm\n{q.network.folder}"), theme.OK
        elif q.why:
            yield f"{'field maps' if used else 'to be trained'}: {q.why}", q.why, theme.WARN
        else:
            yield "not trained", "", theme.TEXT_2
        yield (*_error_text(q.network), "") if q.network is not None else ("—", "", "")

    def _selected(self) -> list:
        rows = sorted({i.row() for i in self._table.selectedIndexes()})
        return [self._states[r].group.name for r in rows if r < len(self._states)]

    def _busy(self) -> bool:
        return _runs(self._train_worker) or _runs(self._compare_worker)

    def _set_enabled(self) -> None:
        from linac_gen.surrogates import registry
        free = not self._busy() and not self.state.running
        possible = {q.group.name for q in self._states if q.place is not None}
        used = set(registry.list_groups())
        self._train_btn.setEnabled(free and bool(possible & set(self._selected())))
        self._train_all_btn.setEnabled(free and bool(possible))
        self._use_all_btn.setEnabled(any(q.network is not None for q in self._states))
        self._use_none_btn.setEnabled(bool(used))
        self._compare_btn.setEnabled(free and bool(used))
        self._cancel_btn.setVisible(self._busy())
        self._bar.setVisible(self._busy())
        config = self.state.beam_config
        from_file = getattr(config, "source", "") == "file"
        self._particles.setEnabled(not from_file)
        self._particles.setToolTip("A beam from a file: all its particles are tracked" if from_file else
                                   "How many particles the comparison tracks")

    # -- use -------------------------------------------------------------------------------------------------------------------------
    def _on_use_toggled(self, on: bool) -> None:
        name = self.sender().objectName()
        for q in self._states:
            if q.group.name == name:
                self._use(q, on)
        self._timer_fill.start()                            # (not here: it would delete the box that is calling)

    @staticmethod
    def _use(q, on: bool) -> None:
        from linac_gen.surrogates import registry
        if on and q.network is not None:
            registry.register_group(q.network, q.group.name)
        elif not on:
            registry.unregister_group(q.group.name)

    def _on_use_all(self) -> None:
        for q in self._states:
            if q.network is not None:
                self._use(q, True)
        self._fill()

    def _on_use_none(self) -> None:
        self._left = {}
        for q in self._states:
            self._use(q, False)
        self._fill()

    def _on_outside(self, _index: int) -> None:
        from linac_gen.surrogates.groups import set_outside
        set_outside(self._outside.currentData())

    # -- training ----------------------------------------------------------------------------------------------------------------------
    def _on_train(self) -> None:
        self._open_training([q.group.name for q in self._states
                             if q.place is not None and q.group.name in set(self._selected())])

    def _on_train_all(self) -> None:
        possible = [q for q in self._states if q.place is not None]
        self._open_training([q.group.name for q in possible if q.network is None] or [q.group.name for q in possible])

    def _open_training(self, names) -> None:
        if not names or self._busy() or self.state.running:
            return
        dialog = TrainGroupsDialog([q.place for q in self._states if q.place is not None], names, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.train(names, dialog.ranges(), dialog.processes())
        dialog.deleteLater()

    def train(self, names, ranges, processes: int) -> None:
        """Train networks for the groups ``names``."""
        self._keys = {q.group.name: _key(q.group) for q in self._states if q.group.name in names}
        self._parts, self._said = dict.fromkeys(self._keys.values(), 0.0), ""
        self._train_worker = w = _TrainWorker(*self._setup(), names=names, ranges=ranges, processes=processes, parent=self)
        w.progress.connect(self._on_train_progress)
        w.trained.connect(self._on_trained)
        w.failed.connect(self._on_train_failed)
        w.cancelled.connect(self._on_train_cancelled)
        w.finished.connect(self._on_work_finished)
        w.start()
        self._bar.setValue(0)
        self._status.setText(f"Training {len(names)} network{'s' * (len(names) != 1)}…")
        self._fill()

    def _on_train_progress(self, parts) -> None:
        if self.sender() is not self._train_worker:
            return
        self._parts = {self._keys.get(name): part for name, part in parts.items()}
        self._bar.setValue(int(100 * sum(parts.values()) / max(len(parts), 1)))
        for row, q in enumerate(self._states):
            part = self._parts.get(_key(q.group))
            if part is not None and self._table.item(row, self.NETWORK) is not None:
                self._table.item(row, self.NETWORK).setText(f"training {100 * part:.0f} %")

    def _on_trained(self, results, note: str) -> None:
        if self.sender() is not self._train_worker:
            return
        from linac_gen.surrogates.group_training import stands_for
        good = [name for name, network, _why in results if network is not None and not network.meta.get("failed")]
        # (they can be used at once: the look that follows waits for the end of a run that is going on)
        new = {self._keys.get(name): network for name, network, _why in results if name in good}
        for q in self._states:
            network = new.get(_key(q.group))
            if network is not None and q.place is not None and not stands_for(network, q.place):
                q.network, q.why = network, ""
        lines = ["No network can be used." if not good else "The network can be used: tick Use to track with it."
                 if len(results) == 1 else f"{len(good)} of {len(results)} networks can be used: tick Use to track with them."]
        lines += [f"{name}: {why or network.meta['failed']}" for name, network, why in results if name not in good]
        if not {_key(q.group) for q in self._states} & set(self._keys.values()):
            lines[0] = f"The training for the lattice before is finished: {len(good)} of {len(results)} networks can be used."
        self._finish_training("\n".join([*lines, *([note] if note else [])]))

    def _on_train_failed(self, why: str) -> None:
        if self.sender() is self._train_worker:
            self._finish_training(f"The training failed: {why}")

    def _on_train_cancelled(self) -> None:
        if self.sender() is self._train_worker:
            self._finish_training("Training stopped.  The networks that were ready are kept.")

    def _finish_training(self, text: str) -> None:
        self._parts, self._said = {}, text
        self._status.setText(text)
        self._fill()
        self.refresh()

    # -- comparison ----------------------------------------------------------------------------------------------------------------------
    def _on_compare(self) -> None:
        if self._busy() or self.state.running or self.state.beam_config is None:
            return
        lattice, config, steps = self._setup()
        config = copy.deepcopy(config)
        if self._particles.isEnabled():
            config.n_particles = self._particles.value()
        try:
            from linac_gen.distributions.factory import create_beam
            few = copy.deepcopy(config)
            few.n_particles = min(100, int(config.n_particles))
            continuous = bool(getattr(create_beam(few, seed=42), "continuous", False))
            sc = self.sc_config_provider(config.current, continuous=continuous) if self.sc_config_provider else None
        except Exception as error:                                          # noqa: BLE001
            QMessageBox.critical(self, "Compare with the field maps", str(error))
            return
        self._said = ""
        self._compare_worker = w = _CompareWorker(lattice, config, steps, sc_config=sc, parent=self)
        w.progress.connect(self._on_compare_progress)
        w.compared.connect(self._on_compared)
        w.failed.connect(self._on_compare_failed)
        w.cancelled.connect(self._on_compare_cancelled)
        w.finished.connect(self._on_work_finished)
        self.state.set_running(True)
        self._compare_runs = True
        w.start()
        self.state.add_run_worker(w)
        self._bar.setValue(0)
        self._status.setText("Tracking through the field maps…")
        self._set_enabled()

    def _on_compare_progress(self, run: int, i: int, n: int) -> None:
        if self.sender() is self._compare_worker:
            self._bar.setValue(int(100 * i / max(n, 1)))
            self._status.setText("Tracking with the networks…" if run else "Tracking through the field maps…")

    def _end_compare(self, text: str) -> None:
        if self._compare_runs:                              # (else the toolbar's Stop has ended it already)
            self._compare_runs = False
            self.state.set_running(False)
        self._said = text
        self._status.setText(text)

    def _on_compared(self, report) -> None:
        if self.sender() is not self._compare_worker:
            return
        if not report.used():
            text = report.summary_text()
            self._end_compare(text[0].upper() + text[1:] + ".")
            return
        maps = [f"{q['element']}: {q['why']}" for q in report.said if not q["used"]]
        self._end_compare(
            f"Largest difference of the rms size: x {abs(report.largest('sigma_x')[0]):.2g} %, y "
            f"{abs(report.largest('sigma_y')[0]):.2g} %.  {report.wall_maps_s:.1f} s through the field maps, "
            f"{report.wall_networks_s:.1f} s with the networks of {report.used()} of {len(report.said)} groups."
            + (f"  Through the field maps both times: {'; '.join(maps)}." if maps else ""))
        self.show_comparison(report)

    def show_comparison(self, report) -> None:
        if self._compare_dialog is not None:
            self._compare_dialog.close()
            self._compare_dialog.deleteLater()
        path = getattr(self.state, "lattice_path", None)
        self._compare_dialog = CompareGroupsDialog(report, str(path or ""), parent=self)
        self._compare_dialog.show()

    def _on_compare_failed(self, why: str) -> None:
        if self.sender() is self._compare_worker:
            self._end_compare(f"The comparison failed: {why}")

    def _on_compare_cancelled(self) -> None:
        if self.sender() is self._compare_worker:
            self._end_compare("Comparison stopped.")

    # -- both -----------------------------------------------------------------------------------------------------------------------------
    def _on_work_finished(self) -> None:
        with contextlib.suppress(RuntimeError):             # (the window is closing)
            self._set_enabled()

    def _on_cancel(self) -> None:
        for w in (self._train_worker, self._compare_worker):
            if _runs(w):
                w.request_stop()
                self._status.setText("Stopping…")

    def shutdown_begin(self) -> list:
        """The window closes: stop the threads; the ones still at work."""
        self._timer.stop()
        self._timer_fill.stop()
        if self._compare_dialog is not None:
            self._compare_dialog.close()
        busy = [w for w in (self._look_worker, self._train_worker, self._compare_worker) if _runs(w)]
        for w in busy:
            w.request_stop()
        return busy


def _runs(worker) -> bool:
    try:
        return worker is not None and worker.isRunning()
    except RuntimeError:                                    # Qt has deleted it
        return False


def _error_text(network) -> tuple:
    """The largest error a network's test found of the beam's widths, with the width it is of; and all it found."""
    from linac_gen.surrogates.groups import WIDTHS, errors_text
    test = network.meta.get("test")
    found = (test.get("errors") if isinstance(test, dict) else None) or {}
    errors = {k: found[k] for k in WIDTHS if found.get(k) is not None}
    if not errors:
        return "not tested", ""
    k = max(errors, key=errors.get)
    beam = test.get("beam") or {}
    part = beam.get("through_maps", 0) / max(beam.get("settings", 0) * beam.get("particles", 0), 1)
    return ("below 0.001 %" if errors[k] < 1e-5 else f"{100 * errors[k]:.2g} %, {WIDTHS[k][2].removeprefix('the ')}",
            "behind the group against the field maps, for settings the training has not seen:\n"
            + errors_text(network).replace(", ", "\n")
            + (f"\n{100 * part:.0f} % of the test's particles went through the field maps somewhere" if part > 0.01 else ""))


def _range_text(setting) -> str:
    """The trained range of a setting, in words."""
    if setting.kind == "factor":
        return f"factor {setting.low:g} to {setting.high:g}"
    return f"{100 * setting.low:g} % to {100 * setting.high:g} % of the training lattice's value"


# ---- what to train on ---------------------------------------------------------------------------------------------------------------
class TrainGroupsDialog(QDialog):
    """How far the settings of the groups ``chosen`` are varied in their training (``group_training.Ranges``): general
    parts at the top, the range of every single setting in the table.  ``places``: all groups of the lattice."""

    GROUP, SETTING, KIND, VALUE, LOW, HIGH = range(6)

    def __init__(self, places, chosen, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Train networks for groups of superposed field maps")
        self.resize(900, 640)
        self._places, self._chosen = list(places), list(chosen)
        self._limits: dict = {}                             # {map's name: (low, high)}, as typed
        self._tied: list = []                               # [(map's name, ...)]
        self._rows: list = []                               # (place, Setting) of every row

        v = QVBoxLayout(self)
        v.addWidget(_Text(f"{len(self._chosen)} group{'s' * (len(self._chosen) != 1)}: {', '.join(self._chosen)}\n"
                          "The networks answer for all settings inside these ranges.  A wider range takes no longer to "
                          "train, but the networks get less accurate.", f"color:{theme.TEXT_0}; font-size:13px;"))

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        def spin(value, low, high, suffix, step=1.0, decimals=1, by_rule=False):
            q = QDoubleSpinBox()
            q.setDecimals(decimals)
            q.setRange(0.0 if by_rule else low, high)
            q.setSingleStep(step)
            q.setSuffix(suffix)
            if by_rule:
                q.setSpecialValueText("by rule")
            q.setValue(value)
            q.setFixedWidth(150)
            q.valueChanged.connect(self._rebuild)
            return q

        self._magnets = spin(20.0, 0.1, 90.0, " %")
        self._cavities = spin(20.0, 0.1, 90.0, " %")
        self._phase = spin(80.0, 1.0, 175.0, "°", 5.0)
        self._between = spin(40.0, 1.0, 180.0, "°", 5.0)
        self._correctors = spin(4.0, 0.01, 100.0, " mrad", 0.5, 2)
        self._energy = spin(0.0, 0.0, 1000.0, " MeV", 0.05, 3, by_rule=True)
        self._radius = spin(0.0, 0.0, 200.0, " mm", 1.0, 1, by_rule=True)
        self._energy.setToolTip("By rule: 7 % of the reference energy, or more where the group's electric fields change it "
                                "by more")
        self._radius.setToolTip("By rule: two thirds of the pipe's radius, at most five sixths of the field maps' half width")
        self._processes = QSpinBox()
        from linac_gen.surrogates.group_training import available_workers
        most = available_workers()
        self._processes.setRange(1, max(most, 1))
        self._processes.setValue(max(1, min(most, len(self._chosen))))
        self._processes.setToolTip("Groups trained at the same time")
        self._processes.setFixedWidth(150)
        for text, q in (("Quadrupoles and solenoids  ±", self._magnets), ("Amplitude of cavities  ±", self._cavities),
                        ("RF phase of a particle  ±", self._phase), ("Phase between cavities of a group  ±", self._between),
                        ("Correctors, kick  ±", self._correctors), ("Energy of a particle  ±", self._energy),
                        ("Distance from the axis", self._radius), ("Processes", self._processes)):
            form.addRow(text, q)
        v.addLayout(form)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["Group", "Setting", "Kind", "In the lattice", "From", "To"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        head = self._table.horizontalHeader()
        for column in range(6):
            head.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch if column == self.SETTING
                                      else QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemChanged.connect(self._on_item_changed)
        self._table.itemSelectionChanged.connect(self._on_selection)
        v.addWidget(self._table, stretch=1)

        row = QHBoxLayout()
        self._tie_btn = QPushButton("On one supply")
        self._tie_btn.setToolTip("The selected magnets of a group are always set together: one setting instead of several")
        self._tie_btn.clicked.connect(self._on_tie)
        self._untie_btn = QPushButton("Separate")
        self._untie_btn.setToolTip("Every magnet of the selected rows is a setting of its own")
        self._untie_btn.clicked.connect(self._on_untie)
        for q in (self._tie_btn, self._untie_btn):
            q.setStyleSheet(_BUTTON)
        row.addWidget(self._tie_btn)
        row.addWidget(self._untie_btn)
        row.addStretch(1)
        v.addLayout(row)

        self._problem = _Text(style=f"color:{theme.ERR}; font-size:12px;")
        v.addWidget(self._problem)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._ok = box.button(QDialogButtonBox.StandardButton.Ok)
        self._ok.setText("Train")
        self._ok.setStyleSheet(_BUTTON)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        v.addWidget(box)
        self._rebuild()

    def ranges(self):
        from linac_gen.surrogates.group_training import Ranges
        return Ranges(magnets=self._magnets.value() / 100.0, cavities=self._cavities.value() / 100.0,
                      phase_deg=self._phase.value(), between_deg=self._between.value(),
                      corrector_mrad=self._correctors.value(), energy_MeV=self._energy.value() or None,
                      radius_mm=self._radius.value() or None, limits=dict(self._limits), tied=tuple(self._tied))

    def processes(self) -> int:
        return self._processes.value()

    def _rebuild(self, *_args) -> None:
        """The table for the ranges as they are now."""
        from linac_gen.surrogates.group_training import check_ranges
        from linac_gen.surrogates.groups import settings_record
        problem, rows = "", []
        try:
            ranges = self.ranges()
        except ValueError as why:                           # what was typed cannot be
            self._problem.setText(str(why))
            self._ok.setEnabled(False)
            return
        for place in self._places:
            if place.group.name not in self._chosen:
                continue
            try:
                found = check_ranges(place, ranges)
            except ValueError as why:
                problem = problem or str(why)
                continue
            if not found:
                problem = problem or f"{place.group.name}: every map of it stands at zero"
            rows += [(place, s) for s in found]
        self._problem.setText(problem)
        self._ok.setEnabled(not problem and bool(rows))
        if problem and self._rows:                          # the last good table stays, with what was typed
            return
        self._rows = rows
        self._table.blockSignals(True)
        try:
            self._table.setRowCount(len(rows))
            for row, (place, s) in enumerate(rows):
                now = settings_record(place.group)
                value = ", ".join(f"{now[i][0] if s.kind == 'rf' or now[i][1] is None else now[i][1]:g}" for i in s.maps)
                kind = "cavity" if s.kind == "rf" else "corrector" if s.kind == "factor" else "magnet"
                texts = (place.group.name, s.name, kind, value, self._text(s, s.low), self._text(s, s.high))
                for column, text in enumerate(texts):
                    item = QTableWidgetItem(text)
                    editable = column in (self.LOW, self.HIGH)
                    item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
                                  | (Qt.ItemFlag.ItemIsEditable if editable else Qt.ItemFlag.NoItemFlags))
                    if editable:
                        item.setToolTip("the factor on the FIELD_MAP card" if s.kind == "factor" else
                                        "of the value in the lattice")
                    self._table.setItem(row, column, item)
        finally:
            self._table.blockSignals(False)
        self._on_selection()

    @staticmethod
    def _text(setting, value: float) -> str:
        return f"{value:.6g}" if setting.kind == "factor" else f"{100 * value:.6g} %"

    def _on_item_changed(self, item) -> None:
        if item.column() not in (self.LOW, self.HIGH) or item.row() >= len(self._rows):
            return
        place, s = self._rows[item.row()]
        ends = []
        for column in (self.LOW, self.HIGH):
            text = self._table.item(item.row(), column).text().replace("%", "").replace("−", "-").strip()
            try:
                ends.append(float(text) / (1.0 if s.kind == "factor" else 100.0))
            except ValueError:
                self._problem.setText(f"{s.name}: “{text}” is not a number")
                self._ok.setEnabled(False)
                return
        for i in s.maps:
            self._limits[place.group.children[i][1].name] = tuple(ends)
        self._rebuild()

    def _chosen_rows(self) -> list:
        rows = sorted({i.row() for i in self._table.selectedIndexes()})
        return [self._rows[r] for r in rows if r < len(self._rows)]

    def _on_selection(self) -> None:
        rows = self._chosen_rows()
        self._tie_btn.setEnabled(len(rows) > 1 and len({id(p) for p, _s in rows}) == 1
                                 and all(s.kind == "relative" for _p, s in rows))
        self._untie_btn.setEnabled(any(s.kind == "relative" and len(s.maps) > 1 for _p, s in rows))

    def _names(self, rows) -> list:
        return [place.group.children[i][1].name for place, s in rows if s.kind == "relative" for i in s.maps]

    def _on_tie(self) -> None:
        names = self._names(self._chosen_rows())
        self._tied = [t for t in self._tied if not set(t) & set(names)] + [tuple(names)]
        self._rebuild()

    def _on_untie(self) -> None:
        names = set(self._names(self._chosen_rows()))
        self._tied = [t for t in self._tied if not set(t) & names]
        self._rebuild()


# ---- the comparison ------------------------------------------------------------------------------------------------------------------
#: what the window can show: words, unit, columns of the report with their planes
QUANTITIES = (
    ("rms size", "mm", (("sigma_x", "x"), ("sigma_y", "y"))),
    ("normalised emittance", "mm mrad", (("emit_nx", "x"), ("emit_ny", "y"))),
    ("rms phase width", "deg", (("sigma_phi", ""),)),
    ("rms energy spread", "MeV", (("sigma_w", ""),)),
    ("normalised emittance z", "mm mrad", (("emit_nz", ""),)),
    ("particles left", "", (("left", ""),)),
)


class CompareGroupsDialog(_PopupPlot):
    """A run with networks against the run through the field maps (``compare.CompareGroupsReport``): the values along the
    line, under them the difference in per cent, and the numbers of the row under the mouse."""

    def __init__(self, report, title: str = "", parent=None):
        super().__init__(parent, "Networks against field maps", size=(1100, 760))
        self._report, self._title = report, title
        self._s = report.s * 1e-3
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show:"))
        self._quantity = QComboBox()
        for name, _unit, _columns in QUANTITIES:
            self._quantity.addItem(name)
        self._quantity.currentIndexChanged.connect(self._draw)
        row.addWidget(self._quantity)
        row.addSpacing(24)
        self._legend = QLabel("")                           # (beside the plots: never over a curve)
        row.addWidget(self._legend)
        row.addStretch(1)
        save = QPushButton("Save figure…")
        save.clicked.connect(self._on_save)
        row.addWidget(save)
        v.addLayout(row)

        self._top, self._below = pg.PlotWidget(), pg.PlotWidget()
        self._cursors, self._proxies = [], []
        for plot, stretch in ((self._top, 3), (self._below, 2)):
            plot.getAxis("left").setWidth(78)
            v.addWidget(plot, stretch=stretch)
            self._proxies.append(pg.SignalProxy(plot.scene().sigMouseMoved, rateLimit=30, slot=self._on_mouse))
        self._below.setXLink(self._top)
        self._readout = QLabel("")
        self._readout.setStyleSheet(f"color:{theme.TEXT_0}; font-size:13px; font-family:{theme.FONT_MONO};")
        self._readout.setMinimumHeight(40)
        v.addWidget(self._readout)
        text = QLabel(report.summary_text())
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        text.setWordWrap(True)
        font = QFont("Menlo")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(11)
        text.setFont(font)
        text.setStyleSheet(f"color:{theme.TEXT_1};")
        v.addWidget(text)
        self._draw()

    def refresh(self, _results) -> None:
        """Nothing to do: the numbers are those of its own two runs."""

    def _draw(self, *_args) -> None:
        name, unit, columns = QUANTITIES[self._quantity.currentIndex()]
        for plot in (self._top, self._below):
            plot.clear()
        style_plot(self._top, name, unit, "s", "m")
        style_plot(self._below, "difference", "%", "s", "m")
        dots = {"symbol": "o", "symbolSize": 6, "symbolPen": None} if len(self._s) <= 80 else {}
        dashed = pg.mkPen(theme.TEXT_0, width=1.6, style=Qt.PenStyle.DashLine)
        legend = []
        for colour, (key, plane) in zip(COLOURS, columns, strict=False):
            shown = {**dots, "symbolBrush": colour} if dots else {}
            legend.append(f"<span style='color:{colour}'>━━ {plane + ', ' if plane else ''}field maps</span>")
            what = f"{name} {plane}".strip()                # (the names of the saved data, Ctrl+S)
            self._top.plot(self._s, self._report.maps[key], pen=curve_pen(colour), name=f"{what}, field maps", **shown)
            self._top.plot(self._s, self._report.networks[key], pen=dashed, name=f"{what}, networks")
            self._below.plot(self._s, self._report.difference(key), pen=curve_pen(colour), connect="finite",
                             name=f"{what}, difference in per cent", **shown)
        self._legend.setText("<b>" + " &nbsp;&nbsp; ".join(
            [*legend, f"<span style='color:{theme.TEXT_0}'>╍╍ networks</span>"]) + "</b>")
        self._cursors = [pg.InfiniteLine(angle=90, movable=False, pen=cursor_pen(theme.TEXT_2)) for _ in range(2)]
        for plot, line in zip((self._top, self._below), self._cursors, strict=True):
            line.setVisible(False)
            plot.addItem(line, ignoreBounds=True)
            plot.enableAutoRange()
        self._readout.setText("Move the mouse over a plot for the values.")

    def _on_mouse(self, event) -> None:
        for plot in (self._top, self._below):
            if plot.scene() is not None and plot.sceneBoundingRect().contains(event[0]) and plot.underMouse():
                self.show_row(int(np.abs(self._s - plot.getViewBox().mapSceneToView(event[0]).x()).argmin()))
                return

    def show_row(self, i: int) -> None:
        """The numbers of row ``i``, and the line at its place."""
        _name, unit, columns = QUANTITIES[self._quantity.currentIndex()]
        for line in self._cursors:
            line.setPos(float(self._s[i]))
            line.setVisible(True)
        out = [f"s = {self._s[i]:.4f} m   {self._report.names[i]}"]
        for key, plane in columns:
            a, b, d = self._report.maps[key][i], self._report.networks[key][i], self._report.difference(key)[i]
            out.append(f"{plane + ': ' if plane else ''}field maps {a:.5g} {unit}, networks {b:.5g} {unit}"
                       + (f", difference {d:+.3f} %" if np.isfinite(d) else ""))
        self._readout.setText("\n".join(out))

    def _on_save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", "networks_against_field_maps.png",
                                              "PNG (*.png);;PDF (*.pdf);;All Files (*)")
        if not path:
            return
        from linac_gen.surrogates.compare import plot_compare_groups
        try:
            plot_compare_groups(self._report, path, self._title.replace("\\", "/").rsplit("/", 1)[-1] or None)
        except Exception as error:                                          # noqa: BLE001
            QMessageBox.critical(self, "Save figure", str(error))
