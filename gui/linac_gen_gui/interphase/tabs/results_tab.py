"""Results tab — launcher of plot pop-ups.

Each button opens a modeless dialog with the corresponding plot
populated from ``AppState.results`` (envelope or multi-particle).
Dialogs stay open so users can compare multiple quantities side-by-side.
"""
from __future__ import annotations

import copy
import functools
import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QCursor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QDialog, QFileDialog, QMenu, QTableWidget, QTableWidgetItem,
    QHeaderView, QMessageBox, QComboBox, QSpinBox, QCheckBox, QLineEdit,
)

from linac_gen_gui.interphase.app_settings import make_settings
from linac_gen_gui.interphase import theme
from linac_gen_gui.interphase.icons import icon
from linac_gen_gui.interphase.state import AppState
from linac_gen_gui.interphase.panels import kpi_card, kpi_set
from linac_gen_gui.interphase.plots.envelope_plot import EnvelopeTriple


# ---------------------------------------------------------------------------
from linac_gen_gui.interphase.plots.plot_style import (
    style_plot, add_legend, curve_pen, filled_curve,
    density_heatmap, update_density, DensityPanel,
    HelixItemSample, fix_plot_range, rearm_autorange,
)


def _mk_plot(ylabel: str, ylabel_units: str = "") -> pg.PlotWidget:
    p = pg.PlotWidget()
    style_plot(p, ylabel, ylabel_units)
    add_legend(p)
    return p


def _frame_empty_strip(dlg) -> None:
    """After a popup's refresh: a plot left with no data (no results yet,
    or results cleared by a new lattice) is framed on the whole lattice by
    its strip, instead of keeping the frame of the previous lattice."""
    strip = getattr(dlg, "_lattice_strip", None)
    if strip is not None:
        try:
            strip.frame_host_if_empty()
        except RuntimeError:
            pass


def _is_s_title(plain: str) -> bool:
    """An axis title that means the position s (with or without its unit)."""
    import re
    return bool(re.fullmatch(r"s(\s*[\(\[]\s*(m|mm)\s*[\)\]])?", plain.strip()))


class _LoadedResults:
    """In-memory adapter for an HDF5 file saved by :func:`save_results_hdf5`.

    The popups and cards read fields via ``getattr(results, name, default)``.
    We expose every key in the file as an attribute so those lookups
    succeed (and unknown keys fall back to the caller's default, which
    is the existing behaviour for envelope-mode runs that don't record
    every quantity).  A ``source_path`` attr lets the status bar show
    which file is currently loaded.
    """

    def __init__(self, data: dict, source_path):
        for k, v in data.items():
            # 1-D numpy arrays → plain lists, so an imported run's per-step
            # series behave exactly like a live run's.  The GUI reads them
            # with plain truthiness / iteration (e.g. ``if emit_x``), which
            # a numpy array breaks with "ambiguous truth value" — that
            # exception silently aborted the post-import refresh.
            # STRUCTURED arrays (the per-particle loss / unstripped tables)
            # stay arrays: they are read by column (``loss_table["s"]``),
            # which a list of records cannot do.
            if (isinstance(v, np.ndarray) and v.ndim == 1
                    and v.dtype.names is None):
                v = v.tolist()
            setattr(self, k, v)
        self.source_path = source_path

    def density_array(self, axis: str):
        """Same contract as ``DiagnosticRecorder.density_array``: the
        recorded density for ``axis`` as (n_steps, n_bins) int32, or None."""
        cols = (getattr(self, "density", None) or {}).get(axis)
        if not cols:
            return None
        return np.asarray(cols, dtype=np.int32)


@dataclass
class _Curve:
    name: str
    x: np.ndarray
    y: np.ndarray


@dataclass
class _Image:
    name: str
    data: np.ndarray
    extent: tuple[float, float, float, float] | None = None


@dataclass
class _Panel:
    label: str
    xlabel: str = ""
    ylabel: str = ""
    curves: list[_Curve] = field(default_factory=list)
    images: list[_Image] = field(default_factory=list)


def _axis_label(plot_item: pg.PlotItem, side: str) -> str:
    try:
        ax = plot_item.getAxis(side)
        return (ax.labelText or "").strip()
    except Exception:
        return ""


def _panel_label(pw: pg.PlotItem | pg.PlotWidget, fallback: str = "panel") -> str:
    try:
        item = pw.getPlotItem() if isinstance(pw, pg.PlotWidget) else pw
        title = ""
        if item.titleLabel is not None:
            title = (item.titleLabel.toPlainText() or "").strip()
        if not title:
            title = _axis_label(item, "left")
        if not title:
            title = _axis_label(item, "bottom")
        return title or fallback
    except Exception:
        return fallback


def _curves_from_plotitem(item: pg.PlotItem) -> list[_Curve]:
    out: list[_Curve] = []
    for i, di in enumerate(list(item.listDataItems())):
        try:
            x, y = di.getData()
            o = getattr(di, "opts", None) or {}
            if o.get("autoDownsample") or o.get("clipToView") or (o.get("downsample") or 1) > 1:
                # (drawn thinned to the screen or clipped to the view — a ring
                # run's turns: every point goes into the file)
                x, y = di.xData, di.yData
        except Exception:
            continue
        if x is None or y is None:
            continue
        x = np.asarray(x); y = np.asarray(y)
        if x.size == 0 or y.size == 0:
            continue
        name = (di.opts.get("name") if hasattr(di, "opts") else None) or ""
        if not name:
            name = f"{_axis_label(item, 'left') or 'y'}_{i}"
        out.append(_Curve(name=str(name), x=x, y=y))
    # Bar items aren't returned by listDataItems on older pyqtgraph;
    # walk all PlotItem children for BarGraphItem too.
    for it in list(item.items):
        if isinstance(it, pg.BarGraphItem):
            opts = getattr(it, "opts", {}) or {}
            x = opts.get("x"); h = opts.get("height")
            if x is None or h is None:
                continue
            x = np.asarray(x); h = np.asarray(h)
            if x.size == 0 or h.size == 0:
                continue
            out.append(_Curve(name=str(opts.get("name") or "bars"), x=x, y=h))
    return out


def _images_from_plotitem(item: pg.PlotItem, default_name: str) -> list[_Image]:
    out: list[_Image] = []
    for it in list(item.items):
        if isinstance(it, pg.ImageItem):
            arr = it.image
            if arr is None:
                continue
            data = np.asarray(arr)
            if data.size == 0:
                continue
            extent: tuple[float, float, float, float] | None = None
            try:
                # Map through the item's transform: setRect-positioned
                # heatmaps otherwise export a PIXEL-INDEX extent (0..nx,
                # 0..ny) instead of their data coordinates.
                rect = it.mapRectToParent(it.boundingRect())
                extent = (float(rect.left()), float(rect.right()),
                          float(rect.top()),  float(rect.bottom()))
            except Exception:
                pass
            out.append(_Image(name=default_name, data=data, extent=extent))
    return out


def _drop_anonymous_mirrors(curves: list[_Curve]) -> list[_Curve]:
    """Strip the unnamed lower curve of a symmetric ±y band.

    EnvelopeTriple draws ±σ as two `PlotDataItem`s on the same plot: an
    upper curve carrying the ``name='σ_x'`` (or similar) plus an unnamed
    lower curve at exactly ``-y``. For data export the mirror is pure
    redundancy, so drop unnamed curves whose `(x, y)` matches a named
    sibling at `(x, -y)` within tight tolerance.
    """
    if not curves:
        return curves
    keep: list[_Curve] = []
    drop_idx: set[int] = set()
    for j, c in enumerate(curves):
        if j in drop_idx:
            continue
        if c.name and not c.name.startswith("y_"):
            # Look for an unnamed mirror partner with same x and y == -c.y.
            for k, d in enumerate(curves):
                if k == j or k in drop_idx:
                    continue
                if d.name and not d.name.startswith("y_"):
                    continue
                if d.x.shape != c.x.shape or d.y.shape != c.y.shape:
                    continue
                if not np.array_equal(d.x, c.x):
                    continue
                if np.allclose(d.y, -c.y, rtol=1e-7, atol=1e-12):
                    drop_idx.add(k)
                    break
    for j, c in enumerate(curves):
        if j not in drop_idx:
            keep.append(c)
    return keep


# Strong references to worker threads that outlived their popup: a live
# QThread whose last Python reference is dropped gets destroyed while
# running, which aborts the whole process.  Pruned when each finishes.
_ZOMBIE_WORKERS: list = []


def _park_zombie(worker) -> None:
    _ZOMBIE_WORKERS.append(worker)

    def _prune() -> None:
        try:
            _ZOMBIE_WORKERS.remove(worker)
        except ValueError:
            pass
    worker.finished.connect(_prune)
    if not worker.isRunning():   # finished between wait() and here
        _prune()


class _PopupPlot(QDialog):
    """Shared plot-popup shell: title bar, close via Esc/Ctrl-W, dark theme.

    Also carries the universal "Save plot data" pathway: every popup
    inherits a Ctrl+S shortcut and a right-click "Save plot data…"
    action that walks any embedded ``pg.PlotWidget`` /
    ``pg.GraphicsLayoutWidget`` / ``QTableWidget`` and writes the data
    to CSV / NPZ / JSON / HDF5.
    """
    def __init__(self, parent=None, title: str = "", size=(900, 560)):
        super().__init__(parent)
        self._raw_title = title
        self.setWindowTitle(f"{title}  —  Ctrl+S to save" if title else
                            "Ctrl+S to save")
        self.resize(*size)
        self.setStyleSheet(
            f"QDialog {{ background:{theme.BG_0}; }}"
        )
        QShortcut(QKeySequence("Ctrl+W"), self, activated=self.close)
        QShortcut(QKeySequence("Esc"),    self, activated=self.close)
        QShortcut(QKeySequence.StandardKey.Save, self,
                  activated=self._save_plot_data)
        # Optional lattice-strip widget — set by attach_lattice_strip when
        # the subclass calls it.  Used by _on_lattice_changed to refresh.
        self._lattice_strip = None

    #: Every attribute a popup may hang a background QThread on, and every
    #: "a result is pending" sentinel.  closeEvent, ResultsTab.shutdown_begin
    #: and the test fixture's wait_popup_idle all iterate THESE instead of
    #: literal names — adding a worker means adding it here, once.
    _WORKER_ATTRS = ("_worker", "_probe_worker", "_coupled_worker")
    _PENDING_ATTRS = ("_pending_key", "_coupled_pending_key")

    def _live_workers(self) -> list:
        """Running workers this popup references (tolerates absent
        attributes and non-QThread fakes)."""
        out = []
        for name in self._WORKER_ATTRS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, "isRunning") and w.isRunning():
                out.append(w)
        return out

    def _busy(self) -> bool:
        """True while any worker runs or any result is still pending."""
        if self._live_workers():
            return True
        return any(getattr(self, n, None) is not None for n in self._PENDING_ATTRS)

    def closeEvent(self, ev) -> None:                        # noqa: N802
        """Stop any background worker this popup owns before it goes.

        The σ₀ popups spawn a ``_StructWorker`` (a ~30 s lattice walk);
        closing the popup used to leave that thread running headless.
        Cooperative stop + short bounded wait; a straggler is parked in
        a module list so its QThread is never garbage-collected alive.
        A worker other popups are still waiting on (``_waiters``) is
        left running for them.
        """
        for w in self._live_workers():
            waiters = getattr(w, "_waiters", None)
            if waiters is not None:
                waiters.discard(id(self))
                if waiters:
                    continue            # someone else still needs it
            if hasattr(w, "request_stop"):
                w.request_stop()
            w.requestInterruption()
            key = getattr(w, "_key", None)
            if key is not None:
                _coupled_deregister(key, w)   # a dying worker must not be joined
            if not w.wait(2000):
                _park_zombie(w)
        self._coupled_pending_key = None
        super().closeEvent(ev)

    # ------------------------------------------------------------------
    # Lattice-impression strip
    # ------------------------------------------------------------------
    def attach_lattice_strip(self, main_plot, scale: float = 1.0) -> None:
        """Insert a thin lattice-strip widget above ``main_plot``
        (``scale``: plot x per lattice mm -- 1e-3 for a plot of s in m).

        Idempotent — calling twice is a no-op.  Reads the lattice from
        ``self.parent().state.lattice`` and subscribes to
        ``state.lattice_changed`` so the strip rebuilds when the user
        loads a new lattice.

        If the parent has no ``state`` attribute (e.g. the popup is being
        unit-tested in isolation), this method is a silent no-op.
        """
        if main_plot is None or self._lattice_strip is not None:
            return
        layout = self.layout()
        if not isinstance(layout, QVBoxLayout):
            return
        idx = layout.indexOf(main_plot)
        if idx < 0:
            return

        parent = self.parent()
        state = getattr(parent, "state", None)
        lattice = getattr(state, "lattice", None) if state is not None else None

        from linac_gen_gui.interphase.plots.lattice_strip import (
            make_lattice_strip,
        )
        strip = make_lattice_strip(self, main_plot, lattice, scale=scale)
        layout.insertWidget(idx, strip)
        self._lattice_strip = strip

        # Re-render the strip when the user loads a new lattice.
        if state is not None and hasattr(state, "lattice_changed"):
            try:
                state.lattice_changed.connect(self._on_lattice_changed)
            except Exception:
                pass

    def _redraw_new(self, *_args) -> None:
        """A selector picked another quantity, element, plane or range: a
        new plot, fitted to its data (``_redraw`` alone keeps any zoom).
        Combos refilled programmatically (``_suspend_signals``) only
        redraw, as before."""
        if not getattr(self, "_suspend_signals", False):
            rearm_autorange(self)
        self._redraw()

    def _on_period_choice(self, *_args) -> None:
        """Another period or cell definition: a new plot."""
        rearm_autorange(self)
        self.refresh_with_state()

    def _on_lattice_changed(self, new_lattice) -> None:
        """Slot for the parent state's ``lattice_changed`` signal."""
        if self._lattice_strip is None:
            return
        try:
            self._lattice_strip.set_lattice(new_lattice)
        except Exception:
            pass

    def set_lattice_strip_visible(self, visible: bool) -> None:
        """Hide/show the lattice strip.  No-op if it was never attached.
        On a turn axis the strip stays hidden; the choice applies on return."""
        if self._lattice_strip is not None:
            kept = getattr(self, "_strip_hidden", {}).get(id(self._lattice_strip))
            if kept is not None:
                self._strip_hidden[id(self._lattice_strip)] = (kept[0], not bool(visible))
                return
            self._lattice_strip.setVisible(bool(visible))

    # ------------------------------------------------------------------
    # x domain: along s (a linac run) or turn by turn (a ring run)
    # ------------------------------------------------------------------
    def set_x_domain(self, domain: str) -> None:
        """The x domain of the results shown — "s" (along the line) or "turn"
        (a ring run turn by turn).  On a turn axis every axis titled s is
        titled "turn" (no units), the lattice strips are hidden and so are
        their "Show lattice" / "Show aperture" boxes and the "live match
        preview" box, every curve is drawn thinned to the screen, and the plots with
        a domain of their own (EnvelopeTriple) follow; back on s the titles,
        strips and boxes are as they were.  The title gets "ring run, turn by
        turn".  Called by the Results tab before and after each refresh (a
        popup may re-title its axes when it redraws)."""
        import re

        from linac_gen_gui.interphase.plots.lattice_strip import LatticeStripWidget
        turn = domain == "turn"
        self._x_domain = "turn" if turn else "s"
        if not hasattr(self, "_axis_orig"):
            self._axis_orig, self._strip_hidden, self._box_enabled = {}, {}, {}
        axes = [pw.getPlotItem().getAxis("bottom") for pw in self.findChildren(pg.PlotWidget)
                if not isinstance(pw, LatticeStripWidget)]
        for glw in self.findChildren(pg.GraphicsLayoutWidget):
            axes += [it.getAxis("bottom") for it in list(glw.ci.items)
                     if isinstance(it, pg.PlotItem)]
        for ax in axes:
            if turn:
                text = ax.labelText or ""
                plain = re.sub(r"<[^>]+>", "", text).strip()
                if id(ax) not in self._axis_orig and _is_s_title(plain):
                    self._axis_orig[id(ax)] = (ax, text, ax.labelUnits, ax.labelUnitPrefix,
                                               dict(ax.labelStyle))
                    new = (re.sub(r">\s*[^<>\s][^<>]*<", ">turn<", text, count=1)
                           if "<" in text else "turn")
                    ax.setLabel(text=new, units=None)
                elif id(ax) in self._axis_orig and plain != "turn":
                    ax.setLabel(text=re.sub(r">\s*[^<>\s][^<>]*<", ">turn<", text, count=1)
                                if "<" in text else "turn", units=None)
            elif id(ax) in self._axis_orig:
                _ax, text, units, prefix, style = self._axis_orig.pop(id(ax))
                ax.setLabel(text=text, units=units or None, unitPrefix=prefix, **style)
        for strip in self.findChildren(LatticeStripWidget):
            if turn:
                if id(strip) not in self._strip_hidden:
                    self._strip_hidden[id(strip)] = (strip, strip.isHidden())
                strip.suppress_framing = True
                strip.hide()
            elif id(strip) in self._strip_hidden:
                _s, hidden = self._strip_hidden.pop(id(strip))
                strip.suppress_framing = False
                strip.setHidden(hidden)
        # (boxes that do not apply to a turn axis are hidden — a disabled check
        # box looks like an enabled one in the app's style; the match preview
        # streams a linac match's iterates)
        for name in ("_chk_lat", "_chk_ap", "_live_cb"):
            box = getattr(self, name, None)
            if box is None:
                continue
            if turn:
                self._box_enabled.setdefault(name, (box.isEnabled(), box.isHidden()))
                box.setEnabled(False)
                box.hide()
            elif name in self._box_enabled:
                enabled, hidden = self._box_enabled.pop(name)
                box.setEnabled(enabled)
                box.setHidden(hidden)
        # (a ring run keeps up to some 10^5 rows: on a turn axis every curve is
        # drawn thinned to the screen — each pixel column's lowest and highest
        # point — clipped to the view, and as separate segments (a wide pen on
        # one long zig-zag path is slow to stroke); the data and a saved file
        # keep every point; back on s each curve is drawn as before)
        if not hasattr(self, "_thin_orig"):
            self._thin_orig = {}
        items = []
        for pw in self.findChildren(pg.PlotWidget):
            if not isinstance(pw, LatticeStripWidget):
                items += pw.getPlotItem().listDataItems()
        for glw in self.findChildren(pg.GraphicsLayoutWidget):
            items += [di for it in list(glw.ci.items) if isinstance(it, pg.PlotItem)
                      for di in it.listDataItems()]
        for di in items:
            if not isinstance(di, pg.PlotDataItem):
                continue
            if turn:
                if id(di) not in self._thin_orig:
                    o = di.opts
                    self._thin_orig[id(di)] = (di, o.get("downsample", 1),
                                               o.get("autoDownsample", False),
                                               o.get("downsampleMethod", "peak"),
                                               o.get("clipToView", False),
                                               di.curve.opts.get("segmentedLineMode", "auto"))
                    di.setDownsampling(auto=True, method="peak")
                    di.setClipToView(True)
                # (a dashed line drawn in segments starts its pattern again at
                # each point — solid: kept for a short curve, where the dashes
                # show; a long one, thinned to a zig-zag, is drawn in segments)
                solid = pg.mkPen(di.opts.get("pen")).style() == Qt.PenStyle.SolidLine
                n = 0 if di.xData is None else len(di.xData)
                want = "on" if (solid or n > 2000) else self._thin_orig[id(di)][5]
                if di.curve.opts.get("segmentedLineMode") != want:
                    di.curve.setSegmentedLineMode(want)
            elif not turn and id(di) in self._thin_orig:
                _di, ds, auto, method, clip, seg = self._thin_orig.pop(id(di))
                di.setDownsampling(ds=ds, auto=auto, method=method)
                di.setClipToView(clip)
                di.curve.setSegmentedLineMode(seg)
        if not turn:
            self._thin_orig.clear()
        for child in self.findChildren(EnvelopeTriple):
            child.set_x_domain(self._x_domain)
        raw = getattr(self, "_raw_title", "") or ""
        if raw:
            # (on a turn axis, a title "… along s" loses the "along s")
            self.setWindowTitle(
                f"{re.sub(r' along s(?![A-Za-z])', '', raw)}  —  ring run, turn by turn  —  "
                "Ctrl+S to save" if turn else f"{raw}  —  Ctrl+S to save")

    # ------------------------------------------------------------------
    # Save-data plumbing
    # ------------------------------------------------------------------
    def _extra_panels(self) -> list[_Panel]:
        """Subclass hook: append panels the universal walk can't reach.

        Default is empty — only popups that retain raw data not visible
        in any ``PlotDataItem``/``ImageItem`` need to override (currently
        only ``_PhaseSpacePopup`` whose density panels are histogrammed
        on the fly and lose the source coordinates).
        """
        return []

    def _collect_panels(self) -> list[_Panel]:
        """Discover every plotted curve/image/table inside the popup."""
        panels: list[_Panel] = []
        seen_plot_items: set[int] = set()

        # 1. Standalone PlotWidgets (covers EnvelopeTriple — which contains
        #    three `PlotWidget` children — and every other line popup).
        for pw in self.findChildren(pg.PlotWidget):
            item = pw.getPlotItem()
            if id(item) in seen_plot_items:
                continue
            seen_plot_items.add(id(item))
            label = _panel_label(item, fallback=f"plot_{len(panels)+1}")
            panel = _Panel(
                label=label,
                xlabel=_axis_label(item, "bottom"),
                ylabel=_axis_label(item, "left"),
                curves=_drop_anonymous_mirrors(_curves_from_plotitem(item)),
                images=_images_from_plotitem(item, default_name=label),
            )
            if panel.curves or panel.images:
                panels.append(panel)

        # 2. GraphicsLayoutWidgets (DensityPanel inherits this; its inner
        #    PlotItems aren't reachable as PlotWidget instances).
        for glw in self.findChildren(pg.GraphicsLayoutWidget):
            for item in list(glw.ci.items.keys()):
                if not isinstance(item, pg.PlotItem):
                    continue
                if id(item) in seen_plot_items:
                    continue
                seen_plot_items.add(id(item))
                label = _panel_label(item, fallback=f"panel_{len(panels)+1}")
                panel = _Panel(
                    label=label,
                    xlabel=_axis_label(item, "bottom"),
                    ylabel=_axis_label(item, "left"),
                    curves=_drop_anonymous_mirrors(_curves_from_plotitem(item)),
                    images=_images_from_plotitem(item, default_name=label),
                )
                if panel.curves or panel.images:
                    panels.append(panel)

        # 3. QTableWidgets (covers _BpmsPopup).
        for tbl in self.findChildren(QTableWidget):
            ncols = tbl.columnCount(); nrows = tbl.rowCount()
            if ncols == 0 or nrows == 0:
                continue
            headers: list[str] = []
            for c in range(ncols):
                hdr = tbl.horizontalHeaderItem(c)
                headers.append(hdr.text() if hdr else f"col_{c}")
            cols = [[] for _ in range(ncols)]
            for r in range(nrows):
                for c in range(ncols):
                    it = tbl.item(r, c)
                    cols[c].append(it.text() if it is not None else "")
            curves: list[_Curve] = []
            x_idx = np.arange(nrows)
            for c, h in enumerate(headers):
                # Numeric-coerce per CELL (a single text cell must not
                # drop the whole column — the beam-parameters table
                # mixes numbers with species/location strings); skip
                # columns with no numeric content at all.
                y = []
                for v in cols[c]:
                    try:
                        y.append(float(v))
                    except (TypeError, ValueError):
                        y.append(np.nan)
                y = np.asarray(y, dtype=float)
                # not-all-NaN gate (NOT isfinite): an all-inf column is
                # a diverged quantity that must still export; pure-text
                # columns (all NaN) are dropped.
                if (~np.isnan(y)).any():
                    curves.append(_Curve(name=h, x=x_idx, y=y))
            if curves:
                panels.append(_Panel(label=f"table_{len(panels)+1}",
                                     xlabel="row", ylabel="",
                                     curves=curves))

        # 4. Subclass-supplied extras (e.g. raw particles for phase space).
        try:
            panels.extend(self._extra_panels())
        except Exception:
            pass
        return panels

    def _save_plot_data(self) -> None:
        panels = self._collect_panels()
        # Detect optional helpers up front; missing ones drop their filters.
        try:
            import h5py  # noqa: F401
            have_h5 = True
        except Exception:
            have_h5 = False
        try:
            from PyQt6.QtSvg import QSvgGenerator  # noqa: F401
            have_svg = True
        except Exception:
            have_svg = False
        try:
            from PyQt6.QtPrintSupport import QPrinter  # noqa: F401
            have_pdf = True
        except Exception:
            have_pdf = False

        # Data filters first (only if there is data); then image filters,
        # which work even when the popup hasn't received any results yet.
        filters: list[str] = []
        if panels:
            filters += ["CSV (*.csv)", "NumPy (*.npz)", "JSON (*.json)"]
            if have_h5:
                filters.append("HDF5 (*.h5 *.hdf5)")
        filters.append("PNG image (*.png)")
        filters.append("JPEG image (*.jpg *.jpeg)")
        if have_svg:
            filters.append("SVG (*.svg)")
        if have_pdf:
            filters.append("PDF (*.pdf)")

        default = (self._raw_title or "plot").split("—")[0].strip() \
            .replace(" ", "_").replace("·", "")
        if not default:
            default = "plot"
        path, sel = QFileDialog.getSaveFileName(
            self, "Save plot", default, ";;".join(filters))
        if not path:
            return
        p = Path(path)
        ext = p.suffix.lower()
        known = (".csv", ".npz", ".json", ".h5", ".hdf5",
                 ".png", ".jpg", ".jpeg", ".svg", ".pdf")
        # If user didn't supply an extension, derive from the picked filter.
        if ext not in known:
            if "npz" in sel:    ext = ".npz"
            elif "json" in sel: ext = ".json"
            elif "h5" in sel or "hdf5" in sel: ext = ".h5"
            elif "png" in sel:  ext = ".png"
            elif "jpg" in sel or "jpeg" in sel: ext = ".jpg"
            elif "svg" in sel:  ext = ".svg"
            elif "pdf" in sel:  ext = ".pdf"
            else:               ext = ".csv"
            p = p.with_suffix(ext)

        is_data = ext in (".csv", ".npz", ".json", ".h5", ".hdf5")
        if is_data and not panels:
            QMessageBox.information(self, "Save plot",
                                    "Nothing to save — no plotted data found.")
            return
        try:
            if   ext == ".csv":  self._write_csv(p, panels)
            elif ext == ".npz":  self._write_npz(p, panels)
            elif ext == ".json": self._write_json(p, panels)
            elif ext in (".h5", ".hdf5"): self._write_h5(p, panels)
            elif ext in (".png", ".jpg", ".jpeg"):
                self._write_raster(p, ext)
            elif ext == ".svg":  self._write_svg(p)
            elif ext == ".pdf":  self._write_pdf(p)
            else:
                raise ValueError(f"Unsupported extension {ext!r}")
        except Exception as e:
            QMessageBox.critical(self, "Save plot",
                                 f"Failed to write {p.name}:\n{e}")
            return
        if is_data:
            msg = f"Saved {len(panels)} panel(s) to {p}"
        else:
            msg = f"Saved image to {p}"
        QMessageBox.information(self, "Save plot", msg)

    # ------------------------------------------------------------------
    # Format writers
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_key(s: str) -> str:
        out = []
        for ch in s:
            if ch.isalnum() or ch in "._-":
                out.append(ch)
            else:
                out.append("_")
        return "".join(out).strip("_") or "x"

    def _write_csv(self, path: Path, panels: list[_Panel]) -> None:
        # Try wide-table mode if all curves across all panels share one x.
        all_curves = [c for p in panels for c in p.curves]
        wide = False
        if all_curves:
            x0 = all_curves[0].x
            wide = all(c.x.shape == x0.shape and np.array_equal(c.x, x0)
                       for c in all_curves)
        with open(path, "w", encoding="utf-8") as f:
            if wide and all_curves:
                # Header: x then panel:curve names.
                xname = (panels[0].xlabel or "x")
                cols = [xname] + [f"{p.label}:{c.name}"
                                  for p in panels for c in p.curves]
                f.write(",".join(cols) + "\n")
                arrs = [all_curves[0].x] + [c.y for c in all_curves]
                for row in zip(*arrs):
                    f.write(",".join(f"{v:.7g}" for v in row) + "\n")
            else:
                for pn in panels:
                    if not pn.curves and not pn.images:
                        continue
                    f.write(f"# panel: {pn.label}\n")
                    if pn.xlabel: f.write(f"# xlabel: {pn.xlabel}\n")
                    if pn.ylabel: f.write(f"# ylabel: {pn.ylabel}\n")
                    if pn.curves:
                        # Each panel: x | y_curve1 | y_curve2 | … aligned
                        # on the first curve's x; non-matching curves get
                        # their own block.
                        x0 = pn.curves[0].x
                        same_x = all(c.x.shape == x0.shape and
                                     np.array_equal(c.x, x0)
                                     for c in pn.curves)
                        if same_x:
                            cols = [pn.xlabel or "x"] + [c.name for c in pn.curves]
                            f.write(",".join(cols) + "\n")
                            arrs = [x0] + [c.y for c in pn.curves]
                            for row in zip(*arrs):
                                f.write(",".join(f"{v:.7g}" for v in row) + "\n")
                        else:
                            for c in pn.curves:
                                f.write(f"# curve: {c.name}\n")
                                f.write(f"{pn.xlabel or 'x'},{c.name}\n")
                                for xv, yv in zip(c.x, c.y):
                                    f.write(f"{xv:.7g},{yv:.7g}\n")
                    for img in pn.images:
                        side = path.with_suffix("")
                        side = side.parent / (
                            side.name + "_" + self._safe_key(pn.label) +
                            "_" + self._safe_key(img.name) + ".csv")
                        f.write(f"# image dumped to {side.name}\n")
                        np.savetxt(side, img.data, delimiter=",", fmt="%.7g")
                    f.write("\n")

    def _write_npz(self, path: Path, panels: list[_Panel]) -> None:
        out: dict[str, np.ndarray] = {}
        for pn in panels:
            base = self._safe_key(pn.label)
            for c in pn.curves:
                key = f"{base}__{self._safe_key(c.name)}"
                out[key + "_x"] = np.asarray(c.x)
                out[key + "_y"] = np.asarray(c.y)
            for img in pn.images:
                key = f"{base}__image"
                if img.name and img.name != pn.label:
                    key = f"{base}__{self._safe_key(img.name)}_image"
                out[key] = np.asarray(img.data)
                if img.extent is not None:
                    out[key + "_extent"] = np.asarray(img.extent, dtype=float)
        np.savez_compressed(path, **out)

    def _write_json(self, path: Path, panels: list[_Panel]) -> None:
        doc: dict = {}
        for pn in panels:
            entry: dict = {"xlabel": pn.xlabel, "ylabel": pn.ylabel,
                            "curves": [], "images": []}
            for c in pn.curves:
                entry["curves"].append({
                    "name": c.name,
                    "x": np.asarray(c.x).tolist(),
                    "y": np.asarray(c.y).tolist(),
                })
            for img in pn.images:
                entry["images"].append({
                    "name": img.name,
                    "data": np.asarray(img.data).tolist(),
                    "extent": list(img.extent) if img.extent else None,
                })
            doc[pn.label] = entry
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f)

    def _write_h5(self, path: Path, panels: list[_Panel]) -> None:
        import h5py
        with h5py.File(path, "w") as h:
            for pn in panels:
                gname = self._safe_key(pn.label)
                if gname in h:
                    gname = f"{gname}_{id(pn) & 0xffff:04x}"
                g = h.create_group(gname)
                g.attrs["label"]  = pn.label
                g.attrs["xlabel"] = pn.xlabel
                g.attrs["ylabel"] = pn.ylabel
                for c in pn.curves:
                    name = self._safe_key(c.name)
                    sub = g.create_group(name) if name not in g else g[name]
                    sub.create_dataset("x", data=np.asarray(c.x))
                    sub.create_dataset("y", data=np.asarray(c.y))
                    sub.attrs["name"] = c.name
                for img in pn.images:
                    iname = self._safe_key(img.name) or "image"
                    if iname in g:
                        iname = f"{iname}_{id(img) & 0xffff:04x}"
                    ds = g.create_dataset(iname, data=np.asarray(img.data))
                    ds.attrs["name"] = img.name
                    if img.extent is not None:
                        ds.attrs["extent"] = np.asarray(img.extent, dtype=float)

    # ------------------------------------------------------------------
    # Image writers — render the entire popup widget (plots + chrome).
    # ------------------------------------------------------------------
    def _write_raster(self, path: Path, ext: str) -> None:
        pix = self.grab()
        fmt = "PNG" if ext == ".png" else "JPEG"
        ok = pix.save(str(path), fmt, 95 if fmt == "JPEG" else -1)
        if not ok:
            raise IOError(f"QPixmap.save returned False for {path}")

    def _write_svg(self, path: Path) -> None:
        from PyQt6.QtCore import QRectF, QSize
        from PyQt6.QtGui import QPainter
        from PyQt6.QtSvg import QSvgGenerator
        gen = QSvgGenerator()
        gen.setFileName(str(path))
        size = self.size()
        gen.setSize(size)
        gen.setViewBox(QRectF(0.0, 0.0, float(size.width()),
                              float(size.height())))
        gen.setTitle(self._raw_title or "linac_gen plot")
        painter = QPainter(gen)
        try:
            self.render(painter)
        finally:
            painter.end()

    def _write_pdf(self, path: Path) -> None:
        from PyQt6.QtGui import QPainter, QPageSize
        from PyQt6.QtCore import QSizeF
        from PyQt6.QtPrintSupport import QPrinter
        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
        printer.setOutputFileName(str(path))
        # Match page size to the popup, scaled from px → points (72 dpi).
        size = self.size()
        pt = QSizeF(size.width() * 72.0 / 96.0,
                    size.height() * 72.0 / 96.0)
        printer.setPageSize(QPageSize(pt, QPageSize.Unit.Point))
        printer.setFullPage(True)
        painter = QPainter(printer)
        try:
            self.render(painter)
        finally:
            painter.end()

    # ------------------------------------------------------------------
    # Right-click menu — only fires on dialog chrome / empty margins so
    # pyqtgraph's per-plot Export menu remains the primary path on the
    # plot canvas itself.
    # ------------------------------------------------------------------
    def contextMenuEvent(self, event):  # noqa: N802 (Qt convention)
        target = self.childAt(event.pos())
        w = target
        while w is not None and w is not self:
            if isinstance(w, (pg.PlotWidget, pg.GraphicsLayoutWidget,
                               pg.GraphicsView)):
                event.ignore()
                return
            w = w.parentWidget()
        menu = QMenu(self)
        act = QAction("Save plot…  (Ctrl+S)", menu)
        act.triggered.connect(self._save_plot_data)
        menu.addAction(act)
        menu.exec(event.globalPos())


# ---------------------------------------------------------------------------
# Per-quantity popups.  Each owns a `refresh(results)` method so the popup
# stays in sync if results change while it's open.
# ---------------------------------------------------------------------------
class _BetatronResultsView:
    """Lightweight wrapper that overrides ``sigma_x``/``sigma_y`` (and
    optionally other transverse fields) with their dispersion-corrected
    betatron-only values while transparently forwarding every other
    attribute to the original results object.

    Used by the popups' Raw / Dispersion-corrected dropdowns so the
    plotting widgets (e.g. ``EnvelopeTriple``) don't need to know
    which mode they're in — they just call ``getattr(view, 'sigma_x')``
    and get the right thing.
    """
    __slots__ = ("_inner", "_overrides")

    def __init__(self, inner, overrides: dict):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name):
        ov = self._overrides
        if name in ov:
            return ov[name]
        return getattr(self._inner, name)


def _build_betatron_view(results, fields=("sigma_x", "sigma_y")):
    """Compute a ``_BetatronResultsView`` for ``results`` with the
    requested transverse RMS fields replaced by their Schur-complement
    betatron values.  Returns ``None`` if ``results`` has no σ-matrix
    record (in which case the caller should fall back to raw).
    """
    S = _sigma_stack(results)
    if S is None or S.size == 0:
        return None
    sxx, sxxp, sxpxp, syy, syyp, sypyp = _betatron_sigma_blocks(S)
    overrides: dict = {}
    if "sigma_x" in fields:
        overrides["sigma_x"] = np.sqrt(sxx)
    if "sigma_y" in fields:
        overrides["sigma_y"] = np.sqrt(syy)
    if "sigma_xp" in fields:
        overrides["sigma_xp"] = np.sqrt(sxpxp)
    if "sigma_yp" in fields:
        overrides["sigma_yp"] = np.sqrt(sypyp)
    return _BetatronResultsView(results, overrides)


# Shared text for the Raw/Corrected dropdown so every popup uses
# identical wording.
_MODE_RAW = "Raw (includes dispersion)"
_MODE_BETA = "Dispersion-corrected (betatron only)"


def _mk_mode_combo(callback):
    """Build the standard Raw / Dispersion-corrected QComboBox.

    ``callback`` is connected to ``currentIndexChanged``.  Returns
    the QComboBox.
    """
    cb = QComboBox()
    cb.addItem(_MODE_RAW)
    cb.addItem(_MODE_BETA)
    cb.setCurrentIndex(0)
    cb.setToolTip(
        "Raw shows the σ-matrix entry as recorded (includes the\n"
        "dispersive contribution D · σ_δ in dispersive regions).\n"
        "Dispersion-corrected subtracts the Schur-complement piece\n"
        "  Σ_β,ii = Σ_ii − Σ_i5² / Σ_55\n"
        "giving the pure-betatron quantity — the right number to\n"
        "compare against the design β·ε in matched-Twiss workflows."
    )
    cb.currentIndexChanged.connect(callback)
    return cb


class _RmsPopup(_PopupPlot):
    def __init__(self, parent):
        super().__init__(parent, "RMS σ  —  σ_x · σ_y · σ_z", size=(1000, 700))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # Top control row: aperture-overlay + lattice-strip + mode toggles.
        from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QLabel
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self._chk_ap = QCheckBox("Show aperture")
        self._chk_ap.setChecked(True)
        self._chk_ap.toggled.connect(lambda b: self._triple.set_aperture_visible(b))
        ctrl.addWidget(self._chk_ap)
        self._chk_lat = QCheckBox("Show lattice")
        self._chk_lat.setChecked(True)
        self._chk_lat.toggled.connect(self.set_lattice_strip_visible)
        ctrl.addWidget(self._chk_lat)
        ctrl.addWidget(QLabel("Display:"))
        self._mode_combo = _mk_mode_combo(lambda _i: self._redraw())
        ctrl.addWidget(self._mode_combo)
        ctrl.addStretch(1)
        v.addLayout(ctrl)
        self._last_results = None

        self._triple = EnvelopeTriple()
        v.addWidget(self._triple, stretch=1)
        # Pull the current lattice (if any) from the parent ResultsTab and
        # subscribe to changes so the aperture overlay stays in sync.
        state = getattr(parent, "state", None)
        if state is not None:
            self._triple.set_lattice(getattr(state, "lattice", None))
            try:
                state.lattice_changed.connect(self._triple.set_lattice)
            except Exception:
                pass

        # Lattice impression strip above the triple — EnvelopeTriple's
        # first sub-plot drives the shared x-axis.
        first_plot = self._triple.findChildren(pg.PlotWidget)
        if first_plot:
            self.attach_lattice_strip(self._triple)

    def refresh(self, results):
        self._last_results = results
        self._redraw()

    def _redraw(self):
        results = self._last_results
        if results is None:
            self._triple.set_data(None)
            return
        if self._mode_combo.currentIndex() == 1:
            view = _build_betatron_view(results, fields=("sigma_x", "sigma_y"))
            self._triple.set_data(view if view is not None else results)
        else:
            self._triple.set_data(results)


class _EmittancePopup(_PopupPlot):
    def __init__(self, parent):
        super().__init__(parent,
                         "Emittance  —  ε_x · ε_y · ε_z · ε_t (4-D)",
                         size=(1000, 620))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # Top control row: lattice-strip + Raw/Corrected mode toggles.
        from PyQt6.QtWidgets import QCheckBox, QHBoxLayout
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self._chk_lat = QCheckBox("Show lattice")
        self._chk_lat.setChecked(True)
        self._chk_lat.toggled.connect(self.set_lattice_strip_visible)
        ctrl.addWidget(self._chk_lat)
        ctrl.addWidget(QLabel("Display:"))
        self._mode_combo = _mk_mode_combo(lambda _i: self._redraw())
        ctrl.addWidget(self._mode_combo); ctrl.addStretch(1)
        v.addLayout(ctrl)
        self._last_results = None

        self._px = _mk_plot("ε_x  (with ε_t overlay)", "mm·mrad")
        self._py = _mk_plot("ε_y", "mm·mrad")
        self._pz = _mk_plot("ε_z", "deg·MeV")
        for p in (self._py, self._pz):
            p.setXLink(self._px)
        self._cx = filled_curve(self._px, theme.ACCENT, name="ε_x")
        # 4-D coupling-invariant transverse emittance (= TraceWin εt) lives
        # on the same axis as ε_x because both share mm·mrad.  In an
        # uncoupled lattice ε_t = ε_x · ε_y; under solenoid coupling it
        # stays smooth while the 2-D projections wobble.
        self._ct = self._px.plot(pen=pg.mkPen("#c08cff", width=2),
                                  name="ε_t (4-D)")
        self._cy = filled_curve(self._py, "#a3e635", name="ε_y")
        self._cz = filled_curve(self._pz, "#fbbf24", name="ε_z")
        for p in (self._px, self._py, self._pz):
            v.addWidget(p, stretch=1)

        # Lattice strip above the first plot — all three share x-axis.
        self.attach_lattice_strip(self._px)

    def refresh(self, results):
        self._last_results = results
        self._redraw()

    def _redraw(self):
        results = self._last_results
        if results is None:
            for c in (self._cx, self._cy, self._cz, self._ct): c.setData([], [])
            return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        def arr(a): return np.asarray(getattr(results, a, []), dtype=float)
        def pair(c, v):
            if s.size and v.size == s.size: c.setData(s, v)
        if self._mode_combo.currentIndex() == 1:
            # Dispersion-corrected: derive ε_x,β / ε_y,β from the Schur-
            # complement Σ_β sub-blocks; ε_4D,β from det(Σ_β,4×4).
            # ε_z left raw -- z is already the dispersive plane.
            S = _sigma_stack(results)
            if S is None or S.size == 0 or S.shape[0] != s.size:
                # No Σ recorded → fall back to raw quietly.
                pair(self._cx, arr("emit_x"))
                pair(self._cy, arr("emit_y"))
                pair(self._ct, arr("emit_4d"))
            else:
                sxx, sxxp, sxpxp, syy, syyp, sypyp = _betatron_sigma_blocks(S)
                ex_b = np.sqrt(np.clip(sxx * sxpxp - sxxp ** 2, 0.0, None))
                ey_b = np.sqrt(np.clip(syy * sypyp - syyp ** 2, 0.0, None))
                pair(self._cx, ex_b)
                pair(self._cy, ey_b)
                # ε_4D,β = √det(Σ_β,4×4) — build the 4×4 betatron Σ
                # from the six independent entries and take the
                # determinant per step.
                S_b = np.zeros_like(S[:, :4, :4])
                S_b[:, 0, 0] = sxx;    S_b[:, 1, 1] = sxpxp
                S_b[:, 2, 2] = syy;    S_b[:, 3, 3] = sypyp
                S_b[:, 0, 1] = sxxp;   S_b[:, 1, 0] = sxxp
                S_b[:, 2, 3] = syyp;   S_b[:, 3, 2] = syyp
                # Off-diagonal x↔y blocks: copy from raw (coupling
                # term, NOT dispersion).
                for (i, j) in ((0, 2), (0, 3), (1, 2), (1, 3)):
                    S_b[:, i, j] = S[:, i, j] - (
                        S[:, i, 5] * S[:, j, 5]
                        / np.where(S[:, 5, 5] > 1e-30, S[:, 5, 5], 1.0)
                    ) * (S[:, 5, 5] > 1e-30).astype(float)
                    S_b[:, j, i] = S_b[:, i, j]
                e4d_b_sq = np.linalg.det(S_b)
                e4d_b = np.sqrt(np.clip(e4d_b_sq, 0.0, None))
                pair(self._ct, e4d_b)
        else:
            pair(self._cx, arr("emit_x"))
            pair(self._cy, arr("emit_y"))
            pair(self._ct, arr("emit_4d"))
        pair(self._cz, arr("emit_z_mmmrad") if hasattr(results, "emit_z_mmmrad") else arr("emit_z"))


def _sigma_stack(results) -> np.ndarray | None:
    """Return the recorded sigma matrices as a 3-D array (n, 6, 6), or None."""
    if results is None:
        return None
    sm = getattr(results, "sigma_matrix", None)
    if not sm:
        return None
    try:
        return np.asarray(sm, dtype=float)
    except Exception:
        return None


def _betatron_sigma_blocks(S: np.ndarray, eps: float = 1e-30):
    """Schur-complement dispersion correction on a 6×6 Σ stack.

    Given a stack of 6×6 σ matrices ``S`` (shape ``(n, 6, 6)``),
    return six 1-D arrays of length ``n`` giving the betatron (i.e.
    dispersion-corrected) entries of the transverse 4×4 sub-block:

        sxx,β  = Σ[0,0] − Σ[0,5]² / Σ[5,5]
        sxxp,β = Σ[0,1] − Σ[0,5]·Σ[1,5] / Σ[5,5]
        sxpxp,β= Σ[1,1] − Σ[1,5]² / Σ[5,5]
        syy,β  = Σ[2,2] − Σ[2,5]² / Σ[5,5]
        syyp,β = Σ[2,3] − Σ[2,5]·Σ[3,5] / Σ[5,5]
        sypyp,β= Σ[3,3] − Σ[3,5]² / Σ[5,5]

    Where Σ[5,5] ≤ ``eps`` (DC beam / zero energy spread / empty
    record), the dispersive contribution is zero by construction so
    the raw entries are returned unchanged.

    Numerical clamp: results are clipped to ≥ 0 for the diagonal
    entries (positivity is a property of the true betatron Σ; tiny
    negative numbers from float subtraction would otherwise NaN the
    downstream √).

    Returns ``(sxx, sxxp, sxpxp, syy, syyp, sypyp)``.

    Mirrors the inner ``_state`` helper at
    ``linac_gen/matching/periodic.py:487`` (which uses the same
    Schur complement for 8-state SC matching).  Kept self-contained
    in this module so results_tab.py has no upward dependency on
    matching code.
    """
    sww = S[:, 5, 5]
    safe = sww > eps
    inv = np.where(safe, 1.0 / np.where(safe, sww, 1.0), 0.0)

    def _diag(i):
        return np.clip(S[:, i, i] - (S[:, i, 5] ** 2) * inv, 0.0, None)

    def _off(i, j):
        return S[:, i, j] - S[:, i, 5] * S[:, j, 5] * inv

    sxx = _diag(0)
    sxpxp = _diag(1)
    sxxp = _off(0, 1)
    syy = _diag(2)
    sypyp = _diag(3)
    syyp = _off(2, 3)
    return sxx, sxxp, sxpxp, syy, syyp, sypyp


def _twiss_from_block(s11: np.ndarray, s12: np.ndarray, s22: np.ndarray):
    """Extract (α, β, γ, ε) per step from three 1-D arrays of σ-matrix entries."""
    emit_sq = s11 * s22 - s12 * s12
    emit_sq = np.clip(emit_sq, 0.0, None)
    emit = np.sqrt(emit_sq)
    safe = emit > 1e-30
    beta = np.where(safe, s11 / np.where(safe, emit, 1.0), 0.0)
    alpha = np.where(safe, -s12 / np.where(safe, emit, 1.0), 0.0)
    gamma_t = np.where(safe, s22 / np.where(safe, emit, 1.0), 0.0)
    return alpha, beta, gamma_t, emit


class _LongTwissPopup(_PopupPlot):
    """Longitudinal Twiss α_z, β_z, γ_z (derived from σ_matrix[4:6, 4:6])."""

    def __init__(self, parent):
        super().__init__(parent,
                         "Longitudinal Twiss  —  α_z · β_z · γ_z (from [Δφ,ΔW])",
                         size=(1000, 620))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # Top control row: lattice-strip toggle.
        from PyQt6.QtWidgets import QCheckBox, QHBoxLayout
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self._chk_lat = QCheckBox("Show lattice")
        self._chk_lat.setChecked(True)
        self._chk_lat.toggled.connect(self.set_lattice_strip_visible)
        ctrl.addWidget(self._chk_lat); ctrl.addStretch(1)
        v.addLayout(ctrl)

        self._pa = _mk_plot("α_z", "")
        self._pb = _mk_plot("β_z", "deg/MeV")
        self._pg = _mk_plot("γ_z", "MeV/deg")
        for p in (self._pb, self._pg): p.setXLink(self._pa)
        self._ca = self._pa.plot(pen=curve_pen(theme.ACCENT), name="α_z")
        self._cb = filled_curve(self._pb, "#a3e635", name="β_z")
        self._cg = filled_curve(self._pg, "#fbbf24", name="γ_z")
        for p in (self._pa, self._pb, self._pg):
            v.addWidget(p, stretch=1)

        self.attach_lattice_strip(self._pa)

    def refresh(self, results):
        S = _sigma_stack(results)
        if S is None or S.size == 0:
            for c in (self._ca, self._cb, self._cg): c.setData([], [])
            return
        s = np.asarray(results.s, dtype=float)
        a_z, b_z, g_z, _ = _twiss_from_block(S[:, 4, 4], S[:, 4, 5], S[:, 5, 5])
        self._ca.setData(s, a_z)
        self._cb.setData(s, b_z)
        self._cg.setData(s, g_z)


class _DivergencePopup(_PopupPlot):
    """RMS divergence σ_x', σ_y' (mrad)."""

    def __init__(self, parent):
        super().__init__(parent, "Divergence  —  σ_x' · σ_y'", size=(1000, 480))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # Top control row: lattice-strip + Raw/Corrected mode toggles.
        from PyQt6.QtWidgets import QCheckBox, QHBoxLayout
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self._chk_lat = QCheckBox("Show lattice")
        self._chk_lat.setChecked(True)
        self._chk_lat.toggled.connect(self.set_lattice_strip_visible)
        ctrl.addWidget(self._chk_lat)
        ctrl.addWidget(QLabel("Display:"))
        self._mode_combo = _mk_mode_combo(lambda _i: self._redraw())
        ctrl.addWidget(self._mode_combo); ctrl.addStretch(1)
        v.addLayout(ctrl)
        self._last_results = None

        self._px = _mk_plot("σ_x'", "mrad")
        self._py = _mk_plot("σ_y'", "mrad")
        self._py.setXLink(self._px)
        self._cx = filled_curve(self._px, theme.ACCENT, name="σ_x'")
        self._cy = filled_curve(self._py, "#a3e635", name="σ_y'")
        for p in (self._px, self._py): v.addWidget(p, stretch=1)

        self.attach_lattice_strip(self._px)

    def refresh(self, results):
        self._last_results = results
        self._redraw()

    def _redraw(self):
        results = self._last_results
        S = _sigma_stack(results)
        if S is None or S.size == 0:
            self._cx.setData([], []); self._cy.setData([], []); return
        s = np.asarray(results.s, dtype=float)
        if self._mode_combo.currentIndex() == 1:
            _, _, sxpxp, _, _, sypyp = _betatron_sigma_blocks(S)
            self._cx.setData(s, np.sqrt(sxpxp))
            self._cy.setData(s, np.sqrt(sypyp))
        else:
            self._cx.setData(s, np.sqrt(np.clip(S[:, 1, 1], 0, None)))
            self._cy.setData(s, np.sqrt(np.clip(S[:, 3, 3], 0, None)))


class _PeakExcursionPopup(_PopupPlot):
    """Peak excursion — ±X_max and ±Y_max of any surviving particle.

    Plotted symmetrically about y = 0 so the values read against the
    beam pipe context.  The aperture overlay is on by default and can
    be toggled off via the checkbox.
    """

    def __init__(self, parent):
        super().__init__(parent, "Peak excursion  —  X_max · Y_max",
                         size=(1000, 540))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # Top control row.
        from PyQt6.QtWidgets import QCheckBox, QHBoxLayout
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self._chk_ap = QCheckBox("Show aperture")
        self._chk_ap.setChecked(True)
        self._chk_ap.toggled.connect(self._on_aperture_toggled)
        ctrl.addWidget(self._chk_ap)
        self._chk_lat = QCheckBox("Show lattice")
        self._chk_lat.setChecked(True)
        self._chk_lat.toggled.connect(self.set_lattice_strip_visible)
        ctrl.addWidget(self._chk_lat)
        ctrl.addWidget(QLabel("Display:"))
        self._mode_combo = _mk_mode_combo(lambda _i: self._redraw())
        self._mode_combo.setToolTip(
            self._mode_combo.toolTip() + "\n\nFor _PeakExcursionPopup: "
            "Corrected mode only affects the envelope-fallback path "
            "(5·σ_x → 5·σ_x,β).  When MP-tracked x_max is available it "
            "is used as-is in both modes -- per-particle dispersion "
            "correction is not supported."
        )
        ctrl.addWidget(self._mode_combo)
        ctrl.addStretch(1)
        v.addLayout(ctrl)
        self._last_results = None

        self._px = _mk_plot("X_max", "mm")
        self._py = _mk_plot("Y_max", "mm")
        self._py.setXLink(self._px)
        # Symmetric ±X_max / ±Y_max bands using FillBetweenItem so the
        # full range from -value to +value is filled (not just above 0).
        from linac_gen_gui.interphase.plots.envelope_plot import (
            _make_symmetric_band, _make_aperture_curves, set_aperture_data,
            set_band_data, _autorange,
        )
        self._set_band_data = set_band_data
        self._autorange = _autorange
        self._cx_pos, self._cx_neg, _ = _make_symmetric_band(
            self._px, "#f87171", name="X_max")
        self._cy_pos, self._cy_neg, _ = _make_symmetric_band(
            self._py, "#fb923c", name="Y_max")

        # Aperture overlay — sourced from the lattice.
        from linac_gen_gui.interphase.plots.envelope_plot import (
            _set_aperture_visibility,
        )
        self._set_aperture_visibility = _set_aperture_visibility
        self._make_aperture_curves = _make_aperture_curves
        self._set_aperture_data = set_aperture_data
        self._ap_x = _make_aperture_curves(self._px)
        self._ap_y = _make_aperture_curves(self._py)
        self._ap_visible = True
        self._ap_x_cache = None
        self._ap_y_cache = None

        for p in (self._px, self._py): v.addWidget(p, stretch=1)

        state = getattr(parent, "state", None)
        if state is not None:
            self._set_lattice(getattr(state, "lattice", None))
            try:
                state.lattice_changed.connect(self._set_lattice)
            except Exception:
                pass

        # Lattice impression strip above the X_max plot.
        self.attach_lattice_strip(self._px)

    def _set_lattice(self, lattice) -> None:
        from linac_gen.analysis.aperture_profile import aperture_profile
        if lattice is None:
            self._ap_x_cache = None
            self._ap_y_cache = None
        else:
            s_mm, rx_mm, ry_mm = aperture_profile(lattice)
            if s_mm.size == 0:
                self._ap_x_cache = None
                self._ap_y_cache = None
            else:
                self._ap_x_cache = (s_mm, rx_mm)
                self._ap_y_cache = (s_mm, ry_mm)
        self._on_aperture_toggled(self._ap_visible)

    def _on_aperture_toggled(self, visible: bool) -> None:
        self._ap_visible = bool(visible)
        self._set_aperture_visibility(self._ap_x, self._ap_x_cache, visible)
        self._set_aperture_visibility(self._ap_y, self._ap_y_cache, visible)
        for p in (self._px, self._py):
            self._autorange(p)

    def refresh(self, results):
        self._last_results = results
        self._redraw()

    def _redraw(self):
        results = self._last_results
        if results is None:
            for c in (self._cx_pos, self._cx_neg,
                      self._cy_pos, self._cy_neg):
                c.setData([], [])
            return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        xm = np.asarray(getattr(results, "x_max", []), dtype=float)
        ym = np.asarray(getattr(results, "y_max", []), dtype=float)
        # Envelope mode doesn't record per-particle extremes — fall back to a
        # 5-σ envelope (TraceWin convention) so the aperture overlay is still
        # meaningful for design studies.  In Dispersion-corrected mode use
        # σ_β instead of raw σ for the fallback so the 5-σ envelope shows
        # the pure betatron content (matches the other transverse popups).
        corrected = self._mode_combo.currentIndex() == 1
        if corrected:
            S = _sigma_stack(results)
            if S is not None and S.size and S.shape[0] == s.size:
                sxx, _, _, syy, _, _ = _betatron_sigma_blocks(S)
                sx_arr = np.sqrt(sxx)
                sy_arr = np.sqrt(syy)
            else:
                sx_arr = np.asarray(getattr(results, "sigma_x", []), dtype=float)
                sy_arr = np.asarray(getattr(results, "sigma_y", []), dtype=float)
        else:
            sx_arr = np.asarray(getattr(results, "sigma_x", []), dtype=float)
            sy_arr = np.asarray(getattr(results, "sigma_y", []), dtype=float)
        if s.size and xm.size != s.size:
            if sx_arr.size == s.size:
                xm = 5.0 * sx_arr
        if s.size and ym.size != s.size:
            if sy_arr.size == s.size:
                ym = 5.0 * sy_arr
        if s.size and xm.size == s.size:
            self._set_band_data(self._cx_pos, self._cx_neg, s, xm)
        if s.size and ym.size == s.size:
            self._set_band_data(self._cy_pos, self._cy_neg, s, ym)


class _DensityPopup(_PopupPlot):
    """2-D particle-density histogram along the lattice.

    The y-axis is one of the beam coordinates (x, x', y, y', φ, W); the
    x-axis is the longitudinal s.  Counts come from the recorder's
    :meth:`density_array` cache, which is populated only when the user
    opted in via the Numerics tab's "Record particle density" toggle.
    A log-intensity colour map keeps the diffuse halo visible alongside
    the dense core.

    The popup also overlays the corresponding ±σ envelope curve and (for
    the transverse position axes) the lattice aperture profile, so the
    heatmap reads against the same context as the other envelope plots.

    The recorded steps are unevenly spaced along s (many short elements
    in one section, long drifts in another), so the heatmap is drawn on an
    even s grid (:func:`plot_style.resample_on_even_s`): each column covers
    the same length of beamline and shows the average of the steps inside
    it, or the last step before it — the columns line up with the s axis
    and with the ±σ / aperture overlays, which are drawn at the true s.
    """

    # Display units for each axis: (label, internal→display scale, units).
    # The beam particle array is already stored in mm / mrad / deg / MeV
    # (sigma_x and the other recorder columns are computed without scaling),
    # so the display scale is 1.0 across the board.
    _AXIS_INFO = {
        "x":   ("x",   1.0, "mm"),
        "y":   ("y",   1.0, "mm"),
        "xp":  ("x'",  1.0, "mrad"),
        "yp":  ("y'",  1.0, "mrad"),
        "phi": ("φ",   1.0, "deg"),
        "w":   ("W",   1.0, "MeV"),
    }
    # Sigma column on results that pairs with each axis (None = no overlay).
    _SIGMA_ATTR = {
        "x":   "sigma_x",      # mm
        "y":   "sigma_y",      # mm
        "xp":  None,
        "yp":  None,
        "phi": "sigma_phi",    # deg
        "w":   "sigma_w",      # MeV
    }

    def __init__(self, parent):
        super().__init__(parent, "Particle density  —  axis vs s",
                         size=(1100, 600))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # Top control row.
        from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QComboBox
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        ctrl.addWidget(QLabel("axis:"))
        self._axis_cb = QComboBox()
        for key, (label, _scale, units) in self._AXIS_INFO.items():
            self._axis_cb.addItem(f"{label}  [{units}]", userData=key)
        self._axis_cb.currentIndexChanged.connect(lambda _: self._redraw())
        ctrl.addWidget(self._axis_cb)
        ctrl.addSpacing(12)
        self._chk_log = QCheckBox("log scale")
        self._chk_log.setChecked(True)
        self._chk_log.toggled.connect(lambda _: self._redraw())
        ctrl.addWidget(self._chk_log)
        ctrl.addSpacing(12)
        self._chk_sigma = QCheckBox("overlay ±σ")
        self._chk_sigma.setChecked(True)
        self._chk_sigma.toggled.connect(lambda _: self._redraw())
        ctrl.addWidget(self._chk_sigma)
        self._chk_ap = QCheckBox("show aperture")
        self._chk_ap.setChecked(True)
        self._chk_ap.toggled.connect(self._on_aperture_toggled)
        ctrl.addWidget(self._chk_ap)
        ctrl.addStretch(1)
        v.addLayout(ctrl)

        # Hint shown when density wasn't recorded for the active run.
        self._hint = QLabel(
            "No density recorded.  Enable “Record particle density” on "
            "the Numerics tab and re-run."
        )
        self._hint.setStyleSheet(
            f"color:{theme.TEXT_2}; padding:2px 0;"
        )
        self._hint.setVisible(False)
        v.addWidget(self._hint)

        # Plot.
        self._plot = _mk_plot("y-axis", "")
        self._plot.setLabel("bottom", "s", units="mm")
        v.addWidget(self._plot, stretch=1)

        # Heatmap image (filled in by ``_redraw``).
        self._image = pg.ImageItem(axisOrder="row-major")
        self._image.setZValue(-10)
        self._plot.addItem(self._image)
        from linac_gen_gui.interphase.plots.plot_style import _density_colormap
        self._cmap = _density_colormap()
        self._image.setLookupTable(self._cmap.getLookupTable(0.0, 1.0, 256))

        # ±σ overlay band (FillBetweenItem-based).
        from linac_gen_gui.interphase.plots.envelope_plot import (
            _make_symmetric_band, _make_aperture_curves, set_aperture_data,
            set_band_data, _autorange, _set_aperture_visibility,
        )
        self._set_band_data = set_band_data
        self._autorange = _autorange
        self._set_aperture_visibility = _set_aperture_visibility
        self._set_aperture_data = set_aperture_data
        self._sigma_pos, self._sigma_neg, _ = _make_symmetric_band(
            self._plot, theme.ACCENT, name="±σ")

        # Aperture curves — shown only for transverse position axes (x, y).
        self._ap_pair = _make_aperture_curves(self._plot)
        self._ap_visible = True
        self._ap_x_cache = None
        self._ap_y_cache = None
        # Cache of the (s, density, edges) most-recently rendered so a
        # toggle (log / σ overlay / aperture) doesn't have to re-fetch.
        self._results = None

        # Pull the current lattice (if any) for aperture overlay.
        state = getattr(parent, "state", None)
        if state is not None:
            self._set_lattice(getattr(state, "lattice", None))
            try:
                state.lattice_changed.connect(self._set_lattice)
            except Exception:
                pass

    # ------------------------------------------------------------------
    def _set_lattice(self, lattice) -> None:
        from linac_gen.analysis.aperture_profile import aperture_profile
        if lattice is None:
            self._ap_x_cache = None
            self._ap_y_cache = None
        else:
            s_mm, rx_mm, ry_mm = aperture_profile(lattice)
            if s_mm.size == 0:
                self._ap_x_cache = None
                self._ap_y_cache = None
            else:
                self._ap_x_cache = (s_mm, rx_mm)
                self._ap_y_cache = (s_mm, ry_mm)
        self._on_aperture_toggled(self._ap_visible)

    def _on_aperture_toggled(self, visible: bool) -> None:
        self._ap_visible = bool(visible)
        # Aperture only meaningful for x / y axes.
        axis = self._axis_cb.currentData()
        cache = (self._ap_x_cache if axis == "x"
                 else self._ap_y_cache if axis == "y"
                 else None)
        self._set_aperture_visibility(self._ap_pair, cache, visible)
        self._autorange(self._plot)

    # ------------------------------------------------------------------
    def refresh(self, results):
        self._results = results
        self._redraw()

    def _redraw(self) -> None:
        results = self._results
        axis = self._axis_cb.currentData() or "x"
        label, scale, units = self._AXIS_INFO.get(
            axis, ("?", 1.0, ""))
        self._plot.setLabel("left", label, units=units)

        # Hide overlays then short-circuit if nothing to draw.
        density = (getattr(results, "density_array", lambda _a: None)(axis)
                   if results is not None else None)
        s = (np.asarray(getattr(results, "s", []), dtype=float)
             if results is not None else np.array([]))
        edges = None
        if results is not None:
            edges_dict = getattr(results, "density_edges", {}) or {}
            edges = edges_dict.get(axis)

        if density is None or s.size == 0 or edges is None:
            # Render an empty image so any previous heatmap is cleared.
            self._image.setImage(np.zeros((2, 2)))
            self._sigma_pos.setData([], []); self._sigma_neg.setData([], [])
            self._hint.setVisible(True)
            self._on_aperture_toggled(self._ap_visible)
            return
        self._hint.setVisible(False)

        # Trim to a common length in case density was recorded only on
        # the per-element record sites and ``s`` has more entries from
        # substeps (or vice-versa).
        n_steps = min(len(s), density.shape[0])
        if n_steps < 2:
            self._image.setImage(np.zeros((2, 2)))
            self._sigma_pos.setData([], []); self._sigma_neg.setData([], [])
            return
        s = s[:n_steps]
        density = density[:n_steps, :]

        # One image column per EQUAL length of s (not per recorded step:
        # steps are unevenly spaced, so step-indexed columns would stretch
        # dense sections and squeeze sparse ones).  ImageItem expects
        # (rows, cols) with row-major axisOrder: rows are the bins.
        from linac_gen_gui.interphase.plots.plot_style import (
            resample_on_even_s)
        cols, s_lo, s_hi = resample_on_even_s(density, s, pool="mean")
        H = cols.T.astype(float)
        # Gaussian-smooth the heatmap so adjacent-bin transitions read as
        # a continuous distribution rather than a stair-step.  Mirrors the
        # treatment in DensityPanel (phase-space popup).  Sigma is in
        # array indices: ~0.9 px in the bin direction, ~0.6 px along s.
        # ``mode="constant"`` (zero-pad) fades the edges to zero rather
        # than mirroring the boundary row — kills the sharp step at the
        # image rect when the beam reaches the far bins.
        try:
            from scipy.ndimage import gaussian_filter
            H = gaussian_filter(H, sigma=(0.9, 0.6),
                                mode="constant", cval=0.0)
        except ImportError:
            pass
        if self._chk_log.isChecked():
            H = np.log1p(H)
        self._image.setImage(H, autoLevels=False)
        # Levels: clip the colour scale to the [1 %, 99.5 %] quantile so
        # a single high-density spike doesn't compress the rest of the
        # image into the lowest colour-bin.  Falls back gracefully on
        # all-zero arrays.
        nonzero = H[H > 0.0]
        if nonzero.size:
            lo = float(np.quantile(nonzero, 0.01))
            hi = float(np.quantile(nonzero, 0.995))
        else:
            lo, hi = 0.0, 1.0
        if hi <= lo:
            hi = lo + 1.0
        self._image.setLevels((lo, hi))

        # Map the image rect to data coords.  Edges are in internal units;
        # scale to display units for the y-axis.
        y_lo = float(edges[0]) * scale
        y_hi = float(edges[-1]) * scale
        self._image.setRect(pg.QtCore.QRectF(
            s_lo, y_lo, s_hi - s_lo, y_hi - y_lo,
        ))

        # ±σ overlay.
        sigma_attr = self._SIGMA_ATTR.get(axis)
        if self._chk_sigma.isChecked() and sigma_attr is not None:
            sig = np.asarray(
                getattr(results, sigma_attr, []), dtype=float)
            if sig.size >= n_steps:
                self._set_band_data(self._sigma_pos, self._sigma_neg,
                                    s, sig[:n_steps])
            else:
                self._sigma_pos.setData([], [])
                self._sigma_neg.setData([], [])
        else:
            self._sigma_pos.setData([], [])
            self._sigma_neg.setData([], [])

        # Aperture (transverse axes only).
        self._on_aperture_toggled(self._ap_visible)


class _LongOffsetPopup(_PopupPlot):
    """Δφ_s (centroid − ref) and ΔW_s over s — captures centroid drift."""

    def __init__(self, parent):
        super().__init__(parent, "Longitudinal offset  —  Δφ_s · ΔW_s",
                         size=(1000, 480))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._pp = _mk_plot("Δφ_s", "deg")
        self._pw = _mk_plot("ΔW_s", "MeV")
        self._pw.setXLink(self._pp)
        self._cp = self._pp.plot(pen=curve_pen("#fbbf24"), name="Δφ_s")
        self._cw = self._pw.plot(pen=curve_pen("#a78bfa"), name="ΔW_s")
        for p in (self._pp, self._pw): v.addWidget(p, stretch=1)
        self.attach_lattice_strip(self._pp)

    def refresh(self, results):
        if results is None:
            self._cp.setData([], []); self._cw.setData([], []); return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        c = getattr(results, "centroid", None)
        if c and len(c) == s.size:
            arr = np.asarray(c)
            self._cp.setData(s, arr[:, 4])   # ⟨φ⟩ already = Δφ_s
            self._cw.setData(s, arr[:, 5])   # ⟨ΔW⟩
        elif s.size:
            # Results without a centroid (legacy/foreign) → flat zero.
            zeros = np.zeros_like(s)
            self._cp.setData(s, zeros)
            self._cw.setData(s, zeros)


class _DispersionWorker(_QThread2 := __import__("PyQt6.QtCore", fromlist=["QThread"]).QThread):
    """Background thread for the transfer-matrix dispersion walk.

    Field-map matrices are RK4-integrated on first evaluation, so a full
    linac walk can take tens of seconds — same reason ``_StructWorker``
    exists.  Cooperative stop + stale-key protocol mirror that class.
    """
    from PyQt6.QtCore import pyqtSignal as _Signal
    finished_signal = _Signal(object, object)
    failed_signal   = _Signal(object, str)

    def __init__(self, lattice, ref, eta0, key, matrix_cache=None):
        super().__init__()
        # numpy/BLAS on the 544 KB default macOS QThread stack → SIGBUS
        # (house pattern — see workers._MatchWorker).
        self.setStackSize(16 * 1024 * 1024)
        self._lattice = lattice
        self._ref = ref
        self._eta0 = eta0
        self._key = key
        self._matrix_cache = matrix_cache
        import threading
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def _stopping(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def run(self):
        from linac_gen.core.cancelled import OperationCancelled
        try:
            from linac_gen.analysis.dispersion import dispersion_along_s
            out = dispersion_along_s(
                self._lattice, self._ref, eta0=self._eta0,
                cache=self._matrix_cache, should_stop=self._stopping,
            )
            self.finished_signal.emit(self._key, out)
        except OperationCancelled:
            return          # cancelled — emit nothing (no stale caching)
        except Exception as exc:                              # noqa: BLE001
            self.failed_signal.emit(self._key, str(exc))


class _DispersionPopup(_PopupPlot):
    """Dispersion D_x, D_y (metres) from σ-matrix cross terms, with an
    optional transfer-matrix (model) overlay.

    Statistical curve: δ ≡ Δp/p = ΔW / (β²γ·mc²);
    D_u = ⟨u·δ⟩ / ⟨δ²⟩ for u ∈ {x, y} — what the *beam* actually
    carries (includes space charge, seeded input dispersion, MP halo).

    Model curve (checkbox): the unit energy-offset ray propagated by the
    element transfer matrices (``analysis.dispersion``), seeded with the
    beam config's ``disp_*`` — pure linear machine optics, independent
    of the tracked beam.  On a static SC-free line fed a dispersion-free
    beam the two coincide exactly; where they split, the difference IS
    the beam physics (space charge, nonlinearity, losses).
    """

    def __init__(self, parent, state=None):
        super().__init__(parent, "Dispersion  —  D_x · D_y", size=(1000, 520))
        self._state = state if state is not None else getattr(
            parent, "state", None)
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        from PyQt6.QtWidgets import QCheckBox
        row = QHBoxLayout(); row.setSpacing(8)
        self._chk_model = QCheckBox("Transfer-matrix model")
        self._chk_model.setToolTip(
            "Overlay the dispersion of the lattice itself — the unit "
            "energy-offset ray propagated by the element transfer "
            "matrices, seeded with the beam config's input dispersion.  "
            "Independent of the tracked beam (no space charge)."
        )
        self._chk_model.toggled.connect(self._on_model_toggled)
        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet(
            f"color:{theme.TEXT_2}; font-size:11px;")
        row.addWidget(self._chk_model)
        row.addWidget(self._lbl_status)
        row.addStretch(1)
        v.addLayout(row)

        self._px = _mk_plot("D_x", "m")
        self._py = _mk_plot("D_y", "m")
        self._py.setXLink(self._px)
        self._cx = self._px.plot(pen=curve_pen(theme.ACCENT), name="D_x")
        self._cy = self._py.plot(pen=curve_pen("#a3e635"),    name="D_y")
        # Model pens must NOT share a hue with the statistical curves
        # (ACCENT is #22d3ee — a dashed overlay in the same cyan is
        # invisible on top of the solid curve): warm colours instead.
        _dash = Qt.PenStyle.DashLine
        self._cx_m = self._px.plot(
            pen=pg.mkPen("#fbbf24", width=2, style=_dash),
            name="D_x model (matrix)")
        self._cy_m = self._py.plot(
            pen=pg.mkPen("#f472b6", width=2, style=_dash),
            name="D_y model (matrix)")
        for p in (self._px, self._py): v.addWidget(p, stretch=1)
        self.attach_lattice_strip(self._px)

        self._model_out = None       # last finished walk result
        self._model_key = None       # key the stored result belongs to
        self._pending_key = None     # key the running worker computes
        self._worker = None          # generic name — base closeEvent stops it
        if self._state is None:
            self._chk_model.setEnabled(False)
            self._chk_model.setToolTip(
                "No app state (isolated popup) — model curve unavailable.")
        else:
            # attach_lattice_strip only subscribes via parent().state;
            # when the popup was handed a state explicitly (tests,
            # embedding) subscribe here instead — never twice.
            parent_state = getattr(parent, "state", None)
            if (self._state is not parent_state
                    and hasattr(self._state, "lattice_changed")):
                self._state.lattice_changed.connect(self._on_lattice_changed)

    # ---- model-curve plumbing ---------------------------------------
    def _model_inputs(self):
        """(lattice, ref, eta0, key) from app state, or None + reason."""
        state = self._state
        lattice = getattr(state, "lattice", None)
        cfg = getattr(state, "beam_config", None)
        if lattice is None or not getattr(lattice, "elements", None):
            return None, "Load a lattice first."
        if cfg is None:
            return None, "Set a beam config (Beam tab) first."
        try:
            from linac_gen.core.particle import PROTON, SPECIES_BY_NAME
            from linac_gen.core.reference import ReferenceParticle
            sp_map = SPECIES_BY_NAME
            sp = sp_map.get(cfg.species, PROTON)
            from linac_gen.distributions.factory import reference_config
            start = reference_config(cfg)     # a .dst beam: the file's energy and clock
            ref = ReferenceParticle(species=sp, w_kin=start.energy,
                                    frequency=start.frequency)
        except Exception as exc:                              # noqa: BLE001
            return None, f"Reference particle build failed: {exc}"
        eta0 = tuple(float(getattr(cfg, k, 0.0) or 0.0)
                     for k in ("disp_x", "disp_xp", "disp_y", "disp_yp"))
        key = (id(lattice), len(lattice.elements), float(start.energy),
               float(start.frequency), str(cfg.species), eta0)
        return (lattice, ref, eta0, key), None

    def _on_model_toggled(self, checked: bool) -> None:
        if not checked:
            self._cx_m.setData([], []); self._cy_m.setData([], [])
            self._lbl_status.setText("")
            return
        self._ensure_model()

    def _ensure_model(self) -> None:
        inputs, why = self._model_inputs()
        if inputs is None:
            self._lbl_status.setText(why)
            return
        lattice, ref, eta0, key = inputs
        if self._model_out is not None and self._model_key == key:
            self._draw_model(self._model_out)
            return
        if self._worker is not None and self._worker.isRunning():
            if self._pending_key == key:
                return                       # already computing this key
            self._worker.request_stop()
            self._worker.requestInterruption()
            # Overwriting the only reference to a RUNNING QThread lets
            # GC destroy it alive → Qt abort.  Park it until it exits.
            _park_zombie(self._worker)
        self._pending_key = key
        self._lbl_status.setText(
            "Computing model dispersion (field-map matrices are slow "
            "on first run)…")
        w = _DispersionWorker(
            lattice, ref, eta0, key,
            matrix_cache=getattr(self._state, "matrix_cache", None))
        w.finished_signal.connect(self._on_model_done)
        w.failed_signal.connect(self._on_model_failed)
        self._worker = w
        w.start()

    def _on_model_done(self, key, out) -> None:
        if key != self._pending_key:
            return                            # stale (lattice changed)
        self._model_out = out
        self._model_key = key
        if self._chk_model.isChecked():
            self._draw_model(out)

    def _on_model_failed(self, key, msg: str) -> None:
        if key != self._pending_key:
            return
        self._lbl_status.setText(f"Model dispersion failed: {msg}")

    def _draw_model(self, out) -> None:
        s = np.asarray(out.get("s", []), dtype=float)
        dx = np.asarray(out.get("disp_x_m", []), dtype=float)
        dy = np.asarray(out.get("disp_y_m", []), dtype=float)
        self._cx_m.setData(s, dx, connect="finite")
        self._cy_m.setData(s, dy, connect="finite")
        self._lbl_status.setText(
            "Model overlay drawn (dashed)." if out.get("complete", True) else
            "Model curve partial — chain broke at an unsupported element.")

    def _on_lattice_changed(self, new_lattice) -> None:
        try:
            super()._on_lattice_changed(new_lattice)
            self._model_out = None
            self._model_key = None
            if self._chk_model.isChecked():
                self._ensure_model()
        except RuntimeError:
            # Popup already destroyed but the state signal outlived it
            # (house rule: bound methods + RuntimeError guard).
            pass

    def _follow_domain(self, domain: str) -> None:
        """A ring run turn by turn has no model along s: the model box is
        unchecked (its curve cleared) and disabled; back on s it is as it
        was."""
        turn = domain == "turn"
        if turn == getattr(self, "_model_off_for_turns", False):
            return
        self._model_off_for_turns = turn
        if turn:
            self._model_kept = (self._chk_model.isChecked(), self._chk_model.toolTip(),
                                self._chk_model.isHidden())
            self._chk_model.setChecked(False)
            self._chk_model.setEnabled(False)
            self._chk_model.setToolTip("A ring run turn by turn: the ring's periodic dispersion "
                                       "along s is on the RING RUN tile Ring optics.")
            self._chk_model.hide()
        else:
            checked, tip, hidden = getattr(self, "_model_kept",
                                           (False, self._chk_model.toolTip(), False))
            self._chk_model.setToolTip(tip)
            self._chk_model.setEnabled(self._state is not None)
            self._chk_model.setHidden(hidden)
            self._chk_model.setChecked(checked)
        # (the model curves' legend entries go with the box)
        for plot, curve in ((self._px, self._cx_m), (self._py, self._cy_m)):
            leg = plot.getPlotItem().legend
            if leg is None:
                continue
            listed = any(sample.item is curve for sample, _label in leg.items)
            if turn and listed:
                leg.removeItem(curve)
            elif not turn and not listed:
                leg.addItem(curve, curve.name())

    def refresh(self, results):
        self._follow_domain(getattr(results, "x_domain", "s"))
        S = _sigma_stack(results)
        if S is None or S.size == 0:
            self._cx.setData([], []); self._cy.setData([], []); return
        s = np.asarray(results.s, dtype=float)
        beta  = np.asarray(getattr(results, "ref_beta",  []), dtype=float)
        gamma = np.asarray(getattr(results, "ref_gamma", []), dtype=float)
        mass  = float(getattr(results, "mass_mev", 0.0))
        if not mass and gamma.size and gamma[0] > 1 + 1e-6:
            # Fall back to recovering mass from (γ-1) and ref_w_kin.
            w0 = float(getattr(results, "ref_w_kin", [0.0])[0])
            mass = w0 / max(gamma[0] - 1.0, 1e-9)
        if not mass or beta.size == 0: return
        # σ[0,5] is ⟨x·ΔW⟩ in mm·MeV; σ[5,5] is ⟨ΔW²⟩ in MeV²
        # D_x [mm] = ⟨x·δ⟩/⟨δ²⟩ = (σ[0,5]/σ[5,5]) · β²γ·mc²
        denom = S[:, 5, 5]
        safe = denom > 1e-30
        factor = np.where(safe, (beta ** 2) * gamma * mass, 1.0)
        dx_mm = np.where(safe, S[:, 0, 5] / np.where(safe, denom, 1.0), 0.0) * factor
        dy_mm = np.where(safe, S[:, 2, 5] / np.where(safe, denom, 1.0), 0.0) * factor
        self._cx.setData(s, dx_mm * 1e-3)      # mm → m
        self._cy.setData(s, dy_mm * 1e-3)


class _DpPRmsPopup(_PopupPlot):
    """RMS momentum spread σ(Δp/p) along s -- the beam momentum
    spread normalised to the reference particle.

    Derivation: for small longitudinal offsets the dispersion relation
    E² = (pc)² + (mc²)² gives ``dp/p = dE/(β²γ·mc²)``, so for the
    RMS:

        σ(Δp/p)[i] = sigma_w[i] / (ref_beta[i]² · ref_gamma[i] · mass_mev)

    This is the *inverse* conversion the dispersion popup applies
    when going from σ-matrix cross terms to D_x [m]; reuses the same
    physics + the same fallback for ``mass_mev`` when it's not in the
    results (recover from γ and ref_w_kin).

    Dimensionless on the y axis -- typical values are 1e-4 to 1e-3
    for a proton beam at MeV energies.  Useful for matching design
    (longitudinal acceptance), dispersion gymnastics, and watching
    adiabatic damping shrink dp/p through accelerating sections.
    """

    def __init__(self, parent):
        super().__init__(parent, "Momentum spread  —  σ(Δp/p)",
                         size=(1000, 480))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._p = _mk_plot("σ(Δp/p)", "")
        self._c = self._p.plot(pen=curve_pen("#f97316"),     # orange
                               name="σ(Δp/p)")
        v.addWidget(self._p, stretch=1)
        self.attach_lattice_strip(self._p)

    def refresh(self, results):
        if results is None:
            self._c.setData([], []); return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        sigw = np.asarray(getattr(results, "sigma_w", []), dtype=float)
        beta = np.asarray(getattr(results, "ref_beta", []), dtype=float)
        gamma = np.asarray(getattr(results, "ref_gamma", []), dtype=float)
        if (s.size == 0 or sigw.size != s.size
                or beta.size != s.size or gamma.size != s.size):
            self._c.setData([], []); return
        mass = float(getattr(results, "mass_mev", 0.0))
        if not mass and gamma.size and gamma[0] > 1 + 1e-9:
            # Fall back to recovering mass from γ-1 and ref_w_kin
            # (same trick _DispersionPopup uses).
            w0 = float(getattr(results, "ref_w_kin", [0.0])[0])
            mass = w0 / max(gamma[0] - 1.0, 1e-9)
        if not mass:
            self._c.setData([], []); return
        # Avoid 0/0 at the entrance of a DC beam (β = 0 would NaN).
        denom = beta ** 2 * gamma * mass
        safe = denom > 1e-30
        dpp = np.where(safe, sigw / np.where(safe, denom, 1.0), 0.0)
        self._c.setData(s, dpp)


class _Emit6DPopup(_PopupPlot):
    """6-D normalised emittance ε_6D = ε_nx · ε_ny · ε_nz (mm³·mrad³)."""

    def __init__(self, parent):
        super().__init__(parent, "6-D emittance  —  ε_nx · ε_ny · ε_nz",
                         size=(1000, 420))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._p = _mk_plot("ε_6D", "mm³·mrad³")
        self._c = filled_curve(self._p, "#e879f9", name="ε_6D")
        v.addWidget(self._p, stretch=1)
        self.attach_lattice_strip(self._p)

    def refresh(self, results):
        if results is None: self._c.setData([], []); return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        nx = np.asarray(getattr(results, "emit_nx", []), dtype=float)
        ny = np.asarray(getattr(results, "emit_ny", []), dtype=float)
        nz = np.asarray(getattr(results, "emit_nz", []), dtype=float)
        # Envelope mode: derive ε_n = βγ · ε_geom for any plane that's missing.
        if not (s.size == nx.size == ny.size == nz.size) or s.size == 0:
            beta = np.asarray(getattr(results, "ref_beta", []), dtype=float)
            gamma = np.asarray(getattr(results, "ref_gamma", []), dtype=float)
            if beta.size == s.size and gamma.size == s.size:
                bg = beta * gamma
                ex = np.asarray(getattr(results, "emit_x", []), dtype=float)
                ey = np.asarray(getattr(results, "emit_y", []), dtype=float)
                ez = np.asarray(getattr(results, "emit_z_mmmrad", []), dtype=float)
                if ex.size == s.size:  nx = ex * bg
                if ey.size == s.size:  ny = ey * bg
                if ez.size == s.size:  nz = ez * bg
        if not (s.size == nx.size == ny.size == nz.size) or s.size == 0: return
        self._c.setData(s, nx * ny * nz)


class _Emit4DPopup(_PopupPlot):
    """4-D transverse invariant emittance ε_4D = √det(σ_4D).

    Conserved under linear coupling (solenoid rotation).  Spikes in the
    2-D ε_xx' / ε_yy' projections from solenoid fringes DO NOT appear
    here — they are purely a projection effect.  Real 4-D growth
    (nonlinear RF defocus, SC, aperture losses) shows up cleanly.
    """

    def __init__(self, parent):
        super().__init__(parent, "4-D invariant emittance  —  ε_4D = √det(σ_4D)",
                         size=(1000, 420))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        banner = QLabel(
            "ε_4D is conserved under linear transverse coupling (solenoid "
            "rotation) — unlike ε_x / ε_y, which oscillate with the rotation "
            "because they're 2-D projections of the 4-D phase-space ellipsoid."
        )
        banner.setStyleSheet(
            f"color:{theme.TEXT_2}; font-size:11px; padding:4px 8px;"
            f"background:{theme.BG_INSET}; border:1px solid {theme.BORDER_0};"
            f"border-radius:3px;"
        )
        banner.setWordWrap(True)
        v.addWidget(banner)
        self._p = _mk_plot("ε_4D", "(mm·mrad)²")
        self._c = filled_curve(self._p, "#a78bfa", name="ε_4D")
        v.addWidget(self._p, stretch=1)
        self.attach_lattice_strip(self._p)

    def refresh(self, results):
        if results is None: self._c.setData([], []); return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        e = np.asarray(getattr(results, "emit_4d", []), dtype=float)
        if s.size and e.size == s.size:
            self._c.setData(s, e)


class _EigenEmitPopup(_PopupPlot):
    """6-D eigenemittances ε₁, ε₂, ε₃ (Balandin invariants).

    Constants of motion under any linear symplectic transport — including
    the dispersive, x-y, and longitudinally-coupled regimes where ε_x /
    ε_y / ε_z visibly oscillate.  In an uncoupled lattice they reduce
    to (ε_x, ε_y, ε_z); under coupling the projections wobble but the
    eigenemittances stay flat.  Use these to distinguish *coupling*
    (constant ε_i, oscillating ε_x/y/z) from *real phase-space growth*
    (rising ε_i, e.g. SC mismatch or RF non-linearity).
    """

    def __init__(self, parent):
        super().__init__(parent, "Eigenemittances  —  ε₁ · ε₂ · ε₃ (6-D, Balandin)",
                         size=(1000, 420))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        banner = QLabel(
            "Eigenemittances are invariants of any linear symplectic "
            "transport.  Flat ε₁/₂/₃ + oscillating ε_x/ε_y/ε_z = pure "
            "coupling (no growth).  Rising ε₁/₂/₃ = real 6-D phase-space "
            "growth (SC mismatch, RF non-linearity, aperture losses)."
        )
        banner.setStyleSheet(
            f"color:{theme.TEXT_2}; font-size:11px; padding:4px 8px;"
            f"background:{theme.BG_INSET}; border:1px solid {theme.BORDER_0};"
            f"border-radius:3px;"
        )
        banner.setWordWrap(True)
        v.addWidget(banner)
        self._p = _mk_plot("ε_i", "mm·mrad / deg·MeV")
        self._p.addLegend(offset=(10, 10))
        self._c1 = self._p.plot(pen=pg.mkPen("#c084fc", width=2), name="ε₁ (≈ε_x)")
        self._c2 = self._p.plot(pen=pg.mkPen("#a3e635", width=2), name="ε₂ (≈ε_y)")
        self._c3 = self._p.plot(pen=pg.mkPen("#fbbf24", width=2), name="ε₃ (≈ε_z)")
        v.addWidget(self._p, stretch=1)
        self.attach_lattice_strip(self._p)

    def refresh(self, results):
        if results is None:
            self._c1.setData([], []); self._c2.setData([], []); self._c3.setData([], [])
            return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        e1 = np.asarray(getattr(results, "emit_e1", []), dtype=float)
        e2 = np.asarray(getattr(results, "emit_e2", []), dtype=float)
        e3 = np.asarray(getattr(results, "emit_e3", []), dtype=float)
        if s.size and e1.size == s.size:
            self._c1.setData(s, e1)
        else:
            self._c1.setData([], [])
        if s.size and e2.size == s.size:
            self._c2.setData(s, e2)
        else:
            self._c2.setData([], [])
        if s.size and e3.size == s.size:
            self._c3.setData(s, e3)
        else:
            self._c3.setData([], [])


class _CanonEigenPopup(_PopupPlot):
    """Normalised canonical intrinsic emittances ε₁ · ε₂ · ε₃.

    Same physics as :class:`_EigenEmitPopup`, but Σ is first mapped to
    normalised canonical coordinates (x, βγx', y, βγy', cΔt, −ΔE/mc²) in
    which all three planes carry the same symplectic weight
    (:func:`canonical_eigenemittances_series`).  The modes are then true
    invariants also under transverse–longitudinal coupling (dispersion,
    RF), acceleration and FREQ jumps, and reduce to ε_nx / ε_ny / ε_nz
    without coupling.  The lower panel shows how much the projections
    overstate the intrinsic volume.
    """

    _COLORS = ("#38bdf8", "#a3e635", "#fbbf24")

    def __init__(self, parent):
        super().__init__(parent, "Intrinsic emittances  —  normalised canonical "
                         "ε₁ · ε₂ · ε₃ (6-D)", size=(1000, 640))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        banner = QLabel(
            "Σ in normalised canonical units (x, βγx\u2032, y, βγy\u2032, "
            "cΔt, −ΔE/mc²), all planes in mm·mrad.  Solid: intrinsic modes "
            "(eigenvalues of ΣJ), labelled by dominant plane; dashed: "
            "projected ε_nx, ε_ny, ε_nz.  Lower panel: ε_nx·ε_ny·ε_nz / "
            "ε₁ε₂ε₃ and ε_nx·ε_ny / ε_4D (1 = no coupling).  Mechanical "
            "momenta: inside solenoid fields the modes are not invariants."
        )
        banner.setStyleSheet(
            f"color:{theme.TEXT_2}; font-size:11px; padding:4px 8px;"
            f"background:{theme.BG_INSET}; border:1px solid {theme.BORDER_0};"
            f"border-radius:3px;"
        )
        banner.setWordWrap(True)
        v.addWidget(banner)
        self._p = _mk_plot("ε_n", "mm·mrad")
        self._pr = _mk_plot("projected / intrinsic", "")
        self._pr.setXLink(self._p)
        self._modes, self._proj = [], []
        for k, (lab, plab) in enumerate((("ε₁ (x-like)", "ε_nx"),
                                         ("ε₂ (y-like)", "ε_ny"),
                                         ("ε₃ (z-like)", "ε_nz"))):
            c = self._COLORS[k]
            self._modes.append(self._p.plot(pen=pg.mkPen(c, width=2), name=lab))
            self._proj.append(self._p.plot(
                pen=pg.mkPen(c, width=1, style=Qt.PenStyle.DashLine), name=plab))
        self._r6 = self._pr.plot(pen=pg.mkPen("#e879f9", width=2), name="6-D")
        self._r4 = self._pr.plot(pen=pg.mkPen("#a78bfa", width=1.5,
                                              style=Qt.PenStyle.DashLine),
                                 name="4-D (transverse)")
        v.addWidget(self._p, stretch=3)
        v.addWidget(self._pr, stretch=2)
        self.attach_lattice_strip(self._p)

    def _curves(self):
        return (*self._modes, *self._proj, self._r6, self._r4)

    def refresh(self, results):
        from linac_gen.diagnostics.eigenemittance import (
            canonical_eigenemittances_series)
        ser = None if results is None else canonical_eigenemittances_series(results)
        s = np.asarray(getattr(results, "s", []) if results is not None else [],
                       dtype=float)
        if ser is None or s.size != ser["e4d"].size:
            for c in self._curves(): c.setData([], [])
            return
        for k, pl in enumerate("xyz"):
            self._modes[k].setData(s, ser[f"eps_{pl}"], connect="finite")
            self._proj[k].setData(s, ser[f"proj_{pl}"], connect="finite")
        self._r6.setData(s, ser["coupling6"], connect="finite")
        self._r4.setData(s, ser["coupling4"], connect="finite")


class _BeamPowerPopup(_PopupPlot):
    """Beam power P = I · W_kin along the lattice.

    Uses beam.current and the recorded reference kinetic energy per step;
    losses reduce the power proportionally via transmission.
    """

    def __init__(self, parent, state: AppState):
        super().__init__(parent, "Beam power  —  P = I · W × transmission",
                         size=(1000, 420))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._p = _mk_plot("P", "W")
        self._c = filled_curve(self._p, "#4ade80", name="P [W]")
        v.addWidget(self._p, stretch=1)
        self.attach_lattice_strip(self._p)

    def refresh(self, results):
        if results is None: self._c.setData([], []); return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        w = np.asarray(getattr(results, "ref_w_kin", []), dtype=float)
        t = np.asarray(getattr(results, "transmission", []), dtype=float)
        cfg = self._state.beam_config
        I_mA = float(getattr(cfg, "current", 0.0)) if cfg is not None else 0.0
        if s.size == 0 or w.size != s.size or I_mA <= 0:
            self._c.setData([], []); return
        # Envelope mode doesn't track transmission — assume 100% so the
        # P = I·W·(t/100) curve is well-defined.
        if t.size != s.size:
            t = np.full_like(s, 100.0)
        # P [W] = I [A] · W [MeV] · 1e6 · transmission/100
        P = (I_mA * 1e-3) * (w * 1e6) * (t / 100.0)
        self._c.setData(s, P)


class _NormEmittancePopup(_PopupPlot):
    """Normalised RMS emittance ε_nx, ε_ny, ε_nz in mm·mrad.

    Convention used:
        ε_n = (βγ) · ε_geom                  (transverse)
        ε_nz = (βγ) · ε_z,mm·mrad            (longitudinal, [z, δ=Δp/p])
    The longitudinal geometric emittance is the TraceWin ``ε_zδ`` — the
    native (Δφ, ΔW) emittance converted to (z, δ = Δp/p) via the
    Jacobian (β·λ / 360) × (1 / β²γ·mc²), then multiplied by βγ to
    normalise.  That is why ε_nz is not 1-to-1 comparable to the input
    ``emit_z`` (which is in deg·MeV — a different phase-space pair).
    """

    def __init__(self, parent):
        super().__init__(parent,
                         "Normalised RMS emittance  —  ε_nx · ε_ny · ε_nz  (mm·mrad)",
                         size=(1000, 700))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        convention = QLabel(
            "Convention:  ε_n = (βγ)·ε_geom   (all three planes).\n"
            "Longitudinal ε_z is in the (z, δ=Δp/p) basis, so ε_nz is "
            "NOT directly comparable to BeamConfig.emit_z (which is in deg·MeV)."
        )
        convention.setStyleSheet(
            f"color:{theme.TEXT_2}; font-size:11px; padding:4px 8px;"
            f"background:{theme.BG_INSET}; border:1px solid {theme.BORDER_0};"
            f"border-radius:3px;"
        )
        v.addWidget(convention)

        # Mode toggle row
        from PyQt6.QtWidgets import QHBoxLayout
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        ctrl.addWidget(QLabel("Display:"))
        self._mode_combo = _mk_mode_combo(lambda _i: self._redraw())
        ctrl.addWidget(self._mode_combo); ctrl.addStretch(1)
        v.addLayout(ctrl)
        self._last_results = None

        self._px = _mk_plot("ε_nx", "mm·mrad")
        self._py = _mk_plot("ε_ny", "mm·mrad")
        self._pz = _mk_plot("ε_nz", "mm·mrad")
        for p in (self._py, self._pz):
            p.setXLink(self._px)
        self._cx = filled_curve(self._px, theme.ACCENT, name="ε_nx")
        self._cy = filled_curve(self._py, "#a3e635",    name="ε_ny")
        self._cz = filled_curve(self._pz, "#fbbf24",    name="ε_nz")
        for p in (self._px, self._py, self._pz):
            v.addWidget(p, stretch=1)
        self.attach_lattice_strip(self._px)

    def refresh(self, results):
        self._last_results = results
        self._redraw()

    def _redraw(self):
        results = self._last_results
        if results is None:
            for c in (self._cx, self._cy, self._cz): c.setData([], [])
            return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        def arr(a): return np.asarray(getattr(results, a, []), dtype=float)
        def pair(c, v):
            if s.size and v.size == s.size: c.setData(s, v)

        corrected = self._mode_combo.currentIndex() == 1
        if corrected:
            # Use the betatron 4×4 Σ sub-block to compute ε_x,β / ε_y,β
            # and then normalise via βγ.  ε_nz is z-plane → leave raw
            # (z is already the dispersive plane).
            S = _sigma_stack(results)
            beta = arr("ref_beta")
            gamma = arr("ref_gamma")
            if (S is not None and S.size and S.shape[0] == s.size
                    and beta.size == s.size and gamma.size == s.size):
                sxx, sxxp, sxpxp, syy, syyp, sypyp = _betatron_sigma_blocks(S)
                ex_b = np.sqrt(np.clip(sxx * sxpxp - sxxp ** 2, 0.0, None))
                ey_b = np.sqrt(np.clip(syy * sypyp - syyp ** 2, 0.0, None))
                bg = beta * gamma
                nx = ex_b * bg
                ny = ey_b * bg
            else:
                # No Σ recorded → fall back to raw silently
                nx = arr("emit_nx")
                ny = arr("emit_ny")
            nz = arr("emit_nz")
            if nz.size != s.size:
                ezmm = arr("emit_z_mmmrad")
                if beta.size == s.size and gamma.size == s.size and ezmm.size == s.size:
                    nz = ezmm * beta * gamma
        else:
            nx = arr("emit_nx"); ny = arr("emit_ny"); nz = arr("emit_nz")
            # Envelope mode does not record normalised emittances; derive on
            # the fly from geometric ε × βγ so the plot still works.
            if nx.size != s.size or ny.size != s.size or nz.size != s.size:
                beta = arr("ref_beta")
                gamma = arr("ref_gamma")
                if beta.size == s.size and gamma.size == s.size:
                    bg = beta * gamma
                    ex = arr("emit_x")
                    ey = arr("emit_y")
                    ezmm = arr("emit_z_mmmrad")
                    if ex.size == s.size:  nx = ex * bg
                    if ey.size == s.size:  ny = ey * bg
                    if ezmm.size == s.size: nz = ezmm * bg

        pair(self._cx, nx)
        pair(self._cy, ny)
        pair(self._cz, nz)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Helpers to extract scalar "lattice-parameter" values out of a FieldMap /
# FieldMap3D element.  These are used by the E_acc, V_gap and B_peak
# popups so that lattices built from FIELD_MAP cards (not RFGap / SOLENOID
# lumped elements) still populate those charts.  Raw electric / magnetic
# field data is stored in ``el.field_data.channels``; the physical
# amplitude is reached by multiplying by ``el.ke`` (or ``el.kb``) and
# dividing by ``ch.norm_factor`` — the same rule the tracker uses inside
# ``FieldMap._scale``.
# ---------------------------------------------------------------------------
def _fieldmap_onaxis_fz(channel) -> np.ndarray | None:
    """Return the on-axis (x=y=r=0) Fz samples as a 1-D numpy array for a
    field-map channel of any geometry, or None if unavailable."""
    if channel is None or channel.Fz is None:
        return None
    fz = np.asarray(channel.Fz)
    g = int(getattr(channel, "geometry", 0) or 0)
    if g == 1:
        return fz.reshape(-1)
    if g in (4, 5):
        # 2-D cyl (r, z) — on-axis is the r = 0 slice, index 0 along the r
        # axis.  Grid shape may be (n_r, n_z) or (n_z, n_r) depending on
        # how the reader laid it out; take whichever slicing gives the
        # same length as the z-axis.
        z = channel.z
        if z is None:
            return None
        if fz.ndim == 2:
            if fz.shape[0] == len(z):
                return fz[:, 0].reshape(-1)     # layout (n_z, n_r)
            return fz[0, :].reshape(-1)          # layout (n_r, n_z)
        return fz.reshape(-1)
    if g == 7:
        # 3-D Cart (x, y, z) — on-axis is the x=0, y=0 pillar.  Find the
        # mid-index along each transverse axis and slice.
        x = channel.x; y = channel.y
        if x is None or y is None:
            return fz.reshape(-1)
        ix = int(np.argmin(np.abs(x)))
        iy = int(np.argmin(np.abs(y)))
        if fz.ndim == 3:
            # Shape can be (n_x, n_y, n_z) or (n_z, n_y, n_x) — pick the
            # axis with length == len(z).
            z = channel.z
            if z is not None:
                nz = len(z)
                if fz.shape[2] == nz:
                    return fz[ix, iy, :].reshape(-1)
                if fz.shape[0] == nz:
                    return fz[:, iy, ix].reshape(-1)
            return fz[ix, iy, :].reshape(-1)
        return fz.reshape(-1)
    return None


def _fieldmap_efield_channel(el):
    """Return the first electric (non-quad-gradient) channel of a field map
    element, or None if it carries no accelerating E-field."""
    fd = getattr(el, "field_data", None)
    if fd is None:
        return None
    for ch_enum, ch in fd.channels.items():
        if not ch_enum.is_electric:
            continue
        if int(getattr(ch, "geometry", 0) or 0) == 9:
            continue          # quad gradient has no axial E
        return ch
    return None


def _fieldmap_bfield_channel(el):
    """Return the first magnetic channel of a field map element (used for
    solenoid peak-B plots).  None if the element has no B channel."""
    fd = getattr(el, "field_data", None)
    if fd is None:
        return None
    for ch_enum, ch in fd.channels.items():
        if ch_enum.is_electric:
            continue
        if int(getattr(ch, "geometry", 0) or 0) == 9:
            continue
        return ch
    return None


def _SuperposedFieldMap():
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    return SuperposedFieldMap


def _RfqCell():
    """Lazy import (keeps the module import light)."""
    from linac_gen.elements.rfq_cell import RfqCell
    return RfqCell


def _is_cluster(el) -> bool:
    return isinstance(el, _SuperposedFieldMap())


def _field_map_entries(lattice):
    """Every field map of *lattice* as ``(element index, map, cluster)``.

    A plain map has cluster ``None``.  A SUPERPOSE_MAP cluster (a curved one
    too) gives one entry per map, unpowered correctors included.
    """
    from linac_gen.elements.field_map import FieldMap
    from linac_gen.elements.field_map_3d import FieldMap3D
    for i, el in enumerate(lattice.elements if lattice is not None else ()):
        if _is_cluster(el):
            for _z0, child in el.children:
                if isinstance(child, (FieldMap, FieldMap3D)):
                    yield i, child, el
        elif isinstance(el, (FieldMap, FieldMap3D)):
            yield i, el, None


def _channel_run_factor(el, ch) -> float | None:
    """What a run multiplies this channel's file values by: Kb or Ke with the
    global scale, the amplitude error and the map's norm (``_scale_factor`` /
    ``_scale``).  A cluster-level ERROR_CAV amplitude is not included."""
    fd = getattr(el, "field_data", None)
    fn = getattr(el, "_scale_factor", None) or getattr(el, "_scale", None)
    if fd is None or not fd.channels or fn is None:
        return None
    for ch_enum, c in fd.channels.items():
        if c is ch:
            return float(fn(ch_enum, c))
    return None


def _field_map_strengths(el) -> str:
    """The deck's strengths of a map, for a label: ``Kb 0.2839``."""
    fd = getattr(el, "field_data", None)
    channels = list(fd.channels) if fd is not None and fd.channels else []
    parts = []
    if any(not c.is_electric for c in channels):
        parts.append(f"Kb {float(getattr(el, 'kb', 0.0)):.4g}")
    if any(c.is_electric for c in channels):
        parts.append(f"Ke {float(getattr(el, 'ke', 0.0)):.4g}")
    return ", ".join(parts)


def _cluster_map_label(i: int, cluster, child) -> str:
    """``[1] SUPERP_001 › FMAP_002  (FieldMap3D) — corrector_h · Kb 0``.

    It names the file: a static-B channel alone cannot tell a solenoid from a
    corrector or a dipole.
    """
    name = getattr(child, "label", None) or child.name
    src = getattr(child, "field_file", None)
    what = Path(str(src)).name if src else "no source file"
    strengths = _field_map_strengths(child)
    return (f"[{i}] {cluster.name} › {name}  ({type(child).__name__}) — {what}"
            + (f" · {strengths}" if strengths else ""))


def _clipped_trapz(z_mm, g, lo, hi) -> float:
    """Trapezoid of samples ``g`` at ``z_mm`` restricted to [lo, hi] mm
    (end points interpolated when the samples reach past them), in ·m."""
    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    z = np.asarray(z_mm, dtype=float); g = np.asarray(g, dtype=float)
    a, b = max(lo, z[0]), min(hi, z[-1])
    if b <= a:
        return 0.0
    inside = (z > a) & (z < b)
    zz = np.concatenate(([a], z[inside], [b]))
    gg = np.concatenate(([np.interp(a, z, g)], g[inside], [np.interp(b, z, g)]))
    return float(_trap(gg, x=zz * 1e-3))


def _group_rf_phases(state, el, results_fn=None) -> list[float] | None:
    """The RF phase (deg) of each map of a SUPERPOSE_MAP cluster at the instant the
    reference enters the cluster, as the run shown sets it: each card's phase counts
    from its own map's start, or is a synchronous one, so the cards' do not compare.
    None without a run, and for anything but a cluster with several RF maps."""
    from linac_gen.elements.field_map import has_rf_channel
    maps = list(getattr(el, "children", None) or ())
    if getattr(el, "is_curved", False) \
            or sum(has_rf_channel(c.field_data.channels) for _z0, c in maps) < 2:
        return None
    ref = _reference_into(state, el, results_fn)
    if ref is None:
        return None
    walk = copy.copy(el)                       # the maps' state is the run's: leave it
    walk.children = [(z0, copy.copy(c)) for z0, c in maps]
    walk.reset_run_state()
    walk.advance_ref(ref.copy())
    return [math.degrees(walk._child_phase_rad(c, ref, ref.phi_s)) for _z0, c in walk.children]


def _count_from_one_start(el, parts) -> bool:
    """Whether the card phases of a cluster's RF maps can be compared: all on the line's
    plain clock, or all of one kind for maps that start together."""
    from linac_gen.elements.field_map import P_CLOCK
    flags = {getattr(c, "p_flag", P_CLOCK) for c, _z0, _z, _f in parts}
    return ((flags == {P_CLOCK} and not getattr(el, "clock_at_start", False))
            or (len(flags) == 1 and len({z0 for _c, z0, _z, _f in parts}) == 1))


def _cluster_metric(el, kind: str, phases=None) -> float | None:
    """Lattice-parameter value of a SUPERPOSE_MAP cluster.

    The cluster's field is the SUM of its children, evaluated over the
    span the container tracks ([0, length]; a child placed at negative z0
    only counts from the entrance on).  Solenoid metrics (``"bpeak"``,
    ``"int_b2"``) use the static-magnetic children, cavity metrics
    (``"eacc"``, ``"vgap"``) the electric ones — a mixed cluster appears
    on both kinds of chart.  RF children are added as phasors
    (``ke·E_z·e^{iθ}``), so cavities in and out of phase add or cancel as the
    fields do: with ``phases``, one per child (:func:`_group_rf_phases`), or
    with their cards' where these compare, None where they do not (cavities
    that start apart, before a run).  Children with zero amplitude (the unpowered
    PIP-II correctors on every solenoid) add nothing; when ONE child
    contributes and it lies inside the span, the standalone function is
    used on it, so the value equals that map's own exactly.

    ∫B²·dz is split as Σ ∫B_i² (each map on its own samples) + 2 Σ ∫B_iB_j
    (on the union grid), so it changes smoothly when a corrector is
    powered from zero instead of jumping by the regridding error."""
    if getattr(el, "is_curved", False):
        # a bend given as field maps (SUPERPOSE_MAP_OUT): neither a solenoid
        # nor a cavity, and its maps' z axis is not the beam's path
        return None
    electric = kind in ("eacc", "vgap")
    single = {"bpeak": _fieldmap_bpeak_T, "int_b2": _fieldmap_int_b2,
              "eacc": _fieldmap_eacc_MV_per_m, "vgap": _fieldmap_vgap_MV}[kind]
    span = float(getattr(el, "length", 0.0))
    parts = []
    for i, (z0, child) in enumerate(el.children):
        e_ch = _fieldmap_efield_channel(child)
        if electric:
            ch = e_ch
        else:
            ch = None if e_ch is not None else _fieldmap_bfield_channel(child)
        fz = _fieldmap_onaxis_fz(ch)
        if fz is None or fz.size < 2:
            continue
        k = (float(getattr(child, "ke" if electric else "kb", 1.0))
             * float(getattr(child, "scale", 1.0))
             / float(getattr(ch, "norm_factor", 1.0) or 1.0))
        if k == 0.0:
            continue
        L = float(getattr(child, "length", 0.0))
        if L <= 0:
            continue
        # same geometry as the standalone functions: samples span the
        # child's card length
        z = float(z0) + np.linspace(0.0, L, fz.size)
        f = k * np.asarray(fz, dtype=float)
        if electric:
            f = f * np.exp(1j * np.deg2rad(float(getattr(child, "phase", 0.0))
                                           if phases is None else phases[i]))
        parts.append((child, float(z0), z, f))
    if not parts or span <= 0:
        return None
    if (len(parts) == 1 and abs(parts[0][1]) < 1e-12
            and parts[0][0].length <= span + 1e-9):
        return single(parts[0][0])
    if electric and phases is None and len(parts) > 1 and not _count_from_one_start(el, parts):
        return None
    grid = np.unique(np.concatenate([z for _c, _z0, z, _f in parts]
                                    + [np.array([0.0, span])]))
    grid = grid[(grid >= 0.0) & (grid <= span)]
    on_grid = [np.interp(grid, z, f.real, left=0.0, right=0.0)
               + (1j * np.interp(grid, z, f.imag, left=0.0, right=0.0)
                  if np.iscomplexobj(f) else 0.0)
               for _c, _z0, z, f in parts]
    total = np.sum(on_grid, axis=0)
    if kind in ("bpeak", "eacc"):
        return float(np.max(np.abs(total)))
    if kind == "vgap":
        return _clipped_trapz(grid, np.abs(total), 0.0, span)       # MV
    val = sum(_clipped_trapz(z, f * f, 0.0, span) for _c, _z0, z, f in parts)
    for i in range(len(on_grid)):
        for j in range(i + 1, len(on_grid)):
            val += 2.0 * _clipped_trapz(grid, on_grid[i] * on_grid[j],
                                        0.0, span)
    return float(val)                                                # T²·m


def _fieldmap_eacc_MV_per_m(el, phases=None) -> float | None:
    """Peak axial accelerating gradient E_acc = |ke| · max|E_z_axis| /
    |norm_factor|, in MV/m.  Returns None if no E-channel present.

    The absolute values matter: TraceWin uses negative ``ke`` (and
    occasionally negative ``norm_factor``) to encode a cavity polarity
    flip — the physical *amplitude* is always positive, and the user
    expects the plotted bar to reflect that amplitude.  ``phases``: of a
    cluster's maps, see :func:`_cluster_metric`.
    """
    if _is_cluster(el):
        return _cluster_metric(el, "eacc", phases)
    ch = _fieldmap_efield_channel(el)
    fz = _fieldmap_onaxis_fz(ch)
    if fz is None or fz.size == 0:
        return None
    ke = float(getattr(el, "ke", 1.0))
    scale_global = float(getattr(el, "scale", 1.0))
    norm = float(getattr(ch, "norm_factor", 1.0) or 1.0)
    return abs(ke * scale_global / norm) * float(np.max(np.abs(fz)))


def _fieldmap_vgap_MV(el, phases=None) -> float | None:
    """Integrated (peak) voltage V_0 = |ke| · ∫|E_z_axis|·dz / |norm_factor|,
    in MV.  Uses the on-axis E_z samples and trapezoidal integration
    across the element length.  See :func:`_fieldmap_eacc_MV_per_m`
    for why the scaling factors are taken in absolute value.
    """
    if _is_cluster(el):
        return _cluster_metric(el, "vgap", phases)
    ch = _fieldmap_efield_channel(el)
    fz = _fieldmap_onaxis_fz(ch)
    if fz is None or fz.size < 2:
        return None
    ke = float(getattr(el, "ke", 1.0))
    scale_global = float(getattr(el, "scale", 1.0))
    norm = float(getattr(ch, "norm_factor", 1.0) or 1.0)
    L_m = float(getattr(el, "length", 0.0)) * 1e-3       # mm → m
    if L_m <= 0:
        return None
    dz = L_m / (fz.size - 1)
    # NumPy 2.0 dropped ``trapz`` in favour of ``trapezoid``; fall back so
    # this works on both.
    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    integ = float(_trap(np.abs(fz), dx=dz))              # (MV/m)·m = MV
    return abs(ke * scale_global / norm) * integ


def _fieldmap_bpeak_T(el) -> float | None:
    """Peak axial |B_z| for a magnetic-only field map, = |kb| · max|B_z| /
    |norm_factor| in tesla.  Returns None if the element has an E channel
    (RF cavity) — those belong on the E_acc chart, not this one.  See
    :func:`_fieldmap_eacc_MV_per_m` for the rationale on absolute values.
    """
    if _is_cluster(el):
        return _cluster_metric(el, "bpeak")
    if _fieldmap_efield_channel(el) is not None:
        return None
    ch = _fieldmap_bfield_channel(el)
    fz = _fieldmap_onaxis_fz(ch)
    if fz is None or fz.size == 0:
        return None
    kb = float(getattr(el, "kb", 1.0))
    scale_global = float(getattr(el, "scale", 1.0))
    norm = float(getattr(ch, "norm_factor", 1.0) or 1.0)
    return abs(kb * scale_global / norm) * float(np.max(np.abs(fz)))


def _fieldmap_int_b2(el) -> float | None:
    """Solenoid focusing strength ∫B_z²·dz [T²·m] from the on-axis field map.

    The longitudinal integral of B_z² sets a solenoid's transverse focusing
    (the thin-lens kick ∝ (∫B·dz/2Bρ)² for a hard edge, ∝ ∫B²dz for the
    distributed field), so it's the field-map-shape-aware measure of strength.
    Returns None for RF cavities (those have an E channel) and for maps with no
    magnetic channel.  Scaling (kb·scale/norm) matches ``_fieldmap_bpeak_T``.
    """
    if _is_cluster(el):
        return _cluster_metric(el, "int_b2")
    if _fieldmap_efield_channel(el) is not None:
        return None
    ch = _fieldmap_bfield_channel(el)
    fz = _fieldmap_onaxis_fz(ch)
    if fz is None or fz.size < 2:
        return None
    kb = float(getattr(el, "kb", 1.0))
    scale_global = float(getattr(el, "scale", 1.0))
    norm = float(getattr(ch, "norm_factor", 1.0) or 1.0)
    L_m = float(getattr(el, "length", 0.0)) * 1e-3       # mm → m
    if L_m <= 0:
        return None
    dz = L_m / (fz.size - 1)
    bz = abs(kb * scale_global / norm) * np.abs(np.asarray(fz, dtype=float))  # |B_z(z)| [T]
    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(_trap(bz * bz, dx=dz))                  # T²·m


def _solenoid_int_b2(el) -> float | None:
    """∫B_z²·dz [T²·m] for any solenoid element.

    A lumped ``Solenoid`` is hard-edge uniform (B₀ over its length), so
    ∫B²·dz = B₀²·L; field-map solenoids integrate the on-axis B_z(z)² profile
    via :func:`_fieldmap_int_b2`.  Returns None for non-solenoid elements
    (RF cavities, quads, …) so the popup plots only solenoids.
    """
    from linac_gen.elements.solenoid import Solenoid
    if isinstance(el, Solenoid):
        b0 = abs(float(getattr(el, "field", 0.0)))
        L_m = float(getattr(el, "length", 0.0)) * 1e-3
        return b0 * b0 * L_m if L_m > 0 else None
    return _fieldmap_int_b2(el)


def _ncells_v0_MV(el) -> float | None:
    """Total effective cavity voltage V₀ = Σ|EoT·Lc| per gap [MV] for NCELLS,
    including any ERROR_CAV amplitude factor (mirrors how the RFGap chart
    shows the errored ``voltage``).  βg≤0 cavities have no gap list until a
    run resolves their geometry — None until then (skipped by the plots)."""
    gaps = getattr(el, "_gaps", None)
    if not gaps:
        return None
    fac = 1.0 + float(getattr(el, "voltage_rel", 0.0) or 0.0)
    return float(sum(abs(g.voltage_mv) for g in gaps)) * abs(fac)


def _ncells_phase_deg(el) -> float | None:
    """Per-cavity RF phase for the φ_s chart (wrapped to [−180°, 180°)).

    * SET_SYNC_PHASE / P=0 / P=2 : θs (+ any ERROR_CAV phase offset) IS the
      synchronous/relative phase — plot it directly.
    * P=1 (absolute)             : θs is the raw RF-clock setting (a
      meaningless ramp on a φ_s chart, e.g. 62/242/422/… on fnalscl) — plot
      the RUN-RESOLVED phase the beam actually saw at gap 1,
      wrap(φ_clock(gap 1) − θs − offset), which the element snapshots during
      tracking (θs in the cavity's degrees).  None before any run so the raw ramp
      is never shown.
    """
    theta = float(getattr(el, "theta_s_deg", 0.0))
    off = float(getattr(el, "phase_offset", 0.0) or 0.0)
    if getattr(el, "sync_phase", False) or getattr(el, "p_flag", 0) != 1:
        return ((theta + off + 180.0) % 360.0) - 180.0
    gap1 = float(getattr(el, "_phi_s_at_gap1", 0.0) or 0.0)
    if gap1 == 0.0 and getattr(el, "_step_idx", 0) == 0:
        return None                          # P=1 with no run yet
    seen = getattr(el, "_theta_at_run", None)
    return ((gap1 - (theta + off if seen is None else seen) + 180.0) % 360.0) - 180.0


def _rf_phase_value(el) -> float | None:
    """Dispatch for the synchronous-phase chart: NCELLS via
    :func:`_ncells_phase_deg`, everything else via its flat ``phase``."""
    from linac_gen.elements.ncells import NCells
    from linac_gen.elements.rfq_cell import RfqCell
    if isinstance(el, NCells):
        return _ncells_phase_deg(el)
    if isinstance(el, RfqCell):
        return float(el.phi_s_deg)
    v = getattr(el, "phase", None)
    return float(v) if v is not None else None


def _sync_phase_deg(state, results_fn=None):
    """value_fn factory of the synchronous-phase chart: :func:`_rf_phase_value`, but for
    an RF field map without SET_SYNC_PHASE and a GAP with P = 1, whose own phase is not
    the synchronous one, the phase the cavity worked at in the run shown (None without
    a run)."""
    from linac_gen.elements.field_map import P_SYNC, FieldMap, synchronous_phase_deg
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.elements.rf_gap import RFGap

    def needs_run(el):
        if isinstance(el, RFGap):
            return el.p_flag == 1
        return (isinstance(el, (FieldMap, FieldMap3D)) and el.p_flag != P_SYNC
                and any(ch.is_electric and not ch.is_static for ch in el.field_data.channels))

    def fn(el):
        if not needs_run(el):
            return _rf_phase_value(el)
        ref = _reference_into(state, el, results_fn)
        if ref is None:
            return None
        if isinstance(el, RFGap):
            return (el._operating_phase(ref) + 180.0) % 360.0 - 180.0
        return synchronous_phase_deg(el, ref)
    fn.needs_run = needs_run
    return fn


def _rfq_min_aperture(el) -> float | None:
    """Smallest vane-tip distance of an RFQ cell from its card (mm)."""
    from linac_gen.analysis.rfq_design import min_aperture
    return min_aperture(el)


def _rfq_loss_series(state):
    """Thumbnail of the RFQ tile "losses": macroparticles lost per RFQ cell
    (cell s in m), or None without a run on this lattice."""
    def fn(results):
        if results is None or state is None or state.lattice is None:
            return None
        from linac_gen.analysis import rfq_design as rd
        chain = rd.find_rfq(state.lattice)
        if chain is None:
            return None
        lo = rd.cell_losses(results, chain)
        if lo is None or not lo["count"].any():
            return None
        return 0.5e-3 * (chain.s0 + chain.s1), lo["count"].astype(float)
    return fn


class _LatticeParamPopup(_PopupPlot):
    """Per-element lattice parameter plot: stems at each element's s_mid.

    Used for quad gradient, gradient-integral, RF voltage, synch phase,
    Eacc — any attribute that decorates a subset of the lattice elements.
    Gracefully shows a "no data" label when no element of the requested
    type is present in the lattice.
    """

    def __init__(self, parent, state: AppState,
                 title: str,
                 element_types: tuple[type, ...],
                 attr: str,
                 ylabel: str, yunits: str,
                 color: str = theme.ACCENT,
                 transform=None,
                 type_name: str = "matching",
                 value_fn=None):
        super().__init__(parent, title, size=(1000, 480))
        self._state = state
        self._types = element_types
        self._attr  = attr
        self._transform = transform
        self._type_name = type_name
        self._color = color
        # ``value_fn(element) -> float | None`` takes precedence over
        # ``getattr(element, attr)`` when provided.  Used for FieldMap /
        # FieldMap3D popups where the relevant scalar (peak E_z, peak B_z,
        # V_gap = ∫E_z·dz) has to be computed from the field-map grid,
        # not read off a flat Python attribute.
        self._value_fn = value_fn
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._plot = _mk_plot(ylabel, yunits)
        v.addWidget(self._plot, stretch=1)
        # Overlay a large centred "no data" label when the lattice has no
        # matching elements — hidden once data shows up.
        self._empty_lbl = QLabel("", self._plot.getViewBox().scene().views()[0])
        self._empty_lbl.setStyleSheet(
            f"color:{theme.TEXT_3}; font-size:14px; letter-spacing:1px;"
            f"background:transparent; padding:24px;"
        )
        self._empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_lbl.hide()
        self.attach_lattice_strip(self._plot)

    def refresh(self, results):
        # Data comes from the **lattice**, not the recorded results — the
        # values are element attributes set at load time.  We still refresh
        # when results change because lattice may have been loaded after.
        lat = getattr(self._state, "lattice", None)
        self._plot.clear()
        if lat is None:
            self._show_empty(f"No lattice loaded")
            return
        s_mids, values, lengths, names = [], [], [], []
        s_cursor = 0.0
        for el in lat.elements:
            L = float(getattr(el, "length", 0.0) or 0.0)
            if isinstance(el, self._types):
                if self._value_fn is not None:
                    try:
                        val = self._value_fn(el)
                    except Exception:
                        val = None
                else:
                    val = getattr(el, self._attr, None)
                if val is not None:
                    if self._transform is not None:
                        val = self._transform(el, val)
                    s_mids.append(s_cursor + 0.5 * L)
                    values.append(float(val))
                    lengths.append(max(L, 10.0))  # min bar width so thin lenses show
                    names.append(getattr(el, "name", ""))
            s_cursor += L
        if not s_mids:
            needs_run = getattr(self._value_fn, "needs_run", lambda _el: False)
            self._show_empty("Run the lattice to see the phase its cavities work at"
                             if any(needs_run(el) for el in lat.elements if isinstance(el, self._types))
                             else f"No {self._type_name} elements in the current lattice")
            return
        self._empty_lbl.hide()
        # Bar chart with element-length-sized bars
        import pyqtgraph as pg
        r, g, b = _hex_to_rgb(self._color)
        bar = pg.BarGraphItem(
            x=s_mids, height=values, width=lengths,
            brush=pg.mkBrush(r, g, b, 160),
            pen=pg.mkPen(self._color, width=1.2),
        )
        self._plot.addItem(bar)
        # Marker on top for readability
        sc = pg.ScatterPlotItem(
            x=s_mids, y=values,
            pen=pg.mkPen(self._color, width=1.2),
            brush=pg.mkBrush(r, g, b, 230),
            size=8, symbol="o",
        )
        self._plot.addItem(sc)

    def _show_empty(self, msg: str) -> None:
        self._empty_lbl.setText(msg)
        self._empty_lbl.adjustSize()
        # Centre over the plot widget
        geom = self._plot.geometry()
        self._empty_lbl.setGeometry(
            geom.x(), geom.y() + geom.height() // 2 - 30,
            geom.width(), 60,
        )
        self._empty_lbl.show()
        self._empty_lbl.raise_()


def _hex_to_rgb(color: str):
    c = color.lstrip("#")
    return int(c[:2], 16), int(c[2:4], 16), int(c[4:6], 16)


# ---------------------------------------------------------------------------
class _TwissPopup(_PopupPlot):
    def __init__(self, parent):
        super().__init__(parent, "Twiss  —  α · β", size=(1000, 620))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # Mode toggle row
        from PyQt6.QtWidgets import QHBoxLayout
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        ctrl.addWidget(QLabel("Display:"))
        self._mode_combo = _mk_mode_combo(lambda _i: self._redraw())
        ctrl.addWidget(self._mode_combo); ctrl.addStretch(1)
        v.addLayout(ctrl)
        self._last_results = None

        self._pa_x = _mk_plot("α_x")
        self._pb_x = _mk_plot("β_x", "mm/mrad")
        self._pa_y = _mk_plot("α_y")
        self._pb_y = _mk_plot("β_y", "mm/mrad")
        for p in (self._pb_x, self._pa_y, self._pb_y):
            p.setXLink(self._pa_x)
        self._cax = self._pa_x.plot(pen=curve_pen(theme.ACCENT))
        self._cbx = self._pb_x.plot(pen=curve_pen(theme.ACCENT))
        self._cay = self._pa_y.plot(pen=curve_pen("#a3e635"))
        self._cby = self._pb_y.plot(pen=curve_pen("#a3e635"))
        for p in (self._pa_x, self._pb_x, self._pa_y, self._pb_y):
            v.addWidget(p, stretch=1)
        self.attach_lattice_strip(self._pa_x)

    def refresh(self, results):
        self._last_results = results
        self._redraw()

    def _redraw(self):
        results = self._last_results
        if results is None:
            for c in (self._cax, self._cbx, self._cay, self._cby): c.setData([], [])
            return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        def arr(a): return np.asarray(getattr(results, a, []), dtype=float)
        def pair(c, v):
            if s.size and v.size == s.size: c.setData(s, v)
        if self._mode_combo.currentIndex() == 1:
            # Compute α_β, β_β from the betatron 2×2 sub-blocks via
            # _twiss_from_block — same routine the dispersed code uses
            # internally on the raw Σ.
            S = _sigma_stack(results)
            if S is not None and S.size and S.shape[0] == s.size:
                sxx, sxxp, sxpxp, syy, syyp, sypyp = _betatron_sigma_blocks(S)
                ax, bx, _, _ = _twiss_from_block(sxx, sxxp, sxpxp)
                ay, by, _, _ = _twiss_from_block(syy, syyp, sypyp)
                pair(self._cax, ax); pair(self._cbx, bx)
                pair(self._cay, ay); pair(self._cby, by)
                return
            # No Σ recorded → silent fallback to raw
        pair(self._cax, arr("alpha_x")); pair(self._cbx, arr("beta_x"))
        pair(self._cay, arr("alpha_y")); pair(self._cby, arr("beta_y"))


class _StructWorker(_QThread := __import__("PyQt6.QtCore", fromlist=["QThread"]).QThread):
    """Background thread that computes the (cache-miss) structure σ₀
    curves so the GUI thread doesn't freeze on a 30 s lattice walk.

    Emits ``finished_signal(key_tuple, curves_dict, sigma0_dict)`` on
    success and ``failed_signal(key_tuple, msg)`` on failure.  The
    caller passes a ``key_tuple`` it can use to ignore stale results
    (e.g. user changed period mid-flight).
    """
    from PyQt6.QtCore import pyqtSignal as _Signal
    finished_signal = _Signal(object, object, object)
    failed_signal   = _Signal(object, str)

    def __init__(self, lattice, ref, period, key, fallback_seed=None,
                 matrix_cache=None):
        super().__init__()
        # numpy/BLAS on the 544 KB default macOS QThread stack → SIGBUS
        # (house pattern — see workers._MatchWorker).
        self.setStackSize(16 * 1024 * 1024)
        self._lattice = lattice
        self._ref = ref
        self._period = period
        self._key = key
        self._fallback_seed = fallback_seed
        # Opt-in per-element transfer-matrix cache (see
        # linac_gen.tracking.matrix_tracking.get_element_matrix).  Lives
        # on the popup and is replaced when lattice or beam_config
        # changes.  Threading-safe because each worker owns its own
        # reference to the dict, and we only read+write entries that
        # have a fingerprint matching the current ref state — no
        # cross-thread mutation of the same entry.
        self._matrix_cache = matrix_cache
        # Cooperative stop — popup close / app teardown sets this; the
        # three core walks poll it per element / per cell.
        import threading
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def _stopping(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def run(self):
        from linac_gen.core.cancelled import OperationCancelled
        # All three walks below mutate the shared elements: hold the walk
        # lock across the whole run, not just the first walk.
        if not _acquire_walk_lock(self._stopping):
            return
        try:
            from linac_gen.analysis.phase_advance import (
                structure_phase_advance, structure_phase_advance_along_s,
                coupled_phase_advance_along_s,
            )
            cache = self._matrix_cache
            sigma0 = structure_phase_advance(
                self._lattice, self._ref, self._period, cache=cache,
                should_stop=self._stopping,
            )
            # Per-plane fallback: any plane whose periodic Twiss came
            # back None (because the period was unstable or coupled in
            # that pair) falls back to the user-supplied beam_config
            # initial Twiss so the user always gets a curve.
            seed_for_curves = dict(sigma0)
            used_planes: list[str] = []
            if self._fallback_seed is not None:
                for plane in ("x", "y", "z"):
                    if seed_for_curves.get(f"alpha_{plane}") is None:
                        seed_for_curves[f"alpha_{plane}"] = (
                            self._fallback_seed.get(f"alpha_{plane}")
                        )
                        seed_for_curves[f"beta_{plane}"] = (
                            self._fallback_seed.get(f"beta_{plane}")
                        )
                        used_planes.append(plane)
            curves = structure_phase_advance_along_s(
                self._lattice, self._ref, self._period, seed=seed_for_curves,
                cache=cache, should_stop=self._stopping,
            )
            curves["fallback_planes"] = used_planes
            curves["used_fallback_seed"] = bool(used_planes)
            # Coupled along-s for the eigenmode μ_I, μ_II curves —
            # only meaningful when the period is xy-coupled
            # (solenoid + HWR cavity).
            if sigma0.get("coupled_xy"):
                try:
                    coupled = coupled_phase_advance_along_s(
                        self._lattice, self._ref, self._period,
                        cache=cache, should_stop=self._stopping,
                    )
                    curves["coupled_along_s"] = coupled
                except OperationCancelled:
                    raise   # never swallow a cancel into a ⅔ result
                except Exception:                              # noqa: BLE001
                    pass
            self.finished_signal.emit(self._key, curves, sigma0)
        except OperationCancelled:
            # Cancelled — emit NOTHING: a partial result delivered via
            # finished_signal would be cached as valid σ₀ data.
            return
        except Exception as exc:                              # noqa: BLE001
            self.failed_signal.emit(self._key, str(exc))
        finally:
            _WALK_LOCK.release()


#: Every background lattice walk holds workers.WALK_LOCK -- see there.  The
#: GUI thread never takes it.
from linac_gen_gui.interphase.workers import (   # noqa: E402
    WALK_LOCK as _WALK_LOCK, acquire_walk_lock as _acquire_walk_lock,
)

#: Memo of the coupled per-cell walks, shared by the tune-depression and
#: phase-advance popups.  key = the popups' _struct_cache_key(lattice, period,
#: ref) -- exactly the dependency set of coupled_phase_advance_per_cell;
#: value = (cpc, bpc, results_obj, generation).  bpc is valid only while
#: results_obj IS the current results: never key on id(results), CPython
#: reuses the address as soon as AppState.set_results drops the old object.
_COUPLED_PER_CELL: dict = {}
#: key -> running _CoupledWalkWorker, so a second popup on the same key joins
#: the first worker instead of starting a duplicate walk.
_COUPLED_PENDING: dict = {}
#: key -> message of a walk that failed on this input set, reported through
#: the popups' existing failure text once instead of re-spawning the walk on
#: every refresh.
_COUPLED_FAILED: dict = {}
#: Generation of the memo, bumped by every invalidation.  A worker records
#: the generation it started under and its result is discarded if the memo
#: was invalidated meanwhile: an in-place lattice edit re-emits
#: lattice_changed with the SAME object, so the key alone cannot tell a
#: pre-edit walk from a post-edit one.
_COUPLED_GEN = [0]


def _coupled_stop_pending() -> None:
    for w in list(_COUPLED_PENDING.values()):
        w.request_stop()
    _COUPLED_PENDING.clear()


def _coupled_invalidate_all() -> None:
    """Lattice or beam changed: nothing memoised survives, and a walk in
    flight is stopped and its result discarded."""
    _COUPLED_GEN[0] += 1
    _COUPLED_PER_CELL.clear()
    _COUPLED_FAILED.clear()
    _coupled_stop_pending()


def _coupled_drop_results(results) -> None:
    """A new results object: cpc (results-independent) stays, bpc computed
    for other results goes, and a walk in flight -- possibly computing bpc
    for the old results -- is stopped and its result discarded."""
    _COUPLED_GEN[0] += 1
    gen = _COUPLED_GEN[0]
    for key, (cpc, bpc, res_obj, _g) in list(_COUPLED_PER_CELL.items()):
        keep = bpc is not None and res_obj is results
        _COUPLED_PER_CELL[key] = (cpc, bpc if keep else None,
                                  res_obj if keep else None, gen)
    _COUPLED_FAILED.clear()
    _coupled_stop_pending()


def _coupled_store(key, cpc, bpc, results, gen) -> bool:
    """Memoise a finished walk unless the memo was invalidated since the
    worker started, keeping a still-valid bpc when this walk computed only
    cpc.  Called on the worker thread before its signal is emitted, so a
    popup refreshing between the worker finishing and the slot running finds
    the result instead of starting a duplicate.  A get-then-set is not
    atomic as a unit; the generation check is what lets a concurrent
    invalidation win."""
    if gen != _COUPLED_GEN[0]:
        return False
    prev = _COUPLED_PER_CELL.get(key)
    if bpc is None and prev is not None and prev[1] is not None and prev[3] == gen:
        bpc, results = prev[1], prev[2]
    if gen != _COUPLED_GEN[0]:
        return False
    _COUPLED_PER_CELL[key] = (cpc, bpc, results, gen)
    return True


def _coupled_lookup(key, results):
    """``(cpc, bpc)`` for this popup's needs, or None; raises RuntimeError
    carrying the memoised message for a walk that failed on this input set
    (the popups' existing except paths turn it into their failure text)."""
    if key in _COUPLED_FAILED:
        raise RuntimeError(_COUPLED_FAILED[key])
    entry = _COUPLED_PER_CELL.get(key)
    if entry is None:
        return None
    cpc, bpc, res_obj, _gen = entry
    if results is None:
        return cpc, None
    if bpc is not None and res_obj is results:
        return cpc, bpc
    return None


def _coupled_deregister(key, worker) -> None:
    if _COUPLED_PENDING.get(key) is worker:
        _COUPLED_PENDING.pop(key, None)


class _CoupledWalkWorker(
        __import__("PyQt6.QtCore", fromlist=["QThread"]).QThread):
    """Background ``coupled_phase_advance_per_cell`` (+ the depressed
    ``..._via_M`` walk when results are given), same arguments the popups
    used to pass on the GUI thread -- no ``cache=``: the matrix cache's ref
    fingerprint is rounded, so a hit could hand back a matrix computed at a
    fuzz-different reference, and the legacy depressed replay would write
    matrices computed under a possibly stale sync-phase offset into a cache
    shared with _StructWorker.  Holds WALK_LOCK while walking; stores each
    finished walk itself (generation-checked) before signalling; emits
    nothing on cancel."""
    from PyQt6.QtCore import pyqtSignal as _Signal
    finished_signal = _Signal(object, int)          # key, generation
    failed_signal = _Signal(object, str, int)       # key, message, generation

    def __init__(self, lattice, ref, period, key, results, cpc=None, gen=0):
        super().__init__()
        # numpy/BLAS on the 544 KB default macOS QThread stack → SIGBUS
        # (house pattern — see workers._MatchWorker).
        self.setStackSize(16 * 1024 * 1024)
        self._args = (lattice, ref, period, results, cpc)
        self._key = key
        self._gen = gen
        self._waiters: set = set()
        self._stop_event = threading.Event()
        # True from the moment before its one signal goes out (the result
        # or the failure is in the memo by then).  The thread lives a
        # little longer; a popup that connected now would wait for a
        # signal that is gone (_CoupledWalkMixin._coupled_can_join).
        self._announced = False

    def request_stop(self) -> None:
        self._stop_event.set()

    def _stopping(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def run(self):
        from linac_gen.core.cancelled import OperationCancelled
        if not _acquire_walk_lock(self._stopping):
            return
        try:
            from linac_gen.analysis.phase_advance import (
                coupled_phase_advance_per_cell,
                coupled_beam_phase_advance_per_cell_via_M,
            )
            lattice, ref, period, results, cpc = self._args
            if cpc is None:
                cpc = coupled_phase_advance_per_cell(
                    lattice, ref, period, should_stop=self._stopping)
                # cpc stands on its own even if the depressed walk fails
                _coupled_store(self._key, cpc, None, None, self._gen)
            if results is not None:
                bpc = coupled_beam_phase_advance_per_cell_via_M(
                    lattice, ref, period, results, should_stop=self._stopping)
                _coupled_store(self._key, cpc, bpc, results, self._gen)
            self._announced = True
            self.finished_signal.emit(self._key, self._gen)
        except OperationCancelled:
            return          # a partial walk must never reach the memo
        except Exception as exc:                              # noqa: BLE001
            if self._gen == _COUPLED_GEN[0]:
                _COUPLED_FAILED[self._key] = str(exc)
            self._announced = True
            self.failed_signal.emit(self._key, str(exc), self._gen)
        finally:
            _WALK_LOCK.release()


class _CoupledWalkMixin:
    """Shared by the two σ₀ popups: the coupled per-cell walks off the GUI
    thread, memoised across popups, one live worker per key.

    Attributes are created lazily so neither popup's ``__init__`` changes;
    ``_PopupPlot._live_workers`` / ``_busy`` read them with getattr.
    """

    def _coupled_can_join(self, w, results) -> bool:
        """A registry worker is worth waiting on only if it is alive, not
        stopping, of the current generation, still at work (its one signal
        has not gone out), and computing what we need."""
        if (not w.isRunning() or w._stopping() or w._gen != _COUPLED_GEN[0]
                or w._announced):
            return False
        theirs = w._args[3]
        return results is None or theirs is None or theirs is results

    def _coupled_release_current(self, key) -> None:
        """Moving to another key: stop waiting on the current worker and,
        if nobody else waits on it, stop it and keep it parked until it
        exits (it may hold the walk lock the new worker needs)."""
        w = getattr(self, "_coupled_worker", None)
        if w is None or getattr(w, "_key", None) == key:
            return
        w._waiters.discard(id(self))
        if not w._waiters:
            w.request_stop()
            _coupled_deregister(w._key, w)
            if w.isRunning():
                _park_zombie(w)
        self._coupled_worker = None

    def _get_or_compute_coupled(self, lattice, ref, period, results):
        """``(cpc, bpc)`` from the memo, or ``None`` while a worker computes
        them (its signal re-enters ``refresh_with_state``).  Raises for a
        walk that failed on this input set."""
        key = self._struct_cache_key(lattice, period, ref)
        got = _coupled_lookup(key, results)
        if got is not None:
            self._coupled_pending_key = None
            return got
        self._coupled_release_current(key)
        self._coupled_pending_key = key
        w = _COUPLED_PENDING.get(key)
        if w is not None and self._coupled_can_join(w, results):
            if getattr(self, "_coupled_worker", None) is not w:
                w.finished_signal.connect(self._on_coupled_ready)
                w.failed_signal.connect(self._on_coupled_failed)
                self._coupled_worker = w
            w._waiters.add(id(self))
            if not w._announced:
                return None
            # it announced its result while we were joining: the signal may
            # have gone out before our connection was made, and would then
            # never come.  Its result is in the memo: look again.
        if w is not None and w._announced:
            # The worker is done, though its thread may still be alive: the
            # memo has what it computed (a look into it before the worker
            # finished found nothing).  A walk that failed is raised here as
            # above, and then nothing is pending: no signal will come for it.
            try:
                got = _coupled_lookup(key, results)
            except RuntimeError:
                self._coupled_pending_key = None
                raise
            if got is not None:
                self._coupled_pending_key = None
                return got
            # it computed less than we need (the bare tunes, and we need
            # the depressed ones too): a worker of our own for the rest
            w._waiters.discard(id(self))
            _coupled_deregister(key, w)
        elif w is not None and not w.isRunning():
            _coupled_deregister(key, w)     # finished; its result is memoised or failed
        entry = _COUPLED_PER_CELL.get(key)
        w = _CoupledWalkWorker(lattice, ref.copy(), period, key, results,
                               cpc=(entry[0] if entry is not None else None),
                               gen=_COUPLED_GEN[0])
        w._waiters.add(id(self))
        w.finished_signal.connect(self._on_coupled_ready)
        w.failed_signal.connect(self._on_coupled_failed)
        w.finished.connect(functools.partial(_coupled_deregister, key, w))
        _COUPLED_PENDING[key] = w
        self._coupled_worker = w
        w.start()
        return None

    def _coupled_settle(self, key) -> None:
        """Tail of the ready/failed slots: clear a satisfied pending key and
        re-enter the refresh whenever anything was pending -- the memo now
        answers this key, and a DIFFERENT key that became pending mid-flight
        gets its own worker instead of stalling.  The re-entry for another
        key is deferred one event-loop turn so the finished thread has
        exited before the join test runs."""
        pending = getattr(self, "_coupled_pending_key", None)
        if pending == key:
            self._coupled_pending_key = None
            self.refresh_with_state()
        elif pending is not None:
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, self.refresh_with_state)

    def _on_coupled_ready(self, key, gen) -> None:
        try:
            self._coupled_settle(key)
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_coupled_failed(self, key, msg, gen) -> None:
        try:
            self._coupled_settle(key)      # the worker memoised the failure itself
        except RuntimeError:
            pass

    def _struct_followup(self) -> None:
        """QThread.finished of a σ₀ worker that computed a key the user has
        since moved away from: dispatch the pending key now."""
        try:
            w = getattr(self, "_struct_followup_for", None)
            if w is not None and w.isRunning():
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(20, self._struct_followup)   # not exited yet
                return
            self._struct_followup_for = None
            if getattr(self, "_pending_key", None) is not None:
                self.refresh_with_state()
        except RuntimeError:                                 # C++ side gone
            pass

    def _coupled_invalidate(self) -> None:
        _coupled_invalidate_all()

    def _recompute(self, *_args) -> None:
        """The Recompute button: drop every memo (σ₀ and the shared
        coupled walks), then refresh."""
        self._struct_cache.clear()
        self._coupled_invalidate()
        self.refresh_with_state()


class _PhaseAdvancePopup(_CoupledWalkMixin, _PopupPlot):
    """Cumulative μ(s) plots — structure σ₀ from periodic Twiss
    propagation, beam σ from envelope-output β(s).

    Three stacked plots (x · y · z); each plot has *two* y-axes —
    structure σ₀ on the left (cyan) and beam σ on the right (lime) —
    so the two curves don't visually collapse when they have very
    different magnitudes (e.g. small RF-driven σ_z vs large structure
    σ₀_z over many cells, or vice-versa under heavy SC depression).

    Auto-detects period candidates from the loaded lattice; the
    selected one drives both the seed Twiss and the dashed period
    markers.
    """

    def __init__(self, parent, state):
        super().__init__(parent, "Phase advance σ₀ · σ", size=(1600, 920))
        from PyQt6.QtWidgets import QComboBox, QPushButton, QGridLayout
        self._state = state
        self._periods: list = []
        # Cache of structure σ₀ curves (slow — full lattice walk).  Keyed
        # on (lattice id, period start/inner, ref tuple) so a results-only
        # refresh doesn't trigger recomputation.
        self._struct_cache: dict = {}
        # Per-element transfer-matrix cache lives on AppState
        # (``state.matrix_cache``) — shared across tabs and the
        # background warmer.  We just read it at use-time.
        # Subscribe to state changes directly so this popup stays in
        # sync even if the parent results-tab refresh loop misses us.
        if state is not None:
            try:
                state.results_changed.connect(self._on_results_changed)
            except Exception:                                # noqa: BLE001
                pass
            try:
                state.beam_config_changed.connect(self._on_beam_changed)
            except Exception:                                # noqa: BLE001
                pass
            try:
                state.lattice_changed.connect(self._on_lattice_changed)
            except Exception:                                # noqa: BLE001
                pass

        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(8)

        # Period picker row
        pr = QHBoxLayout(); pr.setSpacing(8)
        pr.addWidget(QLabel("Period:"))
        self._combo = QComboBox()
        self._combo.setMinimumWidth(280)
        self._combo.currentIndexChanged.connect(self._on_period_choice)
        pr.addWidget(self._combo, stretch=1)
        recompute = QPushButton("Recompute")
        recompute.clicked.connect(self._recompute)
        pr.addWidget(recompute)
        self._info = QLabel("")
        self._info.setStyleSheet(
            f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO}; font-size:10px;"
        )
        self._info.setWordWrap(True)
        pr.addWidget(self._info)
        v.addLayout(pr)

        # Column headers
        hdr = QGridLayout(); hdr.setSpacing(8)
        h0 = QLabel("STRUCTURE  σ₀(s)"); h0.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h0.setStyleSheet(f"color:{theme.ACCENT}; font-weight:600; font-size:11px; "
                         f"letter-spacing:1px;")
        hb = QLabel("BEAM  σ(s)"); hb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hb.setStyleSheet(f"color:#a3e635; font-weight:600; font-size:11px; "
                         f"letter-spacing:1px;")
        hp0 = QLabel("PER-CELL  Δσ₀"); hp0.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hp0.setStyleSheet(f"color:{theme.ACCENT}; font-weight:600; font-size:11px; "
                          f"letter-spacing:1px;")
        hpb = QLabel("PER-CELL  Δσ"); hpb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hpb.setStyleSheet(f"color:#a3e635; font-weight:600; font-size:11px; "
                          f"letter-spacing:1px;")
        hdr.addWidget(h0, 0, 0); hdr.addWidget(hb, 0, 1)
        hdr.addWidget(hp0, 0, 2); hdr.addWidget(hpb, 0, 3)
        for c in range(4):
            hdr.setColumnStretch(c, 1)
        v.addLayout(hdr)

        # 3 (planes) × 4 (σ₀(s) | σ(s) | Δσ₀/cell | Δσ/cell) grid.
        # One curve per plot — no overlay, no crowding.
        grid = QGridLayout(); grid.setSpacing(6)
        for c in range(4):
            grid.setColumnStretch(c, 1)
        self._rows: dict[str, dict] = {}
        for r, (plane, title) in enumerate((("x", "μ_x"), ("y", "μ_y"), ("z", "μ_z"))):
            p_struct = _mk_plot(f"{title} σ₀", "deg")
            p_beam   = _mk_plot(f"{title} σ",  "deg")
            p_per0   = _mk_plot(f"{title} Δσ₀", "deg"); p_per0.setLabel("bottom", "cell #")
            p_perb   = _mk_plot(f"{title} Δσ",  "deg"); p_perb.setLabel("bottom", "cell #")
            c0 = p_struct.plot(pen=curve_pen(theme.ACCENT, width=2.0),
                                name=f"{title} σ₀ (structure)")
            cb = p_beam.plot(pen=curve_pen("#a3e635", width=2.0),
                              name=f"{title} σ (beam)")
            c0_pp = p_per0.plot(pen=curve_pen(theme.ACCENT, width=2.0),
                                 symbol="o", symbolSize=7,
                                 symbolBrush=theme.ACCENT, symbolPen=theme.ACCENT,
                                 name=f"{title} Δσ₀")
            cb_pp = p_perb.plot(pen=curve_pen("#a3e635", width=2.0),
                                 symbol="s", symbolSize=7,
                                 symbolBrush="#a3e635", symbolPen="#a3e635",
                                 name=f"{title} Δσ")
            grid.addWidget(p_struct, r, 0)
            grid.addWidget(p_beam,   r, 1)
            grid.addWidget(p_per0,   r, 2)
            grid.addWidget(p_perb,   r, 3)
            self._rows[plane] = {
                "plot_struct": p_struct, "plot_beam": p_beam,
                "plot_per0": p_per0, "plot_perb": p_perb,
                "c0": c0, "cb": cb, "c0_pp": c0_pp, "cb_pp": cb_pp,
            }
        # Link s-axis plots; per-cell plots share their own cell-# x-axis.
        anchor = self._rows["x"]["plot_struct"]
        for plane in ("x", "y", "z"):
            for key in ("plot_struct", "plot_beam"):
                if self._rows[plane][key] is not anchor:
                    self._rows[plane][key].setXLink(anchor)
        anchor_pp0 = self._rows["x"]["plot_per0"]
        for plane in ("x", "y", "z"):
            for key in ("plot_per0", "plot_perb"):
                if self._rows[plane][key] is not anchor_pp0:
                    self._rows[plane][key].setXLink(anchor_pp0)
        v.addLayout(grid, stretch=1)

        # Holders for period boundary InfiniteLines (cleared on each refresh).
        self._period_marks: list = []

        self._populate_periods()

    # ------------------------------------------------------------------
    def _populate_periods(self) -> None:
        from linac_gen.analysis.period_detect import detect_periods
        self._combo.blockSignals(True)
        self._combo.clear()
        self._periods = []
        lattice = self._state.lattice if self._state else None
        if lattice is not None:
            try:
                self._periods = detect_periods(lattice)
            except Exception:                                # noqa: BLE001
                self._periods = []
        if not self._periods:
            self._combo.addItem("(no lattice)")
        else:
            for p in self._periods:
                tag = {
                    "lattice_card":            "[LATTICE]",
                    "lattice_card_recovered":  "[LATTICE+]",
                    "type_sequence":           "[auto]",
                    "fallback":                "[full]",
                }.get(p.source, "[?]")
                self._combo.addItem(f"{tag}  {p.label}")
        self._combo.blockSignals(False)

    def refresh_with_state(self, *_args) -> None:
        """Convenience wrapper for buttons / signals."""
        self.refresh(self._state.results if self._state else None)

    def _on_results_changed(self, results) -> None:
        """Handle state.results_changed — auto-refreshes whether or not
        the parent tab's loop got to us first.  Hidden popups skip: a
        just-invalidated σ₀ cache would otherwise spawn a ~30 s
        _StructWorker off-screen; showEvent re-refreshes on reopen."""
        _coupled_drop_results(results)     # before the guard: hidden popups too
        if not self.isVisible():
            return
        rearm_autorange(self)              # a new run: a new plot
        self.refresh(results)

    def _on_beam_changed(self, *_args) -> None:
        """Beam config affects ref-particle energy → invalidate σ₀ cache.
        ``state.matrix_cache`` is replaced by AppState itself; we just
        drop the local σ₀ memo."""
        self._struct_cache.clear()
        self._coupled_invalidate()
        self.refresh_with_state()

    def _on_lattice_changed(self, *_args) -> None:
        """Lattice mutation → drop σ₀ cache and re-detect periods.
        ``state.matrix_cache`` is replaced by AppState itself."""
        self._struct_cache.clear()
        self._coupled_invalidate()
        self._populate_periods()
        self.refresh_with_state()

    def _struct_cache_key(self, lattice, period, ref) -> tuple:
        cfg = self._state.beam_config if self._state else None
        cfg_sig = (
            float(getattr(cfg, "alpha_x", 0.0)) if cfg else 0.0,
            float(getattr(cfg, "beta_x",  1.0)) if cfg else 0.0,
            float(getattr(cfg, "alpha_y", 0.0)) if cfg else 0.0,
            float(getattr(cfg, "beta_y",  1.0)) if cfg else 0.0,
            float(getattr(cfg, "alpha_z", 0.0)) if cfg else 0.0,
            float(getattr(cfg, "beta_z",  1.0)) if cfg else 0.0,
        )
        return (
            id(lattice),
            period.start, period.inner_slice_end, period.n_repeats,
            float(ref.w_kin), float(ref.frequency),
            type(ref.species).__name__ if ref.species else "",
            cfg_sig,
        )

    def _build_fallback_seed(self) -> dict | None:
        """Return a Twiss seed dict from beam_config, or None if absent.
        Used when the periodic Twiss is unavailable (non-periodic
        transport like MEBT+HWR with no LATTICE card)."""
        cfg = self._state.beam_config if self._state else None
        if cfg is None:
            return None
        return {
            "alpha_x": float(getattr(cfg, "alpha_x", 0.0)),
            "beta_x":  float(getattr(cfg, "beta_x",  1.0)),
            "alpha_y": float(getattr(cfg, "alpha_y", 0.0)),
            "beta_y":  float(getattr(cfg, "beta_y",  1.0)),
            "alpha_z": float(getattr(cfg, "alpha_z", 0.0)),
            "beta_z":  float(getattr(cfg, "beta_z",  1.0)),
        }

    def _get_or_compute_struct(self, lattice, ref, period):
        """Return ``(curves, sigma0)`` from cache, or ``None`` if a
        background worker is computing it (caller should bail out and
        the worker's ``finished_signal`` will trigger another refresh).
        """
        key = self._struct_cache_key(lattice, period, ref)
        cached = self._struct_cache.get(key)
        if cached is not None:
            return cached
        # Cache miss — kick off (or already running) background worker.
        # Track the active key to ignore stale results.
        self._pending_key = key
        w = getattr(self, "_worker", None)
        if w is not None and w.isRunning():
            # A worker for another key is still running and its ready slot
            # only refreshes for its own key: come back for THIS key once
            # that thread has exited (QThread.finished), never by polling
            # isRunning() a loop turn later -- the thread may not have
            # exited yet and the popup would wait on "Computing…" for good.
            if getattr(self, "_struct_followup_for", None) is not w:
                self._struct_followup_for = w
                w.finished.connect(self._struct_followup)
            return None
        self._worker = _StructWorker(
            lattice, ref, period, key,
            fallback_seed=self._build_fallback_seed(),
            matrix_cache=(self._state.matrix_cache
                          if self._state is not None else None),
        )
        self._worker.finished_signal.connect(self._on_struct_ready)
        self._worker.failed_signal.connect(self._on_struct_failed)
        self._worker.start()
        return None

    def _on_struct_ready(self, key, curves, sigma0) -> None:
        self._struct_cache[key] = (curves, sigma0)
        # Re-trigger refresh only if user is still on the same selection.
        if getattr(self, "_pending_key", None) == key:
            self._pending_key = None
            self.refresh_with_state()
        # a different pending key is re-dispatched by _struct_followup once
        # this worker's thread has exited (see _get_or_compute_struct)

    def _on_struct_failed(self, key, msg) -> None:
        if getattr(self, "_pending_key", None) == key:
            self._pending_key = None
            self._info.setText(f"σ₀ computation failed: {msg}")

    def showEvent(self, event):                              # noqa: N802
        """Pull in the latest results / lattice every time we're shown."""
        super().showEvent(event)
        # Lattice may have changed while we were hidden — re-detect periods.
        self._populate_periods()
        self.refresh_with_state()

    def refresh(self, results) -> None:
        """Repaint all six curves (σ₀ × σ × {x,y,z})."""
        # Reset curves so stale data never lingers.
        for plane in ("x", "y", "z"):
            self._rows[plane]["c0"].setData([], [])
            self._rows[plane]["cb"].setData([], [])
            self._rows[plane]["c0_pp"].setData([], [])
            self._rows[plane]["cb_pp"].setData([], [])
        self._clear_period_marks()
        self._info.setText("")

        state = self._state
        lattice = state.lattice if state else None
        if lattice is None:
            self._info.setText("Load a lattice first.")
            return
        if not self._periods or self._combo.count() != len(self._periods):
            self._populate_periods()
        idx = max(0, self._combo.currentIndex())
        if idx >= len(self._periods):
            return
        period = self._periods[idx]

        cfg = state.beam_config
        if cfg is None:
            self._info.setText("Set a beam config (Beam tab) to seed Twiss.")
            return

        # Build a ReferenceParticle from the beam config (a .dst beam: the file's).
        try:
            from linac_gen.core.particle import PROTON, SPECIES_BY_NAME
            from linac_gen.core.reference import ReferenceParticle
            from linac_gen.distributions.factory import reference_config
            sp_map = SPECIES_BY_NAME
            sp = sp_map.get(cfg.species, PROTON)
            start = reference_config(cfg)
            ref = ReferenceParticle(species=sp, w_kin=start.energy,
                                    frequency=start.frequency)
        except Exception as exc:                              # noqa: BLE001
            self._info.setText(f"Reference particle build failed: {exc}")
            return

        # ---- Structure σ₀(s) for all three planes -----------------
        try:
            from linac_gen.analysis.phase_advance import (
                beam_phase_advance_along_s,
            )
            out = self._get_or_compute_struct(lattice, ref, period)
            if out is None:
                # Background worker is computing — show a placeholder
                # and bail; finished_signal will re-trigger refresh().
                for plane in ("x", "y", "z"):
                    self._rows[plane]["c0"].setData([], [])
                    self._rows[plane]["cb"].setData([], [])
                    self._rows[plane]["c0_pp"].setData([], [])
                    self._rows[plane]["cb_pp"].setData([], [])
                self._info.setText(
                    "Computing σ₀ in background "
                    "(field-map matrices are slow on first run)…"
                )
                return
            curves, sigma0 = out
        except Exception as exc:                              # noqa: BLE001
            self._info.setText(f"σ₀ failed: {exc}")
            return

        s_struct = np.asarray(curves["s"], dtype=float)
        coupled_along = curves.get("coupled_along_s")

        for plane in ("x", "y", "z"):
            mu = np.asarray(curves[f"mu_{plane}_deg"], dtype=float)
            self._rows[plane]["c0"].setData(s_struct, mu)

        # When the period is xy-coupled, the decoupled per-plane
        # propagation gave NaN for x/y above.  Overlay the eigenmode
        # cumulative μ_I(s)/μ_II(s) on the x/y rows so the user sees
        # the physically-meaningful curves (computed from per-cell 4×4
        # eigenvalues, not Courant-Snyder propagation).
        if coupled_along is not None:
            s_cells = np.asarray(coupled_along["s_cells"], dtype=float)
            mu_I = np.asarray(coupled_along["mu_I_deg"], dtype=float)
            mu_II = np.asarray(coupled_along["mu_II_deg"], dtype=float)
            self._rows["x"]["c0"].setData(s_cells, mu_I)
            self._rows["x"]["plot_struct"].setTitle(
                "<span style='color:#fbbf24;'>μ_I (eigenmode I, coupled)</span>"
            )
            self._rows["y"]["c0"].setData(s_cells, mu_II)
            self._rows["y"]["plot_struct"].setTitle(
                "<span style='color:#fbbf24;'>μ_II (eigenmode II, coupled)</span>"
            )
        else:
            # Restore default titles in case we previously rendered
            # a coupled lattice and now we're back to a decoupled one.
            self._rows["x"]["plot_struct"].setTitle("μ_x σ₀  (deg)")
            self._rows["y"]["plot_struct"].setTitle("μ_y σ₀  (deg)")

        notes = []
        fb_planes = curves.get("fallback_planes") or []
        if fb_planes:
            notes.append(
                f"⚠ {','.join(fb_planes)}: σ₀ unavailable — μ(s) seeded from "
                f"beam_config α/β (transport μ, not periodic σ₀)"
            )
        # Per-cell σ₀ headline (skip planes with no seed).
        head_parts = []
        for plane in ("x", "y", "z"):
            mu_p = sigma0.get(f"mu_{plane}_deg")
            if mu_p is not None:
                head_parts.append(f"{plane}={mu_p:.2f}°")
            else:
                head_parts.append(f"{plane}=—")
        notes.append(
            f"per-cell σ₀ ({', '.join(head_parts)}) × {period.n_repeats}"
        )
        if sigma0.get("dw"):
            notes.append(f"ΔW={sigma0['dw']:+.4f} MeV")
        # Gate the heavy per-cell eigenmode walk on visibility, exactly as the
        # tune-depression popup does: refresh() re-runs on every
        # results/beam/lattice change even while this popup is hidden, and
        # coupled_phase_advance_per_cell rebuilds per-cell transfer matrices
        # synchronously on the UI thread.  showEvent re-refreshes on open, so
        # a visible popup still gets the note.
        if sigma0.get("coupled_xy") and self.isVisible():
            try:
                got = self._get_or_compute_coupled(lattice, ref, period, None)
                if got is None:
                    notes.append("xy coupled — eigenmode tunes computing in background…")
                else:
                    cpc, _bpc = got
                    I_med = float(np.nanmedian(cpc["mu_I_deg"]))
                    II_med = float(np.nanmedian(cpc["mu_II_deg"]))
                    notes.append(
                        f"xy coupled — eigenmode tunes: "
                        f"μ_I={I_med:.2f}°, μ_II={II_med:.2f}° per cell"
                    )
            except Exception:                                # noqa: BLE001
                notes.append("xy coupled — σ₀_x/y unavailable; σ₀_z still valid")

        # ---- Stale-results banner ---------------------------------
        # Compare the current beam_config.current against the current
        # that was used to produce the results (envelope solver, MP
        # tracker and backtracker all record it; saved files carry it).
        # If they differ, the σ curves don't reflect the user's latest
        # input — warn explicitly so the user knows to press Ctrl+R.
        # None-aware: a result whose run current is unknown (hand-built
        # recorder, openPMD import) must never banner; 0.0 is data.
        if results is not None:
            from linac_gen.diagnostics.recorder import run_current_mA
            res_I = run_current_mA(results)
            cfg_I = getattr(cfg, "current", None)
            if (res_I is not None and cfg_I is not None
                    and abs(res_I - float(cfg_I)) > 1e-6):
                notes.append(
                    f"⚠ STALE: σ run at {res_I:.3f} mA, "
                    f"beam_config now {float(cfg_I):.3f} mA "
                    f"— press Ctrl+R to re-run"
                )

        # ---- Beam σ(s) — only if envelope results exist -----------
        if results is not None and getattr(results, "beta_x", None):
            try:
                s_env = np.asarray(results.s, dtype=float)
                start_idx = int(np.searchsorted(s_env, s_struct[period.start]))
                start_idx = max(0, min(start_idx, s_env.size - 1))
                bcurves, beam_note, unresolved = _beam_mu_curves(
                    results, lattice, cfg, start_index=start_idx)
                notes.append(beam_note)
                s_b = np.asarray(bcurves["s"])
                for plane in ("x", "y", "z"):
                    _style_beam_curve(self._rows[plane]["cb"], unresolved[plane],
                                      "#a3e635", 2.0)
                    _style_beam_curve(self._rows[plane]["cb_pp"], unresolved[plane],
                                      "#a3e635", 2.0, symbol=True)
                    mu = np.asarray(bcurves[f"mu_{plane}_deg"], dtype=float)
                    if np.any(np.isfinite(mu)):
                        self._rows[plane]["cb"].setData(s_b, mu)
                # If z-plane has no σ-matrix data, flag it.
                if not np.any(np.isfinite(np.asarray(bcurves["mu_z_deg"]))):
                    notes.append("σ_z unavailable (no σ-matrix in results)")
            except Exception as exc:                          # noqa: BLE001
                notes.append(f"σ failed: {exc}")
        else:
            notes.append("Run an envelope to populate σ.")

        # ---- Period boundary markers --------------------------------
        # Cell boundaries come from period.spans() — explicit per-repeat
        # element ranges (significant-element walk); constant stride only
        # as fallback for manually-built periods.
        boundary_idx: list[int] = []
        if period.n_repeats > 1:
            cell_spans = period.spans()
            boundaries = [cell_spans[0][0]] + [b for (_a, b) in cell_spans]
            for el_idx in boundaries:
                if 0 <= el_idx < len(s_struct):
                    boundary_idx.append(el_idx)
                    x_mm = float(s_struct[el_idx])
                    for plane in ("x", "y", "z"):
                        for col_key in ("plot_struct", "plot_beam"):
                            line = pg.InfiniteLine(
                                x_mm, angle=90,
                                pen=pg.mkPen(theme.TEXT_3, width=1,
                                              style=Qt.PenStyle.DashLine),
                            )
                            self._rows[plane][col_key].addItem(line)
                            self._period_marks.append((plane, col_key, line))

        # ---- Per-period Δσ -----------------------------------------
        # Δμ per cell = μ(boundary[k+1]) − μ(boundary[k]) using the
        # cumulative curves we already drew.  Cell index 1..n_repeats.
        if len(boundary_idx) >= 2:
            cells = np.arange(1, len(boundary_idx))  # 1..n_repeats
            for plane in ("x", "y", "z"):
                mu_struct = np.asarray(curves[f"mu_{plane}_deg"], dtype=float)
                d0 = np.array([
                    mu_struct[boundary_idx[k + 1]] - mu_struct[boundary_idx[k]]
                    for k in range(len(boundary_idx) - 1)
                ], dtype=float)
                if np.any(np.isfinite(d0)):
                    self._rows[plane]["c0_pp"].setData(cells, d0)
            # Coupled-mode per-cell tunes overlay the x/y per-cell columns.
            if coupled_along is not None:
                mu_I = np.asarray(coupled_along["mu_I_deg"], dtype=float)
                mu_II = np.asarray(coupled_along["mu_II_deg"], dtype=float)
                d_I = np.diff(mu_I); d_II = np.diff(mu_II)
                cells_c = np.arange(1, len(mu_I))
                if d_I.size:
                    self._rows["x"]["c0_pp"].setData(cells_c, d_I)
                    self._rows["x"]["plot_per0"].setTitle(
                        "<span style='color:#fbbf24;'>Δμ_I per cell  (deg)</span>"
                    )
                if d_II.size:
                    self._rows["y"]["c0_pp"].setData(cells_c, d_II)
                    self._rows["y"]["plot_per0"].setTitle(
                        "<span style='color:#fbbf24;'>Δμ_II per cell  (deg)</span>"
                    )
            # Beam per-cell — sample bcurves at boundary s-positions.
            if results is not None and getattr(results, "beta_x", None):
                try:
                    s_env = np.asarray(results.s, dtype=float)
                    s_b = np.asarray(bcurves["s"])
                    boundary_s = np.array([s_struct[i] for i in boundary_idx],
                                           dtype=float)
                    sample_idx = np.clip(
                        np.searchsorted(s_b, boundary_s), 0, s_b.size - 1
                    )
                    for plane in ("x", "y", "z"):
                        mu_beam = np.asarray(bcurves[f"mu_{plane}_deg"],
                                             dtype=float)
                        if not np.any(np.isfinite(mu_beam)):
                            continue
                        mu_at_b = mu_beam[sample_idx]
                        db = np.diff(mu_at_b)
                        if np.any(np.isfinite(db)):
                            self._rows[plane]["cb_pp"].setData(cells, db)
                except Exception:                              # noqa: BLE001
                    pass
        self._info.setText("  ·  ".join(notes))

    def _clear_period_marks(self) -> None:
        for plane, col_key, line in self._period_marks:
            self._rows[plane][col_key].removeItem(line)
        self._period_marks.clear()


def _beam_inputs_from_config(cfg):
    """``(ref, initial)`` from a BeamConfig, exactly as
    ``app._run_envelope`` builds them (species map, normalized→geometric
    ε via βγ, DC/continuous metadata included)."""
    from linac_gen.core.particle import PROTON, SPECIES_BY_NAME
    from linac_gen.core.reference import ReferenceParticle
    from linac_gen.distributions.factory import reference_config
    # a beam read from a .dst file: the file's energy, clock, Twiss and centroid, as
    # app._run_envelope and the multiparticle run take them
    cfg = reference_config(cfg)
    sp = SPECIES_BY_NAME.get(getattr(cfg, "species", "proton"), PROTON)
    ref = ReferenceParticle(species=sp, w_kin=cfg.energy,
                            frequency=cfg.frequency)
    bg = max(float(ref.bg), 1e-30)
    # Mismatch-scaled geometric emittances (shared helper) — without
    # this the envelope OVERLAY on MP results showed an artifactual
    # MP/envelope discrepancy for any beam with mismatch_{x,y,z} set.
    # The helper reads BeamConfig fields directly; this seam must stay
    # DEFENSIVE (callers pass partial/mock configs when only `ref` is
    # needed — e.g. the bend-field card series), so getattr-extract
    # with the historical defaults first.
    from types import SimpleNamespace
    from linac_gen.distributions.factory import geometric_emittances, input_dispersion
    _ex, _ey, _ez = geometric_emittances(SimpleNamespace(
        emit_nx=float(getattr(cfg, "emit_nx", 0.2)),
        emit_ny=float(getattr(cfg, "emit_ny", 0.2)),
        emit_z=float(getattr(cfg, "emit_z", 0.0)),
        mismatch_x=getattr(cfg, "mismatch_x", 0.0),
        mismatch_y=getattr(cfg, "mismatch_y", 0.0),
        mismatch_z=getattr(cfg, "mismatch_z", 0.0),
    ), bg)
    initial = dict(
        alpha_x=float(cfg.alpha_x), beta_x=float(cfg.beta_x),
        emit_x=float(_ex),
        alpha_y=float(cfg.alpha_y), beta_y=float(cfg.beta_y),
        emit_y=float(_ey),
        alpha_z=float(getattr(cfg, "alpha_z", 0.0)),
        beta_z=float(getattr(cfg, "beta_z", 1.0)),
        emit_z=float(_ez),
        continuous=bool(getattr(cfg, "continuous", False)),
        dc_energy_spread_keV=float(
            getattr(cfg, "dc_energy_spread_keV", 0.0)),
        # the input dispersion create_beam shears a generated beam by
        **input_dispersion(cfg),
    )
    return ref, initial


def _probe_sig(lattice, cfg) -> tuple:
    """Cache signature for a companion probe run — the lattice object and
    every beam-config field the envelope depends on."""
    return (
        id(lattice),
        str(getattr(cfg, "species", "")),
        float(getattr(cfg, "energy", 0.0)),
        float(getattr(cfg, "frequency", 0.0)),
        float(getattr(cfg, "current", 0.0)),
        float(getattr(cfg, "emit_nx", 0.0)),
        float(getattr(cfg, "alpha_x", 0.0)),
        float(getattr(cfg, "beta_x", 0.0)),
        float(getattr(cfg, "emit_ny", 0.0)),
        float(getattr(cfg, "alpha_y", 0.0)),
        float(getattr(cfg, "beta_y", 0.0)),
        float(getattr(cfg, "emit_z", 0.0)),
        float(getattr(cfg, "alpha_z", 0.0)),
        float(getattr(cfg, "beta_z", 0.0)),
        bool(getattr(cfg, "continuous", False)),
        float(getattr(cfg, "dc_energy_spread_keV", 0.0)),
        # Mismatch now feeds the envelope seed — a change must
        # invalidate the cached probe run.
        float(getattr(cfg, "mismatch_x", 0.0)),
        float(getattr(cfg, "mismatch_y", 0.0)),
        float(getattr(cfg, "mismatch_z", 0.0)),
        # and so does the input dispersion, which a beam read from a file does not take
        str(getattr(cfg, "source", "")),
        *(float(getattr(cfg, k, 0.0) or 0.0)
          for k in ("disp_x", "disp_xp", "disp_y", "disp_yp")),
    )


#: Single-slot cache of the last companion envelope-probe run — shared
#: across popups (tune-depression computes it; Hofmann reuses it), so
#: MP-results sessions pay the ~30 s probe once, not per popup.
_COMPANION_PROBE: dict = {}


def _companion_probe_results(lattice, cfg):
    """The cached companion probe results, or None if stale/absent."""
    if (_COMPANION_PROBE.get("results") is not None
            and _COMPANION_PROBE.get("sig") == _probe_sig(lattice, cfg)):
        return _COMPANION_PROBE["results"]
    return None


def _envelope_twiss_at(env, s_mm: float, plane: str, tol_mm: float = 0.5):
    """Projected Twiss ``{"alpha", "beta", "emit"}`` of the envelope row
    nearest ``s_mm`` (``EnvelopeResults.s`` is mm), or None when no row
    lies within ``tol_mm`` or the plane's Σ block is degenerate.  Same
    projected (dispersion-included) convention as the phase-space
    parameters table, so beam and design ellipses compare like with like."""
    try:
        s = np.asarray(getattr(env, "s", []), dtype=float)
        sig = getattr(env, "sigma_matrix", None)
        if s.size == 0 or sig is None or len(sig) != s.size:
            return None
        k = int(np.argmin(np.abs(s - float(s_mm))))
        if abs(s[k] - float(s_mm)) > tol_mm:
            return None
        from linac_gen.tracking.envelope import _sigma_to_twiss
        tw = _sigma_to_twiss(np.asarray(sig[k], dtype=float), plane)
    except Exception:                                        # noqa: BLE001
        return None
    if not (tw["beta"] > 0.0 and tw["emit"] > 0.0):
        return None
    return tw


def _bmag_along_s(results, env, betatron: bool = False):
    """BMAG per record of ``results`` against the design ``env`` (both with
    ``s`` in mm and one 6×6 Σ per record), matched to the nearest design
    row within 0.5 mm; NaN where no design row, a degenerate plane or a
    DC record (longitudinal).  ``betatron`` uses the dispersion-corrected
    transverse blocks (:func:`_betatron_sigma_blocks`); the longitudinal
    plane is always the raw (Δφ, ΔW) block.  Returns
    ``{"s_mm", "x", "y", "z"}`` or None when either side lacks Σ."""
    S, E = _sigma_stack(results), _sigma_stack(env)
    s = np.asarray(getattr(results, "s", []), dtype=float)
    se = np.asarray(getattr(env, "s", []), dtype=float)
    if (S is None or E is None or s.size == 0 or se.size == 0
            or S.shape[0] != s.size or E.shape[0] != se.size):
        return None
    k = np.clip(np.searchsorted(se, s), 1, se.size - 1)
    kk = np.where(np.abs(s - se[k - 1]) <= np.abs(s - se[k]), k - 1, k)
    ok = np.abs(se[kk] - s) <= 0.5
    Ek = E[kk]

    def twiss(M, plane):
        if plane == "z":
            a, b, _g, _e = _twiss_from_block(M[:, 4, 4], M[:, 4, 5], M[:, 5, 5])
        elif betatron:
            sxx, sxxp, sxpxp, syy, syyp, sypyp = _betatron_sigma_blocks(M)
            blk = (sxx, sxxp, sxpxp) if plane == "x" else (syy, syyp, sypyp)
            a, b, _g, _e = _twiss_from_block(*blk)
        else:
            i, j = (0, 1) if plane == "x" else (2, 3)
            a, b, _g, _e = _twiss_from_block(M[:, i, i], M[:, i, j], M[:, j, j])
        return a, b

    def bmag(plane, mask):
        a1, b1 = twiss(S, plane)
        a2, b2 = twiss(Ek, plane)
        with np.errstate(divide="ignore", invalid="ignore"):
            g1 = (1.0 + a1 * a1) / b1
            g2 = (1.0 + a2 * a2) / b2
            v = 0.5 * (b1 * g2 - 2.0 * a1 * a2 + g1 * b2)
        good = mask & (b1 > 0.0) & (b2 > 0.0) & np.isfinite(v)
        return np.where(good, v, np.nan)

    n = s.size
    dc = np.zeros(n, dtype=bool)
    flags = getattr(results, "continuous_at", None)
    if flags and len(flags) == n:
        dc = np.asarray(flags, dtype=bool)
    elif bool(getattr(results, "continuous", False)):
        dc[:] = True
    if bool(getattr(env, "continuous", False)):
        dc[:] = True
    return {"s_mm": s, "x": bmag("x", ok), "y": bmag("y", ok), "z": bmag("z", ok & ~dc)}


class _DesignProbeMixin:
    """Shared "design = error-free envelope of the current lattice and
    Beam-tab config" machinery: the companion-probe cache first, else a
    background ``_ProbeWorker`` (named ``_probe_worker`` so the popup's
    close / shutdown / cancel hygiene covers it).  Hosts must set
    ``_state``, ``_probe_worker``, ``_probe_sig_pending``,
    ``_design_failed_sig`` and ``_design_error`` in ``__init__`` and
    provide ``_redraw()``."""

    def _design_env(self):
        """(EnvelopeResults or None, status text)."""
        state = self._state
        lattice = getattr(state, "lattice", None)
        cfg = getattr(state, "beam_config", None)
        if lattice is None:
            return None, "unavailable — no lattice loaded"
        if cfg is None:
            return None, "unavailable — no beam config"
        env = _companion_probe_results(lattice, cfg)
        if env is not None:
            return env, "design: error-free envelope of the current lattice"
        if self._maybe_start_probe(lattice, cfg) == "failed":
            return None, f"unavailable — envelope failed: {self._design_error}"
        return None, "computing the error-free envelope…"

    def _maybe_start_probe(self, lattice, cfg) -> str:
        """Launch the companion envelope probe unless it is running or has
        failed for this very lattice/config; returns "pending"/"failed"."""
        sig = _probe_sig(lattice, cfg)
        if sig == self._design_failed_sig:
            return "failed"
        w = self._probe_worker
        if w is not None and hasattr(w, "isRunning") and w.isRunning():
            return "pending"
        try:
            ref, initial = _beam_inputs_from_config(cfg)
        except Exception as exc:                             # noqa: BLE001
            self._design_failed_sig = sig
            self._design_error = str(exc)
            return "failed"
        self._probe_sig_pending = sig
        self._probe_worker = _ProbeWorker(
            lattice, ref, initial, float(getattr(cfg, "current", 0.0) or 0.0))
        self._probe_worker.finished_ok.connect(self._on_probe_ready)
        self._probe_worker.failed.connect(self._on_probe_failed)
        self._probe_worker.start()
        return "pending"

    def _on_probe_ready(self, env) -> None:
        sig = self._probe_sig_pending
        self._probe_sig_pending = None
        lattice = getattr(self._state, "lattice", None)
        n_el = len(getattr(lattice, "elements", []) or []) if lattice is not None else -1
        n_rows = len(getattr(env, "element_exit_idx", []) or []) if env is not None else -1
        if sig is not None and n_el > 0 and n_rows == n_el:
            # Same single-slot cache the tune-depression / Hofmann popups use.
            _COMPANION_PROBE.clear()
            _COMPANION_PROBE["sig"] = sig
            _COMPANION_PROBE["results"] = env
        # A probe truncated by a run (cancel_background_walks) is neither
        # cached nor latched: the post-run refresh launches a fresh one.
        try:
            self._redraw()
        except RuntimeError:
            pass

    def _on_probe_failed(self, msg) -> None:
        self._design_failed_sig = self._probe_sig_pending
        self._probe_sig_pending = None
        self._design_error = str(msg)
        try:
            self._redraw()
        except RuntimeError:
            pass


def _beam_mu_curves(results, lattice, cfg, *, start_index: int = 0):
    """``beam_phase_advance_along_s`` for a popup: the run's own probe maps
    when it has them, else the cached companion probe's maps (MP results),
    else the record-grid trapezoid — plus the note the popup shows.

    Returns ``(bcurves, note, unresolved)``: ``unresolved`` maps each plane
    to True when its curve is a trapezoid on a grid coarser than 20 samples
    per 2π — the element-exit grid of a run without substeps is 12–38 % high
    through metre-long cavities (fnalscl, 2026-09-13), so those markers are
    drawn with the secondary dotted pen and labelled, never as a solid
    value.  Verdicts are per plane: the z "phase" of a DC or RF-free beam
    steps by hundreds of degrees per row and must not grey out x/y."""
    from linac_gen.analysis.phase_advance import beam_phase_advance_along_s
    maps_from = None
    if not getattr(results, "probe_M", None) and lattice is not None and cfg is not None:
        maps_from = _companion_probe_results(lattice, cfg)
    bcurves = beam_phase_advance_along_s(results, start_index=start_index,
                                         maps_from=maps_from)
    none = {"x": False, "y": False, "z": False}
    method = bcurves.get("method")
    if method == "maps":
        if bcurves.get("maps_source") == "companion":
            note = ("beam μ: companion probe maps (SC linearised on the "
                    "envelope beam — approximate for MP)")
        else:
            note = "beam μ: exact (probe maps)"
        return bcurves, note, none
    unresolved = {pl: not bcurves.get(f"resolution_ok_{pl}", True)
                  for pl in ("x", "y", "z")}
    bad = [pl for pl in ("x", "y", "z") if unresolved[pl]]
    if not bad:
        return bcurves, "beam μ: record-grid ∫ds/β (resolved)", none
    steps = ", ".join(f"{pl} {bcurves.get(f'max_step_{pl}_deg') or 0.0:.0f}°"
                      for pl in bad)
    note = (f"⚠ beam μ unresolved in {'/'.join(bad)}: element-grid ∫ds/β, "
            f"max row step {steps} — enable 'Record per-sub-step' or run an "
            "envelope probe")
    return bcurves, note, unresolved


def _style_beam_curve(curve, unresolved: bool, color: str, width: float,
                      symbol: bool = False, hollow: bool = False) -> None:
    """Dotted grey pen while the beam curve is unresolved, the popup's own
    pen otherwise (popups refresh repeatedly, so both directions matter).
    ``hollow`` restores an open symbol (the tune popup's beam markers are
    constructed with ``symbolBrush=None``)."""
    if unresolved:
        pen = pg.mkPen("#9ca3af", width=1.0, style=Qt.PenStyle.DotLine)
        curve.setPen(pen)
        if symbol:
            curve.setSymbolBrush(None); curve.setSymbolPen("#9ca3af")
    else:
        curve.setPen(curve_pen(color, width=width))
        if symbol:
            curve.setSymbolBrush(None if hollow else color); curve.setSymbolPen(color)


class _ProbeWorker(
        __import__("PyQt6.QtCore", fromlist=["QThread"]).QThread):
    """Background companion envelope probe (Option A for MP results):
    runs ``run_phase_probe`` with the current Beam-tab config so the
    channel-model curves (σ₀/σ_model/η_model) can be shown next to a
    multi-particle run's beam markers."""
    from PyQt6.QtCore import pyqtSignal as _Signal
    finished_ok = _Signal(object)
    failed = _Signal(str)

    def __init__(self, lattice, ref, initial, current):
        super().__init__()
        # numpy/BLAS on the 544 KB default macOS QThread stack → SIGBUS
        # (house pattern — see workers._MatchWorker).
        self.setStackSize(16 * 1024 * 1024)
        import threading
        self._args = (lattice, ref, initial, current)
        self._stop = threading.Event()

    def request_stop(self):
        self._stop.set()

    def run(self):
        if not _acquire_walk_lock(self._stop.is_set):
            return
        try:
            self._run_locked()
        finally:
            _WALK_LOCK.release()

    def _run_locked(self):
        try:
            from linac_gen.analysis.phase_advance import run_phase_probe
            lat, ref, initial, current = self._args
            out = run_phase_probe(lat, ref, initial, current,
                                  should_abort=self._stop.is_set)
            self.finished_ok.emit(out)
        except Exception as exc:                              # noqa: BLE001
            self.failed.emit(str(exc))


class _TuneDepressionPopup(_CoupledWalkMixin, _PopupPlot):
    """Tune-depression η = σ / σ₀ along s, per plane.

    σ₀(s) is the cumulative structure phase advance from periodic Twiss
    propagation; σ(s) is the cumulative beam phase advance from
    envelope-output β_beam(s).  Their ratio quantifies how much
    space-charge is depressing the lattice's bare focusing — η → 1 means
    SC-free, η → 0 means fully depressed.

    Three stacked plots (x · y · z), each a single-curve scatter+line
    showing η at every s-point where σ₀ > 0.  Period boundaries are
    marked with vertical dashed lines.
    """

    def __init__(self, parent, state):
        super().__init__(parent, "Tune depression  η = σ / σ₀",
                         size=(1100, 920))
        from PyQt6.QtWidgets import QComboBox, QPushButton
        self._state = state
        self._periods: list = []
        # Cache slow structure-phase-advance computations (independent
        # of envelope results — only depends on lattice / ref / period).
        self._struct_cache: dict = {}
        # Per-element transfer-matrix cache lives on AppState
        # (``state.matrix_cache``); see _PhaseAdvancePopup.
        if state is not None:
            try:
                state.results_changed.connect(self._on_results_changed)
            except Exception:                                # noqa: BLE001
                pass
            try:
                state.beam_config_changed.connect(self._on_beam_changed)
            except Exception:                                # noqa: BLE001
                pass
            try:
                state.lattice_changed.connect(self._on_lattice_changed)
            except Exception:                                # noqa: BLE001
                pass

        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(8)

        # Period picker row.
        pr = QHBoxLayout(); pr.setSpacing(8)
        pr.addWidget(QLabel("Period:"))
        self._combo = QComboBox()
        self._combo.setMinimumWidth(280)
        self._combo.currentIndexChanged.connect(self._on_period_choice)
        pr.addWidget(self._combo, stretch=1)
        recompute = QPushButton("Recompute")
        recompute.clicked.connect(self._recompute)
        pr.addWidget(recompute)
        self._info = QLabel("")
        self._info.setStyleSheet(
            f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO}; font-size:10px;"
        )
        self._info.setWordWrap(True)
        pr.addWidget(self._info)
        # Companion envelope probe (Option A): multi-particle results
        # carry no probe maps, so the model η cannot be extracted from
        # them — this button runs a fast envelope probe with the current
        # Beam-tab config and plots the channel model alongside the MP
        # beam markers.  Hidden while the loaded results carry their own
        # probe maps.
        self._probe_btn = QPushButton("Compute channel model")
        self._probe_btn.setToolTip(
            "Run a companion envelope probe (current Beam-tab config) to "
            "obtain σ₀/σ_model/η_model when the loaded results carry no "
            "probe maps (e.g. multi-particle runs).  ~30–60 s; runs in "
            "the background.")
        self._probe_btn.clicked.connect(self._compute_companion_probe)
        self._probe_btn.hide()
        pr.addWidget(self._probe_btn)
        self._probe_worker = None
        self._probe_sig_pending = None
        v.addLayout(pr)

        # 3 stacked plots, one per plane — η per CELL (the canonical
        # per-period definition; the running ratio σ(s)/σ₀(s) is not
        # standard and breaks down for unmatched beams).
        self._rows: dict[str, dict] = {}
        anchor = None
        for plane, title in (("x", "η_x"), ("y", "η_y"), ("z", "η_z")):
            p = _mk_plot(f"{title}  =  σ_{plane} / σ₀_{plane}  per cell", "")
            p.setLabel("bottom", "cell #")
            p.addLegend(offset=(-8, 8))
            fix_plot_range(p)                   # framing computed in _redraw (y from 0, η = 1 kept)
            # PRIMARY: model η from the phase-probe channel monodromy
            # (matched-channel definition, exact w.r.t. the run).
            model = p.plot(pen=curve_pen("#a3e635", width=2.2),
                           symbol="s", symbolSize=8,
                           symbolBrush="#a3e635", symbolPen="#a3e635",
                           name=f"{title} (model)")
            # SECONDARY: beam ∫ds/β ratio — TraceWin-comparable, valid
            # only for a matched beam.
            curve = p.plot(pen=curve_pen("#fbbf24", width=1.2),
                           symbol="o", symbolSize=7,
                           symbolBrush=None, symbolPen="#fbbf24",
                           name=f"{title} (beam)")
            ref = pg.InfiniteLine(1.0, angle=0,
                                   pen=pg.mkPen(theme.TEXT_3, width=1,
                                                 style=Qt.PenStyle.DashLine))
            p.addItem(ref)
            if anchor is None:
                anchor = p
            else:
                p.setXLink(anchor)
            v.addWidget(p, stretch=1)
            self._rows[plane] = {"plot": p, "curve": curve, "model": model}

        self._populate_periods()

    def _populate_periods(self) -> None:
        from linac_gen.analysis.period_detect import detect_periods
        self._combo.blockSignals(True)
        self._combo.clear()
        self._periods = []
        lattice = self._state.lattice if self._state else None
        if lattice is not None:
            try:
                self._periods = detect_periods(lattice)
            except Exception:                                # noqa: BLE001
                self._periods = []
        if not self._periods:
            self._combo.addItem("(no lattice)")
        else:
            for p in self._periods:
                tag = {
                    "lattice_card":            "[LATTICE]",
                    "lattice_card_recovered":  "[LATTICE+]",
                    "type_sequence":           "[auto]",
                    "fallback":                "[full]",
                }.get(p.source, "[?]")
                self._combo.addItem(f"{tag}  {p.label}")
        self._combo.blockSignals(False)

    def refresh_with_state(self, *_args) -> None:
        self.refresh(self._state.results if self._state else None)

    def _on_results_changed(self, results) -> None:
        _coupled_drop_results(results)     # before the guard: hidden popups too
        # Hidden-popup guard: see _PhaseAdvancePopup._on_results_changed.
        if not self.isVisible():
            return
        self.refresh(results)

    def _on_beam_changed(self, *_args) -> None:
        self._struct_cache.clear()
        self._coupled_invalidate()
        self.refresh_with_state()

    def _on_lattice_changed(self, *_args) -> None:
        self._struct_cache.clear()
        self._coupled_invalidate()
        self._populate_periods()
        self.refresh_with_state()

    def _struct_cache_key(self, lattice, period, ref) -> tuple:
        cfg = self._state.beam_config if self._state else None
        cfg_sig = (
            float(getattr(cfg, "alpha_x", 0.0)) if cfg else 0.0,
            float(getattr(cfg, "beta_x",  1.0)) if cfg else 0.0,
            float(getattr(cfg, "alpha_y", 0.0)) if cfg else 0.0,
            float(getattr(cfg, "beta_y",  1.0)) if cfg else 0.0,
            float(getattr(cfg, "alpha_z", 0.0)) if cfg else 0.0,
            float(getattr(cfg, "beta_z",  1.0)) if cfg else 0.0,
        )
        return (
            id(lattice),
            period.start, period.inner_slice_end, period.n_repeats,
            float(ref.w_kin), float(ref.frequency),
            type(ref.species).__name__ if ref.species else "",
            cfg_sig,
        )

    def _build_fallback_seed(self) -> dict | None:
        cfg = self._state.beam_config if self._state else None
        if cfg is None:
            return None
        return {
            "alpha_x": float(getattr(cfg, "alpha_x", 0.0)),
            "beta_x":  float(getattr(cfg, "beta_x",  1.0)),
            "alpha_y": float(getattr(cfg, "alpha_y", 0.0)),
            "beta_y":  float(getattr(cfg, "beta_y",  1.0)),
            "alpha_z": float(getattr(cfg, "alpha_z", 0.0)),
            "beta_z":  float(getattr(cfg, "beta_z",  1.0)),
        }

    def _get_or_compute_struct(self, lattice, ref, period):
        """Return ``(curves, sigma0)`` from cache, or ``None`` if a
        background worker is computing it."""
        key = self._struct_cache_key(lattice, period, ref)
        cached = self._struct_cache.get(key)
        if cached is not None:
            return cached
        self._pending_key = key
        w = getattr(self, "_worker", None)
        if w is not None and w.isRunning():
            # A worker for another key is still running and its ready slot
            # only refreshes for its own key: come back for THIS key once
            # that thread has exited (QThread.finished), never by polling
            # isRunning() a loop turn later -- the thread may not have
            # exited yet and the popup would wait on "Computing…" for good.
            if getattr(self, "_struct_followup_for", None) is not w:
                self._struct_followup_for = w
                w.finished.connect(self._struct_followup)
            return None
        self._worker = _StructWorker(
            lattice, ref, period, key,
            fallback_seed=self._build_fallback_seed(),
            matrix_cache=(self._state.matrix_cache
                          if self._state is not None else None),
        )
        self._worker.finished_signal.connect(self._on_struct_ready)
        self._worker.failed_signal.connect(self._on_struct_failed)
        self._worker.start()
        return None

    def _on_struct_ready(self, key, curves, sigma0) -> None:
        self._struct_cache[key] = (curves, sigma0)
        if getattr(self, "_pending_key", None) == key:
            self._pending_key = None
            self.refresh_with_state()
        # a different pending key is re-dispatched by _struct_followup once
        # this worker's thread has exited (see _get_or_compute_struct)

    def _on_struct_failed(self, key, msg) -> None:
        if getattr(self, "_pending_key", None) == key:
            self._pending_key = None
            self._info.setText(f"σ₀ computation failed: {msg}")


    # ---- Companion envelope probe (model curves for MP results) -----
    def _compute_companion_probe(self) -> None:
        state = self._state
        lattice = state.lattice if state else None
        cfg = state.beam_config if state else None
        if lattice is None or cfg is None:
            self._info.setText("Load a lattice and set a beam config first.")
            return
        if (self._probe_worker is not None
                and self._probe_worker.isRunning()):
            return
        try:
            ref, initial = _beam_inputs_from_config(cfg)
        except Exception as exc:                              # noqa: BLE001
            self._info.setText(f"probe setup failed: {exc}")
            return
        self._probe_btn.setEnabled(False)
        self._probe_btn.setText("Computing…")
        self._probe_sig_pending = _probe_sig(lattice, cfg)
        self._probe_worker = _ProbeWorker(
            lattice, ref, initial, float(getattr(cfg, "current", 0.0)))
        self._probe_worker.finished_ok.connect(self._on_probe_ready)
        self._probe_worker.failed.connect(self._on_probe_failed)
        self._probe_worker.start()

    def _on_probe_ready(self, probe_results) -> None:
        _COMPANION_PROBE.clear()
        _COMPANION_PROBE["sig"] = self._probe_sig_pending
        _COMPANION_PROBE["results"] = probe_results
        self._probe_btn.setText("Compute channel model")
        self._probe_btn.setEnabled(True)
        self.refresh_with_state()

    def _on_probe_failed(self, msg) -> None:
        self._probe_btn.setText("Compute channel model")
        self._probe_btn.setEnabled(True)
        self._info.setText(f"channel-model probe failed: {msg}")

    def showEvent(self, event):                              # noqa: N802
        super().showEvent(event)
        self._populate_periods()
        self.refresh_with_state()

    def refresh(self, results) -> None:
        for plane in ("x", "y", "z"):
            self._rows[plane]["curve"].setData([], [])
            self._rows[plane]["model"].setData([], [])
        self._info.setText("")
        # Withdraw the companion-probe offer on every pass; the model
        # branch below re-shows it when (and only when) it applies —
        # otherwise an early return leaves a stale button visible.
        self._probe_btn.hide()

        state = self._state
        lattice = state.lattice if state else None
        if lattice is None:
            self._info.setText("Load a lattice first.")
            return
        if results is None or not getattr(results, "beta_x", None):
            self._info.setText("η needs envelope σ(s) — run an envelope first.")
            return
        if not self._periods or self._combo.count() != len(self._periods):
            self._populate_periods()
        idx = max(0, self._combo.currentIndex())
        if idx >= len(self._periods):
            return
        period = self._periods[idx]
        if period.n_repeats < 1:
            self._info.setText("Period has zero repeats — cannot form η.")
            return

        cfg = state.beam_config
        if cfg is None:
            self._info.setText("Set a beam config (Beam tab) to seed Twiss.")
            return

        try:
            from linac_gen.core.particle import PROTON, SPECIES_BY_NAME
            from linac_gen.core.reference import ReferenceParticle
            from linac_gen.distributions.factory import reference_config
            sp_map = SPECIES_BY_NAME
            sp = sp_map.get(cfg.species, PROTON)
            start = reference_config(cfg)     # a .dst beam: the file's energy and clock
            ref = ReferenceParticle(species=sp, w_kin=start.energy,
                                    frequency=start.frequency)
        except Exception as exc:                              # noqa: BLE001
            self._info.setText(f"Reference particle build failed: {exc}")
            return

        # Structure cumulative σ₀(s) (cached) and beam cumulative σ(s).
        try:
            from linac_gen.analysis.phase_advance import (
                beam_phase_advance_along_s,
            )
            out = self._get_or_compute_struct(lattice, ref, period)
            if out is None:
                self._info.setText(
                    "Computing σ₀ in background "
                    "(field-map matrices are slow on first run)…"
                )
                return
            scurves, sigma0 = out
            s_struct = np.asarray(scurves["s"], dtype=float)
            s_env = np.asarray(results.s, dtype=float)
            start_idx = int(np.searchsorted(s_env, s_struct[period.start]))
            start_idx = max(0, min(start_idx, s_env.size - 1))
            bcurves, beam_note, beam_unresolved = _beam_mu_curves(
                results, lattice, cfg, start_index=start_idx)
            s_b = np.asarray(bcurves["s"], dtype=float)
        except Exception as exc:                              # noqa: BLE001
            self._info.setText(f"phase-advance failed: {exc}")
            return
        for plane in ("x", "y", "z"):
            _style_beam_curve(self._rows[plane]["curve"], beam_unresolved[plane],
                              "#fbbf24", 1.2, symbol=True, hollow=True)
        if s_b.size == 0:
            # Degenerate results (zero-step run): np.clip(…, 0, -1) below
            # would yield index −1 and the β-mismatch guard would index an
            # empty array — an IndexError OUTSIDE the try above.
            self._info.setText("η unavailable — beam μ(s) is empty.")
            return

        # Boundary indices of each cell (in lattice-element s space) —
        # explicit per-repeat spans from period.spans() (significant-
        # element walk; constant stride only as manual-period fallback).
        cell_spans = period.spans()
        boundary_idx = [
            b for b in [cell_spans[0][0]] + [sp[1] for sp in cell_spans]
            if b < len(s_struct)
        ]
        if len(boundary_idx) < 2:
            self._info.setText("Need ≥2 cell boundaries to form per-cell η.")
            return

        # For each boundary, sample beam μ at the matching s-position.
        boundary_s = np.array([s_struct[i] for i in boundary_idx], dtype=float)
        sample_idx = np.clip(np.searchsorted(s_b, boundary_s), 0, s_b.size - 1)

        # Matched-beam guard: |β_end − β_start| / β_start over the WHOLE
        # span; if it exceeds 5 % the per-cell η ratio is unreliable
        # because σ_beam reflects mismatch oscillations rather than the
        # SC-depressed periodic phase advance.
        bx = np.asarray(getattr(results, "beta_x", []), dtype=float)
        by = np.asarray(getattr(results, "beta_y", []), dtype=float)
        i_lo = sample_idx[0]; i_hi = sample_idx[-1]
        mismatch_msg = ""
        if bx.size > i_hi and bx[i_lo] > 0:
            mx = abs(bx[i_hi] - bx[i_lo]) / bx[i_lo]
            if mx > 0.05:
                mismatch_msg = f"β_x mismatch {100*mx:.1f}%"
        if by.size > i_hi and by[i_lo] > 0:
            my = abs(by[i_hi] - by[i_lo]) / by[i_lo]
            if my > 0.05:
                if mismatch_msg:
                    mismatch_msg += f" · β_y {100*my:.1f}%"
                else:
                    mismatch_msg = f"β_y mismatch {100*my:.1f}%"

        cells = np.arange(1, len(boundary_idx))  # 1..n_repeats
        notes = []
        any_data = False
        skipped = []

        # ---- PRIMARY: model η per cell from the phase-probe channel
        # monodromies (matched-channel definition; exact w.r.t. the
        # envelope run and valid for coupled sections via modes I/II).
        # MP results carry no probe maps — fall back to the cached
        # companion envelope probe (same beam config) when available,
        # else surface the "Compute channel model" button.
        model_src = (results if getattr(results, "element_maps_dep", None)
                     else _companion_probe_results(lattice, cfg))
        if model_src is not None:
            self._probe_btn.hide()
            if model_src is not results:
                notes.append("model η from companion envelope probe "
                             "(current Beam-tab config)")
            try:
                from linac_gen.analysis.phase_advance import (
                    channel_phase_advance,
                )
                ch = channel_phase_advance(model_src, period)
                cells_m = np.asarray(ch["cells"], dtype=float)
                if ch["coupled_xy"]:
                    series = {"x": ("eta_I", "η_I"), "y": ("eta_II", "η_II"),
                              "z": ("eta_z", "η_z")}
                else:
                    series = {p: (f"eta_{p}", f"η_{p}")
                              for p in ("x", "y", "z")}
                meds = []
                for plane, (key, tag) in series.items():
                    eta_m = np.asarray(ch.get(key, []), dtype=float)
                    fin_m = np.isfinite(eta_m)
                    if fin_m.any():
                        self._rows[plane]["model"].setData(
                            cells_m[fin_m], eta_m[fin_m])
                        meds.append(
                            f"{tag}={float(np.nanmedian(eta_m[fin_m])):.3f}")
                        any_data = True
                if meds:
                    notes.append("model η_med: " + " ".join(meds))
            except Exception as exc:                          # noqa: BLE001
                notes.append(f"model η failed: {exc}")
        else:
            if (self._probe_worker is not None
                    and self._probe_worker.isRunning()):
                notes.append("computing channel model (envelope probe)…")
            else:
                self._probe_btn.show()
                notes.append(
                    "model η: these results carry no probe maps (MP run?) "
                    "— press 'Compute channel model' for a companion "
                    "envelope probe, or re-run the envelope")

        for plane in ("x", "y", "z"):
            mu0_full = np.asarray(scurves[f"mu_{plane}_deg"], dtype=float)
            mub_full = np.asarray(bcurves[f"mu_{plane}_deg"], dtype=float)
            mu0_ok = np.any(np.isfinite(mu0_full))
            mub_ok = np.any(np.isfinite(mub_full))
            if not (mu0_ok and mub_ok):
                # Tell the user *why* this plane is empty.
                if not mu0_ok and not mub_ok:
                    skipped.append(f"{plane}: σ₀ & σ unavailable")
                elif not mu0_ok:
                    skipped.append(f"{plane}: σ₀ unavailable (xy-coupled?)")
                else:
                    skipped.append(f"{plane}: σ unavailable (no β_{plane})")
                continue
            # Per-cell σ₀_k = mu0[boundary_{k+1}] − mu0[boundary_k].
            sigma0_k = np.array([
                mu0_full[boundary_idx[k + 1]] - mu0_full[boundary_idx[k]]
                for k in range(len(boundary_idx) - 1)
            ], dtype=float)
            sigma_k = np.array([
                mub_full[sample_idx[k + 1]] - mub_full[sample_idx[k]]
                for k in range(len(boundary_idx) - 1)
            ], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                eta = np.where(np.abs(sigma0_k) > 1e-6, sigma_k / sigma0_k, np.nan)
            finite = np.isfinite(eta)
            if not finite.any():
                continue
            any_data = True
            eta_f = eta[finite]; cells_f = cells[finite]
            self._rows[plane]["curve"].setData(cells_f, eta_f)
            med = float(np.nanmedian(eta_f))
            notes.append(f"{plane}: η_med = {med:.3f}")
            # y-range encompasses both the data and the η=1 reference.
            ymin = float(np.nanmin(eta_f))
            ymax = float(np.nanmax(eta_f))
            lo = min(0.0, ymin)
            hi = max(1.1, ymax)
            pad = 0.05 * (hi - lo) if hi > lo else 0.1
            self._rows[plane]["plot"].setYRange(lo - pad, hi + pad)
            # x-range covers cell 1..n_repeats with a small margin.
            self._rows[plane]["plot"].setXRange(0.5, len(boundary_idx) - 0.5)

        # If x/y were skipped due to xy-coupling, plot the coupled
        # eigenmode tune depression: η_I = σ_I / σ₀_I, η_II = σ_II /
        # σ₀_II per cell, with σ_I,II from the depressed transfer
        # matrix M_dep_period built by chaining bare element matrices
        # with the SC kick at the recorded σ.  Verified against I=0:
        # η_I = η_II = 1.0 exactly when there's no space charge.
        coupled_msg = ""
        coupled_pending = False
        try:
            # Reuse the σ₀ dict the background worker already computed instead
            # of recomputing structure_phase_advance() synchronously on the UI
            # thread — that rebuilt the full one-period transfer matrix on
            # EVERY refresh (each run / beam-apply / lattice-load) and froze the
            # GUI for seconds on field-map lattices, even while the popup was
            # hidden.
            s_full = sigma0
            # The coupled per-cell walks are heavy (~20 s on a 164-cavity
            # deck): they run in _CoupledWalkWorker, memoised across popups,
            # and only when the popup is actually visible (showEvent
            # re-refreshes on open) so a hidden popup never spawns one.
            got = None
            if s_full.get("coupled_xy") and self.isVisible():
                got = self._get_or_compute_coupled(lattice, ref, period, results)
                if got is None:
                    coupled_pending = True
                    coupled_msg = "computing coupled per-cell tunes in background…"
            if got is not None:
                cpc, bpc = got
                s0_I  = np.asarray(cpc["mu_I_deg"],  dtype=float)
                s0_II = np.asarray(cpc["mu_II_deg"], dtype=float)
                s_I  = np.asarray(bpc["mu_I_deg"],  dtype=float)
                s_II = np.asarray(bpc["mu_II_deg"], dtype=float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    eta_I  = np.where(np.abs(s0_I)  > 1e-6, s_I  / s0_I,  np.nan)
                    eta_II = np.where(np.abs(s0_II) > 1e-6, s_II / s0_II, np.nan)
                cells = np.arange(1, len(s0_I) + 1)
                finI = np.isfinite(eta_I)
                finII = np.isfinite(eta_II)
                if finI.any():
                    self._rows["x"]["curve"].setData(cells[finI], eta_I[finI])
                    eta_f = eta_I[finI]
                    ymin, ymax = float(np.nanmin(eta_f)), float(np.nanmax(eta_f))
                    lo = min(0.0, ymin); hi = max(1.1, ymax)
                    pad = 0.05 * (hi - lo) if hi > lo else 0.1
                    self._rows["x"]["plot"].setYRange(lo - pad, hi + pad)
                    self._rows["x"]["plot"].setXRange(0.5, len(s0_I) + 0.5)
                    self._rows["x"]["plot"].setTitle(
                        "<span style='color:#fbbf24;'>η_I = σ_I / σ₀_I  "
                        "per cell  (coupled mode I)</span>"
                    )
                    any_data = True
                if finII.any():
                    self._rows["y"]["curve"].setData(cells[finII], eta_II[finII])
                    eta_f = eta_II[finII]
                    ymin, ymax = float(np.nanmin(eta_f)), float(np.nanmax(eta_f))
                    lo = min(0.0, ymin); hi = max(1.1, ymax)
                    pad = 0.05 * (hi - lo) if hi > lo else 0.1
                    self._rows["y"]["plot"].setYRange(lo - pad, hi + pad)
                    self._rows["y"]["plot"].setXRange(0.5, len(s0_II) + 0.5)
                    self._rows["y"]["plot"].setTitle(
                        "<span style='color:#fbbf24;'>η_II = σ_II / σ₀_II  "
                        "per cell  (coupled mode II)</span>"
                    )
                    any_data = True
                eI_med = float(np.nanmedian(eta_I[finI])) if finI.any() else float("nan")
                eII_med = float(np.nanmedian(eta_II[finII])) if finII.any() else float("nan")
                I_med = float(np.nanmedian(s0_I)) if np.any(np.isfinite(s0_I)) else float("nan")
                II_med = float(np.nanmedian(s0_II)) if np.any(np.isfinite(s0_II)) else float("nan")
                coupled_msg = (
                    f"xy-coupled — σ₀_I={I_med:.2f}°/σ₀_II={II_med:.2f}°  "
                    f"·  η_I_med={eI_med:.3f}, η_II_med={eII_med:.3f}"
                )
        except Exception as exc:                              # noqa: BLE001
            coupled_msg = f"coupled η failed: {exc}"

        if not any_data:
            msg = "η unavailable — no overlapping σ₀ / σ data."
            if skipped:
                msg += "  ·  " + "  ·  ".join(skipped)
            if coupled_msg:
                mark = "" if coupled_pending else "⚠ "
                msg += "  ·  " + mark + coupled_msg
            msg += "  ·  " + beam_note
            self._info.setText(msg)
            return
        notes.append(beam_note)
        if skipped:
            notes.append("skipped — " + " / ".join(skipped))
        if coupled_msg:
            mark = "" if coupled_pending else "⚠ "
            notes.append(mark + coupled_msg)
        # Stale-results banner.  None-aware (see the phase-advance
        # popup's twin block): banner only when BOTH the run current and
        # the config current are known and differ; 0.0 is data.
        from linac_gen.diagnostics.recorder import run_current_mA
        res_I = run_current_mA(results)
        cfg_I = getattr(cfg, "current", None)
        if (res_I is not None and cfg_I is not None
                and abs(res_I - float(cfg_I)) > 1e-6):
            notes.append(
                f"⚠ STALE: σ run at {res_I:.3f} mA, "
                f"beam_config now {float(cfg_I):.3f} mA — Ctrl+R to re-run"
            )
        if mismatch_msg:
            notes.append(f"⚠ {mismatch_msg} — η unreliable for unmatched beams")
        self._info.setText("  ·  ".join(notes))


#: Single-slot cache of the last computed Hofmann growth chart, keyed by
#: (solver_fingerprint, eps, steps, r_max).  The fingerprint keying is the
#: lesson of the source manuscript's stale-cache incident: a chart is only
#: valid for the physics that produced it.
_HOFMANN_CHART_CACHE: dict = {}


class _HofmannChartWorker(
        __import__("PyQt6.QtCore", fromlist=["QThread"]).QThread):
    """Computes the per-cell stability table + growth-rate chart + optional
    Monte-Carlo instability probabilities off the GUI thread (chart(steps=100)
    ≈ 4 s, steps=200 ≈ 11 s of l=2,3,4 root scans)."""

    from PyQt6.QtCore import pyqtSignal as _Signal
    finished_ok = _Signal(object)
    failed = _Signal(str)
    progress_chunk = _Signal(int, int)         # (chunks done, total)

    def __init__(self, results, period, steps: int = 100,
                 want_prob: bool = False, n_mc: int = 200,
                 r_max: float = 2.2):
        super().__init__()
        # numpy/BLAS on the 544 KB default macOS QThread stack → SIGBUS
        # (house pattern — see workers._MatchWorker).
        self.setStackSize(16 * 1024 * 1024)
        import threading
        self._results = results
        self._period = period
        self._steps = int(steps)
        self._want_prob = bool(want_prob)
        self._n_mc = int(n_mc)
        self._r_max = float(r_max)
        self._stop = threading.Event()

    def request_stop(self):
        self._stop.set()

    def run(self):
        try:
            import warnings as _w

            from linac_gen.analysis.hofmann_dispersion import (
                ChartAborted, DispersionSolver, solver_fingerprint)
            from linac_gen.analysis.hofmann_stability import hofmann_stability
        except Exception as exc:                              # noqa: BLE001
            self.failed.emit(str(exc))
            return
        try:
            with _w.catch_warnings(record=True) as wlist:
                _w.simplefilter("always")
                tab = hofmann_stability(self._results, self._period,
                                        should_stop=self._stop.is_set)
            notes = [str(w.message) for w in wlist]
            chart = None
            eps_used = float("nan")
            if tab["reason"] is None:
                eps_fin = tab["eps_ratio"][np.isfinite(tab["eps_ratio"])]
                eps_used = float(np.median(eps_fin)) if eps_fin.size else 1.0
                if not eps_fin.size:
                    notes.append("no finite per-cell eps_z/eps_x — chart "
                                 "drawn at ASSUMED eps ratio 1.0")
                key = (solver_fingerprint(), round(eps_used, 4),
                       self._steps, self._r_max)
                chart = _HOFMANN_CHART_CACHE.get(key)
                if chart is None:
                    if self._stop.is_set():
                        raise ChartAborted("aborted")
                    chart = DispersionSolver().chart(
                        eps_used, r_max=self._r_max, steps=self._steps,
                        should_stop=self._stop.is_set,
                        progress=self.progress_chunk.emit)
                    _HOFMANN_CHART_CACHE.clear()
                    _HOFMANN_CHART_CACHE[key] = chart
            prob = None
            if self._want_prob and tab["reason"] is None:
                from linac_gen.analysis.hofmann_probabilistic import (
                    instability_probability)
                prob = instability_probability(
                    tab, N_mc=self._n_mc, should_stop=self._stop.is_set)
            self.finished_ok.emit({"tab": tab, "chart": chart, "prob": prob,
                                   "eps": eps_used, "notes": notes})
        except ChartAborted:
            self.failed.emit("aborted")
        except Exception as exc:                              # noqa: BLE001
            self.failed.emit(str(exc))


class _HofmannPopup(_PopupPlot):
    """Channel-tune trajectory on the corrected Hofmann growth-rate chart.

    Axes as in Hofmann et al., PRST-AB 6, 024202 (2003): abscissa k_z/k_x
    (depressed tune ratio), ordinate k_x/k_0x (transverse depression).
    "Compute chart" solves the corrected anisotropic l=2/3/4 KV dispersion
    relations (analysis.hofmann_dispersion, PRE 57, 4713 with the
    manuscript's Eq. (24)/p. 4719/Eq. (41) corrections) on the (R, Y)
    grid at the trajectory's median per-cell ε_z/ε_x and classifies each
    cell: green = valid+stable, red = flagged (γ/ν₀ₓ > 0.01 inside the
    S² ≤ 10 perturbative gate), grey hollow = outside the gate
    (extrapolation), amber ring = fold-risk (bare μ near the 180° fold).
    The optional "legacy bands" overlay draws the old indicative m/n
    heuristic (qualitative only); "P(unstable)" adds per-cell Monte-Carlo
    probabilities under the engineering jitter budget.
    """

    def __init__(self, parent, state):
        super().__init__(parent, "Hofmann stability chart", size=(900, 680))
        self._state = state
        self._worker = None
        self._payload = None
        self._payload_period_idx = -1
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(8)
        pr = QHBoxLayout(); pr.setSpacing(8)
        pr.addWidget(QLabel("Period:"))
        self._combo = QComboBox(); self._combo.setMinimumWidth(280)
        self._combo.currentIndexChanged.connect(self._on_period_changed)
        pr.addWidget(self._combo, stretch=1)
        self._info = QLabel("")
        self._info.setStyleSheet(
            f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO}; font-size:10px;")
        self._info.setWordWrap(True)
        pr.addWidget(self._info, stretch=2)
        v.addLayout(pr)

        cr = QHBoxLayout(); cr.setSpacing(8)
        cr.addWidget(QLabel("Chart steps:"))
        # chart() floors the grid at 100×70, so offering smaller values
        # would only fragment the cache without changing the picture.
        self._steps = QSpinBox(); self._steps.setRange(100, 300)
        self._steps.setValue(100); self._steps.setSingleStep(20)
        self._steps.setToolTip(
            "R-axis resolution of the growth-rate chart.  100 ≈ 4 s, "
            "200 ≈ 11 s (l=2,3,4 root scans, off the GUI thread).")
        cr.addWidget(self._steps)
        self._chk_prob = QCheckBox("P(unstable)")
        self._chk_prob.setToolTip(
            "Per-cell Monte-Carlo probability that γ/ν₀ₓ exceeds 0.01 "
            "under the engineering jitter budget (σ_I=3%, mismatch 10%, "
            "ε-ratio 5%, tunes 2%; N=200 draws, ~0.2 s/cell).")
        cr.addWidget(self._chk_prob)
        self._chk_bands = QCheckBox("legacy bands")
        self._chk_bands.setToolTip(
            "Indicative m/n resonance bands from the pre-solver width "
            "heuristic — qualitative only, superseded by the computed "
            "growth-rate chart.")
        self._chk_bands.toggled.connect(self._on_bands_toggled)
        cr.addWidget(self._chk_bands)
        self._btn = QPushButton("Compute chart")
        self._btn.clicked.connect(self._compute)
        cr.addWidget(self._btn)
        cr.addStretch(1)
        v.addLayout(cr)

        self._plot = _mk_plot(
            "k_z/k_x  vs  k_x/k_0x   (trajectory: one point per cell)", "")
        self._plot.setLabel("bottom", "tune ratio k_z / k_x")
        self._plot.setLabel("left", "tune depression k_x / k_0x")
        # the chart's frame: kept, and restored for every new plot
        fix_plot_range(self._plot, xrange=(0.0, 2.2), yrange=(0.0, 1.05))
        self._image = pg.ImageItem(axisOrder="row-major")
        self._image.setZValue(-10)
        self._plot.addItem(self._image)
        cmap = pg.colormap.get("inferno")
        self._image.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))
        self._band_items: list = []
        self._traj = self._plot.plot(
            pen=curve_pen("#f472b6", width=1.2), symbol="o", symbolSize=9,
            symbolBrush="#f472b6", symbolPen="w")
        self._scatter = pg.ScatterPlotItem(size=11)
        self._scatter.setZValue(5)
        self._plot.addItem(self._scatter)
        v.addWidget(self._plot, stretch=1)
        self._periods: list = []
        self._populate_periods()
        # Bound methods only on the long-lived AppState signals — a
        # lambda here outlives the popup's C++ object and fires on a
        # deleted widget (see the PyQt6 lambda-connection rule).
        state.results_changed.connect(self._on_results_changed)
        state.lattice_changed.connect(self._on_lattice_changed)

    def _on_results_changed(self, results):
        # New run = new physics: a chart/table computed for the previous
        # results must never be rendered as current (a chart is only
        # valid for the physics that produced it).
        self._payload = None
        self._payload_period_idx = -1
        try:
            self.refresh(results)
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_lattice_changed(self, *_a):
        self._payload = None
        self._payload_period_idx = -1
        try:
            self._populate_periods()
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_period_changed(self, *_a):
        # A chart/table computed for another period is stale.
        self._payload = None
        self._payload_period_idx = -1
        self.refresh(self._state.results if self._state else None)

    def _on_bands_toggled(self, *_a):
        try:
            self.refresh(self._state.results if self._state else None)
        except RuntimeError:                                 # C++ side gone
            pass

    def _populate_periods(self):
        from linac_gen.analysis.period_detect import detect_periods
        self._combo.blockSignals(True)
        self._combo.clear()
        self._periods = []
        lat = self._state.lattice if self._state else None
        if lat is not None:
            try:
                self._periods = detect_periods(lat)
            except Exception:                                # noqa: BLE001
                self._periods = []
        for p in self._periods:
            self._combo.addItem(p.label)
        self._combo.blockSignals(False)

    # ------------------------------------------------------------------
    def _resolve_results(self):
        """Probe-bearing results for the current session, or (None, note)."""
        results = self._state.results if self._state else None
        if results is not None and getattr(results, "element_maps_dep", None):
            return results, ""
        # MP results carry no probe maps — reuse the companion envelope
        # probe (shared single-slot cache) when its signature matches.
        lat = self._state.lattice if self._state else None
        cfg = self._state.beam_config if self._state else None
        companion = (_companion_probe_results(lat, cfg)
                     if (lat is not None and cfg is not None) else None)
        if companion is None:
            return None, ""
        return companion, " · companion envelope probe"

    def refresh(self, results):
        """Cheap redraw: trajectory + any cached chart payload.  The
        dispersion solve itself runs only via the Compute button."""
        for it in self._band_items:
            self._plot.removeItem(it)
        self._band_items = []
        self._traj.setData([], [])
        model_note = ""
        if results is None or not getattr(results, "element_maps_dep", None):
            results, model_note = self._resolve_results()
            if results is None:
                self._info.setText(
                    "Needs a probe-bearing envelope run — re-run the "
                    "envelope, or press 'Compute channel model' in the "
                    "Tune-depression popup (the result is shared).")
                return
        if not self._periods:
            self._info.setText("No periodic structure detected.")
            return
        idx = max(0, min(self._combo.currentIndex(), len(self._periods) - 1))
        period = self._periods[idx]
        try:
            from linac_gen.analysis.hofmann import (
                hofmann_trajectory, resonance_bands,
            )
            from linac_gen.analysis.phase_advance import channel_phase_advance
            ch = channel_phase_advance(results, period)
            tr = hofmann_trajectory(ch, results)
        except Exception as exc:                              # noqa: BLE001
            self._info.setText(f"chart failed: {exc}")
            return
        ratio = np.asarray(tr["ratio"], float)
        dep = np.asarray(tr["depression"], float)
        fin = np.isfinite(ratio) & np.isfinite(dep)
        med_dep = float(np.nanmedian(dep[fin])) if fin.any() else 1.0
        if self._chk_bands.isChecked():
            # Legacy indicative bands (pre-solver heuristic), drawn at the
            # trajectory's median depression.
            for band in resonance_bands(tr["emit_ratio"]):
                r0 = band["ratio"]
                w = band["width"](med_dep)
                region = pg.LinearRegionItem(
                    values=(r0 - w, r0 + w), orientation="vertical",
                    movable=False,
                    brush=pg.mkBrush(244, 114, 182, 28),
                    pen=pg.mkPen(244, 114, 182, 60))
                self._plot.addItem(region)
                line = pg.InfiniteLine(
                    r0, angle=90,
                    pen=pg.mkPen("#f472b6", width=1,
                                 style=Qt.PenStyle.DashLine),
                    label=band["label"],
                    labelOpts={"position": 0.95, "color": "#f472b6"})
                self._plot.addItem(line)
                self._band_items += [region, line]
        if fin.any():
            self._traj.setData(ratio[fin], dep[fin])
        er = tr["emit_ratio"]
        er_txt = f"{er:.2f}" if np.isfinite(er) else "n/a"
        base_info = (f"transverse = {tr['transverse_label']} · "
                     f"ε_z/ε_x(entrance) = {er_txt}{model_note}")
        if self._payload is not None and self._payload_period_idx == idx:
            self._apply_payload(base_info)
        else:
            self._scatter.setData([])
            self._image.clear()
            self._info.setText(
                base_info + " · press 'Compute chart' for the corrected "
                "l=2/3/4 growth-rate chart + per-cell flags")

    # ------------------------------------------------------------------
    def _compute(self):
        if self._worker is not None and self._worker.isRunning():
            return
        results, _ = self._resolve_results()
        if results is None:
            self._info.setText(
                "Needs a probe-bearing envelope run — re-run the envelope, "
                "or press 'Compute channel model' in the Tune-depression "
                "popup (the result is shared).")
            return
        if not self._periods:
            self._info.setText("No periodic structure detected.")
            return
        idx = max(0, min(self._combo.currentIndex(), len(self._periods) - 1))
        self._payload = None
        self._payload_period_idx = idx
        self._btn.setEnabled(False)
        self._btn.setText("Computing…")
        self._worker = _HofmannChartWorker(
            results, self._periods[idx],
            steps=self._steps.value(),
            want_prob=self._chk_prob.isChecked())
        self._worker.finished_ok.connect(self._on_chart_done)
        self._worker.failed.connect(self._on_chart_failed)
        self._worker.progress_chunk.connect(self._on_chart_progress)
        self._worker.start()

    def _on_chart_progress(self, done, total):
        try:
            self._btn.setText(f"Computing… {done}/{total}")
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_chart_done(self, payload):
        try:
            if self.sender() is not self._worker:
                return           # stale delivery from a superseded worker
            self._btn.setEnabled(True)
            self._btn.setText("Compute chart")
            self._payload = payload
            self.refresh(self._state.results if self._state else None)
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_chart_failed(self, msg):
        try:
            if self.sender() is not self._worker:
                return           # stale delivery from a superseded worker
            self._btn.setEnabled(True)
            self._btn.setText("Compute chart")
            if msg != "aborted":
                self._info.setText(f"chart failed: {msg}")
        except RuntimeError:                                 # C++ side gone
            pass

    def _apply_payload(self, base_info: str):
        """Render the worker payload: heatmap + classified cells."""
        p = self._payload
        tab = p["tab"]
        if tab["reason"] is not None:
            self._scatter.setData([])
            self._image.clear()
            self._info.setText(f"{base_info} · {tab['reason']}")
            return
        if p["chart"] is not None:
            r_arr, y_arr, G = p["chart"]
            g_hi = float(np.nanmax(G)) if np.isfinite(G).any() else 0.0
            self._image.setImage(G, autoLevels=False,
                                 levels=(0.0, max(g_hi, 1e-3)))
            self._image.setRect(pg.QtCore.QRectF(
                float(r_arr[0]), float(y_arr[0]),
                float(r_arr[-1] - r_arr[0]), float(y_arr[-1] - y_arr[0])))
        spots = []
        R, Y = tab["R"], tab["Y"]
        for k in range(len(tab["cells"])):
            if not (np.isfinite(R[k]) and np.isfinite(Y[k])):
                continue
            if tab["flagged"][k]:
                brush = pg.mkBrush("#ef4444")
            elif tab["valid"][k]:
                brush = pg.mkBrush("#22c55e")
            else:
                brush = pg.mkBrush(0, 0, 0, 0)               # hollow: S²>gate
            pen = (pg.mkPen("#f59e0b", width=2) if tab["fold_risk"][k]
                   else pg.mkPen("w", width=0.6))
            spots.append({"pos": (float(R[k]), float(Y[k])), "brush": brush,
                          "pen": pen, "symbol": "o", "size": 11})
        self._scatter.setData(spots)
        eps_txt = (f"{p['eps']:.2f}" if np.isfinite(p["eps"]) else "n/a")
        prob_txt = ""
        if p["prob"] is not None and np.isfinite(p["prob"]).any():
            prob_txt = f" · max P(unstable) = {np.nanmax(p['prob']):.2f}"
        note_txt = f" · {p['notes'][0]}" if p["notes"] else ""
        self._info.setText(
            f"{base_info} · chart at ε_z/ε_x = {eps_txt} · flags "
            f"{tab['n_flagged']}/{tab['n_valid']} valid cells "
            f"(γ/ν₀ₓ > {tab['threshold']:g}, S² ≤ {tab['s2_gate']:g}; grey "
            f"hollow = extrapolated, amber ring = fold risk){prob_txt} · "
            f"solver {tab['solver_fingerprint']}{note_txt}")


class _FootprintWorker(
        __import__("PyQt6.QtCore", fromlist=["QThread"]).QThread):
    from PyQt6.QtCore import pyqtSignal as _Signal
    finished_ok = _Signal(object)
    failed = _Signal(str)
    progress_turn = _Signal(int, int)          # (turns done, total)

    def __init__(self, lattice, ref, period, initial, current,
                 n_turns: int = 128, n_particles: int = 60):
        super().__init__()
        # numpy/BLAS on the 544 KB default macOS QThread stack → SIGBUS
        # (house pattern — see workers._MatchWorker).
        self.setStackSize(16 * 1024 * 1024)
        import threading
        self._args = (lattice, ref, period, initial, current)
        self._n_turns = int(n_turns)
        self._n_particles = int(n_particles)
        self._stop = threading.Event()

    def request_stop(self):
        self._stop.set()

    def run(self):
        if not _acquire_walk_lock(self._stop.is_set):
            return
        try:
            self._run_locked()
        finally:
            _WALK_LOCK.release()

    def _run_locked(self):
        try:
            from linac_gen.analysis.footprint import tune_footprint
            lat, ref, period, initial, current = self._args
            out = tune_footprint(lat, ref, period, initial, current,
                                 n_turns=self._n_turns,
                                 n_particles=self._n_particles,
                                 should_stop=self._stop.is_set,
                                 progress=self.progress_turn.emit)
            self.finished_ok.emit(out)
        except Exception as exc:                              # noqa: BLE001
            self.failed.emit(str(exc))


class _FootprintPopup(_PopupPlot):
    """Frozen-SC incoherent tune footprint (see analysis.footprint —
    2-D Gaussian-equivalent frozen field, real nonlinear transport)."""

    def __init__(self, parent, state):
        super().__init__(parent, "Tune footprint (frozen SC)",
                         size=(860, 640))
        self._state = state
        self._worker = None
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(8)
        pr = QHBoxLayout(); pr.setSpacing(8)
        pr.addWidget(QLabel("Period:"))
        self._combo = QComboBox(); self._combo.setMinimumWidth(240)
        pr.addWidget(self._combo, stretch=1)
        # Compute budget: cost = turns × particles × per-turn transport;
        # field-map cells (RK4) are ~two orders costlier per turn than
        # hard-edge cells, so the budget must be user-visible (the old
        # hardwired 256×120 ran >20 min on the PIP-II HWR cell).
        pr.addWidget(QLabel("Turns:"))
        self._turns = QSpinBox(); self._turns.setRange(32, 2048)
        self._turns.setValue(128); self._turns.setSingleStep(32)
        self._turns.setToolTip(
            "FFT tune resolution ≈ 360°/turns per cell.  128 → ~2.8°.")
        pr.addWidget(self._turns)
        pr.addWidget(QLabel("Particles:"))
        self._nparts = QSpinBox(); self._nparts.setRange(12, 600)
        self._nparts.setValue(60); self._nparts.setSingleStep(12)
        self._nparts.setToolTip(
            "Amplitude-ladder size (3 rays: x / y / diagonal).")
        pr.addWidget(self._nparts)
        self._btn = QPushButton("Compute footprint")
        self._btn.clicked.connect(self._compute)
        pr.addWidget(self._btn)
        v.addLayout(pr)
        self._info = QLabel(
            "Tracks a test distribution repeatedly through the cell with "
            "the SC field frozen from the first pass — per-particle tunes "
            "via NAFF-lite.  Cost scales with turns × particles; field-map "
            "cells are far costlier per turn than hard-edge cells.")
        self._info.setStyleSheet(
            f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO}; font-size:10px;")
        self._info.setWordWrap(True)
        v.addWidget(self._info)
        self._plot = _mk_plot("per-particle tunes (deg per cell)", "")
        self._plot.setLabel("bottom", "μ_x (deg)")
        self._plot.setLabel("left", "μ_y (deg)")
        self._scatter = pg.ScatterPlotItem(size=7, pen=pg.mkPen("w", width=0.4))
        self._plot.addItem(self._scatter)
        v.addWidget(self._plot, stretch=1)
        self._periods: list = []
        self._populate_periods()
        # Bound method only (long-lived AppState signal ↔ destroyable
        # popup — the PyQt6 lambda-connection rule).
        state.lattice_changed.connect(self._on_lattice_changed)

    def _on_lattice_changed(self, *_a):
        try:
            self._populate_periods()
        except RuntimeError:                                 # C++ side gone
            pass

    def refresh(self, results):                              # noqa: ARG002
        """Popup contract: ``_open_popup`` calls ``refresh(results)`` on
        every open (a missing method surfaces as a warning dialog before
        the popup shows).  The footprint re-tracks the cell only when the
        user presses Compute — nothing is plotted from ``results`` — so
        this just keeps the button state coherent."""
        if self._worker is not None and self._worker.isRunning():
            return                          # keep the "computing…" state
        lat = self._state.lattice if self._state else None
        self._btn.setEnabled(lat is not None)

    def _populate_periods(self):
        from linac_gen.analysis.period_detect import detect_periods
        self._combo.clear()
        self._periods = []
        lat = self._state.lattice if self._state else None
        if lat is not None:
            try:
                self._periods = detect_periods(lat)
            except Exception:                                # noqa: BLE001
                self._periods = []
        for p in self._periods:
            self._combo.addItem(p.label)

    def _compute(self):
        state = self._state
        cfg = state.beam_config if state else None
        lat = state.lattice if state else None
        if lat is None or cfg is None or not self._periods:
            self._info.setText("Load a lattice and set a beam config first.")
            return
        idx = max(0, min(self._combo.currentIndex(), len(self._periods) - 1))
        period = self._periods[idx]
        try:
            ref, initial = _beam_inputs_from_config(cfg)
        except Exception as exc:                              # noqa: BLE001
            self._info.setText(f"setup failed: {exc}")
            return
        n_turns = int(self._turns.value())
        n_parts = int(self._nparts.value())
        self._btn.setEnabled(False)
        self._info.setText(
            f"Computing matched Σ + record pass ({n_turns} turns × "
            f"{n_parts} particles)…")
        self._worker = _FootprintWorker(
            lat, ref, period, initial, float(getattr(cfg, "current", 0.0)),
            n_turns=n_turns, n_particles=n_parts)
        self._worker.finished_ok.connect(self._done)
        self._worker.failed.connect(self._fail)
        self._worker.progress_turn.connect(self._progress)
        self._worker.start()

    def _progress(self, done: int, total: int):
        if done == 0:
            self._info.setText(
                f"Matched Σ + field tape done — tracking turn 1/{total}…")
        else:
            self._info.setText(f"Tracking — turn {done}/{total}…")

    def _done(self, out):
        self._btn.setEnabled(True)
        qx = np.asarray(out["qx"], float) * 360.0
        qy = np.asarray(out["qy"], float) * 360.0
        amp = (np.asarray(out["ax_sigma"], float)
               + np.asarray(out["ay_sigma"], float))
        fin = np.isfinite(qx) & np.isfinite(qy)
        if not fin.any():
            self._info.setText("No finite tunes — beam lost?")
            return
        a = amp[fin]
        a_norm = (a - a.min()) / max(a.max() - a.min(), 1e-12)
        spots = [{"pos": (float(qx[fin][i]), float(qy[fin][i])),
                  "brush": pg.mkBrush(56 + int(180 * a_norm[i]),
                                      189 - int(120 * a_norm[i]), 248, 200)}
                 for i in range(int(fin.sum()))]
        rearm_autorange(self)              # a new result: a new plot
        self._scatter.setData(spots)
        self._info.setText(
            f"core μ_x={out['mu_x_core_deg']:.2f}° μ_y="
            f"{out['mu_y_core_deg']:.2f}° · spread(max−min) "
            f"x: {np.nanmax(qx[fin]) - np.nanmin(qx[fin]):.2f}° · "
            f"{out['model']} · color = launch amplitude")

    def _fail(self, msg):
        self._btn.setEnabled(True)
        self._info.setText(f"footprint failed: {msg}")


class _SccWorker(
        __import__("PyQt6.QtCore", fromlist=["QThread"]).QThread):
    """Runs the LEBT gas-neutralisation analysis (and the optional pressure
    scan) off the GUI thread — the computed-balance mode solves a nonlinear
    Poisson-Boltzmann fixed point per slice."""

    from PyQt6.QtCore import pyqtSignal as _Signal
    finished_ok = _Signal(object)
    failed = _Signal(str)

    def __init__(self, results, lattice, kwargs, scan_pressures=None,
                 mode="analysis", beam_config=None):
        super().__init__()
        # numpy on the 544 KB default macOS QThread stack -> SIGBUS
        # (house pattern — see workers._MatchWorker).
        self.setStackSize(16 * 1024 * 1024)
        import threading
        self._results = results
        self._lattice = lattice
        self._kwargs = dict(kwargs)
        self._scan = list(scan_pressures) if scan_pressures else None
        self._mode = mode
        self._beam_config = beam_config
        self._stop = threading.Event()

    def request_stop(self):
        self._stop.set()

    def run(self):
        try:
            import warnings as _w

            from linac_gen.analysis.scc.driver import scc_analysis
        except Exception as exc:                              # noqa: BLE001
            self.failed.emit(str(exc))
            return
        try:
            with _w.catch_warnings(record=True) as wlist:
                _w.simplefilter("always")
                if self._mode == "iterate":
                    from linac_gen.analysis.scc.iterate import (
                        scc_self_consistent,
                    )
                    out = scc_self_consistent(
                        self._lattice, self._beam_config,
                        should_stop=self._stop.is_set, **self._kwargs)
                    payload = {"kind": "iterate", "out": out}
                elif self._scan is None:
                    out = scc_analysis(self._results, self._lattice,
                                       should_stop=self._stop.is_set,
                                       **self._kwargs)
                    payload = {"kind": "analysis", "out": out}
                else:
                    rows = []
                    for p_mbar in self._scan:
                        if self._stop.is_set():
                            raise RuntimeError("aborted")
                        kw = dict(self._kwargs, pressure_mbar=float(p_mbar))
                        a = scc_analysis(self._results, self._lattice,
                                         should_stop=self._stop.is_set,
                                         **kw)
                        if a["reason"] is not None:
                            raise RuntimeError(a["reason"])
                        rows.append({
                            "pressure_mbar": float(p_mbar),
                            "tau_scc_us": a["tau_scc_global_us"],
                            "mean_fc": a["mean_fc"],
                            "transmission_gas_pct":
                                a["transmission_gas_pct"],
                            "phi_min_V": a["phi_min_V"],
                        })
                    payload = {"kind": "scan", "rows": rows}
            payload["warnings"] = [str(w.message) for w in wlist]
            self.finished_ok.emit(payload)
        except RuntimeError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:                              # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _SccPopup(_PopupPlot):
    """LEBT space-charge compensation (residual-gas neutralisation).

    DC/continuous results only — the mirror of the Hofmann popup's
    bunched-only guard.  Ports the author's standalone SCC tool's
    analysis layer (linac_gen.analysis.scc): gas library + calibrated
    cross sections, tau_scc, the self-consistent Poisson-Boltzmann
    steady-state balance ("Computed" mode) or an assumed eta, exact f_c
    build-up, on-axis beam potential, residual-gas stripping/capture
    loss, and suggested SpaceChargeComp card factors with export and a
    confirm-gated Apply.
    """

    _PMIN_EXP, _PMAX_EXP = -7.0, -4.0        # log10(mbar) slider range

    def __init__(self, parent, state):
        super().__init__(parent, "LEBT compensation (SCC)", size=(1060, 720))
        from PyQt6.QtWidgets import QDoubleSpinBox, QSlider
        self._state = state
        self._worker = None
        self._payload = None
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(8)

        r1 = QHBoxLayout(); r1.setSpacing(8)
        r1.addWidget(QLabel("Gas:"))
        self._gas = QComboBox()
        from linac_gen.analysis.scc.driver import GAS_CHOICES
        for g in GAS_CHOICES:
            self._gas.addItem(g)
        r1.addWidget(self._gas)
        r1.addWidget(QLabel("Pressure:"))
        self._p_slider = QSlider(Qt.Orientation.Horizontal)
        self._p_slider.setRange(0, 1000)
        self._p_slider.setValue(self._pressure_to_slider(8.0e-6))
        self._p_slider.setFixedWidth(180)
        self._p_slider.valueChanged.connect(self._on_pressure_moved)
        r1.addWidget(self._p_slider)
        self._p_label = QLabel("")
        self._p_label.setStyleSheet(
            f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO}; font-size:10px;")
        r1.addWidget(self._p_label)
        self._on_pressure_moved()
        r1.addWidget(QLabel("T:"))
        self._temp = QDoubleSpinBox(); self._temp.setRange(100.0, 600.0)
        self._temp.setValue(300.0); self._temp.setSuffix(" K")
        r1.addWidget(self._temp)
        r1.addStretch(1)
        v.addLayout(r1)

        r2 = QHBoxLayout(); r2.setSpacing(8)
        r2.addWidget(QLabel("Mode:"))
        self._mode = QComboBox()
        self._mode.addItem("Computed — f_c from balance")
        self._mode.addItem("Assumed — eta set below")
        self._mode.currentIndexChanged.connect(self._on_mode_changed)
        r2.addWidget(self._mode)
        r2.addWidget(QLabel("eta steady:"))
        self._eta = QDoubleSpinBox(); self._eta.setRange(0.0, 1.0)
        self._eta.setSingleStep(0.01); self._eta.setValue(0.92)
        self._eta.setEnabled(False)
        self._eta.setToolTip("Used by Assumed mode only; the Computed "
                             "balance derives eta from the gas physics.")
        r2.addWidget(self._eta)
        r2.addWidget(QLabel("T_trapped:"))
        self._ttrap = QDoubleSpinBox(); self._ttrap.setRange(0.5, 20.0)
        self._ttrap.setValue(3.0); self._ttrap.setSuffix(" eV")
        r2.addWidget(self._ttrap)
        self._chk_taper = QCheckBox("end taper")
        self._chk_taper.setChecked(True)
        self._chk_taper.setToolTip(
            "Phenomenological extractor/RFQ-repeller axial-escape taper "
            "(floor 0.25 over the first/last 15% of the line).")
        r2.addWidget(self._chk_taper)
        r2.addWidget(QLabel("t:"))
        self._tbuild = QDoubleSpinBox(); self._tbuild.setRange(0.0, 10000.0)
        self._tbuild.setValue(0.0); self._tbuild.setSuffix(" \u00b5s")
        self._tbuild.setToolTip("f_c build-up time; 0 = steady state.")
        r2.addWidget(self._tbuild)
        self._btn = QPushButton("Compute")
        self._btn.clicked.connect(self._compute)
        r2.addWidget(self._btn)
        self._btn_scan = QPushButton("Pressure scan")
        self._btn_scan.clicked.connect(self._compute_scan)
        r2.addWidget(self._btn_scan)
        self._btn_iter = QPushButton("Iterate")
        self._btn_iter.setToolTip(
            "Self-consistent card factors: repeatedly re-run the ENVELOPE "
            "on a working copy with damped SPACE_CHARGE_COMP cards until "
            "f_c stops moving.  The one-shot Compute uses beam sizes "
            "tracked at the run's own space-charge state — a first "
            "iteration, not the fixed point.  Needs the Beam tab set to "
            "a continuous (DC) beam; the loaded lattice is not modified.")
        self._btn_iter.clicked.connect(self._start_iterate)
        r2.addWidget(self._btn_iter)
        self._btn_export = QPushButton("Export cards")
        self._btn_export.clicked.connect(self._export_cards)
        self._btn_export.setEnabled(False)
        r2.addWidget(self._btn_export)
        self._btn_apply = QPushButton("Apply to lattice\u2026")
        self._btn_apply.clicked.connect(self._apply_cards)
        self._btn_apply.setEnabled(False)
        r2.addWidget(self._btn_apply)
        r2.addStretch(1)
        v.addLayout(r2)

        r3 = QHBoxLayout(); r3.setSpacing(8)
        self._chk_cleared = QCheckBox("cleared region — elements")
        self._chk_cleared.setToolTip(
            "Force f_c toward a residual value over an element range "
            "(ion clearing: a biased chopper/kicker sweeps the "
            "compensating ions out, as in the PXIE LEBT's un-neutralised "
            "section downstream of solenoid 2).  Range is INCLUSIVE and "
            "indexed against the loaded lattice.")
        self._chk_cleared.toggled.connect(self._on_cleared_toggled)
        r3.addWidget(self._chk_cleared)
        from PyQt6.QtWidgets import QSpinBox
        self._cl_from = QSpinBox(); self._cl_to = QSpinBox()
        for sp in (self._cl_from, self._cl_to):
            sp.setRange(0, 0)
            sp.setEnabled(False)
            r3.addWidget(sp)
            if sp is self._cl_from:
                r3.addWidget(QLabel("→"))
        r3.addWidget(QLabel("residual f_c:"))
        self._cl_resid = QDoubleSpinBox()
        self._cl_resid.setRange(0.0, 1.0)
        self._cl_resid.setSingleStep(0.05)
        self._cl_resid.setValue(0.0)
        self._cl_resid.setEnabled(False)
        r3.addWidget(self._cl_resid)
        r3.addStretch(1)
        v.addLayout(r3)
        self._sync_cleared_range()

        self._info = QLabel("")
        self._info.setStyleSheet(
            f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO}; font-size:10px;")
        self._info.setWordWrap(True)
        v.addWidget(self._info)

        grid = QGridLayout(); grid.setSpacing(6)
        self._plot_fc = _mk_plot("neutralisation f_c(z)", "")
        self._plot_fc.setLabel("bottom", "z", units="m")
        # f_c is a fraction: keep 0 … 1
        fix_plot_range(self._plot_fc, yrange=(0.0, 1.05))
        self._c_fc = self._plot_fc.plot(pen=curve_pen("#34d399", width=2.0),
                                        name="f_c")
        self._c_eta = self._plot_fc.plot(
            pen=pg.mkPen("#fbbf24", width=1.2,
                         style=Qt.PenStyle.DashLine), name="eta_ss")
        self._plot_phi = _mk_plot("on-axis beam potential \u03c6(z)", "")
        self._plot_phi.setLabel("bottom", "z", units="m")
        self._plot_phi.setLabel("left", "\u03c6", units="V")
        self._c_phi = self._plot_phi.plot(pen=curve_pen("#38bdf8", width=2.0))
        self._plot_tau = _mk_plot("\u03c4_scc(z)", "")
        self._plot_tau.setLabel("bottom", "z", units="m")
        self._plot_tau.setLabel("left", "\u03c4_scc", units="\u00b5s")
        self._c_tau = self._plot_tau.plot(pen=curve_pen("#f472b6", width=2.0))
        self._plot_loss = _mk_plot("residual-gas beam survival", "")
        self._plot_loss.setLabel("bottom", "z", units="m")
        self._plot_loss.setLabel("left", "survival", units="%")
        self._c_loss = self._plot_loss.plot(pen=curve_pen("#f87171", width=2.0))
        grid.addWidget(self._plot_fc, 0, 0)
        grid.addWidget(self._plot_phi, 0, 1)
        grid.addWidget(self._plot_tau, 1, 0)
        grid.addWidget(self._plot_loss, 1, 1)
        v.addLayout(grid, stretch=1)

        # Bound methods only on long-lived AppState signals (lambda rule).
        state.results_changed.connect(self._on_results_changed)
        state.lattice_changed.connect(self._on_lattice_changed)

    # ------------------------------------------------------------------
    def _pressure_to_slider(self, p_mbar: float) -> int:
        import math as _m
        x = (_m.log10(max(p_mbar, 1e-30)) - self._PMIN_EXP) / (
            self._PMAX_EXP - self._PMIN_EXP)
        return int(round(1000 * min(max(x, 0.0), 1.0)))

    def _slider_to_pressure(self) -> float:
        x = self._p_slider.value() / 1000.0
        return 10.0 ** (self._PMIN_EXP
                        + x * (self._PMAX_EXP - self._PMIN_EXP))

    def _on_pressure_moved(self, *_a):
        try:
            self._p_label.setText(f"{self._slider_to_pressure():.1e} mbar")
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_mode_changed(self, *_a):
        try:
            self._eta.setEnabled(self._mode.currentIndex() == 1)
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_results_changed(self, results):
        self._payload = None
        try:
            self._btn_export.setEnabled(False)
            self._btn_apply.setEnabled(False)
            for c in (self._c_fc, self._c_eta, self._c_phi, self._c_tau,
                      self._c_loss):
                c.setData([], [])
            self.refresh(results)
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_lattice_changed(self, *_a):
        self._payload = None
        try:
            self._btn_export.setEnabled(False)
            self._btn_apply.setEnabled(False)
            self._sync_cleared_range()
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_cleared_toggled(self, on):
        try:
            for w in (self._cl_from, self._cl_to, self._cl_resid):
                w.setEnabled(bool(on))
        except RuntimeError:                                 # C++ side gone
            pass

    def _sync_cleared_range(self):
        lat = self._state.lattice if self._state else None
        n_el = len(lat.elements) if lat is not None else 0
        hi = max(0, n_el - 1)
        for sp in (self._cl_from, self._cl_to):
            sp.setMaximum(hi)
        self._chk_cleared.setEnabled(n_el > 0)
        if n_el == 0:
            self._chk_cleared.setChecked(False)

    # ------------------------------------------------------------------
    def refresh(self, results):
        """Popup contract: cheap; the analysis runs via Compute."""
        from linac_gen.analysis.scc.driver import is_continuous_results
        if results is None:
            self._info.setText("Run a DC/continuous envelope or MP "
                               "simulation of the LEBT first.")
            return
        if not is_continuous_results(results):
            self._info.setText(
                "Bunched-beam results: this analysis applies to "
                "DC/continuous (LEBT) transport — for bunched beams use "
                "the Hofmann stability chart instead.")
            return
        if self._payload is None:
            self._info.setText(
                "DC results loaded \u00b7 choose gas / pressure / mode and "
                "press Compute for the neutralisation analysis")

    def _beam_kwargs(self) -> dict:
        cfg = self._state.beam_config if self._state else None
        species = str(getattr(cfg, "species", "H-") or "H-")
        cur = getattr(cfg, "current", None)
        return dict(
            species=species,
            current_mA=(float(cur) if cur is not None else None),
            gas=self._gas.currentText(),
            pressure_mbar=self._slider_to_pressure(),
            temperature_K=float(self._temp.value()),
            mode=("computed" if self._mode.currentIndex() == 0
                  else "assumed"),
            eta_assumed=float(self._eta.value()),
            trapped_temp_eV=float(self._ttrap.value()),
            taper=self._chk_taper.isChecked(),
            build_up_us=(float(self._tbuild.value())
                         if self._tbuild.value() > 0 else None),
        ) | ({"cleared_regions": [[min(self._cl_from.value(),
                                      self._cl_to.value()),
                                  max(self._cl_from.value(),
                                      self._cl_to.value())]],
              "cleared_residual": float(self._cl_resid.value())}
             if self._chk_cleared.isChecked() else {})

    def _start_worker(self, scan=None):
        if self._worker is not None and self._worker.isRunning():
            return
        from linac_gen.analysis.scc.driver import is_continuous_results
        results = self._state.results if self._state else None
        if results is None or not is_continuous_results(results):
            self.refresh(results)
            return
        lat = self._state.lattice if self._state else None
        self._btn.setEnabled(False)
        self._btn_scan.setEnabled(False)
        self._btn_iter.setEnabled(False)
        self._btn.setText("Computing\u2026")
        self._worker = _SccWorker(results, lat, self._beam_kwargs(),
                                  scan_pressures=scan)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _compute(self):
        self._start_worker()

    def _compute_scan(self):
        import numpy as _np
        self._start_worker(scan=list(_np.logspace(self._PMIN_EXP,
                                                  self._PMAX_EXP, 13)))

    def _start_iterate(self):
        # Deliberately NOT gated on session results: the iterator runs its
        # own envelopes, and Apply nulls state.results \u2014 the button must
        # survive that.  Gates on a DC beam config + a lattice instead.
        if self._worker is not None and self._worker.isRunning():
            return
        state = self._state
        cfg = getattr(state, "beam_config", None) if state else None
        lat = state.lattice if state else None
        if lat is None or cfg is None:
            self._info.setText("self-consistent SCC needs a loaded lattice "
                               "and a beam configuration")
            return
        if not getattr(cfg, "continuous", False):
            self._info.setText(
                "self-consistent SCC needs a DC beam \u2014 enable continuous "
                "beam in the Beam tab")
            return
        kwargs = self._beam_kwargs()
        # The iterator tracks at the Beam-tab current; the run-recorded
        # value each iteration is identical by construction, so passing
        # current_mA would be redundant at best.
        kwargs.pop("current_mA", None)
        self._btn.setEnabled(False)
        self._btn_scan.setEnabled(False)
        self._btn_iter.setEnabled(False)
        self._btn_iter.setText("Iterating\u2026")
        self._worker = _SccWorker(None, lat, kwargs, mode="iterate",
                                  beam_config=cfg)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_done(self, payload):
        try:
            if self.sender() is not self._worker:
                return
            self._btn.setEnabled(True)
            self._btn_scan.setEnabled(True)
            self._btn_iter.setEnabled(True)
            self._btn.setText("Compute")
            self._btn_iter.setText("Iterate")
            if payload["kind"] in ("analysis", "iterate"):
                self._payload = payload["out"]
                self._render_analysis()
                if (payload["kind"] == "iterate"
                        and payload["out"].get("reason") is None):
                    it = payload["out"].get("iterate") or {}
                    line = (f"self-consistent in {it.get('n_iter', 0)} "
                            "iterations"
                            if it.get("converged") else
                            f"NOT converged after {it.get('n_iter', 0)} "
                            "iterations — factors are the last damped set")
                    self._info.setText(self._info.text() + f" · {line}")
            else:
                self._render_scan(payload["rows"])
        except RuntimeError:                                 # C++ side gone
            pass

    def _on_failed(self, msg):
        try:
            if self.sender() is not self._worker:
                return
            self._btn.setEnabled(True)
            self._btn_scan.setEnabled(True)
            self._btn_iter.setEnabled(True)
            self._btn.setText("Compute")
            self._btn_iter.setText("Iterate")
            # substring, not equality: a stop landing mid-analysis raises
            # "SCC analysis aborted" — still a user-initiated abort
            if "aborted" not in msg:
                self._info.setText(f"SCC analysis failed: {msg}")
        except RuntimeError:                                 # C++ side gone
            pass

    def _render_analysis(self):
        a = self._payload
        if a is None:
            return
        if a["reason"] is not None:
            self._info.setText(a["reason"])
            return
        rearm_autorange(self)              # a new result: a new plot
        # restore the z axes (a pressure scan relabels them)
        for pl in (self._plot_fc, self._plot_phi, self._plot_tau,
                   self._plot_loss):
            pl.setLabel("bottom", "z", units="m")
        z = a["z_m"]
        self._c_fc.setData(z, a["fc"])
        self._c_eta.setData(z, a["eta_ss"])
        self._c_phi.setData(z, a["phi_V"])
        tau = np.where(np.isfinite(a["tau_scc_us"]), a["tau_scc_us"], np.nan)
        self._c_tau.setData(z, tau)
        self._c_loss.setData(z, a["survival_gas"] * 100.0)
        self._btn_export.setEnabled(bool(a["scc_cards"]))
        self._btn_apply.setEnabled(bool(a["scc_cards"])
                                   and self._state is not None
                                   and self._state.lattice is not None)
        tau_txt = ("\u221e" if not np.isfinite(a["tau_scc_global_us"])
                   else f"{a['tau_scc_global_us']:.1f} \u00b5s")
        t_txt = ("steady state" if a["build_up_us"] is None
                 else f"t = {a['build_up_us']:g} \u00b5s")
        cleared = ""
        if a.get("cleared_regions"):
            regs = ", ".join(f"{r[0]}\u2013{r[1]}"
                             for r in a["cleared_regions"])
            cleared = (f" \u00b7 cleared el {regs} \u2192 f_c\u2248"
                       f"{a['cleared_residual']:g}")
            if not a.get("cleared_resolved", True):
                cleared += " (UNRESOLVED \u2014 enable record_substeps)"
        notes = f" \u00b7 {a['notes'][0]}" if a["notes"] else ""
        self._info.setText(
            f"f_c source: {a['fc_source']} \u00b7 {t_txt} \u00b7 "
            f"\u03c4_scc = {tau_txt} \u00b7 \u27e8f_c\u27e9 = "
            f"{a['mean_fc']:.3f} \u00b7 \u03c6\u2080 = "
            f"{a['phi_min_V']:.0f}\u2026{a['phi_max_V']:.0f} V \u00b7 "
            f"gas transmission {a['transmission_gas_pct']:.2f}% \u00b7 "
            f"ion mass {a['mean_ion_mass_amu']:.1f} u{cleared}{notes}")

    def _render_scan(self, rows):
        rearm_autorange(self)              # a new result: a new plot
        p = np.array([r["pressure_mbar"] for r in rows])
        self._c_fc.setData(np.log10(p), np.array([r["mean_fc"]
                                                  for r in rows]))
        self._c_eta.setData([], [])
        self._c_phi.setData(np.log10(p), np.array([r["phi_min_V"]
                                                   for r in rows]))
        self._c_tau.setData(np.log10(p), np.array([r["tau_scc_us"]
                                                   for r in rows]))
        self._c_loss.setData(np.log10(p),
                             np.array([r["transmission_gas_pct"]
                                       for r in rows]))
        for pl in (self._plot_fc, self._plot_phi, self._plot_tau,
                   self._plot_loss):
            pl.setLabel("bottom", "log\u2081\u2080 pressure (mbar)")
        self._info.setText(
            f"pressure scan at current settings ({len(rows)} points, "
            "x-axis: log\u2081\u2080 mbar) \u00b7 press Compute to return "
            "to the z-profiles")

    # ------------------------------------------------------------------
    def _apply_cards(self):
        a = self._payload
        state = self._state
        if not a or a.get("reason") or state is None or state.lattice is None:
            return
        cards = a["scc_cards"]
        lat = state.lattice
        from linac_gen.elements.space_charge_comp import SpaceChargeComp
        n_old = sum(isinstance(e, SpaceChargeComp) for e in lat.elements)
        resp = QMessageBox.question(
            self, "Apply SCC factors",
            f"Insert {len(cards)} SPACE_CHARGE_COMP cards into the loaded "
            f"lattice (replacing {n_old} existing ones)?\n\n"
            "Current results will be cleared — re-run the envelope/MP "
            "simulation to track with the computed compensation, and save "
            "the deck to persist the cards.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        if resp != QMessageBox.StandardButton.Ok:
            return
        from linac_gen.analysis.scc.apply import apply_scc_cards
        apply_scc_cards(lat, cards)
        state.set_lattice(lat, path=state.lattice_path)
        self._info.setText(
            f"applied {len(cards)} SPACE_CHARGE_COMP cards "
            f"({a['fc_source']}) — re-run to use them; save the deck to "
            "persist")

    def _export_cards(self):
        a = self._payload
        if not a or a.get("reason"):
            return
        from PyQt6.QtWidgets import QApplication
        from linac_gen.analysis.scc.driver import suggested_scc_deck_lines
        text = "\n".join(suggested_scc_deck_lines(a)) + "\n"
        QApplication.clipboard().setText(text)
        self._info.setText(
            f"{len(a['scc_cards'])} SPACE_CHARGE_COMP lines copied to the "
            "clipboard")


def _beam_mean_energy(results):
    """The beam's mean kinetic energy along s (MeV): the reference particle's
    energy plus the centroid's ΔW, both recorded per row.  None when the
    results carry no centroid, or one with ΔW = 0 at every row (the mean
    is then the reference energy itself)."""
    if results is None:
        return None
    w = np.asarray(getattr(results, "ref_w_kin", []), dtype=float)
    cen = getattr(results, "centroid", None)
    try:
        c = np.asarray(cen if cen is not None else [], dtype=float)
    except (TypeError, ValueError):
        return None
    if (w.size == 0 or c.ndim != 2 or c.shape[0] != w.size
            or c.shape[1] < 6 or not np.any(c[:, 5])):
        return None
    return w + c[:, 5]


def _energy_tooltip(results) -> str:
    """The Energy tile's tooltip: its number is the reference particle's
    energy; the beam's mean energy differs from it by the centroid's ΔW."""
    note = ("The number is the reference particle's kinetic energy at the "
            "end of the lattice: the energy the RF phases are referred to.")
    if getattr(results, "x_domain", "s") == "turn":
        note = ("A ring run: the number is the reference particle's kinetic "
                "energy on the last turn.")
    w = (np.asarray(getattr(results, "ref_w_kin", []), dtype=float)
         if results is not None else np.empty(0))
    if w.size == 0:
        return note
    lines = [f"reference particle  {w[-1]:.4f} MeV"]
    mean = _beam_mean_energy(results)
    if mean is not None:
        lines.append(f"beam mean  {mean[-1]:.4f} MeV  "
                     f"({(mean[-1] - w[-1]) * 1e3:+.1f} keV)")
    return "\n".join(lines) + "\n\n" + note


def _sigma_tooltip(results) -> str:
    """The Σ tile's sparkline: the largest correlation between two planes."""
    from linac_gen.analysis.sigma_terms import largest_coupling
    turn = getattr(results, "x_domain", "s") == "turn"
    along = "turn by turn" if turn else "along s"
    note = ("The curve is the largest correlation |r| between two planes "
            f"(x–y, x–z, y–z) {along}: 0 means uncoupled, 1 fully coupled.\n"
            f"Click for all 21 terms of the Σ matrix {along}.")
    c = None if results is None else largest_coupling(results)
    if c is None:
        return note
    fin = np.isfinite(c)
    if not fin.any():
        return note
    k = int(np.nanargmax(c))
    s = np.asarray(results.s, dtype=float) * (1.0 if turn else 1e-3)
    where = f"on turn {int(round(s[k]))}" if turn else f"at s = {s[k]:.3f} m"
    return (f"largest between planes  {c[k]:.3f}  {where}\n"
            f"at the end  {c[fin][-1]:.3f}\n\n" + note)


#: Tile tooltips that depend on the results: key -> fn(results) -> str.
_TILE_TOOLTIPS = {"energy": _energy_tooltip, "sigma": _sigma_tooltip}

#: Tiles whose end value is shown without a trend against the start
#: (a correlation that starts near 0 gives a meaningless percentage).
_NO_TREND_TILES = frozenset({"sigma"})


class _EnergyPopup(_PopupPlot):
    def __init__(self, parent):
        super().__init__(parent, "Energy · γ · Transmission", size=(1000, 620))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._pw = _mk_plot("W_kin", "MeV")
        self._pg = _mk_plot("γ")
        self._pt = _mk_plot("Transmission", "%")
        fix_plot_range(self._pt, yrange=(0.0, 102.0))   # percent: keep 0 … 100
        for p in (self._pg, self._pt):
            p.setXLink(self._pw)
        self._cw = filled_curve(self._pw, theme.ACCENT, name="reference particle")
        # the beam's mean energy (reference + centroid ΔW), drawn only when
        # it differs from the reference somewhere
        self._cm = self._pw.plot(
            [], [], name="beam mean",
            pen=pg.mkPen(theme.WARN, width=1.6, style=Qt.PenStyle.DashLine))
        self._list_mean(False)
        self._cg = filled_curve(self._pg, "#a78bfa")
        self._ct = filled_curve(self._pt, "#4ade80", fill_alpha=48)
        for p in (self._pw, self._pg, self._pt):
            v.addWidget(p, stretch=1)
        self.attach_lattice_strip(self._pw)

    def _list_mean(self, on: bool) -> None:
        """Keep the "beam mean" legend entry only while that curve has data."""
        leg = self._pw.getPlotItem().legend
        if leg is None:
            return
        listed = any(sample.item is self._cm for sample, _label in leg.items)
        if on and not listed:
            leg.addItem(self._cm, "beam mean")
        elif listed and not on:
            leg.removeItem(self._cm)

    def refresh(self, results):
        self._cm.setData([], [])
        self._list_mean(False)
        if results is None:
            for c in (self._cw, self._cg, self._ct): c.setData([], [])
            return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        def arr(a): return np.asarray(getattr(results, a, []), dtype=float)
        def pair(c, v):
            if s.size and v.size == s.size: c.setData(s, v)
        pair(self._cw, arr("ref_w_kin"))
        mean = _beam_mean_energy(results)
        if mean is not None and s.size == mean.size:
            self._cm.setData(s, mean)
            self._list_mean(True)
        pair(self._cg, arr("ref_gamma"))
        pair(self._ct, arr("transmission"))


class _LossPopup(_PopupPlot):
    def __init__(self, parent):
        super().__init__(parent, "Loss", size=(900, 500))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._p = _mk_plot("Cumulative loss", "%")
        self._c = filled_curve(self._p, "#f87171", fill_alpha=80)
        v.addWidget(self._p)

    def refresh(self, results):
        if results is None: self._c.setData([], []); return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        tr = np.asarray(getattr(results, "transmission", []), dtype=float)
        if s.size and tr.size == s.size:
            self._c.setData(s, 100 - tr)
        elif s.size:
            # Envelope mode tracks no losses; transmission is implicitly
            # 100% throughout, so cumulative loss is 0% along the line.
            self._c.setData(s, np.zeros_like(s))


class _PartranComparePopup(_PopupPlot):
    """Side-by-side overlay of HELIX and a TraceWin partran.out file.

    Top control row: file picker, axis selector (σ_x / σ_y / σ_φ /
    ε_x / ε_y / W), and a "clear overlay" button.  Below: two stacked
    plots — top is the absolute curves (HELIX solid, TraceWin dashed),
    bottom is the per-step relative difference (HELIX − TW) / TW.
    """

    _AXES = [
        ("sigma_x_mm",     "σ_x",    "mm",     "sigma_x"),
        ("sigma_y_mm",     "σ_y",    "mm",     "sigma_y"),
        ("sigma_phi_deg",  "σ_φ",    "deg",    "sigma_phi"),
        ("emit_x_mm_mrad", "ε_x",    "mm·mrad","emit_x"),
        ("emit_y_mm_mrad", "ε_y",    "mm·mrad","emit_y"),
        ("emit_z_deg_MeV", "ε_z",    "deg·MeV","emit_z"),
        ("ref_W_MeV",      "W",      "MeV",    "ref_w_kin"),
    ]

    def __init__(self, parent, state: AppState):
        super().__init__(parent,
                         "Compare with TraceWin partran",
                         size=(1100, 760))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        # Control row.
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        from PyQt6.QtWidgets import QComboBox, QPushButton
        load_btn = QPushButton("Open partran.out…")
        load_btn.clicked.connect(self._on_load)
        ctrl.addWidget(load_btn)
        clear_btn = QPushButton("Clear overlay")
        clear_btn.clicked.connect(self._on_clear)
        ctrl.addWidget(clear_btn)
        ctrl.addSpacing(20)
        ctrl.addWidget(QLabel("axis:"))
        self._axis = QComboBox()
        for _, label, units, _src in self._AXES:
            self._axis.addItem(f"{label}  ({units})", userData=label)
        self._axis.currentIndexChanged.connect(self._on_axis_changed)
        ctrl.addWidget(self._axis)
        ctrl.addStretch(1)
        self._status = QLabel("no overlay loaded")
        self._status.setStyleSheet(f"color:{theme.TEXT_2}; font-size:11px;")
        ctrl.addWidget(self._status)
        v.addLayout(ctrl)
        # Two stacked plots.
        self._p_abs = _mk_plot("HELIX vs TraceWin", "")
        self._p_diff = _mk_plot("(HELIX − TW) / TW", "%")
        self._p_diff.setXLink(self._p_abs)
        self._c_helix = self._p_abs.plot(
            pen=pg.mkPen(theme.ACCENT, width=2.0), name="HELIX")
        self._c_tw = self._p_abs.plot(
            pen=pg.mkPen("#f97316", width=1.6,
                          style=Qt.PenStyle.DashLine), name="TraceWin")
        self._p_abs.addLegend(offset=(-10, 10))
        self._c_diff = self._p_diff.plot(
            pen=pg.mkPen("#a78bfa", width=1.4))
        v.addWidget(self._p_abs, stretch=2)
        v.addWidget(self._p_diff, stretch=1)

    def _on_load(self):
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        fname, _ = QFileDialog.getOpenFileName(
            self, "Open TraceWin partran.out", "",
            "Partran output (*.out *.txt);;All files (*.*)")
        if not fname:
            return
        try:
            from linac_gen.io.tracewin_outputs import read_partran_out
            data = read_partran_out(fname)
        except Exception as exc:
            QMessageBox.critical(self, "Read failed", str(exc))
            return
        self._state.partran_overlay = data
        n = int(np.asarray(data.get("s_m", [])).size)
        self._status.setText(f"loaded {n} rows from {fname}")
        rearm_autorange(self)              # a new file: a new plot
        self._redraw()

    def _on_clear(self):
        self._state.partran_overlay = None
        self._status.setText("no overlay loaded")
        rearm_autorange(self)
        self._redraw()

    def _on_axis_changed(self, *_args):
        rearm_autorange(self)              # another quantity: a new plot
        self._redraw()

    def refresh(self, results):
        self._redraw()

    def _redraw(self):
        results = self._state.results
        ovl = self._state.partran_overlay
        sel = self._axis.currentData()
        # Find the axis spec.
        spec = next((a for a in self._AXES if a[1] == sel), self._AXES[0])
        ovl_key, label, units, helix_attr = spec
        # HELIX curve.
        if results is None:
            self._c_helix.setData([], [])
        else:
            s_h = np.asarray(getattr(results, "s", []), dtype=float) * 1e-3
            y_h = np.asarray(getattr(results, helix_attr, []), dtype=float)
            if s_h.size and y_h.size == s_h.size:
                self._c_helix.setData(s_h, y_h)
            else:
                self._c_helix.setData([], [])
        # TraceWin overlay.
        if ovl is None:
            self._c_tw.setData([], [])
            self._c_diff.setData([], [])
            self._p_abs.setLabel("left", label, units=units)
            self._p_abs.setLabel("bottom", "s", units="m")
            return
        s_t = np.asarray(ovl.get("s_m", []), dtype=float)
        y_t = np.asarray(ovl.get(ovl_key, []), dtype=float)
        if s_t.size and y_t.size == s_t.size:
            self._c_tw.setData(s_t, y_t)
        else:
            self._c_tw.setData([], [])
        self._p_abs.setLabel("left", label, units=units)
        self._p_abs.setLabel("bottom", "s", units="m")
        # Relative difference (HELIX − TW) / TW × 100, resampled onto the
        # HELIX s-grid.  Use linear interpolation on the TW curve.
        if (results is not None and s_h.size and y_h.size == s_h.size and
                s_t.size and y_t.size == s_t.size):
            try:
                y_t_interp = np.interp(s_h, s_t, y_t)
                with np.errstate(divide="ignore", invalid="ignore"):
                    diff = 100.0 * (y_h - y_t_interp) / np.where(
                        y_t_interp != 0, y_t_interp, np.nan)
                self._c_diff.setData(s_h, diff)
            except Exception:
                self._c_diff.setData([], [])
        else:
            self._c_diff.setData([], [])
        self._p_diff.setLabel("bottom", "s", units="m")


class _HaloPopup(_PopupPlot):
    """Halo parameter H = ⟨u⁴⟩/⟨u²⟩² − 1 vs s, both transverse planes.

    H = 0 for a uniformly distributed core (round waterbag); H = 2 for a
    Gaussian; H ≫ 2 means heavy non-Gaussian tails.  The popup overlays
    the x- and y-plane traces with shared x-axis so a halo growth event
    is visible against the matching σ growth in the rms popup.
    """

    def __init__(self, parent):
        super().__init__(parent, "Halo parameter  —  H_x · H_y vs s",
                         size=(960, 540))
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._p = _mk_plot("Halo H = ⟨u⁴⟩/⟨u²⟩² − 1", "")
        self._cx = self._p.plot(pen=pg.mkPen("#60a5fa", width=2.0),
                                 name="H_x")
        self._cy = self._p.plot(pen=pg.mkPen("#f472b6", width=2.0),
                                 name="H_y")
        # Reference horizontal lines at H=0 (uniform) and H=2 (Gaussian).
        self._p.addLine(y=0.0, pen=pg.mkPen("#475569",
                                             width=1.0,
                                             style=Qt.PenStyle.DashLine))
        self._p.addLine(y=2.0, pen=pg.mkPen("#94a3b8",
                                             width=1.0,
                                             style=Qt.PenStyle.DashLine))
        self._p.addLegend(offset=(-10, 10))
        self._p.plot([], [], pen=pg.mkPen("#60a5fa", width=2.0), name="H_x")
        self._p.plot([], [], pen=pg.mkPen("#f472b6", width=2.0), name="H_y")
        v.addWidget(self._p)
        self.attach_lattice_strip(self._p)

    def refresh(self, results):
        if results is None:
            self._cx.setData([], []); self._cy.setData([], []); return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        hx = np.asarray(getattr(results, "halo_x", []), dtype=float)
        hy = np.asarray(getattr(results, "halo_y", []), dtype=float)
        if s.size and hx.size == s.size:
            self._cx.setData(s, hx)
        else:
            self._cx.setData([], [])
        if s.size and hy.size == s.size:
            self._cy.setData(s, hy)
        else:
            self._cy.setData([], [])


class _ApertureLossPopup(_PopupPlot):
    """Per-particle loss locations overlaid on the aperture profile.

    Two stacked plots (x and y).  Solid envelope lines trace the bore
    radius rx(s)/ry(s); orange scatter dots mark each (s_loss, x_loss)
    or (s_loss, y_loss) where a particle hit the aperture.  A side
    table groups losses by element so hot spots are obvious at a glance.
    """

    def __init__(self, parent, state: AppState):
        super().__init__(parent,
                         "Aperture-profile losses  —  per-particle hit map",
                         size=(1200, 760))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # Top half: two stacked s-vs-{x,y} plots with aperture envelope.
        plots_row = QHBoxLayout(); plots_row.setSpacing(8)
        plots_col = QVBoxLayout(); plots_col.setSpacing(6)
        self._px = _mk_plot("x   (mm)", "mm")
        self._py = _mk_plot("y   (mm)", "mm")
        self._py.setXLink(self._px)
        # Aperture envelope curves (thick, dim).
        self._ap_x = self._px.plot(pen=pg.mkPen("#f97316", width=2.0))
        self._ap_x_neg = self._px.plot(pen=pg.mkPen("#f97316", width=2.0))
        self._ap_y = self._py.plot(pen=pg.mkPen("#f97316", width=2.0))
        self._ap_y_neg = self._py.plot(pen=pg.mkPen("#f97316", width=2.0))
        # Loss-location scatter (small bright orange dots).
        self._loss_x = pg.ScatterPlotItem(
            pen=pg.mkPen("#fde047", width=0.5),
            brush=pg.mkBrush("#facc15"), size=5, pxMode=True,
        )
        self._loss_y = pg.ScatterPlotItem(
            pen=pg.mkPen("#fde047", width=0.5),
            brush=pg.mkBrush("#facc15"), size=5, pxMode=True,
        )
        self._px.addItem(self._loss_x)
        self._py.addItem(self._loss_y)
        plots_col.addWidget(self._px); plots_col.addWidget(self._py)
        plots_row.addLayout(plots_col, stretch=3)

        # Right side: per-element loss summary list.
        from PyQt6.QtWidgets import QListWidget
        self._summary = QListWidget()
        self._summary.setStyleSheet(
            f"QListWidget {{ background:{theme.BG_INSET}; "
            f"border:1px solid {theme.BORDER_1}; border-radius:3px; "
            f"color:{theme.TEXT_0}; font-family:{theme.FONT_MONO}; "
            f"font-size:11px; padding:4px; }}"
        )
        self._summary.setMinimumWidth(260)
        plots_row.addWidget(self._summary, stretch=1)
        v.addLayout(plots_row, stretch=1)

        self._status = QLabel("")
        self._status.setStyleSheet(f"color:{theme.TEXT_2}; font-size:11px;")
        v.addWidget(self._status)

    def refresh(self, results):
        # Aperture envelope from the live lattice.
        from linac_gen.analysis.aperture_profile import aperture_profile
        lat = self._state.lattice
        if lat is not None:
            try:
                s_mm, rx, ry = aperture_profile(lat)
                self._ap_x.setData(s_mm, rx)
                self._ap_x_neg.setData(s_mm, -rx)
                self._ap_y.setData(s_mm, ry)
                self._ap_y_neg.setData(s_mm, -ry)
            except Exception:
                pass
        # Per-particle loss table: prefer the results-level attachment
        # (present on live MP runs AND runs reloaded from HDF5 — the
        # beam reference below exists only on live runs, so reloaded
        # runs used to show "No losses recorded" despite having them).
        beam = getattr(results, "beam", None) if results is not None else None
        table = getattr(results, "loss_table", None) \
            if results is not None else None
        if (table is None or len(table) == 0) and beam is not None:
            table = getattr(beam, "loss_table", None)
        self._summary.clear()
        if table is None or len(table) == 0:
            for sc in (self._loss_x, self._loss_y):
                sc.setData([], [])
            self._status.setText(
                "No losses recorded.  Run a multi-particle simulation "
                "with apertures (Aperture / DIAG_APERTURE) for hit "
                "locations.")
            return
        s_loss = np.asarray(table["s"]).astype(float)
        x_loss = np.asarray(table["x"]).astype(float)
        y_loss = np.asarray(table["y"]).astype(float)
        elem = np.asarray(table["element_name"]).astype(str)
        self._loss_x.setData(s_loss, x_loss)
        self._loss_y.setData(s_loss, y_loss)
        # Group by element — with beam power in WATTS when the average
        # current is known (energies at the LOSS point; peak current ×
        # duty from the beam config, each launched macroparticle
        # carrying I_avg/n_macro).
        n_macro = int(getattr(results, "n_macro", 0) or
                      (int(beam.lost.size) if beam is not None else 0))
        cfg = self._state.beam_config
        cur = float(getattr(cfg, "current", 0.0) or 0.0) if cfg else 0.0
        duty = float(getattr(cfg, "duty_cycle", 100.0) or 100.0) \
            if cfg else 100.0
        n_total = int(len(table))
        power_txt = ""
        if n_macro > 0 and cur > 0:
            from linac_gen.analysis.loss_power import (loss_power_profile,
                                                       loss_power_table)
            tab = loss_power_table(table, current_mA=cur, duty_pct=duty,
                                   n_macro=n_macro)
            for r in tab:
                pct = 100.0 * int(r["n_lost"]) / max(n_total, 1)
                w = float(r["watts"])
                w_str = (f"{w/1e3:.2f} kW" if w >= 1e3 else f"{w:.3g} W")
                self._summary.addItem(
                    f"{str(r['element_name']):<28} {int(r['n_lost']):>6}"
                    f"  ({pct:5.1f} %)  {w_str:>10}")
            _, wpm = loss_power_profile(table, current_mA=cur,
                                        duty_pct=duty, n_macro=n_macro,
                                        s_end_mm=float(s_loss.max()) + 1.0)
            lost_w = float(tab["watts"].sum())
            lost_str = (f"{lost_w/1e3:.2f} kW" if lost_w >= 1e3
                        else f"{lost_w:.3g} W")
            power_txt = (f"  |  lost {lost_str} at I_avg="
                         f"{cur*duty/100.0:.3g} mA, peak "
                         f"{float(wpm.max()):.3g} W/m (1 W/m hands-on)")
        else:
            from collections import Counter
            counts = Counter(elem.tolist())
            for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                pct = 100.0 * n / max(n_total, 1)
                self._summary.addItem(f"{name:<28} {n:>6}  ({pct:5.1f} %)")
        self._status.setText(
            f"{n_total} particle losses across "
            f"{len(np.unique(elem))} elements "
            f"(s ∈ [{float(s_loss.min()):.0f}, "
            f"{float(s_loss.max()):.0f}] mm)" + power_txt
        )


class _LossPowerPopup(_PopupPlot):
    """Beam-loss power: W/m profile vs s + exit-plane power density.

    Top: lineal loss density in 1 m bins (energies at the LOSS point,
    average current = peak × duty from the beam config) with the ~1 W/m
    hands-on-maintenance criterion drawn as a dashed reference.
    Bottom: W/cm² heat map of the SURVIVING beam on the terminal plane
    (dump face / window / foil) — needs the final particle distribution,
    so it fills on live MP runs (reloaded runs keep the W/m profile).
    """

    def __init__(self, parent, state: AppState):
        super().__init__(parent,
                         "Loss power  —  W/m profile and exit-plane W/cm²",
                         size=(1150, 780))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        self._p = _mk_plot("loss density", "W/m")
        self._p.setLabel("bottom", "s", units="mm")
        self._curve = self._p.plot(
            stepMode="center", fillLevel=0.0, brush=(248, 113, 113, 90),
            pen=pg.mkPen("#f87171", width=1.4))
        self._handson = pg.InfiniteLine(
            pos=1.0, angle=0,
            pen=pg.mkPen("#facc15", width=1.2,
                         style=Qt.PenStyle.DashLine))
        self._p.addItem(self._handson)
        v.addWidget(self._p, stretch=3)
        self.attach_lattice_strip(self._p)

        self._plane = _mk_plot("y", "mm")
        self._plane.setLabel("bottom", "x", units="mm")
        self._plane.setAspectLocked(True)
        self._image = pg.ImageItem(axisOrder="row-major")
        self._plane.addItem(self._image)
        from linac_gen_gui.interphase.plots.plot_style import _density_colormap
        self._image.setLookupTable(
            _density_colormap().getLookupTable(0.0, 1.0, 256))
        v.addWidget(self._plane, stretch=4)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        v.addWidget(self._status)

    def refresh(self, results):
        self._curve.setData([], [])
        self._image.clear()
        if results is None:
            self._status.setText("No results.")
            return
        beam = getattr(results, "beam", None)
        table = getattr(results, "loss_table", None)
        if (table is None or len(table) == 0) and beam is not None:
            table = getattr(beam, "loss_table", None)
        n_macro = int(getattr(results, "n_macro", 0) or
                      (int(beam.lost.size) if beam is not None else 0))
        cfg = self._state.beam_config
        cur = float(getattr(cfg, "current", 0.0) or 0.0) if cfg else 0.0
        duty = float(getattr(cfg, "duty_cycle", 100.0) or 100.0) \
            if cfg else 100.0
        if n_macro <= 0:
            self._status.setText(
                "No per-particle loss record.  Envelope runs track no "
                "losses — use a multi-particle run.  Result files "
                "written before HELIX stored the loss record also lack "
                "it: re-run to populate this view.")
            return
        if cur <= 0:
            self._status.setText(
                "Beam current is zero — loss power is undefined.  Set a "
                "beam current on the Beam tab and re-run.")
            return
        from linac_gen.analysis.loss_power import (loss_power_profile,
                                                   loss_power_table,
                                                   plane_power_density)
        parts = []
        if table is not None and len(table):
            # Bin to the FULL span: histogram range must cover every
            # recorded loss, not just the last recorder step, or losses
            # past the end are silently dropped from the profile.
            s_arr = np.asarray(getattr(results, "s", []), dtype=float)
            s_end = max(float(s_arr[-1]) if s_arr.size else 0.0,
                        float(np.asarray(table["s"]).max())) + 1.0
            centers, wpm = loss_power_profile(
                table, current_mA=cur, duty_pct=duty, n_macro=n_macro,
                s_end_mm=s_end)
            half = 0.5 * (centers[1] - centers[0]) if centers.size > 1 \
                else 500.0
            edges = np.concatenate([centers - half, [centers[-1] + half]])
            self._curve.setData(edges, wpm)
            # Exact total from the table (binning-independent).
            lost_w = float(loss_power_table(
                table, current_mA=cur, duty_pct=duty,
                n_macro=n_macro)["watts"].sum())
            parts.append(f"lost {lost_w/1e3:.2f} kW" if lost_w >= 1e3
                         else f"lost {lost_w:.3g} W")
            parts.append(f"peak {float(wpm.max()):.3g} W/m "
                         "(dashed line: 1 W/m hands-on)")
        else:
            parts.append("no losses recorded")
        # Exit-plane power density from the surviving beam (live runs).
        alive = beam.alive_particles if beam is not None else None
        w_hist = getattr(results, "ref_w_kin", None)
        if alive is not None and len(alive) and w_hist is not None \
                and len(w_hist):
            # PER-PARTICLE energies (W_ref + ΔW, column 5): truthful when
            # the bunch carries an energy offset from the reference.
            w_ref = float(np.asarray(w_hist)[-1])
            H, xe, ye = plane_power_density(
                alive[:, 0], alive[:, 2],
                energy_mev=w_ref + alive[:, 5],
                current_mA=cur, duty_pct=duty, n_macro=n_macro, bins=64)
            self._image.setImage(H.T, autoLevels=True)
            self._image.setRect(pg.QtCore.QRectF(
                float(xe[0]), float(ye[0]),
                float(xe[-1] - xe[0]), float(ye[-1] - ye[0])))
            parts.append(f"exit plane peak {float(H.max()):.3g} W/cm² "
                         f"({len(alive)} macroparticles)")
        else:
            parts.append("exit-plane map needs the final distribution "
                         "(live MP run)")
        self._status.setText(
            f"I_avg = {cur*duty/100.0:.3g} mA ({cur:g} mA × {duty:g}% "
            "duty)  |  " + "  |  ".join(parts))


class _IbsPopup(_PopupPlot):
    """Intra-beam stripping (H⁻ only) — Lebedev arXiv:1207.5492.

    Computes per-step IBS loss curves from the existing tracking results.
    Has its OWN duty-factor setting (independent of ``BeamConfig.duty_cycle``)
    persisted to QSettings — IBS radiation budgets are usually evaluated
    at a different duty point than the run's beam current.
    """

    _QSETTINGS_GROUP = "linac_gen/ibs"

    def __init__(self, parent, state: AppState):
        super().__init__(parent, "Intra-beam stripping  —  H⁻ losses",
                         size=(1100, 800))
        from PyQt6.QtCore import QSettings
        from PyQt6.QtWidgets import (
            QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
        )
        self._state = state
        self._settings = make_settings("linac_gen", "linac_gen_gui")

        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # ----- top control row ---------------------------------------------
        ctrl = QHBoxLayout(); ctrl.setSpacing(14)

        f1 = QFormLayout(); f1.setSpacing(4)
        self._duty_spin = QDoubleSpinBox()
        self._duty_spin.setRange(0.0, 1.0)
        self._duty_spin.setDecimals(4)
        self._duty_spin.setSingleStep(0.01)
        self._duty_spin.setValue(float(self._settings.value(
            f"{self._QSETTINGS_GROUP}/duty_factor", 0.02, type=float)))
        self._duty_spin.setToolTip(
            "IBS duty factor (independent of the BeamConfig duty cycle).\n"
            "Multiplies the W/m and integral-W curves only.")
        f1.addRow("IBS duty factor", self._duty_spin)
        ctrl.addLayout(f1)

        f2 = QFormLayout(); f2.setSpacing(4)
        self._curr_spin = QDoubleSpinBox()
        self._curr_spin.setRange(0.0, 1000.0)
        self._curr_spin.setDecimals(4)
        self._curr_spin.setSingleStep(0.1)
        self._curr_spin.setSuffix(" mA")
        # Default to whatever the active run used.
        cfg = getattr(state, "beam_config", None)
        self._curr_spin.setValue(float(getattr(cfg, "current", 5.0))
                                  if cfg is not None else 5.0)
        f2.addRow("Peak current", self._curr_spin)
        ctrl.addLayout(f2)

        f3 = QFormLayout(); f3.setSpacing(4)
        self._theta_combo = QComboBox()
        self._theta_combo.addItem("dp/p (paper)", userData="dp_over_p")
        self._theta_combo.addItem("dv/v (Ostiguy)", userData="dv_over_v")
        self._theta_combo.setToolTip(
            "Longitudinal coordinate inside the radical of Lebedev Eq. (7).\n"
            "Paper convention is dp/p; Ostiguy's script substitutes dv/v.")
        f3.addRow("θ_s convention", self._theta_combo)
        ctrl.addLayout(f3)

        self._chk_nonconst = QCheckBox("Non-constant σ_strip")
        self._chk_nonconst.setToolTip(
            "Use the per-step β-dependent σ_H from Eq. (8) instead of a\n"
            "constant σ_max (~the plateau value).  Recommended outside the\n"
            "plateau (PIP-II SC linac: β ≳ 0.5).")
        ctrl.addWidget(self._chk_nonconst)
        ctrl.addStretch(1)
        v.addLayout(ctrl)

        # ----- summary line -------------------------------------------------
        self._summary = QLabel("—")
        self._summary.setStyleSheet(
            f"color:{theme.TEXT_2}; font-size:12px; padding:2px 0;")
        v.addWidget(self._summary)

        # ----- four stacked plots, x-linked --------------------------------
        self._p_rate = _mk_plot("Local fractional loss", "1/m")
        self._p_pwr  = _mk_plot("Local power loss", "W/m")
        self._p_iL   = _mk_plot("Cumulative fractional loss", "")
        self._p_iP   = _mk_plot("Cumulative power loss", "W")
        for p in (self._p_pwr, self._p_iL, self._p_iP):
            p.setXLink(self._p_rate)
        self._p_rate.setLogMode(False, True)
        self._c_rate = self._p_rate.plot(pen=curve_pen("#f87171"),
                                         name="dN/N/ds")
        self._c_pwr  = filled_curve(self._p_pwr, "#fbbf24", name="dP/ds")
        self._c_iL   = self._p_iL.plot(pen=curve_pen("#a3e635"),
                                       name="∫ dN/N")
        self._c_iP   = filled_curve(self._p_iP, "#60a5fa", name="∫ dP")
        for p in (self._p_rate, self._p_pwr, self._p_iL, self._p_iP):
            p.setLabel("bottom", "s", units="m")
            v.addWidget(p, stretch=1)

        # ----- in-plot diagnostic overlay (visible only on guard branches) -
        self._overlay = pg.TextItem(
            "", anchor=(0.5, 0.5), color="#fca5a5",
            border=pg.mkPen("#7f1d1d", width=1),
            fill=pg.mkBrush(20, 20, 30, 220),
        )
        # html lets us bump font-size; pyqtgraph TextItem accepts setHtml.
        self._overlay.setVisible(False)
        # Add to the rate-plot's central viewbox.
        self._p_rate.addItem(self._overlay, ignoreBounds=True)

        # ----- wire control changes to recompute ---------------------------
        self._duty_spin.valueChanged.connect(self._on_controls_changed)
        self._curr_spin.valueChanged.connect(self._on_controls_changed)
        self._theta_combo.currentIndexChanged.connect(self._on_controls_changed)
        self._chk_nonconst.toggled.connect(self._on_controls_changed)

    # ------------------------------------------------------------------
        self.attach_lattice_strip(self._p_rate, scale=1e-3)   # s in m
    def _on_controls_changed(self, *args) -> None:
        # Persist the duty factor independently of any BeamConfig.
        self._settings.setValue(f"{self._QSETTINGS_GROUP}/duty_factor",
                                 float(self._duty_spin.value()))
        rearm_autorange(self)              # other inputs: a new plot
        self.refresh(self._state.results)

    def _show_overlay(self, html: str) -> None:
        """Display a centered diagnostic message and clear all curves."""
        for c in (self._c_rate, self._c_pwr, self._c_iL, self._c_iP):
            c.setData([], [])
        self._overlay.setHtml(
            f"<div style='font-size:14pt; color:#fca5a5; "
            f"padding:10px; line-height:1.4'>{html}</div>"
        )
        vb = self._p_rate.getViewBox()
        # Anchor the overlay at the centre of the current view; pin it
        # there with a sigRangeChanged hook so panning doesn't move it.
        rng = vb.viewRange()
        cx = 0.5 * (rng[0][0] + rng[0][1])
        cy = 0.5 * (rng[1][0] + rng[1][1])
        self._overlay.setPos(cx, cy)
        self._overlay.setVisible(True)

    def _hide_overlay(self) -> None:
        self._overlay.setVisible(False)

    def refresh(self, results) -> None:
        cfg = getattr(self._state, "beam_config", None)
        if cfg is None or results is None:
            self._summary.setText("Run a tracking simulation first.")
            self._show_overlay(
                "No tracking results yet.<br>"
                "Click <b>Run</b> in the Beam tab, then re-open this popup.")
            return
        if getattr(cfg, "species", None) != "H-":
            self._summary.setText(
                f"IBS analysis applies only to H⁻ beams; current species = "
                f"{cfg.species!r}.")
            self._show_overlay(
                f"IBS applies to <b>H⁻ beams only</b>.<br>"
                f"Current species: <code>{cfg.species!r}</code>.<br>"
                f"Switch Species → <b>H-</b> in the Beam tab, click "
                f"<b>Apply</b>, and re-run.")
            return
        # Need σ-matrix entries (1,1)/(3,3) and σ_W to compute θ's.
        sm = getattr(results, "sigma_matrix", None)
        if sm is None or len(sm) == 0:
            self._summary.setText(
                "Tracking results do not include σ_matrix — re-run with "
                "diagnostics enabled to populate σ_x', σ_y'.")
            self._show_overlay(
                "σ-matrix missing from results.<br>"
                "Re-run tracking with diagnostics enabled.")
            return

        from linac_gen.analysis.intrabeam_stripping import ibs_loss
        try:
            out = ibs_loss(
                results, cfg,
                duty_factor=float(self._duty_spin.value()),
                current_mA=float(self._curr_spin.value()),
                non_constant_xs=bool(self._chk_nonconst.isChecked()),
                theta_z_convention=str(self._theta_combo.currentData()),
            )
        except Exception as exc:
            self._summary.setText(f"IBS calculation failed: {exc}")
            self._show_overlay(
                f"IBS computation failed:<br><code>{exc}</code><br><br>"
                f"Re-run tracking after the latest fix; if persistent, "
                f"check that <code>mass_mev</code> and "
                f"<code>ref_frequency</code> are populated on Results.")
            return

        s_m = out.s
        # Plot positive-only loss rate on log axis; pyqtgraph drops <=0.
        rate = np.where(out.loss_rate_per_m > 0,
                        out.loss_rate_per_m, np.nan)
        self._c_rate.setData(s_m, rate)
        self._c_pwr.setData(s_m, out.power_loss_per_m_W)
        self._c_iL.setData(s_m, out.integral_loss)
        self._c_iP.setData(s_m, out.integral_power_loss_W)
        self._hide_overlay()

        n_str = (f"{out.n_per_bunch:.3e}"
                  if np.isfinite(out.n_per_bunch) else "—")
        self._summary.setText(
            f"DF = {out.duty_factor:.3g}   I_peak = {out.current_mA:.3f} mA   "
            f"N/bunch = {n_str}   total loss = "
            f"{out.integral_loss[-1]:.3e}   total ⟨P⟩ = "
            f"{out.integral_power_loss_W[-1]:.3f} W   "
            f"({'non-const σ' if out.non_constant_xs else 'const σ_max'}, "
            f"θ_s = {out.theta_z_convention.replace('_over_', '/')})"
        )


class _EnsemblePopup(_PopupPlot):
    """Error-study ensemble plots: σ_x, σ_y mean ± std envelopes plus a
    transmission histogram across all Monte Carlo seeds.

    Reads ``state.error_study_results`` populated by the Error Study tab.
    Renders nothing if no study has run yet (placeholder banner).
    """

    def __init__(self, parent, state: AppState):
        super().__init__(parent, "Error study  —  ensemble σ envelopes",
                         size=(1100, 700))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        banner = QLabel(
            "Mean ± 1σ across all Monte Carlo seeds (dotted line: maximum "
            "over seeds).  Bottom panel: final transmission histogram.  "
            "Run the Error Study tab first to populate this view."
        )
        banner.setStyleSheet(
            f"color:{theme.TEXT_2}; font-size:11px; padding:4px 8px;"
            f"background:{theme.BG_INSET}; border:1px solid {theme.BORDER_0};"
            f"border-radius:3px;"
        )
        banner.setWordWrap(True)
        v.addWidget(banner)

        # Top: σ_x mean + ±1σ band
        self._p_sx = _mk_plot("σ_x ensemble", "mm")
        self._sx_mean = self._p_sx.plot(pen=pg.mkPen("#60a5fa", width=2),
                                         name="mean")
        self._sx_band_hi = self._p_sx.plot(pen=pg.mkPen("#60a5fa", width=1,
                                                          style=Qt.PenStyle.DashLine))
        self._sx_band_lo = self._p_sx.plot(pen=pg.mkPen("#60a5fa", width=1,
                                                          style=Qt.PenStyle.DashLine))
        self._sx_max = self._p_sx.plot(pen=pg.mkPen("#f87171", width=1,
                                                    style=Qt.PenStyle.DotLine),
                                       name="max over seeds")
        v.addWidget(self._p_sx, stretch=1)

        # Middle: σ_y
        self._p_sy = _mk_plot("σ_y ensemble", "mm")
        self._sy_mean = self._p_sy.plot(pen=pg.mkPen("#a3e635", width=2),
                                         name="mean")
        self._sy_band_hi = self._p_sy.plot(pen=pg.mkPen("#a3e635", width=1,
                                                          style=Qt.PenStyle.DashLine))
        self._sy_band_lo = self._p_sy.plot(pen=pg.mkPen("#a3e635", width=1,
                                                          style=Qt.PenStyle.DashLine))
        self._sy_max = self._p_sy.plot(pen=pg.mkPen("#f87171", width=1,
                                                    style=Qt.PenStyle.DotLine),
                                       name="max over seeds")
        v.addWidget(self._p_sy, stretch=1)

        # Bottom: transmission histogram
        self._p_th = _mk_plot("Final transmission histogram", "%")
        self._th_bars = pg.BarGraphItem(x=[], height=[], width=0.5,
                                         brush=pg.mkBrush("#fb923c"))
        self._p_th.addItem(self._th_bars)
        v.addWidget(self._p_th, stretch=1)

        # Status / summary line
        self._summary = QLabel("")
        self._summary.setStyleSheet(
            f"color:{theme.TEXT_1}; font-family:{theme.FONT_MONO};"
            f" font-size:12px; padding:4px;"
        )
        v.addWidget(self._summary)

    def refresh(self, results) -> None:  # ``results`` ignored — read from state
        study = getattr(self._state, "error_study_results", None)
        if study is None or getattr(study, "n_seeds", 0) == 0:
            self._sx_mean.setData([], []); self._sx_band_hi.setData([], [])
            self._sx_band_lo.setData([], []); self._sx_max.setData([], [])
            self._sy_mean.setData([], []); self._sy_band_hi.setData([], [])
            self._sy_band_lo.setData([], []); self._sy_max.setData([], [])
            self._th_bars.setOpts(x=[], height=[])
            self._summary.setText("No error study results — run the Error Study tab.")
            return
        try:
            sx_mean = study.mean("sigma_x"); sx_std = study.std("sigma_x")
            sy_mean = study.mean("sigma_y"); sy_std = study.std("sigma_y")
            # Worst case over seeds (the manual's third TL;DR plot —
            # maximum-excursion vs s).  percentile(·, 100) == np.max
            # across recorders and shares the equal-length-array
            # requirement mean()/std() already impose in this try-block.
            sx_max = study.percentile("sigma_x", 100)
            sy_max = study.percentile("sigma_y", 100)
            # Pull s from the first recorder (all seeds share the lattice
            # element list, hence identical s arrays).
            s = np.asarray(study._recorders[0].s, dtype=float)
        except Exception as exc:                                 # pragma: no cover
            self._summary.setText(f"render failed: {exc}")
            return
        self._sx_mean.setData(s, sx_mean)
        self._sx_band_hi.setData(s, sx_mean + sx_std)
        self._sx_band_lo.setData(s, np.maximum(sx_mean - sx_std, 0.0))
        self._sx_max.setData(s, sx_max)
        self._sy_mean.setData(s, sy_mean)
        self._sy_band_hi.setData(s, sy_mean + sy_std)
        self._sy_band_lo.setData(s, np.maximum(sy_mean - sy_std, 0.0))
        self._sy_max.setData(s, sy_max)

        if getattr(study, "mode", "mp") == "envelope":
            # an envelope run loses no particle: there is no transmission to show
            self._th_bars.setOpts(x=[], height=[])
            self._summary.setText(f"n_seeds = {study.n_seeds}   envelope study: particle losses "
                                  "are not modelled (no transmission)")
            return
        # Final transmission histogram.  Skip any seed whose recorder has an
        # empty transmission array (a degenerate/zero-step seed) so a single
        # bad seed can't raise IndexError here (this block is outside the
        # try/except above) and abort the whole refresh.
        finals_list = []
        for r in study._recorders:
            t = np.asarray(r.transmission)
            if t.size:
                finals_list.append(float(t[-1]))
        finals = np.array(finals_list, dtype=float)
        if finals.size:
            bins = np.linspace(min(finals.min(), 95.0), 100.0, 21)
            hist, edges = np.histogram(finals, bins=bins)
            centers = 0.5 * (edges[:-1] + edges[1:])
            width = float(edges[1] - edges[0]) * 0.9
            self._th_bars.setOpts(x=centers, height=hist, width=width)
            # Compute the summary from the already-filtered ``finals`` array —
            # study.transmission_stats() indexes r.transmission[-1] over ALL
            # recorders, so the same degenerate empty-transmission seed the
            # histogram loop above skips would raise IndexError here and leave
            # the summary line stale.  np.mean/min/max/std over finals is
            # numerically identical for non-degenerate ensembles.
            self._summary.setText(
                f"n_seeds = {study.n_seeds}   "
                f"transmission: mean = {float(np.mean(finals)):.3f} %, "
                f"min = {float(np.min(finals)):.3f} %, "
                f"max = {float(np.max(finals)):.3f} %, "
                f"σ = {float(np.std(finals)):.3f} %"
            )
        else:
            self._th_bars.setOpts(x=[], height=[])


class _MagStripPopup(_PopupPlot):
    """Magnetic / Lorentz stripping (H⁻) — Folsom 2021 PRAB 24:074201 Eq. (5).

    Sister to ``_IbsPopup``: same 4-stack plot layout (rate · power ·
    cumulative loss · cumulative power), same control-row idiom, same
    QSettings persistence — but evaluating the design |B| at each step
    via element-type dispatch instead of beam-distribution moments.
    """

    _QSETTINGS_GROUP = "linac_gen/magnetic_stripping"

    def __init__(self, parent, state: AppState):
        super().__init__(parent, "Magnetic stripping  —  H⁻ Lorentz losses",
                         size=(1100, 800))
        from PyQt6.QtCore import QSettings
        from PyQt6.QtWidgets import (
            QComboBox, QDoubleSpinBox, QFormLayout,
        )
        self._state = state
        self._settings = make_settings("linac_gen", "linac_gen_gui")

        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        # ----- top control row ---------------------------------------------
        ctrl = QHBoxLayout(); ctrl.setSpacing(14)

        f1 = QFormLayout(); f1.setSpacing(4)
        self._duty_spin = QDoubleSpinBox()
        self._duty_spin.setRange(0.0, 1.0)
        self._duty_spin.setDecimals(4)
        self._duty_spin.setSingleStep(0.01)
        self._duty_spin.setValue(float(self._settings.value(
            f"{self._QSETTINGS_GROUP}/duty_factor", 0.02, type=float)))
        self._duty_spin.setToolTip(
            "Duty factor for the W/m and integral-W curves.\n"
            "Independent of the BeamConfig duty cycle.")
        f1.addRow("Duty factor", self._duty_spin)
        ctrl.addLayout(f1)

        f2 = QFormLayout(); f2.setSpacing(4)
        self._curr_spin = QDoubleSpinBox()
        self._curr_spin.setRange(0.0, 1000.0)
        self._curr_spin.setDecimals(4)
        self._curr_spin.setSingleStep(0.1)
        self._curr_spin.setSuffix(" mA")
        cfg = getattr(state, "beam_config", None)
        self._curr_spin.setValue(float(getattr(cfg, "current", 5.0))
                                  if cfg is not None else 5.0)
        f2.addRow("Peak current", self._curr_spin)
        ctrl.addLayout(f2)

        f3 = QFormLayout(); f3.setSpacing(4)
        self._quad_combo = QComboBox()
        self._quad_combo.addItem("|B| at 2σ (default)", userData="2sigma")
        self._quad_combo.addItem("|B| at 1σ",          userData="1sigma")
        self._quad_combo.addItem("|B| at pole tip",    userData="pole")
        self._quad_combo.setToolTip(
            "Quadrupole |B| evaluation radius.  In a quad, |B|=G·r — particles\n"
            "near the axis see almost no field; this picks the representative\n"
            "radius for the loss-rate integration.  '2σ' is a typical halo\n"
            "approximation; 'pole tip' gives a conservative upper bound.")
        f3.addRow("Quad B", self._quad_combo)
        ctrl.addLayout(f3)

        f4 = QFormLayout(); f4.setSpacing(4)
        self._fmap_combo = QComboBox()
        self._fmap_combo.addItem("|B| max over grid", userData="max")
        self._fmap_combo.addItem("|B| on axis",        userData="on_axis")
        self._fmap_combo.setToolTip(
            "How to sample |B| inside FIELD_MAP elements.\n"
            "'max' is conservative for off-centred halos; 'on_axis' is\n"
            "appropriate for tightly centred reference orbits.")
        f4.addRow("FieldMap B", self._fmap_combo)
        ctrl.addLayout(f4)
        ctrl.addStretch(1)
        v.addLayout(ctrl)

        # ----- summary line -------------------------------------------------
        self._summary = QLabel("—")
        self._summary.setStyleSheet(
            f"color:{theme.TEXT_2}; font-size:12px; padding:2px 0;")
        v.addWidget(self._summary)

        # ----- four stacked plots, x-linked --------------------------------
        self._p_rate = _mk_plot("Local fractional loss", "1/m")
        self._p_pwr  = _mk_plot("Local power loss", "W/m")
        self._p_iL   = _mk_plot("Cumulative fractional loss", "")
        self._p_iP   = _mk_plot("Cumulative power loss", "W")
        for p in (self._p_pwr, self._p_iL, self._p_iP):
            p.setXLink(self._p_rate)
        self._p_rate.setLogMode(False, True)
        self._c_rate = self._p_rate.plot(pen=curve_pen("#fb923c"),
                                         name="dN/N/ds")
        self._c_pwr  = filled_curve(self._p_pwr, "#fbbf24", name="dP/ds")
        self._c_iL   = self._p_iL.plot(pen=curve_pen("#a3e635"),
                                       name="∫ dN/N")
        self._c_iP   = filled_curve(self._p_iP, "#60a5fa", name="∫ dP")
        for p in (self._p_rate, self._p_pwr, self._p_iL, self._p_iP):
            p.setLabel("bottom", "s", units="m")
            v.addWidget(p, stretch=1)

        # ----- diagnostic overlay (visible on guard branches) --------------
        self._overlay = pg.TextItem(
            "", anchor=(0.5, 0.5), color="#fca5a5",
            border=pg.mkPen("#7f1d1d", width=1),
            fill=pg.mkBrush(20, 20, 30, 220),
        )
        self._overlay.setVisible(False)
        self._p_rate.addItem(self._overlay, ignoreBounds=True)

        # ----- wire control changes to recompute ---------------------------
        self._duty_spin.valueChanged.connect(self._on_controls_changed)
        self._curr_spin.valueChanged.connect(self._on_controls_changed)
        self._quad_combo.currentIndexChanged.connect(self._on_controls_changed)
        self._fmap_combo.currentIndexChanged.connect(self._on_controls_changed)

    # ------------------------------------------------------------------
        self.attach_lattice_strip(self._p_rate, scale=1e-3)   # s in m
    def _on_controls_changed(self, *args) -> None:
        self._settings.setValue(f"{self._QSETTINGS_GROUP}/duty_factor",
                                 float(self._duty_spin.value()))
        rearm_autorange(self)              # other inputs: a new plot
        self.refresh(self._state.results)

    def _show_overlay(self, html: str) -> None:
        for c in (self._c_rate, self._c_pwr, self._c_iL, self._c_iP):
            c.setData([], [])
        self._overlay.setHtml(
            f"<div style='font-size:14pt; color:#fca5a5; "
            f"padding:10px; line-height:1.4'>{html}</div>"
        )
        vb = self._p_rate.getViewBox()
        rng = vb.viewRange()
        cx = 0.5 * (rng[0][0] + rng[0][1])
        cy = 0.5 * (rng[1][0] + rng[1][1])
        self._overlay.setPos(cx, cy)
        self._overlay.setVisible(True)

    def _hide_overlay(self) -> None:
        self._overlay.setVisible(False)

    def refresh(self, results) -> None:
        cfg = getattr(self._state, "beam_config", None)
        lattice = getattr(self._state, "lattice", None)
        if cfg is None or results is None:
            self._summary.setText("Run a tracking simulation first.")
            self._show_overlay(
                "No tracking results yet.<br>"
                "Click <b>Run</b> in the Beam tab, then re-open this popup.")
            return
        if lattice is None:
            self._summary.setText("Load a lattice to evaluate magnetic fields.")
            self._show_overlay(
                "No lattice loaded.<br>"
                "Open a TraceWin .dat file, then re-open this popup.")
            return
        if getattr(cfg, "species", None) != "H-":
            self._summary.setText(
                f"Lorentz stripping applies only to H⁻ beams; current "
                f"species = {cfg.species!r}.")
            self._show_overlay(
                f"Lorentz stripping applies to <b>H⁻ beams only</b>.<br>"
                f"Current species: <code>{cfg.species!r}</code>.<br>"
                f"Switch Species → <b>H-</b> in the Beam tab, click "
                f"<b>Apply</b>, and re-run.")
            return

        from linac_gen.analysis.magnetic_stripping import (
            magnetic_stripping_loss,
        )
        try:
            out = magnetic_stripping_loss(
                results, lattice, cfg,
                duty_factor=float(self._duty_spin.value()),
                current_mA=float(self._curr_spin.value()),
                quad_b_scale=str(self._quad_combo.currentData()),
                fieldmap_sample=str(self._fmap_combo.currentData()),
            )
        except Exception as exc:
            self._summary.setText(f"Magnetic-stripping calculation failed: {exc}")
            self._show_overlay(
                f"Computation failed:<br><code>{exc}</code><br><br>"
                f"Re-run tracking; if persistent, check that "
                f"<code>mass_mev</code>, <code>element_names</code>, and "
                f"<code>ref_gamma/beta</code> are populated on Results.")
            return

        s_m = out.s
        # Plot positive-only loss rate on log axis; pyqtgraph drops <=0.
        rate = np.where(out.loss_rate_per_m > 0,
                        out.loss_rate_per_m, np.nan)
        self._c_rate.setData(s_m, rate)
        self._c_pwr.setData(s_m, out.power_loss_per_m_W)
        self._c_iL.setData(s_m, out.integral_loss)
        self._c_iP.setData(s_m, out.integral_power_loss_W)
        self._hide_overlay()

        b_max = float(np.max(out.B_T)) if out.B_T.size else 0.0
        peak_rate = float(np.max(out.loss_rate_per_m)) if out.loss_rate_per_m.size else 0.0
        peak_idx = (int(np.argmax(out.loss_rate_per_m))
                    if out.loss_rate_per_m.size else 0)
        peak_s = float(s_m[peak_idx]) if out.loss_rate_per_m.size else 0.0
        self._summary.setText(
            f"DF = {out.duty_factor:.3g}   I_peak = {out.current_mA:.3f} mA   "
            f"|B|_max = {b_max:.3f} T   peak rate = {peak_rate:.3e} /m at "
            f"s = {peak_s:.2f} m   total loss = "
            f"{out.integral_loss[-1]:.3e}   total ⟨P⟩ = "
            f"{out.integral_power_loss_W[-1]:.3f} W   "
            f"(quad: {out.quad_b_scale}, fmap: {out.fieldmap_sample})"
        )


class _CentroidPopup(_PopupPlot):
    """Achieved orbit ⟨x⟩/⟨y⟩/⟨φ⟩ along s, with the DIAG_POSITION goal
    orbit overlaid when the loaded lattice carries targets — pink points
    are what the deck (or a loaded BPM-targets file) asked for, curves
    are what the beam actually did, and the banner reports the rms gap.
    """

    _GOAL = "#f472b6"

    def __init__(self, parent, state: AppState = None):
        super().__init__(parent, "Centroid  —  ⟨x⟩ · ⟨y⟩ · ⟨φ⟩", size=(1000, 620))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._goal_lbl = QLabel("")
        self._goal_lbl.setStyleSheet(
            f"color:{self._GOAL}; font-family:{theme.FONT_MONO}; "
            f"font-size:12px; padding:0 2px;")
        self._goal_lbl.setVisible(False)
        v.addWidget(self._goal_lbl)
        self._px = _mk_plot("⟨x⟩", "mm")
        self._py = _mk_plot("⟨y⟩", "mm")
        self._pp = _mk_plot("⟨φ⟩", "deg")
        for p in (self._py, self._pp): p.setXLink(self._px)
        self._cx = self._px.plot(pen=curve_pen(theme.ACCENT))
        self._cy = self._py.plot(pen=curve_pen("#a3e635"))
        self._cp = self._pp.plot(pen=curve_pen("#fbbf24"))
        # Goal-orbit overlays (DIAG_POSITION targets at the BPM rows).
        self._tx = self._px.plot(pen=None, symbol="o", symbolSize=8,
                                 symbolPen=pg.mkPen(self._GOAL, width=1.5),
                                 symbolBrush=None)
        self._ty = self._py.plot(pen=None, symbol="o", symbolSize=8,
                                 symbolPen=pg.mkPen(self._GOAL, width=1.5),
                                 symbolBrush=None)
        for p in (self._px, self._py, self._pp):
            v.addWidget(p, stretch=1)
        self.attach_lattice_strip(self._px)

    def refresh(self, results):
        if results is None:
            for c in (self._cx, self._cy, self._cp,
                      self._tx, self._ty):
                c.setData([], [])
            self._goal_lbl.setVisible(False)
            return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        c = getattr(results, "centroid", None)
        have_mp = bool(c and len(c) == s.size)
        if have_mp:
            arr = np.array(c)
            self._cx.setData(s, arr[:, 0])
            self._cy.setData(s, arr[:, 2])
            self._cp.setData(s, arr[:, 4])
        elif s.size:
            # Results without a centroid list (legacy/foreign objects —
            # envelope results carry one now) → plot flat zeros.
            zeros = np.zeros_like(s)
            self._cx.setData(s, zeros)
            self._cy.setData(s, zeros)
            self._cp.setData(s, zeros)
        self._refresh_goals(results, s, np.array(c) if have_mp else None)

    def _refresh_goals(self, results, s, arr):
        """Overlay the DIAG_POSITION goal orbit and report the rms gap."""
        lat = self._state.lattice if self._state is not None else None
        sx_pts, tx_pts, sy_pts, ty_pts = [], [], [], []
        res_x, res_y = [], []
        # (a ring run turn by turn has no BPM positions on its axis)
        if (lat is not None and s.size
                and getattr(results, "x_domain", "s") != "turn"):
            from linac_gen.matching.constraints import _effective_targets
            exit_idx = getattr(results, "element_exit_idx", None) or []
            for ei, el in enumerate(lat.elements):
                if not getattr(el, "is_bpm", False):
                    continue
                tx, ty, _w = _effective_targets(el)
                if tx is None and ty is None:
                    continue
                row = int(exit_idx[ei]) if ei < len(exit_idx) else ei + 1
                if row >= s.size:
                    continue
                if tx is not None:
                    sx_pts.append(s[row]); tx_pts.append(tx)
                    if arr is not None:
                        res_x.append(arr[row, 0] - tx)
                if ty is not None:
                    sy_pts.append(s[row]); ty_pts.append(ty)
                    if arr is not None:
                        res_y.append(arr[row, 2] - ty)
        self._tx.setData(sx_pts, tx_pts)
        self._ty.setData(sy_pts, ty_pts)
        n_goal = len(sx_pts) + len(sy_pts)
        if not n_goal:
            self._goal_lbl.setVisible(False)
            return
        if arr is not None:
            rx = float(np.sqrt(np.mean(np.square(res_x)))) if res_x else 0.0
            ry = float(np.sqrt(np.mean(np.square(res_y)))) if res_y else 0.0
            self._goal_lbl.setText(
                f"○ goal orbit (DIAG_POSITION / targets file): "
                f"{len(sx_pts)}x + {len(sy_pts)}y points — achieved-vs-goal "
                f"rms Δx = {rx:.4f} mm, Δy = {ry:.4f} mm")
        else:
            self._goal_lbl.setText(
                f"○ goal orbit shown ({len(sx_pts)}x + {len(sy_pts)}y "
                "points) — these results carry no centroid, run a "
                "simulation to compare")
        self._goal_lbl.setVisible(True)


def _zdelta_scale(ref, cfg):
    """``(z per deg of Δφ, δ per MeV of ΔW)`` of TraceWin's (z, δ) basis:
    z = −Δφ·βλ/360 (m) and δ = Δp/p = ΔW/(β²γm).  β, γ and λ are those of
    ``ref``, the reference particle of the plotted beam (its own energy and
    RF frequency at that location); without one, the Beam tab's input
    energy.  None when neither is available."""
    import math
    from linac_gen.core.constants import C_LIGHT
    try:
        mass = float(ref.species.mass)
        gamma, beta = float(ref.gamma), float(ref.beta)
        wl_m = float(ref.wavelength) * 1e-3                    # mm -> m
    except (AttributeError, TypeError, ValueError):
        if cfg is None:
            return None
        from linac_gen.core.particle import PROTON, SPECIES_BY_NAME
        mass = SPECIES_BY_NAME.get(cfg.species, PROTON).mass
        gamma = 1 + cfg.energy / mass
        beta = math.sqrt(max(1 - 1 / (gamma * gamma), 0.0))
        wl_m = C_LIGHT / (cfg.frequency * 1e6)
    if not (beta > 0.0 and gamma > 0.0 and mass > 0.0 and wl_m > 0.0):
        return None
    return (-beta * wl_m / 360.0, 1.0 / (beta * beta * gamma * mass))


class _PhaseSpacePopup(_DesignProbeMixin, _PopupPlot):
    _FOLD_TIP = (
        "Fold Δφ into ONE RF period about the bunch centroid.\n"
        "Particles a full period away are in the neighbouring bucket "
        "of the same bunch train — the same physical bunch — and "
        "this is what TraceWin/Toutatis display.\n"
        "Uncheck to see the raw unwrapped phase (the bunch train).\n\n"
        "This is a DISPLAY fold: it changes the plot and the numbers "
        "beside it, not the run.  To remove the train at the source, "
        "enable Periodic phase in the Beam tab — then this control is "
        "disabled because there is nothing left to fold.")
    _ELLIPSE_TIP = (
        "Overlay two ellipses on x–x', y–y' and φ–W:\n"
        "  solid — the beam's own rms (Courant–Snyder) ellipse;\n"
        "  dashed — the DESIGN ellipse (design α, β at this location),\n"
        "           drawn with the beam's rms emittance (same area).\n"
        "Both are centred on the beam centroid.  Projected Twiss\n"
        "(dispersion included), the same numbers as the Beam-parameters\n"
        "table.  The panel title shows\n"
        "  BMAG = ½(β_b γ_d − 2 α_b α_d + γ_b β_d)   (1 = matched).\n"
        "Design: the Beam-tab input Twiss at s = 0; elsewhere the\n"
        "error-free envelope of the current lattice and Beam-tab config,\n"
        "computed once in the background (shared with the tune-depression\n"
        "and Hofmann popups).  No longitudinal ellipse for DC records.")
    _ELLIPSES_KEY = "linac_gen/phase_space/ellipses"
    _PROFILES_TIP = (
        "Show each map's two projected distributions: the horizontal "
        "quantity's histogram below the map and the vertical quantity's "
        "to its left (summed over the other coordinate; same range and "
        "bins as the map; linear scale, each scaled to its own peak).  "
        "They follow zoom, location, basis and fold.")
    _PROFILES_KEY = "linac_gen/phase_space/profiles"
    _GAUSS_KEY = "linac_gen/phase_space/profile_gaussian"

    def __init__(self, parent, state: AppState):
        super().__init__(parent, "Phase Space  —  x-x' · y-y' · x-y · φ-W", size=(1180, 900))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(10, 10, 10, 10); v.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(QLabel("basis:"))
        from PyQt6.QtWidgets import QComboBox
        self._basis = QComboBox()
        self._basis.addItem("(Δφ, ΔW) — our code",  userData="ours")
        self._basis.addItem("(z, δ) — TraceWin",    userData="tracewin")
        self._basis.currentIndexChanged.connect(self._redraw_new)
        top.addWidget(self._basis)
        top.addSpacing(12)
        top.addWidget(QLabel("colour by:"))
        self._colour = QComboBox()
        self._colour.addItem("density (heatmap)",  userData="density")
        self._colour.addItem("ΔW (energy)",        userData="dw")
        self._colour.addItem("particle index",     userData="idx")
        self._colour.addItem("|r| (transverse)",   userData="r")
        self._colour.setToolTip(
            "density: 2-D log-intensity histogram (default).\n"
            "ΔW: per-particle scatter coloured by relative energy.\n"
            "particle index: scatter coloured by index — useful for "
            "tracking individual particles through a halo formation.\n"
            "|r|: transverse radius √(x² + y²); highlights tail "
            "particles."
        )
        self._colour.currentIndexChanged.connect(self._redraw)
        top.addWidget(self._colour)
        top.addSpacing(12)
        top.addWidget(QLabel("location:"))
        # Which recorded distribution to plot — the exit beam (default) or
        # any snapshot captured along the lattice (via "snapshot every N" /
        # "snapshot at elements" / Marker(snapshot=True)).
        self._location = QComboBox()
        self._location.addItem("exit (final)", userData=None)
        self._location.setToolTip(
            "Phase space at the exit (default) or at any location "
            "snapshotted during the run.  Enable snapshots in the Numerics "
            "tab ('Snapshot every N' or 'Snapshot at').")
        self._location.currentIndexChanged.connect(self._redraw_new)
        top.addWidget(self._location)
        top.addSpacing(12)
        # Toggle: swap the four density panels for a full beam-parameter
        # table of the SELECTED distribution (Twiss, RMS, centroid,
        # emittances, halo, extents…).  Ctrl+S export picks the table up
        # automatically (QTableWidget discovery in _collect_panels).
        self._params_btn = QPushButton("Beam parameters")
        self._params_btn.setCheckable(True)
        self._params_btn.setToolTip(
            "Show a table of every beam parameter of the selected "
            "distribution (Twiss all planes, RMS sizes, centroid, "
            "energies, emittances, halo, max extents) instead of the "
            "density plots.  Follows the location selector; Ctrl+S "
            "exports the table.")
        self._params_btn.toggled.connect(self._toggle_view)
        top.addWidget(self._params_btn)
        # Bunch-train fold.  An RFQ turns a DC beam into a train of
        # bunches one RF period apart; particles that slipped into a
        # neighbouring bucket are drawn 360° away, so the φ–ΔW panel
        # shows a row of stripes instead of one bunch.  Folding restores
        # the single-bucket view (TraceWin/Toutatis convention) and
        # matches the σ_φ / ε_z the parameters table reports.
        from PyQt6.QtWidgets import QCheckBox
        self._wrap_phi = QCheckBox("fold φ")
        self._wrap_phi.setChecked(True)
        self._wrap_phi.setToolTip(self._FOLD_TIP)
        self._wrap_phi.toggled.connect(self._redraw_new)
        top.addWidget(self._wrap_phi)
        # Ellipse overlay (rms + design, BMAG in the panel titles).  The
        # remembered state is read BEFORE connecting toggled, so a stored
        # "on" cannot call _redraw before the panels exist.
        self._settings = make_settings("linac_gen", "linac_gen_gui")
        self._probe_worker = None
        self._probe_sig_pending = None
        self._design_failed_sig = None
        self._design_error = ""
        self._ell_items: dict = {}
        self._ellipses = QCheckBox("ellipses")
        self._ellipses.setToolTip(self._ELLIPSE_TIP)
        self._ellipses.setChecked(bool(self._settings.value(
            self._ELLIPSES_KEY, False, type=bool)))
        self._ellipses.toggled.connect(self._on_ellipses_toggled)
        top.addWidget(self._ellipses)
        # Projected profiles under / beside each map, and their dashed
        # rms-equivalent Gaussians.  Remembered like the ellipses; the
        # toggles are connected once the panels exist.
        self._profiles_cb = QCheckBox("profiles")
        self._profiles_cb.setToolTip(self._PROFILES_TIP)
        self._profiles_cb.setChecked(bool(self._settings.value(
            self._PROFILES_KEY, True, type=bool)))
        top.addWidget(self._profiles_cb)
        self._gauss_cb = QCheckBox("rms Gaussian")
        self._gauss_cb.setToolTip(
            "Dashed over each profile: the Gaussian with the plotted "
            "particles' mean and rms, normalised like the profile, so a "
            "non-Gaussian core or tail stands out.")
        self._gauss_cb.setChecked(bool(self._settings.value(
            self._GAUSS_KEY, True, type=bool)))
        top.addWidget(self._gauss_cb)
        top.addStretch(1)
        # How many alive particles the statistics leave out (and so the
        # plot): shown only when there are some.
        self._left_out_note = QLabel("")
        self._left_out_note.setStyleSheet(f"color: {theme.TEXT_2};")
        self._left_out_note.setVisible(False)
        top.addWidget(self._left_out_note)
        self._n_left_out = 0
        self._n_in_one_period = None
        v.addLayout(top)
        # The 2x2 density grid lives in a container widget so the
        # parameters-table toggle can swap the whole block at once.
        self._plots_box = QWidget()
        grid = QGridLayout(self._plots_box)
        grid.setSpacing(8); grid.setContentsMargins(0, 0, 0, 0)
        # Four 2-D density panels (log-intensity, magma colormap with
        # transparent ramp, vertical colorbar on the right), each with its
        # two projected profiles (below and to the left).
        self._panel_xx  = DensityPanel(title="x – x'", xlabel="x",   xunits="mm",
                                       ylabel="x'",  yunits="mrad", profiles=True)
        self._panel_yy  = DensityPanel(title="y – y'", xlabel="y",   xunits="mm",
                                       ylabel="y'",  yunits="mrad", profiles=True)
        self._panel_xy  = DensityPanel(title="x – y",  xlabel="x",   xunits="mm",
                                       ylabel="y",   yunits="mm", profiles=True)
        self._panel_phi = DensityPanel(title="φ – W",  xlabel="Δφ",  xunits="deg",
                                       ylabel="ΔW",  yunits="MeV", profiles=True)
        grid.addWidget(self._panel_xx,  0, 0); grid.addWidget(self._panel_yy,  0, 1)
        grid.addWidget(self._panel_xy,  1, 0); grid.addWidget(self._panel_phi, 1, 1)
        self._apply_profile_settings()
        self._profiles_cb.toggled.connect(self._on_profiles_toggled)
        self._gauss_cb.toggled.connect(self._on_gauss_toggled)
        self._ell_planes = (("x", self._panel_xx, "x – x'"),
                            ("y", self._panel_yy, "y – y'"),
                            ("z", self._panel_phi, "φ – W"))
        # A lattice or Beam-tab change makes a new probe signature: forget
        # a latched probe failure and redraw the overlay if it is showing.
        if state is not None:
            for _sig_name in ("beam_config_changed", "lattice_changed"):
                try:
                    getattr(state, _sig_name).connect(self._on_design_inputs_changed)
                except Exception:                            # noqa: BLE001
                    pass
        v.addWidget(self._plots_box, stretch=1)
        # Beam-parameters table (hidden until toggled) — style mirrors
        # _BpmsPopup.
        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Parameter", "Value", "Unit"])
        self._table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setVisible(False)
        v.addWidget(self._table, stretch=1)

    def refresh(self, results):
        # Populate the location dropdown from any snapshots captured this
        # run, then redraw the currently-selected location.
        self._populate_locations(results)
        self._sync_fold_to_run(results)
        self._redraw()

    def _sync_fold_to_run(self, results) -> None:
        """Disable the display fold for a run that folded while tracking.

        ``wrap_phase_column`` folds about the MEDIAN with a hard 360°
        period.  A run made with ``periodic_phase`` has already folded
        about the synchronous particle using the true bunch spacing —
        720° downstream of a 162.5 → 325 MHz jump — so applying the
        display fold on top would slice a legitimately ±360°-wide bunch
        in half.  Nothing to fold, so take the control away rather than
        leave a checkbox that silently corrupts the picture.
        """
        folded = bool(getattr(results, "periodic_phase", False))
        self._wrap_phi.blockSignals(True)
        if folded:
            self._wrap_phi.setChecked(False)
            self._wrap_phi.setEnabled(False)
            self._wrap_phi.setToolTip(
                "Disabled: this run tracked with periodic phase "
                "coordinates (Beam tab → Periodic phase), so Δφ was "
                "already folded into one bunch spacing during tracking "
                "and the plot below is the single-bunch view.\n\n"
                "The display fold assumes a 360° period, which would be "
                "wrong here downstream of a frequency jump.")
        else:
            self._wrap_phi.setEnabled(True)
            self._wrap_phi.setToolTip(self._FOLD_TIP)
        self._wrap_phi.blockSignals(False)

    def _populate_locations(self, results):
        """Rebuild the location combo: 'exit (final)' + one entry per
        snapshot captured along the lattice (labelled by element name)."""
        combo = self._location
        prev = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("exit (final)", userData=None)
        snaps = getattr(results, "_snapshots", None) if results is not None else None
        if snaps:
            try:
                name_by_s = dict(zip(results.s, results.element_names))
            except Exception:
                name_by_s = {}
            for s in sorted(snaps):
                nm = name_by_s.get(s, "?")
                combo.addItem(f"{nm}  ·  s={s / 1000:.3f} m", userData=s)
        if prev is not None:                        # keep prior selection
            idx = combo.findData(prev)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _current_particles(self):
        """The (N,6) particle array for the selected location — a captured
        snapshot (alive-filtered) or the exit beam, falling back to a
        freshly-generated beam from the BeamConfig."""
        return self._current_particles_with_ref()[0]

    def _current_particles_with_ref(self):
        """(particles, ref_or_None, source_label, n_total_or_None) for the
        selected location.  ``ref`` is the per-snapshot ReferenceParticle
        (captured with the snapshot), the exit beam's ref, or the
        regenerated input beam's ref (the Beam tab's energy); None only
        when there is no particle data at all.  ``n_total`` is the
        launched macroparticle count (for the transmission row)."""
        results = getattr(self._state, "results", None)
        loc = self._location.currentData() if hasattr(self, "_location") else None
        # Alive particles the statistics leave out (beam.stats_excluded:
        # the time-domain RFQ solver's unaccelerated ones) are left out
        # here too, so plot, profiles, ellipses and table match the rms
        # numbers of the run.  Inside a time-domain RFQ the statistics
        # count each particle in the RF period around the bunch; with
        # "fold φ" switched off the phases are shown as tracked.
        self._n_left_out = 0
        self._n_in_one_period = None       # not inside a time-domain RFQ
        fold = getattr(self, "_wrap_phi", None)
        fold = fold is None or fold.isChecked() or not fold.isEnabled()
        if loc is not None and results is not None:
            try:
                alive = results.alive_at(loc)            # snapshot at s
                stat_at = getattr(results, "stat_at", None)
                if callable(stat_at):
                    shown = stat_at(loc, one_period=False)
                    self._n_left_out = len(alive) - len(shown)
                    alive = shown
                    if fold and results.one_period_at(loc):
                        alive = self._in_one_period(shown, stat_at(loc))
                ref = None
                n_total = None
                try:
                    all_p, ref = results.beam_at(loc)
                    n_total = len(all_p)
                except (KeyError, AttributeError):
                    pass
                return alive, ref, "snapshot", n_total
            except (KeyError, AttributeError):
                pass                                     # fall through to exit
        beam = getattr(results, "beam", None) if results is not None else None
        if beam is not None and hasattr(beam, "alive_particles"):
            n_total = getattr(getattr(beam, "particles", None),
                              "shape", (None,))[0]
            # all alive ones when the run marked none
            from linac_gen.diagnostics.recorder import stat_particles
            shown = stat_particles(beam, one_period=False)
            self._n_left_out = len(beam.alive_particles) - len(shown)
            if fold and getattr(beam, "stats_one_period", False):
                # a line that ends in a time-domain RFQ
                shown = self._in_one_period(shown, stat_particles(beam))
            return (shown, getattr(beam, "ref", None), "exit beam", n_total)
        if self._state.beam_config is not None:
            try:
                from linac_gen.distributions.factory import create_beam
                gen = create_beam(self._state.beam_config, seed=42)
                return (gen.alive_particles, getattr(gen, "ref", None),
                        "input beam (regenerated — no particle data "
                        "in results)", gen.particles.shape[0])
            except Exception:
                return None, None, "", None
        return None, None, "", None

    def _in_one_period(self, tracked, shown):
        """``shown``, the particles ``tracked`` in the RF period around the
        bunch; notes how many of them were in another one than the rest (a
        run with periodic phases can store the whole bunch a period away)."""
        k = np.rint((shown[:, 4] - tracked[:, 4]) / 360.0)
        self._n_in_one_period = int(
            k.size - max(np.unique(k, return_counts=True)[1], default=0))
        return shown

    def _folded(self, q):
        """``(particles, how many were moved)`` by the "fold φ" switch.
        Inside a time-domain RFQ ``_current_particles_with_ref`` has done it
        already, as the statistics do, also where the switch is disabled (a
        run with periodic phases)."""
        if q is None or not len(q):
            return q, 0
        if self._n_in_one_period is not None:
            return q, self._n_in_one_period
        fold = getattr(self, "_wrap_phi", None)
        if fold is None or not fold.isChecked():
            return q, 0
        from linac_gen.diagnostics.moments import wrap_phase_column
        return wrap_phase_column(q)

    def _toggle_view(self, checked: bool):
        """Swap the density-panel grid for the beam-parameters table."""
        self._plots_box.setVisible(not checked)
        self._table.setVisible(checked)
        if checked:
            self._fill_table()
        else:
            # Clear on hide: _collect_panels discovers QTableWidgets
            # regardless of visibility, so a populated hidden table
            # would attach STALE (wrong-location) data to a plots-view
            # Ctrl+S export; an empty table is skipped (nrows==0).
            self._table.setRowCount(0)

    def _fill_table(self):
        from linac_gen.diagnostics.beam_summary import summarize_particles
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QFont

        q, ref, src, n_total = self._current_particles_with_ref()
        loc_label = self._location.currentText()
        if src and not src.startswith("snapshot"):
            loc_label = f"{loc_label}  [{src}]"
        # Follow the "fold φ" checkbox so the table can never disagree
        # with the plot beside it (a train would otherwise show
        # σ_φ = 183° next to a picture of a 4° bunch).  Folded rows are
        # labelled so the number is never mistaken for the raw one.
        q, n_folded = self._folded(q)
        if n_folded:
            loc_label = (f"{loc_label}  [φ folded: {n_folded} "
                         "particles from adjacent RF buckets]")
        cfg = self._state.beam_config
        rows = summarize_particles(
            q, ref,
            species_name=getattr(cfg, "species", "") if cfg else "",
            current_ma=getattr(cfg, "current", None) if cfg else None,
            n_total=n_total, location=loc_label,
            n_left_out=getattr(self, "_n_left_out", 0))

        tbl = self._table
        tbl.setRowCount(0)
        tbl.setRowCount(len(rows))
        bold = QFont(); bold.setBold(True)
        for r, (group, name, value, unit) in enumerate(rows):
            if name == "":                       # group header row
                item = QTableWidgetItem(group)
                item.setFont(bold)
                tbl.setItem(r, 0, item)
                tbl.setSpan(r, 0, 1, 3)
                continue
            tbl.setItem(r, 0, QTableWidgetItem(f"  {name}"))
            vitem = QTableWidgetItem(value)
            vitem.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                   | Qt.AlignmentFlag.AlignVCenter)
            tbl.setItem(r, 1, vitem)
            tbl.setItem(r, 2, QTableWidgetItem(unit))

    def _redraw(self):
        # Keep the parameters table in sync with the location selector
        # while it is the selected view (basis/colour don't affect it).
        # isHidden(), not isVisible(): the latter is False for a popup
        # that has not been show()n yet (offscreen tests, pre-show
        # refresh) even when the table IS the selected view.
        if getattr(self, "_table", None) is not None \
                and not self._table.isHidden():
            self._fill_table()
        particles, ref, src, _n_total = self._current_particles_with_ref()
        if particles is None or len(particles) == 0:
            for panel in (self._panel_xx, self._panel_yy,
                          self._panel_xy, self._panel_phi):
                panel.set_data([], [])
            self._clear_ellipses()
            self._show_left_out()
            return
        # Fold BEFORE the (z, δ) basis conversion below, otherwise z
        # would be folded instead of φ.  Same helper as the parameters
        # table, so the two always agree.
        q, n_folded = self._folded(particles)
        self._wrap_phi.setToolTip(
            self._wrap_phi.toolTip().split("\n\nCurrently")[0]
            + (f"\n\nCurrently folding {n_folded} particles from "
               "adjacent RF buckets." if n_folded else
               "\n\nCurrently nothing to fold (single bucket)."))
        phi, dw = q[:, 4], q[:, 5]
        basis = self._basis.currentData()
        cfg = self._state.beam_config
        z_scale = None            # (Δφ, ΔW) → (z, δ) factors in the TraceWin basis
        # Color-by mode dispatch — density (default) keeps the existing
        # histogram render path so older snapshots still look identical.
        mode = self._colour.currentData()
        if mode != "density":
            n = q.shape[0]
            if mode == "dw":
                cvec = dw; clabel = "ΔW (MeV)"
            elif mode == "idx":
                cvec = np.arange(n, dtype=float); clabel = "particle #"
            elif mode == "r":
                cvec = np.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2)
                clabel = "|r| (mm)"
            else:
                cvec = None; clabel = ""
            self._panel_xx.set_scatter(q[:, 0], q[:, 1], cvec, label=clabel)
            self._panel_yy.set_scatter(q[:, 2], q[:, 3], cvec, label=clabel)
            self._panel_xy.set_scatter(q[:, 0], q[:, 2], cvec, label=clabel)
        else:
            self._panel_xx.set_data(q[:, 0], q[:, 1])
            self._panel_yy.set_data(q[:, 2], q[:, 3])
            self._panel_xy.set_data(q[:, 0], q[:, 2])
        if basis == "tracewin":
            z_scale = _zdelta_scale(ref, cfg)
        if z_scale is not None:
            z = phi * z_scale[0]
            delta = dw * z_scale[1]
            # Labels before the data, so the profile curves are named
            # after the coordinates they show.
            self._panel_phi.set_axis_labels("z", "m", "δ = Δp/p", "")
            if mode != "density":
                self._panel_phi.set_scatter(z, delta, cvec, label=clabel)
            else:
                self._panel_phi.set_data(z, delta)
        else:
            self._panel_phi.set_axis_labels("Δφ", "deg", "ΔW", "MeV")
            if mode != "density":
                self._panel_phi.set_scatter(phi, dw, cvec, label=clabel)
            else:
                self._panel_phi.set_data(phi, dw)
        self._show_left_out()
        self._update_ellipses(q, ref, src, z_scale)

    # ----------------------------------------------------------- profiles
    def _density_panels(self):
        return (self._panel_xx, self._panel_yy, self._panel_xy, self._panel_phi)

    def _apply_profile_settings(self) -> None:
        on = self._profiles_cb.isChecked()
        self._gauss_cb.setEnabled(on)
        for panel in self._density_panels():
            panel.set_profiles_visible(on)
            panel.set_gaussian_visible(self._gauss_cb.isChecked())

    def _on_profiles_toggled(self, checked: bool) -> None:
        try:
            self._settings.setValue(self._PROFILES_KEY, bool(checked))
        except Exception:                                    # noqa: BLE001
            pass
        self._apply_profile_settings()

    def _on_gauss_toggled(self, checked: bool) -> None:
        try:
            self._settings.setValue(self._GAUSS_KEY, bool(checked))
        except Exception:                                    # noqa: BLE001
            pass
        self._apply_profile_settings()

    def _show_left_out(self) -> None:
        n = int(getattr(self, "_n_left_out", 0) or 0)
        self._left_out_note.setText(
            f"{n} unaccelerated particle{'s' if n != 1 else ''} not shown "
            "(left out of the statistics too)" if n > 0 else "")
        self._left_out_note.setVisible(n > 0)

    # ----------------------------------------------------------- ellipses
    def _on_ellipses_toggled(self, checked: bool) -> None:
        try:
            self._settings.setValue(self._ELLIPSES_KEY, bool(checked))
        except Exception:                                    # noqa: BLE001
            pass
        self._redraw()

    def _on_design_inputs_changed(self, *_args) -> None:
        self._design_failed_sig = None
        self._design_error = ""
        if self.isVisible() and self._ellipses.isChecked():
            try:
                self._redraw()
            except RuntimeError:
                pass

    def _ellipse_tip(self, status: str) -> None:
        base = self._ellipses.toolTip().split("\n\nDesign now:")[0]
        self._ellipses.setToolTip(base + "\n\nDesign now: " + status)

    def _design_location(self, ref, src):
        """(s in mm, "input" | "envelope"): the regenerated input beam and
        anything at the line entrance take the Beam-tab Twiss."""
        if ref is None or str(src).startswith("input beam"):
            return 0.0, "input"
        s = float(getattr(ref, "s", 0.0) or 0.0)
        if abs(s) <= 0.5:
            return 0.0, "input"
        return s, "envelope"

    def _is_dc_record(self, src) -> bool:
        results = getattr(self._state, "results", None)
        cfg = self._state.beam_config
        try:
            if str(src).startswith("input beam"):
                return bool(getattr(cfg, "continuous", False))
            if str(src) == "snapshot":
                loc = self._location.currentData()
                flags = getattr(results, "continuous_at", None)
                s_arr = np.asarray(getattr(results, "s", []), dtype=float)
                if flags and s_arr.size == len(flags) and loc is not None:
                    return bool(flags[int(np.argmin(np.abs(s_arr - float(loc))))])
            beam = getattr(results, "beam", None)
            if beam is not None:
                return bool(getattr(beam, "continuous", False))
        except Exception:                                    # noqa: BLE001
            pass
        return False

    def _design_twiss(self, plane, s_mm, kind):
        """(design {"alpha", "beta"} or None, status text for the tooltip)."""
        cfg = self._state.beam_config
        if kind == "input":
            if cfg is None:
                return None, "unavailable — no beam config"
            a = float(getattr(cfg, f"alpha_{plane}", 0.0) or 0.0)
            b = float(getattr(cfg, f"beta_{plane}", 0.0) or 0.0)
            if not b > 0.0:
                return None, f"unavailable — input β_{plane} is not positive"
            return {"alpha": a, "beta": b}, "input Twiss at s = 0 (Beam tab)"
        env, status = self._design_env()
        if env is None:
            return None, status
        tw = _envelope_twiss_at(env, s_mm, plane)
        if tw is None:
            return None, (f"unavailable — no envelope row within 0.5 mm of "
                          f"s = {s_mm / 1e3:.3f} m")
        return tw, f"error-free envelope of the current lattice at s = {s_mm / 1e3:.3f} m"

    def _update_ellipses(self, q, ref, src, z_scale) -> None:
        if getattr(self, "_ellipses", None) is None or not self._ellipses.isChecked():
            self._clear_ellipses()
            return
        from linac_gen.analysis.phase_advance import mismatch_factor
        from linac_gen.diagnostics.moments import (
            compute_twiss_from_particles, ellipse_points)
        s_mm, kind = self._design_location(ref, src)
        dc = self._is_dc_record(src)
        statuses = []
        for plane, panel, base in self._ell_planes:
            if plane == "z" and dc:
                self._set_plane_items(panel, None, None)
                panel.set_title(base)
                continue
            tw = compute_twiss_from_particles(q, plane)
            if not (tw["beta"] > 0.0 and tw["emittance"] > 0.0):
                self._set_plane_items(panel, None, None)
                panel.set_title(base)
                continue
            i, j = {"x": (0, 1), "y": (2, 3), "z": (4, 5)}[plane]
            centre = (float(np.mean(q[:, i])), float(np.mean(q[:, j])))
            rms = ellipse_points(tw["alpha"], tw["beta"], tw["emittance"], centre)
            design, status = self._design_twiss(plane, s_mm, kind)
            statuses.append(status)
            des = None
            title = f"{base} · BMAG n/a"
            if design is not None:
                des = ellipse_points(design["alpha"], design["beta"], tw["emittance"], centre)
                bmag = mismatch_factor(tw["alpha"], tw["beta"], design["alpha"], design["beta"])
                title = f"{base} · BMAG {bmag:.3f}"
            elif status.startswith("computing"):
                title = f"{base} · BMAG …"
            if plane == "z" and z_scale is not None:
                rms = (rms[0] * z_scale[0], rms[1] * z_scale[1])
                if des is not None:
                    des = (des[0] * z_scale[0], des[1] * z_scale[1])
            self._set_plane_items(panel, rms, des)
            panel.set_title(title)
        self._ellipse_tip(statuses[0] if statuses else "no distribution to draw")

    _ELLIPSE_LEGEND = {"rms": "beam rms ellipse", "design": "design ellipse (same emittance)"}

    def _set_plane_items(self, panel, rms, design) -> None:
        """Create / update / remove the two overlay curves of one panel and
        keep its legend in step.  Curves are removed, not hidden, so Ctrl+S
        exports never carry a stale curve; the legend is a LegendItem
        created by hand (not ``addLegend``) so PlotItem never auto-registers
        the curves under their export names."""
        items = self._ell_items.setdefault(id(panel), {})
        leg = items.get("legend")
        if leg is None:
            leg = pg.LegendItem(offset=(8, 4), brush=pg.mkBrush(0, 0, 0, 140),
                                pen=pg.mkPen(theme.BG_4, width=0.5),
                                labelTextColor=theme.TEXT_0, labelTextSize="8pt",
                                sampleType=HelixItemSample)
            leg.setParentItem(panel.plot.vb)
            items["legend"] = leg
        # Cyan (complementary to the magma density ramp) stays visible on
        # the bright core of a dense panel; the design is dashed white.
        specs = (("rms", rms, "rms ellipse", pg.mkPen(theme.ACCENT, width=1.8)),
                 ("design", design, "design ellipse",
                  pg.mkPen(theme.TEXT_0, width=1.6, style=Qt.PenStyle.DashLine)))
        shown = 0
        for key, xy, name, pen in specs:
            item = items.get(key)
            if xy is None or len(xy[0]) == 0:
                if item is not None and item in panel.plot.items:
                    panel.plot.removeItem(item)
                    leg.removeItem(item)
                continue
            if item is None:
                item = pg.PlotDataItem(name=name, pen=pen)
                item.setZValue(10)
                items[key] = item
            if item not in panel.plot.items:
                panel.plot.addItem(item, ignoreBounds=True)
                leg.addItem(item, self._ELLIPSE_LEGEND[key])
            item.setData(np.asarray(xy[0], dtype=float), np.asarray(xy[1], dtype=float))
            shown += 1
        leg.setVisible(shown > 0)

    def _clear_ellipses(self) -> None:
        for _plane, panel, base in getattr(self, "_ell_planes", ()):
            self._set_plane_items(panel, None, None)
            if getattr(panel, "_title", None) != base:
                panel.set_title(base)

    def _extra_panels(self):
        """Expose raw per-particle coordinates — DensityPanels histogram
        their inputs and don't retain (x, y) themselves.  Uses the SAME
        selected location as the plot so Ctrl+S export matches the view."""
        particles = self._current_particles()
        if particles is None or len(particles) == 0:
            return []
        # Same fold as the view, so a Ctrl+S CSV never mixes a folded
        # picture with a raw φ column.
        q, _ = self._folded(np.asarray(particles))
        n = q.shape[0]
        idx = np.arange(n, dtype=float)
        names = ("x_mm", "xprime_mrad", "y_mm", "yprime_mrad",
                 "phi_deg", "dW_MeV")
        curves = [_Curve(name=names[i], x=idx, y=q[:, i].astype(float))
                  for i in range(min(6, q.shape[1]))]
        return [_Panel(label="phase_space_particles",
                       xlabel="particle index", ylabel="",
                       curves=curves)]


_CHANNEL_LABEL = {
    "STAT_E": "Static E  (DC electric)",
    "STAT_B": "Static B  (solenoid / DC magnetic)",
    "RF_E":   "RF E      (cavity electric)",
    "RF_B":   "RF B      (cavity magnetic)",
}


class _BmagPopup(_DesignProbeMixin, _PopupPlot):
    """BMAG along s, per plane: the run's own Twiss at every record against
    the design — the error-free envelope of the current lattice and
    Beam-tab config — BMAG = ½(β_b γ_d − 2α_b α_d + γ_b β_d), 1 = matched."""

    def __init__(self, parent, state: AppState):
        super().__init__(parent, "BMAG along s  —  x · y · z  (1 = matched)", size=(1000, 560))
        self._state = state
        self._probe_worker = None
        self._probe_sig_pending = None
        self._design_failed_sig = None
        self._design_error = ""
        self._last_results = None
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        from PyQt6.QtWidgets import QCheckBox, QHBoxLayout
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        ctrl.addWidget(QLabel("Display:"))
        self._mode_combo = _mk_mode_combo(self._on_mode_changed)
        ctrl.addWidget(self._mode_combo)
        self._chk_lat = QCheckBox("Show lattice")
        self._chk_lat.setChecked(True)
        self._chk_lat.toggled.connect(self.set_lattice_strip_visible)
        ctrl.addWidget(self._chk_lat)
        ctrl.addStretch(1)
        self._info = QLabel("")
        self._info.setStyleSheet(f"color:{theme.TEXT_1};")
        self._info.setToolTip(
            "BMAG = ½(β_b γ_d − 2 α_b α_d + γ_b β_d) between the beam's\n"
            "Twiss at each record and the design Twiss at the same s\n"
            "(nearest design row within 0.5 mm).  1 = matched; the\n"
            "mismatch amplitude is BMAG + √(BMAG² − 1).\n"
            "Design: the error-free envelope of the current lattice and\n"
            "Beam-tab config (computed once in the background, shared with\n"
            "the phase-space ellipses and the tune-depression popup).\n"
            "Raw uses the projected Twiss (dispersion included);\n"
            "Dispersion-corrected the betatron Twiss, transverse planes\n"
            "only.  No longitudinal value for DC records.")
        ctrl.addWidget(self._info)
        v.addLayout(ctrl)
        self._plot = _mk_plot("BMAG (1 = matched)")
        self._plot.addItem(pg.InfiniteLine(
            pos=1.0, angle=0, pen=pg.mkPen(theme.TEXT_1, width=0.8, style=Qt.PenStyle.DashLine)))
        self._cx = self._plot.plot(pen=curve_pen(theme.ACCENT), name="BMAG_x", connect="finite")
        self._cy = self._plot.plot(pen=curve_pen("#a3e635"), name="BMAG_y", connect="finite")
        self._cz = self._plot.plot(pen=curve_pen("#fbbf24"), name="BMAG_z", connect="finite")
        v.addWidget(self._plot, stretch=1)
        self.attach_lattice_strip(self._plot)
        if state is not None:
            for _sig_name in ("beam_config_changed", "lattice_changed"):
                try:
                    getattr(state, _sig_name).connect(self._on_design_inputs_changed)
                except Exception:                            # noqa: BLE001
                    pass

    def refresh(self, results):
        self._last_results = results
        self._redraw()

    def _on_mode_changed(self, _index) -> None:
        self._redraw()

    def _on_design_inputs_changed(self, *_args) -> None:
        self._design_failed_sig = None
        self._design_error = ""
        if self.isVisible():
            try:
                self._redraw()
            except RuntimeError:
                pass

    def _clear(self, msg: str) -> None:
        for c in (self._cx, self._cy, self._cz):
            c.setData([], [])
        self._info.setText(msg)

    def _redraw(self) -> None:
        results = self._last_results
        if results is None or not len(getattr(results, "s", []) or []):
            self._clear("no results")
            return
        env, status = self._design_env()
        if env is None:
            self._clear(status)
            return
        out = _bmag_along_s(results, env, betatron=(self._mode_combo.currentIndex() == 1))
        if out is None:
            self._clear("no σ matrices recorded in this run")
            return
        self._cx.setData(out["s_mm"], out["x"])
        self._cy.setData(out["s_mm"], out["y"])
        self._cz.setData(out["s_mm"], out["z"])
        n = int(np.isfinite(out["x"]).sum())
        self._info.setText(f"{status} · {n} of {out['s_mm'].size} records matched")


def _expand_channel_to_grid(ch, *, oversample_xy: int = 25,
                             r_max: float | None = None,
                             ) -> "tuple[dict, dict, list[str]]":
    """Convert any FieldChannel into a uniform ``(axes, comps, ax_order)``.

    Returns:
        axes : ``{'x': ndarray, 'y': ndarray, 'z': ndarray}`` (mm).
        comps: ``{'Fx': arr, 'Fy': arr, 'Fz': arr, 'Fr': arr | None}``.
               Each ``arr`` has shape ``(nx, ny, nz)`` for Cartesian, or
               ``(nz, nr)`` for the 2-D-cyl Fr/Fz cross-views.
        ax_order: 3-element list naming the array's axes in order.

    Geometries:
        1  (1-D on-axis)        → expand to 3-D Cart via paraxial.
        4/5 (2-D cyl)           → expand to 3-D Cart via Fr/Fz on r.
        6  (2-D Cart x-y)       → return as-is, broadcast over a single z.
        7  (3-D Cart)           → return as-is.
        9  (1-D quad gradient)  → expand to 3-D Cart with Bx=G·y, By=G·x.
    """
    g = ch.geometry
    z = np.asarray(ch.z, dtype=float) if ch.z is not None else None

    # -------- helper: build an x-y grid of half-radius r_max --------
    def _xy_grid(r_max_mm: float, n: int):
        if r_max_mm <= 0:
            r_max_mm = 1.0
        xs = np.linspace(-r_max_mm, r_max_mm, n)
        ys = np.linspace(-r_max_mm, r_max_mm, n)
        return xs, ys

    # ------------------- 1-D on-axis (Fz only) ----------------------
    if g == 1 and z is not None and ch.Fz is not None:
        Fz_axis = np.asarray(ch.Fz, dtype=float)
        # Paraxial off-axis: Fr = -(r/2)·dFz/dz.  Expand on a synthetic
        # x-y grid; r_max defaults to a small fraction of the longitudinal
        # span so the off-axis derivative stays valid.
        if r_max is None:
            r_max = max(5.0, 0.05 * (z[-1] - z[0]))
        xs, ys = _xy_grid(r_max, oversample_xy)
        dFz_dz = np.gradient(Fz_axis, z)
        # Build (nx, ny, nz) arrays.
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        R = np.hypot(X, Y)
        # Fz uniform across xy on-axis paraxial.
        Fz = np.broadcast_to(Fz_axis[None, None, :], (xs.size, ys.size, z.size)).copy()
        # Fr(x, y, z) = -(R / 2) · dFz/dz.
        Fr = -0.5 * R[:, :, None] * dFz_dz[None, None, :]
        # Decompose to Fx, Fy with safe-r guard.
        safe_R = np.where(R > 1e-12, R, 1.0)
        Fx = Fr * (X / safe_R)[:, :, None]
        Fy = Fr * (Y / safe_R)[:, :, None]
        zero = R < 1e-12
        Fx[zero, :] = 0.0
        Fy[zero, :] = 0.0
        return ({"x": xs, "y": ys, "z": z},
                {"Fx": Fx, "Fy": Fy, "Fz": Fz, "Fr": Fr},
                ["x", "y", "z"])

    # ------------------- 1-D quad gradient G(z) ---------------------
    if g == 9 and z is not None and ch.Fz is not None:
        Gz = np.asarray(ch.Fz, dtype=float)   # T/m
        if r_max is None:
            r_max = 5.0
        xs, ys = _xy_grid(r_max, oversample_xy)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        # Bx = G·y, By = G·x.  G in T/m, x/y in mm → factor 1e-3 → T.
        Bx = (Y[:, :, None] * 1e-3) * Gz[None, None, :]
        By = (X[:, :, None] * 1e-3) * Gz[None, None, :]
        Bz = np.zeros((xs.size, ys.size, z.size))
        return ({"x": xs, "y": ys, "z": z},
                {"Fx": Bx, "Fy": By, "Fz": Bz, "Fr": None},
                ["x", "y", "z"])

    # ------------------- 2-D cyl (z-r) ------------------------------
    if g in (4, 5) and z is not None and ch.r is not None:
        r = np.asarray(ch.r, dtype=float)
        Fz_zr = np.asarray(ch.Fz, dtype=float) if ch.Fz is not None else None
        Fr_zr = np.asarray(ch.Fr, dtype=float) if ch.Fr is not None else None
        # Loader convention: (n_z, n_r) — match _sample_cart_2d_cyl.
        if Fz_zr is not None and Fz_zr.shape != (z.size, r.size):
            # Some loaders may emit (n_r, n_z); transpose to (n_z, n_r).
            if Fz_zr.shape == (r.size, z.size):
                Fz_zr = Fz_zr.T
        if Fr_zr is not None and Fr_zr.shape != (z.size, r.size):
            if Fr_zr.shape == (r.size, z.size):
                Fr_zr = Fr_zr.T
        # Build a synthetic Cart grid covering ±r[-1].
        rmax = float(r[-1]) if r_max is None else r_max
        xs, ys = _xy_grid(rmax, oversample_xy)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        R = np.hypot(X, Y)
        # Bilinear interpolate Fz(z, r) and Fr(z, r) for every (x, y, z).
        # Vectorise: for each z slice, interp over R.
        nz = z.size
        Fz_full = np.zeros((xs.size, ys.size, nz))
        Fr_full = np.zeros((xs.size, ys.size, nz)) if Fr_zr is not None else None
        for k in range(nz):
            if Fz_zr is not None:
                Fz_full[..., k] = np.interp(R, r, Fz_zr[k, :], left=Fz_zr[k, 0],
                                              right=Fz_zr[k, -1])
            if Fr_full is not None:
                Fr_full[..., k] = np.interp(R, r, Fr_zr[k, :], left=Fr_zr[k, 0],
                                              right=Fr_zr[k, -1])
        # Decompose Fr → Fx, Fy.
        if Fr_full is not None:
            safe_R = np.where(R > 1e-12, R, 1.0)
            Fx = Fr_full * (X / safe_R)[:, :, None]
            Fy = Fr_full * (Y / safe_R)[:, :, None]
            zero = R < 1e-12
            Fx[zero, :] = 0.0
            Fy[zero, :] = 0.0
        else:
            Fx = np.zeros_like(Fz_full)
            Fy = np.zeros_like(Fz_full)
        return ({"x": xs, "y": ys, "z": z},
                {"Fx": Fx, "Fy": Fy, "Fz": Fz_full, "Fr": Fr_full},
                ["x", "y", "z"])

    # ------------------- 2-D Cart (x-y, no z) -----------------------
    if g == 6 and ch.x is not None and ch.y is not None:
        xs = np.asarray(ch.x, dtype=float)
        ys = np.asarray(ch.y, dtype=float)
        # Single z-slice; broadcast to (nx, ny, 1).
        z_arr = z if z is not None and z.size > 0 else np.array([0.0])
        nz = z_arr.size
        comps = {}
        for k in ("Fx", "Fy", "Fz"):
            arr = getattr(ch, k, None)
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=float)
            if arr.shape == (xs.size, ys.size):
                comps[k] = np.broadcast_to(arr[:, :, None], (xs.size, ys.size, nz)).copy()
            else:
                comps[k] = None
        return ({"x": xs, "y": ys, "z": z_arr}, comps, ["x", "y", "z"])

    # ------------------- 3-D Cart (native) --------------------------
    if g == 7 and ch.x is not None and ch.y is not None and z is not None:
        xs = np.asarray(ch.x, dtype=float)
        ys = np.asarray(ch.y, dtype=float)
        comps = {}
        for k in ("Fx", "Fy", "Fz"):
            arr = getattr(ch, k, None)
            if arr is None:
                comps[k] = None; continue
            comps[k] = np.asarray(arr, dtype=float)
        comps["Fr"] = None    # not native
        return ({"x": xs, "y": ys, "z": z}, comps, ["x", "y", "z"])

    # Fallback: nothing we recognise.
    return ({}, {}, [])


class _FieldMapPopup(_PopupPlot):
    """Field-map visualiser: 2D contour + 1D line cuts.

    Lets the user pick (a) a FieldMap / FieldMap3D element from the
    lattice, or a map inside a SUPERPOSE_MAP cluster, (b) a Channel
    (STAT_E / STAT_B / RF_E / RF_B), and (c) a component (Fx, Fy, Fz, Fr,
    Fq).  It shows the file's values; the info line gives the factor a run
    multiplies them by.  Renders:

    * a 2D pseudocolour heatmap of the chosen component on the two
      "in-plane" axes, sliced at the user-picked third-axis coordinate
      (slider).  For native 2-D maps the heatmap is the whole map; for
      1-D maps the heatmap stays empty.
    * three 1-D line plots showing F along each axis at the chosen
      coordinates on the other two.

    Sliders pick the slice indices in each available axis; the line
    plots and the 2-D slice update live.
    """

    def __init__(self, parent, state):
        super().__init__(parent, "Field Map · 2D contour + 1D cuts",
                         size=(1500, 920))
        from PyQt6.QtWidgets import (
            QComboBox, QSlider, QPushButton, QSplitter, QGroupBox,
        )
        from linac_gen_gui.interphase.plots.plot_style import (
            configure_pyqtgraph_defaults,
        )
        configure_pyqtgraph_defaults()

        self._state = state
        self._channel_obj_map: dict = {}     # combo idx → FieldChannel
        self._component_keys: list = []      # combo idx → "Fx"/"Fy"/...
        self._suspend_signals = False

        v = QVBoxLayout(self); v.setContentsMargins(10, 10, 10, 10); v.setSpacing(6)

        # ── Top toolbar: element / channel / component selectors ──
        tb = QHBoxLayout(); tb.setSpacing(8)
        tb.addWidget(QLabel("Element:"))
        self._el_combo = QComboBox(); self._el_combo.setMinimumWidth(220)
        self._el_combo.currentIndexChanged.connect(self._on_element_choice)
        tb.addWidget(self._el_combo)
        tb.addWidget(QLabel("Channel:"))
        self._ch_combo = QComboBox(); self._ch_combo.setMinimumWidth(120)
        self._ch_combo.currentIndexChanged.connect(self._on_channel_choice)
        tb.addWidget(self._ch_combo)
        tb.addWidget(QLabel("Component:"))
        self._cp_combo = QComboBox(); self._cp_combo.setMinimumWidth(80)
        self._cp_combo.currentIndexChanged.connect(self._redraw_new)
        tb.addWidget(self._cp_combo)
        tb.addWidget(QLabel("2D plane:"))
        self._plane_combo = QComboBox(); self._plane_combo.setMinimumWidth(80)
        self._plane_combo.currentIndexChanged.connect(self._redraw_new)
        tb.addWidget(self._plane_combo)
        recompute = QPushButton("Reload")
        recompute.clicked.connect(self._populate_elements)
        tb.addWidget(recompute)
        tb.addStretch(1)
        self._info = QLabel("")
        self._info.setStyleSheet(
            f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO}; font-size:10px;"
        )
        self._info.setWordWrap(True)        # (it must not widen the window)
        tb.addWidget(self._info, stretch=2)
        v.addLayout(tb)

        # ── Slice-coordinate sliders (one per axis) ──
        sb = QGridLayout(); sb.setSpacing(4)
        self._sliders: dict[str, QSlider] = {}
        self._slider_labels: dict[str, QLabel] = {}
        for r, ax in enumerate(("x", "y", "z")):
            lab = QLabel(f"{ax}:"); lab.setMinimumWidth(20)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setMinimum(0); sl.setMaximum(0)
            sl.setSingleStep(1); sl.setPageStep(5)
            sl.setEnabled(False)
            val = QLabel("—"); val.setMinimumWidth(120)
            val.setStyleSheet(f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO};")
            sl.valueChanged.connect(self._on_slider_changed)
            sb.addWidget(lab, r, 0)
            sb.addWidget(sl,  r, 1)
            sb.addWidget(val, r, 2)
            self._sliders[ax] = sl
            self._slider_labels[ax] = val
        sb.setColumnStretch(1, 1)
        sb_group = QGroupBox("Slice coordinates")
        sb_group.setStyleSheet(
            f"QGroupBox {{ color:{theme.TEXT_2}; border:1px solid {theme.BORDER_2};"
            f" border-radius:4px; margin-top:6px; padding:4px; }}"
            f"QGroupBox::title {{ subcontrol-origin: margin; left:8px;"
            f" padding:0 4px; }}"
        )
        sb_group.setLayout(sb)
        v.addWidget(sb_group)

        # ── Main split: heatmap (left) + 3 line plots (right) ──
        split = QSplitter(Qt.Orientation.Horizontal)
        # 2D heatmap shell — pyqtgraph GraphicsLayoutWidget gives us
        # a PlotItem + ColorBar pair just like DensityPanel.
        from pyqtgraph import GraphicsLayoutWidget, ImageItem, ColorBarItem
        self._gl = GraphicsLayoutWidget()
        self._gl.setBackground(theme.BG_INSET)
        self._heat_plot = self._gl.addPlot(row=0, col=0)
        self._heat_plot.setMenuEnabled(False)
        self._heat_plot.showGrid(x=True, y=True, alpha=0.25)
        self._heat_plot.setAspectLocked(False)
        self._image = ImageItem(axisOrder="row-major")
        self._heat_plot.addItem(self._image)
        # Diverging colormap (blue → white → red) suits ± field components.
        from pyqtgraph import colormap as pgcmap
        try:
            self._cmap = pgcmap.get("CET-D1A")
        except Exception:                                   # noqa: BLE001
            self._cmap = pgcmap.get("magma")
        self._image.setLookupTable(self._cmap.getLookupTable(0.0, 1.0, 256))
        self._cbar = ColorBarItem(
            colorMap=self._cmap, values=(-1.0, 1.0),
            label="F", interactive=False,
            orientation="v", width=14,
        )
        self._cbar.setFixedWidth(56)
        self._cbar.setImageItem(self._image, insert_in=self._heat_plot)
        # Cross-hair lines on the heatmap to show the 1D cut locations.
        self._vline = pg.InfiniteLine(0.0, angle=90,
                                       pen=pg.mkPen("#facc15", width=1))
        self._hline = pg.InfiniteLine(0.0, angle=0,
                                       pen=pg.mkPen("#facc15", width=1))
        self._heat_plot.addItem(self._vline); self._heat_plot.addItem(self._hline)
        split.addWidget(self._gl)

        # Right column: three line plots (F vs x, F vs y, F vs z).
        right = QWidget(); rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(4)
        self._line_plots: dict[str, pg.PlotWidget] = {}
        self._line_curves: dict[str, pg.PlotDataItem] = {}
        self._line_markers: dict[str, pg.InfiniteLine] = {}
        for ax in ("x", "y", "z"):
            p = _mk_plot(f"F vs {ax}", "")
            p.setLabel("bottom", ax, units="mm")
            curve = p.plot(pen=curve_pen(theme.ACCENT, width=2.0))
            mark = pg.InfiniteLine(0.0, angle=90,
                                    pen=pg.mkPen("#facc15", width=1,
                                                  style=Qt.PenStyle.DashLine))
            p.addItem(mark)
            rl.addWidget(p, stretch=1)
            self._line_plots[ax] = p
            self._line_curves[ax] = curve
            self._line_markers[ax] = mark
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        v.addWidget(split, stretch=1)

        # Subscribe to lattice changes so the element combo stays fresh.
        if state is not None:
            try:
                state.lattice_changed.connect(self._populate_elements)
            except Exception:                              # noqa: BLE001
                pass

        self._populate_elements()

    # ------------------------------------------------------------------
    def _populate_elements(self, *_args) -> None:
        """Rebuild the element dropdown from the current lattice."""
        self._suspend_signals = True
        try:
            self._el_combo.clear()
            lat = self._state.lattice if self._state else None
            self._fm_elements = []
            for i, el, cluster in _field_map_entries(lat):
                self._fm_elements.append((i, el))
                if cluster is not None:
                    self._el_combo.addItem(_cluster_map_label(i, cluster, el))
                    continue
                cls = type(el).__name__
                # Quick "what is it" label from the channel set:
                #   STAT_B only      → solenoid
                #   RF_E (+RF_B)     → cavity
                #   STAT_E only      → DC E
                kind = ""
                fd = getattr(el, "field_data", None)
                if fd is not None and fd.channels:
                    chs = {c.name for c in fd.channels.keys()}
                    if "STAT_B" in chs and not (chs & {"RF_E", "RF_B"}):
                        kind = "solenoid"
                    elif chs & {"RF_E", "RF_B"}:
                        kind = "cavity"
                    elif "STAT_E" in chs:
                        kind = "DC electric"
                suffix = f" — {kind}" if kind else ""
                self._el_combo.addItem(f"[{i}] {el.name}  ({cls}){suffix}")
            if not self._fm_elements:
                self._el_combo.addItem("(no field-map elements)")
                self._info.setText("Load a lattice with FIELD_MAP elements.")
                self._ch_combo.clear(); self._cp_combo.clear()
                self._reset_plots()
                return
            self._el_combo.setCurrentIndex(0)
        finally:
            self._suspend_signals = False
        self._on_element_changed()

    def _on_element_choice(self, *_args) -> None:
        if not self._suspend_signals:
            rearm_autorange(self)          # another element: a new plot
        self._on_element_changed()

    def _on_channel_choice(self, *_args) -> None:
        if not self._suspend_signals:
            rearm_autorange(self)          # another channel: a new plot
        self._on_channel_changed()

    def _on_element_changed(self, *_args) -> None:
        if self._suspend_signals or not getattr(self, "_fm_elements", None):
            return
        idx = max(0, self._el_combo.currentIndex())
        if idx >= len(self._fm_elements):
            return
        _, el = self._fm_elements[idx]
        fd = getattr(el, "field_data", None)
        self._suspend_signals = True
        try:
            self._ch_combo.clear()
            self._channel_obj_map.clear()
            if fd is None or not getattr(fd, "channels", None):
                self._ch_combo.addItem("(no channels)")
                self._cp_combo.clear()
                self._reset_plots()
                self._info.setText("Element has no channel data.")
                return
            for ch_enum, ch in fd.channels.items():
                name = getattr(ch_enum, "name", str(ch_enum))
                pretty = _CHANNEL_LABEL.get(name, name)
                geom_lbl = {
                    1: "1D on-axis",
                    4: "2D cyl  (TM)", 5: "2D cyl  (TE)",
                    6: "2D Cart", 7: "3D Cart",
                    9: "1D quad gradient",
                }.get(ch.geometry, f"geom={ch.geometry}")
                self._ch_combo.addItem(f"{pretty}  ·  {geom_lbl}")
                self._channel_obj_map[self._ch_combo.count() - 1] = ch
            self._ch_combo.setCurrentIndex(0)
        finally:
            self._suspend_signals = False
        self._on_channel_changed()

    def _on_channel_changed(self, *_args) -> None:
        if self._suspend_signals:
            return
        ch_idx = max(0, self._ch_combo.currentIndex())
        ch = self._channel_obj_map.get(ch_idx)
        if ch is None:
            self._cp_combo.clear()
            self._reset_plots()
            return
        # Build the synthetic uniform-grid representation once; all
        # downstream plotting operates on this.
        axes, comps, ax_order = _expand_channel_to_grid(ch)
        self._axes = axes
        self._comps = comps
        self._ax_order = ax_order
        self._suspend_signals = True
        try:
            self._cp_combo.clear()
            self._component_keys = []
            # Always offer the standard set; only those with data in
            # ``comps`` are kept.  ``Fr`` is offered only when natively
            # available or computed from a 1-D / 2-D-cyl expansion.
            for key in ("Fx", "Fy", "Fz", "Fr"):
                arr = comps.get(key)
                if arr is not None and arr.size > 0 and np.any(np.isfinite(arr)):
                    self._cp_combo.addItem(key)
                    self._component_keys.append(key)
            # Available 2-D plane choices: any pair from the axes dict.
            self._plane_combo.clear()
            self._plane_combo.addItem("(none)")
            for a, b in (("x", "y"), ("x", "z"), ("y", "z")):
                if a in axes and b in axes:
                    self._plane_combo.addItem(f"{a}-{b}")
            # Default plane: x-z is usually the most physically meaningful
            # for a solenoid / RF cavity (longitudinal slice through axis).
            for cand in ("x-z", "x-y", "y-z"):
                idx = self._plane_combo.findText(cand)
                if idx > 0:
                    self._plane_combo.setCurrentIndex(idx); break
            # Configure sliders for each axis.
            for ax in ("x", "y", "z"):
                arr = axes.get(ax)
                sl = self._sliders[ax]
                if arr is None or len(arr) == 0:
                    sl.setEnabled(False); sl.setMaximum(0); sl.setValue(0)
                    self._slider_labels[ax].setText("—")
                else:
                    sl.setEnabled(True)
                    sl.setMaximum(len(arr) - 1)
                    # Default cuts: x = y = 0 (on-axis), z = midpoint.
                    if ax == "z":
                        i0 = len(arr) // 2
                    else:
                        i0 = int(np.argmin(np.abs(arr)))
                    sl.setValue(i0)
                    self._slider_labels[ax].setText(f"{arr[i0]:.3f} mm")
        finally:
            self._suspend_signals = False
        self._redraw()

    def _channel_axes(self, ch) -> dict[str, np.ndarray]:
        out = {}
        for ax in ("x", "y", "z", "r"):
            arr = getattr(ch, ax, None)
            if arr is not None and np.asarray(arr).size > 0:
                out[ax] = np.asarray(arr, dtype=float)
        return out

    def _on_slider_changed(self, *_args) -> None:
        if self._suspend_signals:
            return
        # Refresh label values then redraw (cheap).
        ch = self._channel_obj_map.get(self._ch_combo.currentIndex())
        if ch is None:
            return
        axes = self._channel_axes(ch)
        for ax in ("x", "y", "z"):
            arr = axes.get(ax)
            if arr is None or len(arr) == 0:
                continue
            i = min(self._sliders[ax].value(), len(arr) - 1)
            self._slider_labels[ax].setText(f"{arr[i]:.3f} mm")
        self._redraw()

    def _reset_plots(self) -> None:
        self._image.setImage(np.zeros((2, 2)))
        for ax in ("x", "y", "z"):
            self._line_curves[ax].setData([], [])

    def _redraw(self, *_args) -> None:
        if self._suspend_signals:
            return
        cp_idx = self._cp_combo.currentIndex()
        if not getattr(self, "_comps", None) or cp_idx < 0:
            self._reset_plots(); return
        if cp_idx >= len(self._component_keys):
            self._reset_plots(); return
        key = self._component_keys[cp_idx]
        F = self._comps.get(key)
        axes = self._axes
        if F is None or F.size == 0:
            self._reset_plots(); return
        ax_order = self._ax_order   # always ['x', 'y', 'z']
        # Indices on each axis (clamped to slider).
        idx = {}
        for ax in ("x", "y", "z"):
            if ax in axes and len(axes[ax]) > 0:
                idx[ax] = min(self._sliders[ax].value(), len(axes[ax]) - 1)

        # ----- 2-D heatmap on the chosen plane ------------------------
        plane = self._plane_combo.currentText()
        if plane and plane != "(none)" and "-" in plane:
            a, b = plane.split("-")
            self._draw_heatmap(F, ax_order, axes, idx, a, b)
            self._heat_plot.setLabel("bottom", a, units="mm")
            self._heat_plot.setLabel("left",   b, units="mm")
        else:
            self._image.setImage(np.zeros((2, 2)))

        # ----- 1-D line plots -----------------------------------------
        for ax in ("x", "y", "z"):
            self._draw_line_along(ax, F, ax_order, axes, idx)
        # Sync cross-hairs.
        if plane and plane != "(none)" and "-" in plane:
            a, b = plane.split("-")
            if a in axes:
                self._vline.setValue(float(axes[a][idx.get(a, 0)]))
            if b in axes:
                self._hline.setValue(float(axes[b][idx.get(b, 0)]))
        # Info ribbon.
        ch = self._channel_obj_map.get(self._ch_combo.currentIndex())
        geom = ch.geometry if ch is not None else "?"
        derived = ""
        if geom in (1, 9, 4, 5) and key in ("Fx", "Fy", "Fr"):
            derived = " (derived from on-axis Fz)"
        finite = np.isfinite(F)
        if finite.any():
            stats = (f"|F|max={float(np.nanmax(np.abs(F))):.3g}  "
                     f"min={float(np.nanmin(F)):.3g}  "
                     f"max={float(np.nanmax(F)):.3g}")
        else:
            stats = "(no finite values)"
        el_idx = self._el_combo.currentIndex()
        factor = (_channel_run_factor(self._fm_elements[el_idx][1], ch)
                  if 0 <= el_idx < len(self._fm_elements) else None)
        self._info.setText(
            f"{key}{derived}  ·  shape={F.shape}  ·  geom={geom}  ·  {stats}"
            + (f"  ·  the run scales these ×{factor:.4g}"
               if factor is not None else "")
        )

    def _infer_axis_order(self, shape, axes, geometry) -> list[str]:
        """Best-effort mapping of F's array dims to grid axes.

        Loader conventions in this codebase:
          * geometry==1: F has shape (nz,)              → ['z']
          * geometry==4 or 5 (cyl): F has shape (nz, nr) → ['z', 'r']
          * geometry==6 (2D Cart): F has shape (nx, ny)  → ['x', 'y']
          * geometry==7 (3D Cart): F has shape (nx, ny, nz) → ['x','y','z']
          * geometry==9: F has shape (nz,)              → ['z']
        """
        if geometry in (1, 9):
            return ["z"]
        if geometry in (4, 5):
            return ["z", "r"]
        if geometry == 6:
            return ["x", "y"]
        if geometry == 7:
            return ["x", "y", "z"]
        # Fallback: match dims to axes by length.
        order = []
        used = set()
        for d in shape:
            for ax, arr in axes.items():
                if ax in used:
                    continue
                if len(arr) == d:
                    order.append(ax); used.add(ax); break
            else:
                order.append("?")
        return order

    def _slice_to_2d(self, F: np.ndarray, ax_order: list[str],
                     a: str, b: str, idx: dict) -> "tuple[np.ndarray, str, str] | None":
        """Reduce F to a 2-D array over (a, b) by fixing the other dims.

        Returns ``(F2d_with_a_along_rows_b_along_cols, a, b)`` or None
        if the chosen pair isn't extractable.
        """
        if a not in ax_order or b not in ax_order:
            return None
        # Move (a, b) to the front of the array.
        keep_axes = [ax_order.index(a), ax_order.index(b)]
        slice_axes = [i for i in range(F.ndim) if i not in keep_axes]
        # Reduce slice axes by indexing.
        sl = [slice(None)] * F.ndim
        for ai in slice_axes:
            ax_name = ax_order[ai]
            sl[ai] = idx.get(ax_name, 0)
        F2 = F[tuple(sl)]
        # F2 still has dims in (a, b) order if a-axis-index < b-axis-index;
        # if reversed, transpose.
        if ax_order.index(a) > ax_order.index(b):
            F2 = F2.T
        return F2, a, b

    def _draw_heatmap(self, F, ax_order, axes, idx, a, b) -> None:
        out = self._slice_to_2d(F, ax_order, a, b, idx)
        if out is None:
            self._image.setImage(np.zeros((2, 2)))
            return
        F2, a, b = out
        # ImageItem: axisOrder='row-major' → image[r, c] with rows=y.
        # We want axis a along the *horizontal* direction → transpose.
        img = F2.T if F2.shape[0] == len(axes[a]) else F2
        # Symmetric levels for diverging colormap when sign-changing.
        finite = np.isfinite(F2)
        if not finite.any():
            self._image.setImage(np.zeros((2, 2))); return
        vmax = float(np.nanmax(np.abs(F2)))
        if vmax == 0.0:
            vmax = 1.0
        if (F2[finite] < 0).any() and (F2[finite] > 0).any():
            lo, hi = -vmax, vmax
        else:
            lo, hi = float(np.nanmin(F2)), float(np.nanmax(F2))
            if hi <= lo:
                hi = lo + 1.0
        self._image.setImage(img, autoLevels=False)
        self._image.setLevels((lo, hi))
        self._cbar.setLevels((lo, hi))
        # Position the image rectangle in data coordinates.
        a_arr = axes[a]; b_arr = axes[b]
        a0 = float(a_arr[0]); aN = float(a_arr[-1])
        b0 = float(b_arr[0]); bN = float(b_arr[-1])
        self._image.setRect(pg.QtCore.QRectF(
            a0, b0, aN - a0, bN - b0,
        ))

    def _draw_line_along(self, line_ax, F, ax_order, axes, idx) -> None:
        plot = self._line_plots[line_ax]; curve = self._line_curves[line_ax]
        marker = self._line_markers[line_ax]
        if line_ax not in ax_order:
            curve.setData([], []); return
        # Build slicer that varies line_ax and fixes all others.
        sl = [slice(None)] * F.ndim
        for i, ax_name in enumerate(ax_order):
            if ax_name == line_ax:
                continue
            sl[i] = idx.get(ax_name, 0)
        line = F[tuple(sl)]
        x_axis = axes[line_ax] if line_ax in axes else np.arange(line.size)
        if line.size == 0 or x_axis.size != line.size:
            curve.setData([], []); return
        curve.setData(x_axis, line)
        # Marker = where the OTHER cuts are placed for cross-reference.
        # On F-vs-x, mark the y-coordinate at which we sliced (if y exists).
        # That visualisation is not very meaningful — mark the slice point on
        # this axis itself (always 0 mm or the chosen index value).
        cur_idx = idx.get(line_ax, 0) if line_ax in idx else 0
        if line_ax in axes and len(axes[line_ax]) > cur_idx:
            marker.setValue(float(axes[line_ax][cur_idx]))

    def refresh(self, results) -> None:
        """API parity with other popups; field maps don't depend on results."""
        self._populate_elements()


class _TtfPopup(_PopupPlot):
    """Transit-time factor T(β) plotted across an RF cavity's β range.

    For each FieldMap / FieldMap3D RF cavity (carrying an RF_E channel)
    this popup computes the **phase-optimised TTF**::

        I_c(β) = ∫ E_z(z) · cos(2π z / (β λ)) dz
        I_s(β) = ∫ E_z(z) · sin(2π z / (β λ)) dz
        T(β)   = √(I_c² + I_s²) / ∫|E_z(z)| dz

    The peak of T(β) is annotated as ``β_opt``.  When tracking results
    are available, the *current beam β* at the cavity is also drawn as
    a vertical reference so the user can see how far the design β sits
    from the actual operating β.
    """

    def __init__(self, parent, state):
        super().__init__(parent,
                         "Transit-time factor T(β)  —  RF cavities",
                         size=(1200, 720))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)

        from PyQt6.QtWidgets import QComboBox, QPushButton, QDoubleSpinBox
        tb = QHBoxLayout(); tb.setSpacing(8)
        tb.addWidget(QLabel("Cavity:"))
        self._el_combo = QComboBox(); self._el_combo.setMinimumWidth(280)
        self._el_combo.currentIndexChanged.connect(self._redraw_new)
        tb.addWidget(self._el_combo)
        tb.addWidget(QLabel("β range:"))
        self._beta_min = QDoubleSpinBox()
        self._beta_min.setRange(0.005, 0.99); self._beta_min.setDecimals(3)
        self._beta_min.setSingleStep(0.01); self._beta_min.setValue(0.05)
        self._beta_min.valueChanged.connect(self._redraw_new)
        tb.addWidget(self._beta_min)
        tb.addWidget(QLabel("→"))
        self._beta_max = QDoubleSpinBox()
        self._beta_max.setRange(0.01, 1.0); self._beta_max.setDecimals(3)
        self._beta_max.setSingleStep(0.01); self._beta_max.setValue(1.0)
        self._beta_max.valueChanged.connect(self._redraw_new)
        tb.addWidget(self._beta_max)
        reload_btn = QPushButton("Reload")
        reload_btn.clicked.connect(self._populate)
        tb.addWidget(reload_btn)
        tb.addStretch(1)
        self._info = QLabel("")
        self._info.setStyleSheet(
            f"color:{theme.TEXT_2}; font-family:{theme.FONT_MONO}; font-size:11px;"
        )
        tb.addWidget(self._info, stretch=2)
        v.addLayout(tb)

        self._plot = _mk_plot("T(β)", "")
        self._plot.setLabel("bottom", "β = v/c")
        self._plot.setLabel("left", "T(β)")
        self._curve = self._plot.plot(
            pen=pg.mkPen(theme.ACCENT, width=2.0))
        self._opt_line = pg.InfiniteLine(
            angle=90, pen=pg.mkPen("#facc15", width=1.4,
                                    style=Qt.PenStyle.DashLine),
            label="β_opt", labelOpts={"position": 0.92,
                                       "color": "#facc15"},
        )
        self._opt_line.hide()
        self._plot.addItem(self._opt_line)
        self._beam_line = pg.InfiniteLine(
            angle=90, pen=pg.mkPen("#a3e635", width=1.4,
                                    style=Qt.PenStyle.DotLine),
            label="β_beam", labelOpts={"position": 0.08,
                                        "color": "#a3e635"},
        )
        self._beam_line.hide()
        self._plot.addItem(self._beam_line)
        v.addWidget(self._plot, stretch=1)

        self._fm_elements: list = []
        if state is not None:
            try:
                state.lattice_changed.connect(self._populate)
            except Exception:
                pass
        self._populate()

    def _populate(self, *_):
        self._el_combo.blockSignals(True)
        self._el_combo.clear()
        self._fm_elements = []
        lat = self._state.lattice if self._state is not None else None
        for i, el, cluster in _field_map_entries(lat):
            fd = getattr(el, "field_data", None)
            if fd is None:
                continue
            channel_names = {c.name for c in fd.channels.keys()}
            if "RF_E" not in channel_names:
                continue
            if float(getattr(el, "ke", 0.0)) == 0.0:
                continue
            if float(getattr(el, "frequency", 0.0)) <= 0.0:
                continue
            self._fm_elements.append((i, el))
            where = f"{cluster.name} › " if cluster is not None else ""
            self._el_combo.addItem(
                f"[{i}] {where}{el.name}  (f={el.frequency:.1f} MHz, "
                f"L={el.length:.0f} mm)"
            )
        self._el_combo.blockSignals(False)
        if not self._fm_elements:
            self._info.setText(
                "No RF cavities with field maps in the lattice.")
            self._curve.setData([], [])
            self._opt_line.hide(); self._beam_line.hide()
            return
        self._redraw()

    def _redraw(self, *_):
        if not self._fm_elements:
            return
        i = max(0, self._el_combo.currentIndex())
        if i >= len(self._fm_elements):
            return
        elem_idx, el = self._fm_elements[i]
        ch = _fieldmap_efield_channel(el)
        if ch is None:
            self._info.setText("No electric channel on this element.")
            return
        fz = _fieldmap_onaxis_fz(ch)
        if fz is None or fz.size < 4:
            self._info.setText("On-axis E_z grid too small for TTF.")
            return
        L_m = float(el.length) * 1e-3
        if L_m <= 0:
            self._info.setText("Element length is zero.")
            return
        n = fz.size
        z_m = np.linspace(-L_m / 2.0, L_m / 2.0, n)
        ke = float(getattr(el, "ke", 1.0))
        scale_global = float(getattr(el, "scale", 1.0))
        norm = float(getattr(ch, "norm_factor", 1.0) or 1.0)
        amp = abs(ke * scale_global / norm)
        ez = amp * fz.astype(float)
        c_mps = 299_792_458.0
        f_hz = float(el.frequency) * 1e6
        wl = c_mps / f_hz
        b_lo = max(1e-3, float(self._beta_min.value()))
        b_hi = max(b_lo + 1e-3, float(self._beta_max.value()))
        betas = np.linspace(b_lo, b_hi, 600)
        T = np.zeros_like(betas)
        _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        denom = float(_trap(np.abs(ez), z_m))
        if denom <= 0:
            self._info.setText("∫|E_z|·dz = 0 — cannot normalise TTF.")
            return
        for j, b in enumerate(betas):
            kz = 2.0 * np.pi * z_m / (b * wl)
            ic = float(_trap(ez * np.cos(kz), z_m))
            isn = float(_trap(ez * np.sin(kz), z_m))
            T[j] = np.sqrt(ic * ic + isn * isn) / denom
        self._curve.setData(betas, T)
        j_opt = int(np.argmax(T))
        beta_opt = float(betas[j_opt]); T_opt = float(T[j_opt])
        self._opt_line.setValue(beta_opt)
        self._opt_line.show()
        beam_beta_str = ""
        results = self._state.results if self._state is not None else None
        try:
            ref_bg = list(getattr(results, "ref_bg", []) or [])
            elem_names = list(getattr(results, "element_names", []) or [])
            # (a run records the cluster's name, not the name of a map inside)
            name = self._state.lattice.elements[elem_idx].name
            if elem_names and ref_bg and name in elem_names:
                k = elem_names.index(name)
                bg = float(ref_bg[k])
                bb = bg / np.sqrt(1.0 + bg * bg)
                self._beam_line.setValue(bb); self._beam_line.show()
                beam_beta_str = f"  β_beam={bb:.4f}"
            else:
                self._beam_line.hide()
        except Exception:
            self._beam_line.hide()
        self._info.setText(
            f"β_opt = {beta_opt:.4f}   T(β_opt) = {T_opt:.4f}   "
            f"f = {el.frequency:.1f} MHz   L = {L_m*1e3:.1f} mm   "
            f"∫|E_z|·dz = {denom:.3f} MV{beam_beta_str}"
        )

    def refresh(self, results):
        """Rebuild on results change so β_beam tracks the latest run."""
        self._populate()


class _BpmsPopup(_PopupPlot):
    def __init__(self, parent, state: AppState):
        super().__init__(parent, "BPMs", size=(720, 500))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(10, 10, 10, 10)
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(["BPM", "s [mm]", "σ_x [mm]", "σ_y [mm]", "⟨x⟩ [mm]"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().setVisible(False)
        v.addWidget(self._table)

    def refresh(self, results):
        self._table.setRowCount(0)
        if results is None: return
        s = np.asarray(getattr(results, "s", []), dtype=float)
        sx = np.asarray(getattr(results, "sigma_x", []), dtype=float)
        sy = np.asarray(getattr(results, "sigma_y", []), dtype=float)
        names = getattr(results, "element_names", [])
        centroid = getattr(results, "centroid", None)
        lat = self._state.lattice
        rows = []
        # Source of truth: the lattice's is_bpm flags mapped to record
        # rows via element_exit_idx — correct even with substep
        # recording on, where rows ≠ elements+1 and any positional
        # guess shows drift-interior rows as "BPM readings".  Labeled
        # BPMs ("D01BPM") don't start with "BPM", so the old name-
        # prefix scan stays only as the no-lattice fallback.
        exit_idx = getattr(results, "element_exit_idx", None) or []
        if lat is not None:
            for ei, el in enumerate(lat.elements):
                if not getattr(el, "is_bpm", False):
                    continue
                i = int(exit_idx[ei]) if ei < len(exit_idx) else ei + 1
                if i >= len(names):
                    continue
                rows.append((getattr(el, "name", names[i]),
                             s[i] if i < len(s) else 0.0,
                             sx[i] if i < len(sx) else 0.0,
                             sy[i] if i < len(sy) else 0.0,
                             centroid[i][0] if centroid and i < len(centroid) else 0.0))
        else:
            for i, n in enumerate(names):
                if n and n.upper().startswith("BPM"):
                    rows.append((n,
                                 s[i] if i < len(s) else 0.0,
                                 sx[i] if i < len(sx) else 0.0,
                                 sy[i] if i < len(sy) else 0.0,
                                 centroid[i][0] if centroid and i < len(centroid) else 0.0))
        self._table.setRowCount(len(rows))
        for r, (name, pos, six, siy, cx) in enumerate(rows):
            self._table.setItem(r, 0, QTableWidgetItem(str(name)))
            for c, v in enumerate((pos, six, siy, cx), start=1):
                it = QTableWidgetItem(f"{v:.3f}")
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self._table.setItem(r, c, it)


class _FloorPlanPopup(_PopupPlot):
    """Design-trajectory survey: top view (x–z, aspect-locked) with the
    horizontal dipole arcs highlighted, and a side view (y vs path
    length s) for vertical bends.  Pure lattice geometry — no run
    required."""

    def __init__(self, parent, state: AppState):
        super().__init__(parent, "Floor plan — design trajectory survey",
                         size=(1100, 640))
        self._state = state
        v = QVBoxLayout(self); v.setContentsMargins(12, 12, 12, 12); v.setSpacing(6)
        self._info = QLabel("")
        self._info.setStyleSheet(f"color:{theme.TEXT_2}; font-size:12px;")
        v.addWidget(self._info)
        self._top = _mk_plot("x (horizontal)", "m")
        self._top.setLabel("bottom", "z", units="m")
        self._top.getViewBox().setAspectLocked(True)
        v.addWidget(self._top, stretch=3)
        # side view is y(s) — after strong horizontal bending the floor
        # plan folds back over itself and y(z) would be multivalued.
        self._side = _mk_plot("y (vertical)", "m")
        self._side.setLabel("bottom", "s along line", units="m")
        v.addWidget(self._side, stretch=1)

    def refresh(self, results) -> None:
        lat = getattr(self._state, "lattice", None)
        self._top.clear(); self._side.clear()
        sv = _survey_lattice(lat, ds_mm=50.0)
        if sv is None or sv["s"].size < 2:
            self._info.setText("No lattice loaded")
            return
        z, x, y, sarr = sv["z"], sv["x"], sv["y"], sv["s"]
        pen = pg.mkPen(theme.ACCENT, width=2)
        self._top.plot(z, x, pen=pen, name="design orbit")
        self._side.plot(sarr, y, pen=pen)
        dip_pen_h = pg.mkPen("#f97316", width=5)
        dip_pen_v = pg.mkPen("#f472b6", width=5)
        for i0, i1 in sv["dip_h"]:
            self._top.plot(z[i0:i1 + 1], x[i0:i1 + 1], pen=dip_pen_h)
        for i0, i1 in sv["dip_v"]:
            self._side.plot(sarr[i0:i1 + 1], y[i0:i1 + 1], pen=dip_pen_v)
        self._top.plot([z[0]], [x[0]], pen=None, symbol="o", symbolSize=9,
                       symbolBrush="#34d399", name="entrance")
        self._top.plot([z[-1]], [x[-1]], pen=None, symbol="s", symbolSize=9,
                       symbolBrush="#f87171", name="exit")
        self._side.plot([sarr[0]], [y[0]], pen=None, symbol="o", symbolSize=7,
                        symbolBrush="#34d399")
        self._side.plot([sarr[-1]], [y[-1]], pen=None, symbol="s", symbolSize=7,
                        symbolBrush="#f87171")
        self._info.setText(
            f"path length {sv['s'][-1]:.3f} m   ·   Σ|θ| = "
            f"{sv['bend_deg']:.2f}°   ·   {len(sv['dip_h'])} horizontal + "
            f"{len(sv['dip_v'])} vertical dipoles   ·   exit at "
            f"(z {z[-1]:+.2f}, x {x[-1]:+.2f}, y {y[-1]:+.3f}) m")


# ---------------------------------------------------------------------------
# Results tab: button grid → spawns popups.
# ---------------------------------------------------------------------------
_BUTTONS_LEGACY: list[tuple[str, str, str]] = [  # preserved for reference
    # (key, label, icon)
    ("rms",         "RMS σ (x · y · z)",                "wave"),
    ("emit",        "Emittance (geometric)",            "chart"),
    ("emit_n",      "Normalised emittance",             "chart"),
    ("twiss",       "Twiss α · β",                      "sliders"),
    ("energy",      "Energy · γ · Transmission",        "gauge"),
    ("loss",        "Loss",                             "collision"),
    ("centroid",    "Centroid ⟨x⟩, ⟨y⟩, ⟨φ⟩",            "target"),
    ("phase",       "Phase Space (4-panel)",            "scatter"),
    ("bpms",        "BPMs",                             "target"),
    ("long_twiss",  "Longitudinal Twiss (α_z · β_z · γ_z)", "sliders"),
    ("divergence",  "Divergence (σ_x' · σ_y')",          "wave"),
    ("peak",        "Peak excursion (X_max · Y_max)",    "chart"),
    ("long_offset", "Longitudinal offset (Δφ_s · ΔW_s)", "target"),
    ("dispersion",  "Dispersion (D_x · D_y)",            "wave"),
    ("dpp",         "σ(Δp/p) along s",                   "wave"),
    ("emit6d",      "6-D emittance (ε_nx·ε_ny·ε_nz)",    "chart"),
    ("power",       "Beam power (I · W · trans)",        "gauge"),
    # Lattice-parameter plots — show N/A when the lattice has no matching
    # elements (e.g. a FODO has quads but no RF, a cavity chain has no quads).
    ("quad_grad",   "Quadrupole gradient",              "sliders"),
    ("quad_gl",     "Quadrupole ∫G·ds",                  "sliders"),
    ("rf_volt",     "RF voltage",                       "gauge"),
    ("sync_phase",  "Synchronous phase",                "target"),
    ("sigma",       "Sigma Matrix (6×6)",               "grid"),
    ("tmatrix",     "Transfer Matrix (6×6)",            "grid"),
    ("convergence", "SC Convergence",                   "heatmap"),
]


# ---------------------------------------------------------------------------
# Derived sparkline series — for tiles whose thumbnail is not a plain
# results attribute.  Built per-tab (closures over AppState so lattice
# tiles render live values even before any run).  Every function returns
# ``ys`` (aligned with results.s), ``(xs, ys)``, or None → "—" placeholder.
# ---------------------------------------------------------------------------
def _bpeak_value(el):
    """Peak |B_z|: lumped Solenoid axis field first (|field|/Bz/B0 — the
    popup's extraction), field-map on-axis peak as the fallback."""
    for a in ("field", "Bz", "B0"):
        v = getattr(el, a, None)
        if v is not None:
            return abs(float(v))
    return _fieldmap_bpeak_T(el)


def _brho_for_element(state, el, results_fn=None):
    """Beam rigidity Bρ [T·m] at ``el``.

    Species (mass, |q|) always comes from the beam config.  βγ is the
    run's per-element reference value when results exist (exact through
    accelerating sections); without a run it falls back to the entrance
    energy — exact for fixed-energy transfer lines, a live preview
    otherwise.  Returns None without a beam config: a BEND card stores
    only geometry (θ, ρ), so B is undefined until a rigidity is known.
    ``results_fn`` gives the run shown (default ``state.results``); a ring
    run gives its own species and reference: the rigidity at its first
    statistics row (the start of a ramp).
    """
    if results_fn is not None:
        shown = results_fn()
        if getattr(shown, "is_ring_view", False):
            bg_rows = getattr(shown, "ref_bg", None) or []
            m = float(getattr(shown, "mass_mev", float("nan")))
            if len(bg_rows) and m > 0.0 and np.isfinite(bg_rows[0]):
                return float(bg_rows[0]) * m / 299.792458
            return None
    cfg = getattr(state, "beam_config", None) if state is not None else None
    if cfg is None:
        return None
    try:
        ref, _ = _beam_inputs_from_config(cfg)
    except Exception:                                        # noqa: BLE001
        return None
    m = float(ref.species.mass)
    q = abs(float(getattr(ref.species, "charge", 1) or 1))
    bg = float(ref.bg)                       # entrance βγ (preview)
    res = results_fn() if results_fn is not None else getattr(state, "results", None)
    lat = getattr(state, "lattice", None)
    if res is not None and lat is not None:
        try:
            # NOTE: no ``x or []`` here — ref_gamma is an ndarray and
            # ambiguous-truth would raise, silently killing this branch.
            g_raw = getattr(res, "ref_gamma", None)
            g = np.asarray(g_raw if g_raw is not None else [], float)
            ei_raw = getattr(res, "element_exit_idx", None)
            exit_idx = list(ei_raw) if ei_raw is not None else []
            els = list(getattr(lat, "elements", []))
            if g.size and len(exit_idx) == len(els):
                i = next(j for j, e in enumerate(els) if e is el)
                gamma = float(g[min(int(exit_idx[i]), g.size - 1)])
                if gamma > 1.0:
                    bg = float(np.sqrt(gamma * gamma - 1.0))
        except Exception:                                    # noqa: BLE001
            pass                # stale/mismatched results → entrance βγ
    return bg * m / (299.792458 * q)


def _reference_into(state, el, results_fn=None):
    """The reference particle as the run shown brings it to ``el``, on ``el``'s clock;
    None without a run of this lattice (``results_fn`` as in
    :func:`_brho_for_element`)."""
    res = results_fn() if results_fn is not None else getattr(state, "results", None)
    cfg = getattr(state, "beam_config", None)
    els = list(getattr(getattr(state, "lattice", None), "elements", []))
    exits = getattr(res, "element_exit_idx", None)
    if cfg is None or exits is None or len(exits) != len(els) \
            or getattr(res, "is_ring_view", False):
        return None
    i = next((j for j, e in enumerate(els) if e is el), None)
    if i is None:
        return None
    from linac_gen.core.track_state import TrackState
    from linac_gen.elements.lattice_commands import SetBeamPhaseError
    row = int(exits[i - 1]) if i else 0
    ref = _beam_inputs_from_config(cfg)[0].copy()
    for j, e in enumerate(els[:i]):         # the RF shifts in force there
        if isinstance(e, SetBeamPhaseError):
            ref.switch_clock(float(res.ref_frequency[int(exits[j - 1]) if j else 0]), quiet=True)
            e.apply_command(TrackState(ref=ref))
    ref.switch_clock(float(res.ref_frequency[row]), quiet=True)      # (the run said what there is to say)
    ref.w_kin = float(res.ref_w_kin[row])
    ref.phi_s = float(res.ref_phi_s[row])
    if hasattr(el, "_propagate_frequency_to_ref"):      # (a gap makes its jump itself)
        el._propagate_frequency_to_ref(ref)
    return ref


def _bend_field_T(state, results_fn=None):
    """value_fn factory: hard-edge |B| [T] of a BEND, B = Bρ/|ρ|
    (``results_fn``: the run shown, see :func:`_brho_for_element`)."""
    def fn(el):
        brho = _brho_for_element(state, el, results_fn)
        rho_m = abs(float(getattr(el, "rho", 0.0) or 0.0)) * 1e-3
        if brho is None or rho_m <= 0:
            return None
        return brho / rho_m
    return fn


def _survey_lattice(lattice, ds_mm: float = 100.0):
    """3-D design-trajectory survey of the lattice (floor-plan geometry).

    Walks the reference orbit with an orthonormal frame (tangent t,
    horizontal normal n_h, vertical normal n_v).  Straight elements
    translate along t; each Dipole rotates the frame about n_v
    (horizontal bend, hv=0) or n_h (vertical bend, hv=1) via Rodrigues
    steps, sampling the arc every ~``ds_mm``.  Positive horizontal angle
    curves toward +x; positive vertical angle toward +y — matching the
    sign convention of the BEND cards.  A curved field-map cluster
    (SUPERPOSE_MAP_OUT) follows its traced reference and continues from
    its exit frame, drawn in the same convention (``survey_geometry``).

    Returns None when the lattice is missing, else a dict of float
    arrays in metres: ``s, z, x, y`` plus ``dip_h`` / ``dip_v`` lists of
    (i0, i1) point-index spans covering each horizontal / vertical
    dipole (for highlighting), and ``bend_deg`` = Σ|θ|.
    """
    from linac_gen.elements.dipole import Dipole
    if lattice is None:
        return None

    def rot(v, axis, ang):
        return (v * np.cos(ang) + np.cross(axis, v) * np.sin(ang)
                + axis * np.dot(axis, v) * (1.0 - np.cos(ang)))

    p = np.zeros(3)                        # (z, x, y) in mm
    t = np.array([1.0, 0.0, 0.0])          # tangent: along +z
    n_h = np.array([0.0, 1.0, 0.0])        # +x
    n_v = np.array([0.0, 0.0, 1.0])        # +y
    pts, svals = [p.copy()], [0.0]
    dip_h, dip_v = [], []
    s = 0.0
    total_bend = 0.0
    for el in getattr(lattice, "elements", []):
        L = float(getattr(el, "length", 0.0) or 0.0)
        if L == 0.0:
            continue
        # Negative drifts (MAD-style overlap bookkeeping) fall through to
        # the straight-translation branch and step backward — skipping
        # them would inflate the path length and shift everything
        # downstream.
        if L > 0.0 and isinstance(el, Dipole) and abs(float(el.angle)) > 1e-12:
            th = float(np.radians(el.angle))
            total_bend += abs(float(el.angle))
            vertical = int(getattr(el, "hv", 0)) == 1
            axis = -n_h if vertical else n_v
            n = max(4, int(L / ds_mm))
            i0 = len(pts) - 1
            dth, dl = th / n, L / n
            for _ in range(n):
                # rotate half, advance, rotate half (midpoint stepping)
                t = rot(t, axis, dth / 2.0)
                p = p + t * dl
                t = rot(t, axis, dth / 2.0)
                n_h = rot(n_h, axis, dth)
                n_v = rot(n_v, axis, dth)
                s += dl
                pts.append(p.copy()); svals.append(s)
            (dip_v if vertical else dip_h).append((i0, len(pts) - 1))
        elif L > 0.0 and getattr(el, "is_curved", False):
            # Curved field-map cluster (SUPERPOSE_MAP_OUT): the traced
            # reference, then on from the card's exit frame
            from linac_gen.elements.curved_field_map import survey_geometry, survey_points
            Lc, P, A = survey_geometry(el)
            i0 = len(pts) - 1
            for sk, d in zip(*survey_points(el, ds_mm), strict=True):
                pts.append(p + d[2] * t + d[0] * n_h + d[1] * n_v)
                svals.append(s + sk)
            p = p + P[2] * t + P[0] * n_h + P[1] * n_v
            t, n_h, n_v = (A[2, 2] * t + A[0, 2] * n_h + A[1, 2] * n_v,
                           A[2, 0] * t + A[0, 0] * n_h + A[1, 0] * n_v,
                           A[2, 1] * t + A[0, 1] * n_h + A[1, 1] * n_v)
            s += Lc
            pts.append(p.copy())
            svals.append(s)
            ang = float(np.degrees(np.arccos(np.clip(A[2, 2], -1.0, 1.0))))
            total_bend += ang
            if ang > 1e-9:
                vertical = abs(A[1, 2]) > abs(A[0, 2])
                (dip_v if vertical else dip_h).append((i0, len(pts) - 1))
        else:
            p = p + t * L
            s += L
            pts.append(p.copy()); svals.append(s)
    pts = np.asarray(pts) * 1e-3
    return {"s": np.asarray(svals) * 1e-3,
            "z": pts[:, 0], "x": pts[:, 1], "y": pts[:, 2],
            "dip_h": dip_h, "dip_v": dip_v, "bend_deg": total_bend}


def _floorplan_series(state):
    """Sparkline series for the floor-plan tile: plan-view x(z) [m].

    Coarse sampling (1 m) — the thumbnail only needs the shape; the
    popup resamples finely.  A straight lattice gives a flat line at 0,
    which is the honest picture rather than a placeholder.
    """
    def fn(_results):
        lat = state.lattice if state is not None else None
        sv = _survey_lattice(lat, ds_mm=1000.0)
        if sv is None or sv["s"].size < 2:
            return None
        return (sv["z"], sv["x"])
    return fn


def _lattice_param_series(state, element_types, attr=None, value_fn=None,
                          transform=None):
    """(mid-s [m], value) per matching lattice element — the same data the
    ``_LatticeParamPopup`` stems show."""
    def fn(_results):
        lat = state.lattice if state is not None else None
        if lat is None:
            return None
        xs, ys = [], []
        s_mm = 0.0
        for el in getattr(lat, "elements", []):
            L = float(getattr(el, "length", 0.0) or 0.0)
            mid = (s_mm + L / 2.0) * 1e-3
            s_mm += L
            if not isinstance(el, element_types):
                continue
            try:
                if value_fn is not None:
                    v = value_fn(el)
                else:
                    v = getattr(el, attr, None)
                if v is None:
                    continue
                v = float(v)
                if transform is not None:
                    v = transform(el, v)
            except Exception:                                # noqa: BLE001
                continue          # one bad element must not kill the tile
            xs.append(mid); ys.append(v)
        return (np.asarray(xs), np.asarray(ys)) if ys else None
    return fn


def _ring_series_fns() -> dict:
    """The RING RUN tiles' thumbnails for a ring run shown, turn by turn (None
    for anything else — nothing of ring mode is imported for a linac run)."""
    def _ring(results):
        return getattr(results, "ring", None) if getattr(results, "is_ring_view", False) else None

    def ramp(results):
        r = _ring(results)
        w = ((getattr(r, "ramp", None) or {}) if r is not None else {}).get("kinetic_mev")
        if w is None or not len(w):
            return None
        return np.arange(len(w), dtype=float), np.asarray(w, dtype=float)

    def bunch(results):
        if _ring(results) is None or not results.turns:
            return None
        return (np.asarray(results.turns, dtype=float),
                np.asarray(results.emit_long_evs, dtype=float))

    def losses(results):
        r = _ring(results)
        if r is None:
            return None
        t = np.asarray((r.losses or {}).get("turn", []), dtype=np.int64)
        if not t.size:
            return None
        h = np.bincount(np.clip(t, 0, None) + 1, minlength=int(r.turns_done) + 1)
        return np.arange(h.size, dtype=float), np.cumsum(h).astype(float)

    def optics(results):
        r = _ring(results)
        t = (getattr(r, "optics_table", None) or {}) if r is not None else {}
        if "s" not in t or not len(t["s"]):
            return None
        return np.asarray(t["s"], dtype=float), np.asarray(t["betx"], dtype=float)

    def injection(results):
        r = _ring(results)
        v = ((getattr(r, "injection", None) or {}) if r is not None else {}).get("injected")
        if v is None or not len(v):
            return None
        return np.arange(len(v), dtype=float), np.asarray(v, dtype=float)

    return {"ring_ramp": ramp, "ring_long": bunch, "ring_losses": losses,
            "ring_optics": optics, "ring_injection": injection}


def _build_series_fns(state, results_fn=None) -> dict:
    """key → series_fn for every tile whose thumbnail is derivable
    (``results_fn``: the run the tab shows, for the tiles that read a run
    besides the lattice; default ``state.results``)."""
    from linac_gen.elements.quadrupole import Quadrupole
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    from linac_gen.elements.rf_gap import RFGap
    from linac_gen.elements.field_map import FieldMap
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.elements.solenoid import Solenoid
    from linac_gen.elements.dipole import Dipole
    from linac_gen.elements.ncells import NCells
    from linac_gen.elements.rfq_cell import RfqCell

    def _arr(results, name):
        # NEVER `x or []`: a numpy array's truth value raises, so every
        # provider-based tile (power, aperture loss, dispersion, phase
        # advance …) silently fell back to its "—" placeholder on runs
        # RELOADED from HDF5/openPMD, whose fields are numpy arrays
        # while a live recorder's are lists.  Test for None explicitly.
        v = getattr(results, name, None)
        if v is None or (not isinstance(v, np.ndarray) and not v):
            v = []                      # preserves the old `or []` for
        return np.asarray(v, dtype=float)   # every non-array input

    def _mass(results):
        m = float(getattr(results, "mass_mev", 0.0) or 0.0)
        if not m:
            g = _arr(results, "ref_gamma"); w = _arr(results, "ref_w_kin")
            if g.size and w.size and g[0] > 1 + 1e-9:
                m = float(w[0]) / max(float(g[0]) - 1.0, 1e-9)
        return m

    def emit6d(results):
        if results is None:
            return None
        e1, e2, e3 = (_arr(results, "emit_e1"), _arr(results, "emit_e2"),
                      _arr(results, "emit_e3"))
        if e1.size and e1.size == e2.size == e3.size:
            return e1 * e2 * e3
        return None

    def phase_adv(results):
        # Cumulative beam μ_x(s) [deg] — s is mm, β is mm/mrad.
        if results is None:
            return None
        s = _arr(results, "s"); bx = _arr(results, "beta_x")
        if s.size < 2 or bx.size != s.size:
            return None
        inv = np.where(bx > 0, 1.0 / np.clip(bx, 1e-30, None), 0.0)
        mu = np.concatenate(
            [[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(s))])
        return mu * (180.0 / np.pi) * 1e-3

    def _channel(results):
        from linac_gen.analysis.period_detect import detect_periods
        from linac_gen.analysis.phase_advance import channel_phase_advance
        if results is None or not getattr(results, "element_maps_dep", None):
            return None
        lat = state.lattice if state is not None else None
        if lat is None:
            return None
        periods = detect_periods(lat)
        multi = [p for p in periods if p.n_repeats > 1]
        if multi:
            # A genuine repeating block (e.g. the 8-cell HWR bracket).
            period = max(multi, key=lambda p: p.n_repeats)
        else:
            # Single-repeat LATTICE brackets are still declared periods;
            # the "(whole lattice)" catch-all is NOT — the eigenphase of
            # an arbitrary aperiodic line is not a tune, so show the
            # placeholder rather than a misleading number.
            declared = [p for p in periods if p.source != "fallback"]
            if not declared:
                return None
            period = declared[0]
        return channel_phase_advance(results, period)

    def tune_depr(results):
        ch = _channel(results)
        if ch is None:
            return None
        eta = np.asarray(
            ch.get("eta_I" if ch["coupled_xy"] else "eta_x", []), float)
        cells = np.asarray(ch.get("cells", []), float)
        return (cells, eta) if eta.size else None

    def hofmann(results):
        # The chart's abscissa k_z/k_x per cell (the depression ordinate
        # is already the tune_depr tile) — NaN for DC beams (no z tune),
        # rendering the placeholder.
        from linac_gen.analysis.hofmann import hofmann_trajectory
        ch = _channel(results)
        if ch is None:
            return None
        tr = hofmann_trajectory(ch, results)
        return (np.asarray(tr["cells"], float),
                np.asarray(tr["ratio"], float))

    def long_twiss(results):
        from linac_gen.analysis.phase_advance import _beta_z_eff_from_sigma
        if results is None:
            return None
        bz = _beta_z_eff_from_sigma(results)
        if bz is None:
            return None
        bz = np.asarray(bz, float)
        if getattr(results, "is_ring_view", False):
            # (the card's gamma^2 is a linac's slip; a ring's slip is eta:
            # the plain statistical beta_z)
            g = _arr(results, "ref_gamma")
            if g.size == bz.size:
                bz = bz / (g * g)
        return bz

    def sigma_coupling(results):
        from linac_gen.analysis.sigma_terms import largest_coupling
        return None if results is None else largest_coupling(results)

    def _sigma_diag(results, i):
        mats = getattr(results, "sigma_matrix", None) or []
        s = _arr(results, "s")
        if len(mats) != s.size or not len(mats):
            return None
        out = np.full(s.size, np.nan)
        for k, S in enumerate(mats):
            S = np.asarray(S, dtype=float)
            if S.shape == (6, 6) and S[i, i] >= 0:
                out[k] = np.sqrt(S[i, i])
        return out

    def divergence(results):
        return None if results is None else _sigma_diag(results, 1)

    def power(results):
        if results is None:
            return None
        w = _arr(results, "ref_w_kin")
        if not w.size:
            return None
        cfg = state.beam_config if state is not None else None
        i_ma = float(getattr(cfg, "current",
                             getattr(results, "current_mA", 0.0) or 0.0)
                     if cfg is not None else
                     getattr(results, "current_mA", 0.0) or 0.0)
        tr = _arr(results, "transmission")
        frac = tr / 100.0 if tr.size == w.size else np.ones_like(w)
        return i_ma * 1e-3 * w * 1e6 * frac

    def aperture_loss(results):
        if results is None:
            return None
        tr = _arr(results, "transmission")
        if not tr.size:                      # envelope: lossless
            s = _arr(results, "s")
            return np.zeros(s.size) if s.size else None
        return 100.0 - tr

    def loss_power(results):
        """Cumulative lost beam power [W] vs s — the tile footer is the
        run's TOTAL lost power.  Needs a multi-particle run (per-particle
        loss record) and a non-zero current; otherwise the card shows its
        placeholder rather than a misleading zero."""
        if results is None:
            return None
        beam = getattr(results, "beam", None)
        table = getattr(results, "loss_table", None)
        if (table is None or len(table) == 0) and beam is not None:
            table = getattr(beam, "loss_table", None)
        n_macro = int(getattr(results, "n_macro", 0) or
                      (int(beam.lost.size) if beam is not None else 0))
        cfg = state.beam_config if state is not None else None
        cur = float(getattr(cfg, "current", 0.0) or 0.0) if cfg else 0.0
        if table is None or len(table) == 0 or n_macro <= 0 or cur <= 0:
            return None
        duty = float(getattr(cfg, "duty_cycle", 100.0) or 100.0)
        from linac_gen.analysis.loss_power import loss_power_profile
        s_arr = _arr(results, "s")
        s_end = max(float(s_arr[-1]) if s_arr.size else 0.0,
                    float(np.asarray(table["s"]).max())) + 1.0
        centers, wpm = loss_power_profile(table, current_mA=cur,
                                          duty_pct=duty, n_macro=n_macro,
                                          s_end_mm=s_end)
        bin_m = (float(centers[1] - centers[0]) if centers.size > 1
                 else 1000.0) * 1e-3
        return centers, np.cumsum(wpm * bin_m)

    def _centroid_comp(results, comp):
        if results is None:
            return None
        s = _arr(results, "s")
        cents = getattr(results, "centroid", None) or []
        if len(cents) != s.size:
            # Centroid-less results (loaded archives, foreign objects,
            # backtrack): no first moment recorded → show 0.
            return np.zeros(s.size) if s.size else None
        out = np.full(s.size, np.nan)
        for k, c in enumerate(cents):
            c = np.asarray(c, dtype=float).flatten()
            if c.size >= 6:
                out[k] = c[comp]
        return out

    def centroid(results):
        return _centroid_comp(results, 0)

    def long_offset(results):
        return _centroid_comp(results, 4)

    def dispersion(results):
        # D_x [m] = (Σ[0,5]/Σ[5,5])·β²γ·mc² · 1e-3  (same as the popup).
        if results is None:
            return None
        mats = getattr(results, "sigma_matrix", None) or []
        s = _arr(results, "s")
        beta = _arr(results, "ref_beta"); gamma = _arr(results, "ref_gamma")
        m = _mass(results)
        if (len(mats) != s.size or not len(mats) or not m
                or beta.size != s.size or gamma.size != s.size):
            return None
        out = np.full(s.size, np.nan)
        for k, S in enumerate(mats):
            S = np.asarray(S, dtype=float)
            if S.shape == (6, 6) and S[5, 5] > 0:
                out[k] = (S[0, 5] / S[5, 5]
                          * beta[k] * beta[k] * gamma[k] * m) * 1e-3
        return out

    def dpp(results):
        if results is None:
            return None
        sw = _arr(results, "sigma_w")
        beta = _arr(results, "ref_beta"); gamma = _arr(results, "ref_gamma")
        m = _mass(results)
        if not (sw.size and sw.size == beta.size == gamma.size and m):
            return None
        return sw / (beta * beta * gamma * m)

    def eigen_canon(results):
        # Sparkline: the x-like normalised canonical intrinsic emittance.
        from linac_gen.diagnostics.eigenemittance import (
            canonical_eigenemittances_series)
        if results is None:
            return None
        ser = canonical_eigenemittances_series(results)
        return None if ser is None else ser["eps_x"]

    def bmag_s(results):
        if results is None or state is None:
            return None
        lat = getattr(state, "lattice", None); cfg = getattr(state, "beam_config", None)
        if lat is None or cfg is None:
            return None
        env = _companion_probe_results(lat, cfg)
        if env is None:
            return None
        out = _bmag_along_s(results, env)
        if out is None:
            return None
        v, s_mm = out["x"], out["s_mm"]
        fin = np.isfinite(v)
        if fin.sum() < 2:
            return None
        return np.interp(s_mm, s_mm[fin], v[fin])     # gap-filled for the sparkline

    return {
        **_ring_series_fns(),
        "sigma": sigma_coupling,
        "emit6d": emit6d,
        "bmag_s": bmag_s,
        "eigen_canon": eigen_canon,
        "phase_adv": phase_adv,
        "tune_depr": tune_depr,
        "hofmann": hofmann,
        "long_twiss": long_twiss,
        "divergence": divergence,
        "power": power,
        "aperture_loss": aperture_loss,
        "loss_power": loss_power,
        "centroid": centroid,
        "long_offset": long_offset,
        "dispersion": dispersion,
        "dpp": dpp,
        "quad_grad": _lattice_param_series(
            state, (Quadrupole,), attr="gradient"),
        "quad_gl": _lattice_param_series(
            state, (Quadrupole,), attr="gradient",
            transform=lambda el, v: v * (float(el.length) * 1e-3)),
        "rf_volt": _lattice_param_series(
            state, (RFGap, FieldMap, FieldMap3D, NCells, SuperposedFieldMap,
                    RfqCell),
            attr=None,
            value_fn=lambda el: (
                _ncells_v0_MV(el) if isinstance(el, NCells)
                else abs(float(el.voltage_V)) * 1e-6
                if isinstance(el, RfqCell)
                else abs(float(el.voltage))
                if getattr(el, "voltage", None) is not None
                else _fieldmap_vgap_MV(el, _group_rf_phases(state, el, results_fn)))),
        "eacc": _lattice_param_series(
            state, (FieldMap, FieldMap3D, NCells, SuperposedFieldMap),
            attr=None,
            value_fn=lambda el: (
                float(el.eot_v_per_m) * 1e-6 if isinstance(el, NCells)
                else _fieldmap_eacc_MV_per_m(el, _group_rf_phases(state, el, results_fn)))),
        "bpeak": _lattice_param_series(
            state, (Solenoid, FieldMap, FieldMap3D, SuperposedFieldMap),
            attr=None,
            value_fn=_bpeak_value),
        "int_b2": _lattice_param_series(
            state, (Solenoid, FieldMap, FieldMap3D, SuperposedFieldMap),
            attr=None,
            value_fn=_solenoid_int_b2),
        "sync_phase": _lattice_param_series(
            state, (RFGap, FieldMap, FieldMap3D, NCells, RfqCell), attr=None,
            value_fn=_sync_phase_deg(state, results_fn)),
        # RFQ section: per-cell card values (render before any run)
        "rfq_modulation": _lattice_param_series(
            state, (RfqCell,), attr="modulation"),
        "rfq_geometry": _lattice_param_series(
            state, (RfqCell,), attr=None, value_fn=_rfq_min_aperture),
        "rfq_phase": _lattice_param_series(
            state, (RfqCell,), attr="phi_s_deg"),
        "rfq_focusing": _lattice_param_series(
            state, (RfqCell,), attr="A10"),
        "rfq_losses": _rfq_loss_series(state),
        "bend_b": _lattice_param_series(
            state, (Dipole,), attr=None, value_fn=_bend_field_T(state, results_fn)),
        "bend_bl": _lattice_param_series(
            state, (Dipole,), attr=None, value_fn=_bend_field_T(state, results_fn),
            # B[T] × arc length[mm] → T·m needs L in metres
            transform=lambda el, v: v * (float(el.length) * 1e-3)),
        "floorplan": _floorplan_series(state),
    }


# ---------------------------------------------------------------------------
# Redesigned layout: sectioned cards with sparklines
# ---------------------------------------------------------------------------
# Each tuple is (key, label, icon, series_attr, unit, fmt, accent_color).
# ``series_attr`` of None means no sparkline UNLESS the key has a derived
# series in ``_build_series_fns`` (per-cell tunes, dispersion, lattice
# parameters…); truly plain tiles (phase space, matrix viewers) stay
# thumbnail-less because their data isn't a 1-D curve.

# ---------------------------------------------------------------------------
# Tile search: what the Results-tab search box matches against.  Tiles have
# no description text, so each key gets a line of synonyms (popup names,
# physics words, spellings) and the label glyphs are transliterated so
# "sigma", "eta" or "H-" can be typed.  Pure helpers, unit-tested.
# ---------------------------------------------------------------------------
_GLYPHS = {
    "σ": " sigma ", "Σ": " sigma ", "ε": " epsilon eps ", "η": " eta ", "α": " alpha ",
    "β": " beta ", "γ": " gamma ", "φ": " phi ", "μ": " mu ", "Δ": " delta ", "δ": " delta ",
    "⁻": "-", "₀": "0", "₁": "1", "₂": "2", "₃": "3", "²": "2", "∫": " int ", "×": " x ",
    "⟨": " ", "⟩": " ", "·": " ", "—": " ", "–": " ",
}
_TILE_KEYWORDS: dict[str, str] = {
    "rms":         "sigma rms beam size envelope width x y z",
    "emit":        "emittance epsilon eps geometric unnormalised rms",
    "emit_n":      "emittance epsilon eps normalised normalized rms",
    "emit6d":      "emittance epsilon 6d six dimensional volume",
    "twiss":       "twiss alpha beta courant snyder optics transverse",
    "phase_adv":   "phase advance sigma0 sigma zero mu tune per cell channel",
    "tune_depr":   "tune depression eta space charge sigma sigma0 ratio",
    "bmag_s":      "bmag mismatch matched match factor design twiss along s",
    "hofmann":     "hofmann stability chart resonance space charge k_z k_x",
    "footprint":   "tune footprint frozen space charge resonance",
    "scc":         "lebt space charge compensation scc gas neutralisation",
    "long_twiss":  "longitudinal twiss alpha_z beta_z gamma_z z phase energy",
    "divergence":  "divergence angle x' y' xp yp sigma prime",
    "peak":        "peak excursion maximum extent xmax ymax amplitude",
    "halo":        "halo parameter wangler h tails",
    "halo_scan":   "halo action scan ellipse n eps rms tails outside",
    "energy":      "energy kinetic gamma transmission w beta",
    "power":       "beam power watts kw average current",
    "emit4d":      "emittance 4d four dimensional invariant coupling",
    "eigenemit":   "eigenemittance eigen emittance epsilon1 epsilon2 epsilon3 invariant coupled",
    "eigen_canon": "intrinsic canonical eigenemittance normalised solenoid",
    "loss":        "loss losses lost particles profile along s",
    "aperture_loss": "aperture losses lost profile bore radius",
    "loss_power":  "loss power watts per metre w/m w/cm2 deposition",
    "ibs":         "intrabeam intra-beam stripping h- h minus hminus losses",
    "magstrip":    "magnetic lorentz stripping h- h minus hminus field losses",
    "ensemble":    "error study ensemble seeds errors statistics misalignment",
    "centroid":    "centroid orbit offset mean position x y phi beam centre center",
    "long_offset": "longitudinal offset synchronous phase energy delta phi delta w",
    "dispersion":  "dispersion eta d_x d_y momentum",
    "dpp":         "momentum spread dp/p delta p energy spread sigma",
    "phase":       "phase space distribution particles x-x' y-y' x-y phi-w ellipse bmag density scatter",
    "density_s":   "density heatmap along s particles",
    "bpms":        "bpm bpms beam position monitors readings orbit",
    "field_map":   "field map fieldmap 2d cuts cavity solenoid e b",
    "ttf":         "ttf transit time factor cavity t(beta)",
    "quad_grad":   "quadrupole gradient g k1 focusing lattice",
    "quad_gl":     "quadrupole integrated gradient gl gdl lattice",
    "rf_volt":     "rf voltage v0 cavity gap lattice",
    "eacc":        "accelerating field eacc gradient cavity peak",
    "bpeak":       "solenoid peak field bz lattice",
    "int_b2":      "solenoid integrated b2 field integral lattice",
    "bend_b":      "dipole bend field b magnet lattice",
    "bend_bl":     "dipole bend integrated field bl bdl lattice",
    "floorplan":   "floor plan survey geometry layout coordinates",
    "sync_phase":  "synchronous phase phi_s rf cavity",
    "partran":     "tracewin partran compare comparison cross-check benchmark",
    "sigma":       "sigma matrix 6x6 second moments covariance correlation "
                   "coupling",
    "tmatrix":     "transfer matrix 6x6 r matrix map",
    "rfq_geometry": "rfq vane geometry vane tips electrodes aperture bore "
                    "top side view beam envelope modulation",
    "rfq_section": "rfq vane cross section cut electrode shape tip radius "
                   "aperture circle slice",
    "rfq_modulation": "rfq vane modulation m aperture r0 minimum aperture "
                      "cell length beta lambda",
    "rfq_phase":   "rfq synchronous phase phi_s energy acceleration "
                   "reference particle cell lengths",
    "rfq_focusing": "rfq focusing strength b rf defocusing delta phase "
                    "advance sigma0 current limit a10 acceleration efficiency",
    "rfq_surface": "rfq surface field kilpatrick bravery factor sparking "
                   "peak field vane tip",
    "rfq_fields":  "rfq field ez on axis accelerating field quadrupole "
                   "gradient field map two-term profile",
    "rfq_losses":  "rfq losses lost particles power energy at loss vane hit",
    "rfq_bunching": "rfq bunching capture transmission phase spread energy "
                    "spread longitudinal phase space",
    "rfq_table":   "rfq cell table parameters export per cell numbers "
                   "solver summary",
    "convergence": "space charge convergence sc steps grid numerics",
    "ring_ramp":   "ring ramp energy program kinetic synchronous phase rf voltage "
                   "frequency transition acceleration cycle turn",
    "ring_long":   "ring bunch longitudinal emittance ev s bunch length energy spread "
                   "line density bins synchrotron turn",
    "ring_losses": "ring losses lost particles loss map aperture survival turn element",
    "ring_tunes":  "ring tunes tune diagram footprint naff probe resonance lines working "
                   "point space charge tune shift laslett",
    "ring_phase":  "ring phase space snapshot turn particles density separatrix bucket "
                   "line density distribution",
    "ring_optics": "ring optics periodic twiss beta dispersion tunes chromaticity "
                   "transition gamma momentum compaction lattice functions",
    "ring_injection": "ring injection foil painting bump stripping injected waste hit map "
                      "closed orbit chopper",
}


def _translit(text: str) -> str:
    out = str(text)
    for g, r in _GLYPHS.items():
        out = out.replace(g, r)
    return out


def _tile_haystack(key: str, label: str, section: str = "", unit: str = "",
                   attr: str | None = None) -> str:
    """Casefolded search text of one tile: key, label (as written and
    transliterated), section, unit, series attribute and the synonyms."""
    parts = [key, key.replace("_", " "), label, _translit(label), section, unit or "",
             attr or "", _TILE_KEYWORDS.get(key, "")]
    return " ".join(p for p in parts if p).casefold()


def _tile_matches(query: str, haystack: str) -> bool:
    """Every whitespace-separated term of ``query`` must occur in
    ``haystack`` (substring), or be close to one of its words (≥ 4
    letters, difflib ratio ≥ 0.8 — so a typo like "emitance" still finds
    emittance).  An empty query matches everything."""
    terms = query.casefold().split()
    if not terms:
        return True
    words = None
    for term in terms:
        if term in haystack:
            continue
        if len(term) < 4:
            return False
        if words is None:
            import re
            words = [w for w in re.findall(r"[a-z0-9_'/.\-]+", haystack) if len(w) >= 4]
        from difflib import SequenceMatcher
        if not any(SequenceMatcher(None, term, w).ratio() >= 0.8 for w in words):
            return False
    return True


_SECTIONS: list[tuple[str, list[tuple]]] = [
    ("BEAM SIZE & EMITTANCE", [
        ("rms",     "RMS σ (x · y · z)",            "wave",   "sigma_x",
            "mm",        "{:.3f}", theme.ACCENT),
        ("emit",    "Geometric emittance",          "chart",  "emit_x",
            "mm·mrad",   "{:.3f}", "#a3e635"),
        ("emit_n",  "Normalised emittance",         "chart",  "emit_nx",
            "mm·mrad",   "{:.3f}", "#a3e635"),
        ("emit6d",  "6-D emittance",                "chart",  None,
            "",          "{:.2e}", "#e879f9"),
    ]),
    ("TWISS · DIVERGENCE · HALO", [
        ("twiss",       "Transverse Twiss α · β",   "sliders", "beta_x",
            "mm/mrad",  "{:.3f}", theme.ACCENT),
        ("phase_adv",   "Phase advance σ₀ · σ",      "sliders", None,
            "deg",      "{:.1f}", "#a3e635"),
        ("tune_depr",   "Tune depression η = σ/σ₀",  "gauge",   None,
            "",         "{:.3f}", "#fbbf24"),
        ("bmag_s",      "BMAG along s",              "sliders", None,
            "",         "{:.3f}", "#38bdf8"),
        ("hofmann",     "Hofmann stability chart",   "scatter", None,
            "k_z/k_x",  "{:.3f}", "#f472b6"),
        ("footprint",   "Tune footprint (frozen SC)", "scatter", None,
            "",         "",       "#38bdf8"),
        ("scc",         "LEBT compensation (SCC)",   "gauge",   None,
            "f_c",      "{:.2f}", "#34d399"),
        ("long_twiss",  "Longitudinal Twiss",        "sliders", None,
            "mm/mrad",  "{:.3g}", "#fbbf24"),
        ("divergence",  "Divergence σ_x' · σ_y'",    "wave",    None,
            "mrad",     "{:.3f}", theme.ACCENT),
        ("peak",        "Peak excursion X / Y_max",  "chart",   "x_max",
            "mm",       "{:.3f}", "#f87171"),
        ("halo",        "Halo parameter H_x · H_y",  "scatter", "halo_x",
            "",         "{:.3f}", "#fde047"),
        ("halo_scan",   "Halo action scan (n·ε_rms)", "heatmap", None,
            "",         "{:.3g}", "#e879f9"),
    ]),
    ("ENERGY · KINEMATICS", [
        ("energy",      "Energy · γ · Transmission", "gauge",   "ref_w_kin",
            "MeV",      "{:.4f}", theme.ACCENT),
        ("power",       "Beam power",                "gauge",   None,
            "W",        "{:.2f}", "#4ade80"),
        ("emit4d",      "4-D invariant ε_4D",        "chart",   "emit_4d",
            "(mm·mrad)²", "{:.3g}", "#a78bfa"),
        ("eigenemit",   "Eigenemittances ε₁·ε₂·ε₃",  "chart",   "emit_e1",
            "mm·mrad",  "{:.3g}", "#c084fc"),
        ("eigen_canon", "Intrinsic ε (canonical, norm.)", "chart", None,
            "mm·mrad",  "{:.3g}", "#38bdf8"),
    ]),
    ("LOSSES · TRANSMISSION", [
        ("loss",        "Loss profile",              "collision","transmission",
            "%",        "{:.2f}", "#f87171"),
        ("aperture_loss", "Aperture-profile losses", "collision", None,
            "%",        "{:.2f}", "#f97316"),
        ("loss_power",  "Loss power (W/m · W/cm²)",  "collision", None,
            "W",        "{:.2f}", "#ef4444"),
        ("ibs",         "Intra-beam stripping (H⁻)", "collision", None,
            "W",        "{:.2f}", "#fbbf24"),
        ("magstrip",    "Magnetic stripping (H⁻)",    "magnet",    None,
            "W",        "{:.2f}", "#fb923c"),
        ("ensemble",    "Error study ensemble",      "scatter",   None,
            "",         "",       "#60a5fa"),
    ]),
    ("CENTROID · DISPERSION", [
        ("centroid",    "Centroid ⟨x⟩ · ⟨y⟩ · ⟨φ⟩",   "target",  None,
            "mm",       "{:.3g}", "#fbbf24"),
        ("long_offset", "Long. offset Δφ_s · ΔW_s",  "target",  None,
            "deg",      "{:.3g}", "#a78bfa"),
        ("dispersion",  "Dispersion D_x · D_y",      "wave",    None,
            "m",        "{:.3e}", "#a3e635"),
        ("dpp",         "σ(Δp/p) along s",           "wave",    None,
            "",         "{:.3e}", "#f97316"),
    ]),
    ("PHASE SPACE · DIAGNOSTICS", [
        ("phase",       "Phase space (4-panel)",     "scatter", None,
            "",         "",       theme.ACCENT),
        ("density_s",   "Density vs s · heatmap",    "heatmap", None,
            "",         "",       "#e879f9"),
        ("bpms",        "BPMs",                      "target",  None,
            "",         "",       "#f472b6"),
        ("field_map",   "Field maps · 2D + cuts",    "magnet",  None,
            "",         "",       "#60a5fa"),
        ("ttf",         "Cavity TTF · T(β)",         "wave",    None,
            "",         "",       "#fbbf24"),
    ]),
    ("LATTICE PARAMETERS", [
        ("quad_grad",   "Quadrupole gradient",       "sliders", None,
            "T/m",      "{:.2f}", theme.ACCENT),
        ("quad_gl",     "Quadrupole ∫G·ds",           "sliders", None,
            "T",        "{:.3f}", "#a3e635"),
        ("rf_volt",     "RF voltage (V₀)",           "gauge",   None,
            "MV",       "{:.3f}", "#fbbf24"),
        ("eacc",        "Peak E_acc",                "zap",     None,
            "MV/m",     "{:.2f}", "#fbbf24"),
        ("bpeak",       "Peak solenoid |B_z|",       "magnet",  None,
            "T",        "{:.3f}", "#60a5fa"),
        ("int_b2",      "Solenoid ∫B²·dz",           "magnet",  None,
            "T²·m",     "{:.3g}", "#38bdf8"),
        ("bend_b",      "Dipole field |B|",          "magnet",  None,
            "T",        "{:.4f}", "#f97316"),
        ("bend_bl",     "Dipole ∫B·dl",              "magnet",  None,
            "T·m",      "{:.4f}", "#fb7185"),
        ("floorplan",   "Floor plan (survey)",       "scatter", None,
            "",         "",       "#f97316"),
        ("sync_phase",  "Synchronous phase",         "target",  None,
            "deg",      "{:.1f}", "#f472b6"),
    ]),
    ("RFQ", [
        ("rfq_geometry",   "RFQ vane geometry",           "box_3d",   None,
            "mm",       "{:.3f}", "#22d3ee"),
        ("rfq_section",    "RFQ vane cross-section",      "target",   None,
            "",         "",       "#22d3ee"),
        ("rfq_modulation", "RFQ modulation & aperture",   "wave",     None,
            "",         "{:.3f}", "#a3e635"),
        ("rfq_phase",      "RFQ synchronous phase & energy", "ring",  None,
            "deg",      "{:.1f}", "#f472b6"),
        ("rfq_focusing",   "RFQ focusing & acceleration", "magnet",   None,
            "",         "{:.3f}", "#a3e635"),
        ("rfq_surface",    "RFQ surface field (Kilpatrick)", "zap",   None,
            "",         "",       "#fbbf24"),
        ("rfq_fields",     "RFQ fields along the axis",   "atom",     None,
            "",         "",       "#fbbf24"),
        ("rfq_losses",     "RFQ losses",                  "collision", None,
            "",         "{:.0f}", "#f472b6"),
        ("rfq_bunching",   "RFQ bunching & transmission", "beam",     None,
            "",         "",       "#22d3ee"),
        ("rfq_table",      "RFQ cell table",              "grid",     None,
            "",         "",       "#a78bfa"),
    ]),
    ("CROSS-CHECKS · COMPARE", [
        ("partran",     "Compare with TraceWin partran", "scatter", None,
            "",         "",       "#f97316"),
    ]),
    ("ADVANCED · MATRIX VIEWERS", [
        ("sigma",       "Σ matrix along s",           "grid",   None,
            "",         "{:.2f}", "#a78bfa"),
        ("tmatrix",     "Transfer matrix (6×6)",     "grid",   None,
            "",         "",       "#a78bfa"),
        ("convergence", "SC convergence",            "heatmap", None,
            "",         "",       "#e879f9"),
    ]),
    # (a ring run only: shown, at the top of the grid, while the Results tab
    # shows a ring run; last here so that the plot names the assistant
    # resolves resolve as before)
    ("RING RUN", [
        ("ring_ramp",      "Ring ramp · energy and RF",  "gauge",     None,
            "MeV",      "{:.4g}", "#fbbf24"),
        ("ring_long",      "Ring bunch · eV s",          "wave",      None,
            "eV·s",     "{:.3g}", "#f472b6"),
        ("ring_losses",    "Ring losses · map",          "collision", None,
            "",         "{:.0f}", "#f87171"),
        ("ring_tunes",     "Ring tunes · diagram",       "scatter",   None,
            "",         "",       "#38bdf8"),
        ("ring_phase",     "Ring phase space · snapshots", "scatter", None,
            "",         "",       theme.ACCENT),
        ("ring_optics",    "Ring optics · periodic β, D", "sliders",  None,
            "m",        "{:.3g}", "#a3e635"),
        ("ring_injection", "Ring injection · foil",      "target",    None,
            "",         "{:.0f}", "#fb923c"),
    ]),
]

#: Tiles that show a ring run turn by turn (x = turn) from its statistics rows.
_TURN_TILES = frozenset({
    "rms", "emit", "emit_n", "emit6d", "twiss", "long_twiss", "divergence", "energy",
    "emit4d", "eigenemit", "eigen_canon", "loss", "centroid", "long_offset", "dispersion",
    "dpp", "sigma"})

def _n_items(x) -> int:
    """len(x), 0 for None (never ``x or ()``: an array's truth value raises)."""
    return 0 if x is None else len(x)


def _ring_tile_unavailable(key: str, rr):
    """Why a RING RUN tile cannot open for the ring results ``rr`` (None: it
    can)."""
    if rr is None:
        return "No ring run yet (Ring tab: Run)."
    if key == "ring_ramp" and not _n_items((getattr(rr, "ramp", None) or {}).get("t_s")):
        return "No ramp: the run was at the ring's fixed energy (the Programs page sets a ramp)."
    if key == "ring_long" and not _n_items(getattr(rr, "turns", None)):
        return "The ring run has no statistics row."
    if key == "ring_losses" and not _n_items((getattr(rr, "losses", None) or {}).get("s")):
        return "No particle was lost."
    if key == "ring_tunes" and not (getattr(rr, "probes", None) or {}):
        return "No tune probe (Tune probes 0)."
    if key == "ring_phase" and not (getattr(rr, "snapshots", None) or {}):
        return "No snapshot turn was asked for (Run page: Snapshot turns)."
    if key == "ring_optics" and not (getattr(rr, "optics_table", None) or {}):
        return "This ring run carries no optics table (a run made before 2026-10-25)."
    if key == "ring_injection" and not (getattr(rr, "injection", None) or {}):
        return "No foil in the ring (the Injection page sets the injection)."
    return None


#: Tiles disabled while a ring run is shown, with the reason (their tooltip).
_RING_OFF = {
    "peak": "A ring run does not record the largest excursion turn by turn.",
    "bpms": "BPM readings are per element; a ring run is shown turn by turn.",
    "halo": "A ring run does not record the halo parameter.",
    "phase_adv": "A linac channel's phase advance per cell — the ring's tunes are in "
                 "RING RUN (Ring tunes, Ring optics).",
    "tune_depr": "A linac channel's tune depression per cell — the ring's tunes are in "
                 "RING RUN (Ring tunes).",
    "bmag_s": "Mismatch against a linac design along s — the ring's periodic optics are in "
              "RING RUN (Ring optics).",
    "hofmann": "A linac channel's stability chart — the ring's tunes are in RING RUN "
               "(Ring tunes).",
    "footprint": "A linac channel's frozen footprint — the ring's tune diagram is in RING RUN "
                 "(Ring tunes).",
    "scc": "LEBT space-charge compensation: linac runs only.",
    "halo_scan": "Recorded by multiparticle linac runs only.",
    "power": "Needs the beam current of a linac run.",
    "aperture_loss": "A ring run's losses are in RING RUN (Ring losses).",
    "loss_power": "Needs the beam current of a linac run — a ring run's losses are in "
                  "RING RUN (Ring losses).",
    "ibs": "Intra-beam stripping of an H\u207b linac beam.",
    "magstrip": "Magnetic stripping of an H\u207b linac beam.",
    "ensemble": "Error-study results.",
    "phase": "A ring run's phase space is in RING RUN (Ring phase space).",
    "density_s": "Recorded by multiparticle linac runs only.",
    "ttf": "Cavity transit-time factors of a linac.",
    "partran": "A comparison with a linac code's output.",
}


class ResultsTab(QWidget):
    open_sigma_matrix_requested     = None  # wired by app
    open_transfer_matrix_requested  = None
    open_convergence_requested      = None

    def __init__(self, state: AppState,
                 open_sigma_cb, open_tmatrix_cb, open_convergence_cb):
        super().__init__()
        self.state = state
        self._popups: dict[str, QDialog] = {}
        # The run the tiles show: "linac" (state.results) or "ring"
        # (state.ring_results through linac_gen.ring.view, imported only when
        # a ring run is shown: a linac session loads no ring module).
        self._source = "linac"
        self._ring_view = None
        self._ring_view_of = None
        self._gate_tips: dict = {}
        #: () -> bool, set by the app: whether a Ring-tab run is going
        self.ring_running_provider = None

        # Subtle top-to-bottom gradient so the results canvas has depth
        # instead of a flat BG_0 — reads as a "stage" the cards sit on.
        self.setStyleSheet(
            "ResultsTab, QWidget#ResultsTabRoot {"
            " background: qlineargradient(x1:0 y1:0 x2:0 y2:1,"
            f"    stop:0 {theme.BG_1}, stop:0.25 {theme.BG_0},"
            f"    stop:1 #05070a);"
            "}"
        )
        self.setObjectName("ResultsTabRoot")

        v = QVBoxLayout(self)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(12)

        # --- KPI header row --------------------------------------------
        kpi_lay = QHBoxLayout(); kpi_lay.setSpacing(8)
        self._k_sx = kpi_card("σ_x end", "—", "mm")
        self._k_sy = kpi_card("σ_y end", "—", "mm")
        self._k_sz = kpi_card("σ_z end", "—", "mm")
        self._k_ex = kpi_card("ε_x growth", "—")
        self._k_loss = kpi_card("loss", "—", "%")
        self._k_trans = kpi_card("transmission", "—", "%")
        for k in (self._k_sx, self._k_sy, self._k_sz, self._k_ex,
                  self._k_trans, self._k_loss):
            kpi_lay.addWidget(k, stretch=1)
        v.addLayout(kpi_lay)

        hint = QLabel(
            "Tap any card to open its full-size plot — windows stay open so "
            "you can compare side-by-side.  The sparkline inside each card is "
            "a live preview of the underlying quantity along s."
        )
        hint.setStyleSheet(f"color:{theme.TEXT_2}; font-size:13px;")
        hint.setWordWrap(True)
        v.addWidget(hint)
        self._hint = hint
        # (while a ring run is shown: what the tiles show)
        self._ring_banner = QLabel("")
        self._ring_banner.setWordWrap(True)
        self._ring_banner.setStyleSheet(f"color:{theme.ACCENT}; font-size:13px;")
        self._ring_banner.setVisible(False)
        v.addWidget(self._ring_banner)

        # --- Import / load saved run -----------------------------------
        # Loads any HDF5 produced by save_results_hdf5 (auto-saved after
        # every run into the configured calc dir) so all the cards and
        # popups below re-populate from the on-disk arrays.
        import_row = QHBoxLayout(); import_row.setSpacing(6)
        # Tile search: filters the card grid below as you type (label,
        # section, unit, synonyms, Greek letters typed as words, small
        # typos); Enter opens the first match, Esc clears, Ctrl+F focuses
        # the box while this tab is current.
        self._search = QLineEdit()
        self._search.setPlaceholderText("Search tiles…  (Ctrl+F)")
        self._search.setClearButtonEnabled(True)
        self._search.setMaximumWidth(340)
        self._search.addAction(icon("search", 14, theme.TEXT_2),
                               QLineEdit.ActionPosition.LeadingPosition)
        self._search.setToolTip(
            "Type one or more words to show only the matching tiles — "
            "label, section, unit and common synonyms are searched; Greek "
            "letters can be typed as words (sigma, eta, …) and small typos "
            "are tolerated.  Enter opens the first match, Esc clears.")
        self._search.textChanged.connect(self._apply_tile_filter)
        self._search.returnPressed.connect(self._open_first_match)
        _esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self._search)
        _esc.setContext(Qt.ShortcutContext.WidgetShortcut)
        _esc.activated.connect(self._clear_search)
        _find = QShortcut(QKeySequence(QKeySequence.StandardKey.Find), self)
        _find.activated.connect(self._focus_search)
        import_row.addWidget(self._search)
        import_row.addStretch(1)
        self._import_btn = QPushButton("  Import Results…")
        self._import_btn.setIcon(icon("folder-open", 12))
        self._import_btn.setStyleSheet(
            f"background:{theme.BG_2}; color:{theme.TEXT_0};"
            f"border:1px solid {theme.BORDER_1}; border-radius:3px;"
            f"padding:6px 12px;"
        )
        self._import_btn.clicked.connect(self._import_results)
        # "Run shown": a linac run's results or a ring run's (shown while
        # ring results exist; never saved with the project)
        self._run_label = QLabel("Run shown:")
        self._run_label.setStyleSheet(f"color:{theme.TEXT_1};")
        self._run_combo = QComboBox()
        self._run_combo.addItem("Linac run", "linac")
        self._run_combo.addItem("Ring run", "ring")
        self._run_combo.setToolTip("The run the tiles show: the last linac run (envelope or "
                                   "multiparticle) or the last ring run, turn by turn.")
        self._run_combo.currentIndexChanged.connect(self._on_run_combo)
        for w in (self._run_label, self._run_combo):
            w.setVisible(False)
            import_row.addWidget(w)
        import_row.addWidget(self._import_btn)
        v.addLayout(import_row)

        # --- Sectioned card grid -------------------------------------
        from linac_gen_gui.interphase.panels.result_card import (
            ResultCard, section_header,
        )
        # Scroll area so the redesigned layout stays readable on small screens
        from PyQt6.QtWidgets import QScrollArea
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        # Inherit the gradient from the tab — transparent scroll viewport
        scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: 0; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        inner = QWidget(); inner.setStyleSheet("background: transparent;")
        scroll_lay = QVBoxLayout(inner)
        scroll_lay.setContentsMargins(0, 0, 0, 0)
        scroll_lay.setSpacing(12)

        # Callbacks for classic dialogs (routed through app.py).  The Σ tile
        # opens its own popup (open_sigma_cb is no longer used here).
        classic_routes = {
            "tmatrix":     open_tmatrix_cb,
            "convergence": open_convergence_cb,
        }
        self._cards: list[ResultCard] = []
        COLS = 4
        self._tile_cols = COLS

        # Derived-series providers (per-cell tunes, dispersion, lattice
        # parameters…) — closures over AppState so lattice tiles render
        # live values even before any run.
        self._series_fns = _build_series_fns(state, results_fn=self._shown_results)

        self._ibs_card: Optional[ResultCard] = None
        self._tile_sections: list[tuple[QWidget, QGridLayout, list]] = []
        self._card_haystack: dict[str, str] = {}
        placed: list = []
        for section_name, cards_def in _SECTIONS:
            hdr = section_header(section_name)
            grid = QGridLayout(); grid.setSpacing(10)
            section_cards: list = []
            for idx, (key, label, ic, attr, unit, fmt, accent) in enumerate(cards_def):
                card = ResultCard(
                    key=key, title=label, icon_name=ic, accent=accent,
                    series_attr=attr, unit=unit,
                    value_fmt=fmt if fmt else "{:.3g}",
                    series_fn=self._series_fns.get(key),
                    tooltip_fn=_TILE_TOOLTIPS.get(key),
                    show_trend=key not in _NO_TREND_TILES,
                )
                if key in classic_routes:
                    card.clicked.connect(
                        lambda _k, cb=classic_routes[key]: cb()
                    )
                else:
                    card.clicked.connect(self._open_popup)
                grid.addWidget(card, idx // COLS, idx % COLS)
                self._cards.append(card)
                section_cards.append(card)
                self._card_haystack[key] = _tile_haystack(key, label, section_name, unit, attr)
                if key == "ibs":
                    self._ibs_card = card
            # Make the grid columns stretch uniformly
            for c in range(COLS):
                grid.setColumnStretch(c, 1)
            placed.append((section_name == "RING RUN", hdr, grid))
            self._tile_sections.append((hdr, grid, section_cards))
        # (the RING RUN section at the top: it shows only for a ring run)
        for first in (True, False):
            for is_ring, hdr, grid in placed:
                if is_ring == first:
                    scroll_lay.addWidget(hdr)
                    scroll_lay.addLayout(grid)

        self._no_match = QLabel("No tiles match — clear the search to show all tiles.")
        self._no_match.setStyleSheet(f"color:{theme.TEXT_2}; font-size:13px; padding:12px;")
        self._no_match.setVisible(False)
        scroll_lay.addWidget(self._no_match)
        scroll_lay.addStretch(1)
        scroll.setWidget(inner)
        v.addWidget(scroll, stretch=1)
        self._scroll = scroll

        state.results_changed.connect(self._on_results_changed)
        state.ring_results_changed.connect(self._on_ring_results)
        state.lattice_changed.connect(self._on_lattice_for_tiles)
        self._apply_tile_filter("")
        # Tile is H⁻-only — re-evaluate whenever the beam config changes
        # (Apply on the Beam tab) and once at construction time.
        state.beam_config_changed.connect(self._update_ibs_tile_state)
        self._update_ibs_tile_state(getattr(state, "beam_config", None))
        # Lattice-derived sparklines (quad gradients, RF voltages, …) read
        # the lattice live — refresh the cards when it changes, and once
        # now so they render before any run.
        state.lattice_changed.connect(self._refresh_cards_from_state)
        # beam-config edits change the dipole-field tiles (B = Bρ/ρ needs
        # the beam rigidity); the other lattice tiles ignore the config.
        state.beam_config_changed.connect(self._refresh_cards_from_state)
        self._refresh_cards_from_state()
        self._on_ring_results(getattr(state, "ring_results", None))

    # ------------------------------------------------------------ tile search
    def _lattice_has_rfq(self) -> bool:
        lat = getattr(self.state, "lattice", None)
        if lat is None:
            return False
        from linac_gen.elements.rfq_cell import RfqCell
        return any(isinstance(e, RfqCell)
                   for e in (getattr(lat, "elements", None) or []))

    def _on_lattice_for_tiles(self, _lattice) -> None:
        """A new or edited lattice: re-apply the tile filter (the RFQ
        section follows whether the lattice has an RFQ)."""
        try:
            self._apply_tile_filter(self._search.text())
        except RuntimeError:
            pass                                    # widget destroyed

    def _apply_tile_filter(self, text: str) -> None:
        """Show only the tiles matching ``text`` and re-pack every section
        grid from the left (a QGridLayout does not reflow hidden cells);
        hide the header of a section without a match.  Enabled state is
        never touched (IBS gating, assistant ``open_plot``)."""
        query = str(text or "")
        any_match = False
        # the RFQ section shows only for a lattice with RFQ cells, the RING RUN
        # section only while a ring run is shown
        ring_ok = self._ring_shown()
        rfq_ok = self._lattice_has_rfq() and not ring_ok
        for hdr, grid, cards in self._tile_sections:
            matches = [_tile_matches(query, self._card_haystack.get(getattr(c, "_key", ""), ""))
                       and (rfq_ok or not str(getattr(c, "_key", "")).startswith("rfq_"))
                       and (ring_ok or not str(getattr(c, "_key", "")).startswith("ring_"))
                       for c in cards]
            for c in cards:
                grid.removeWidget(c)
            shown = 0
            for c, ok in zip(cards, matches):
                if ok:
                    grid.addWidget(c, shown // self._tile_cols, shown % self._tile_cols)
                    c.show()
                    shown += 1
                else:
                    c.hide()
            hdr.setVisible(shown > 0)
            any_match = any_match or shown > 0
        self._no_match.setVisible(bool(query.strip()) and not any_match)
        try:
            self._scroll.verticalScrollBar().setValue(0)
        except Exception:                                    # noqa: BLE001
            pass

    def _open_first_match(self) -> None:
        """Enter in the search box: open the first visible, enabled tile (the
        RING RUN section, at the top while a ring run is shown, first)."""
        sections = sorted(self._tile_sections,
                          key=lambda t: not (t[2] and str(t[2][0]._key).startswith("ring_")))
        for _hdr, _grid, cards in sections:
            for c in cards:
                if not c.isHidden() and c.isEnabled():
                    self.open_plot(getattr(c, "_key", None))
                    return

    def _focus_search(self) -> None:
        self._search.setFocus()
        self._search.selectAll()

    def _clear_search(self) -> None:
        self._search.clear()

    def _refresh_cards_from_state(self, *_a) -> None:
        self._feed_cards(self._shown_results())

    # ------------------------------------------------------------------
    # The run shown: a linac run, or a ring run turn by turn
    # ------------------------------------------------------------------
    def _ring_shown(self) -> bool:
        return (getattr(self, "_source", "linac") == "ring"
                and getattr(getattr(self, "state", None), "ring_results", None) is not None)

    def _shown_results(self):
        """The results the tiles show: the linac run's (``state.results``) or,
        while the ring run is shown, a :class:`~linac_gen.ring.view.
        RingResultsView` of ``state.ring_results`` (built once per run; None
        when it cannot be built, said on the status bar)."""
        state = getattr(self, "state", None)
        if not self._ring_shown():
            return getattr(state, "results", None)
        ring = state.ring_results
        if self._ring_view_of is not ring:
            self._ring_view_of = ring
            try:
                from linac_gen.ring.view import RingResultsView
                self._ring_view = RingResultsView(ring)
            except Exception as exc:                         # noqa: BLE001
                self._ring_view = None
                state.status_message.emit(f"The ring run cannot be shown: {exc}")
        return self._ring_view

    def _on_results_changed(self, results) -> None:
        """``state.results_changed``: a new linac run (or import) is shown; None
        (a new lattice) refreshes what is shown."""
        if results is not None and self._source == "ring":
            self._set_source("linac")
        else:
            self._refresh(self._shown_results())

    def _on_ring_results(self, ring) -> None:
        """``state.ring_results_changed``: a new ring run is shown with ring
        mode on (with it off — a run stopped by switching it off — the run
        shown stays, the selector offers the ring run); None (a new lattice)
        goes back to the linac run."""
        try:
            self._ring_view, self._ring_view_of = None, None
            if ring is None:
                src = "linac"
            elif getattr(self.state, "ring_mode", False):
                src = "ring"
            else:
                src = self._source
            self._set_source(src)
        except Exception as exc:                             # noqa: BLE001
            # (an exception out of a slot would abort the process)
            import traceback
            traceback.print_exc()
            self.state.status_message.emit(f"The Results tab cannot show the ring run: {exc}")

    def _on_run_combo(self, index: int) -> None:
        self._set_source(self._run_combo.itemData(index) or "linac")

    def show_ring_run(self) -> None:
        """Show the ring run (the Ring tab's "Show in the Results tab"; nothing
        to do when it is shown already)."""
        if getattr(self.state, "ring_results", None) is not None and not self._ring_shown():
            self._set_source("ring")

    def _set_source(self, src: str) -> None:
        """Show the linac run or the ring run: the selector, the tiles' gates,
        the windows of tiles not available now closed (their workers stop),
        the filter and the banner; then the KPIs, cards and open windows."""
        has_ring = getattr(self.state, "ring_results", None) is not None
        if not has_ring:
            src = "linac"
        changed = src != self._source
        if changed:
            self._remember_zoom(self._source)
        self._source = src
        self._run_combo.blockSignals(True)
        self._run_combo.setCurrentIndex(1 if src == "ring" else 0)
        self._run_combo.blockSignals(False)
        self._run_label.setVisible(has_ring)
        self._run_combo.setVisible(has_ring)
        if changed:
            # (a match preview of the other run ends here: its title too)
            for d in self._popups.values():
                if getattr(d, "_previewing", False):
                    raw = getattr(d, "_raw_title", None)
                    if raw:
                        d.setWindowTitle(f"{raw}  —  Ctrl+S to save")
                d._previewing = False
        self._apply_gates()
        # the windows of what the run shown cannot show: for a ring run the
        # tiles disabled now, for a linac run the RING RUN tiles (a linac
        # tile disabled for its own reason, e.g. IBS for a proton beam, keeps
        # its window as before)
        for key, d in list(self._popups.items()):
            card = self._card_of(key)
            gone = (card is not None and not card.isEnabled()) if src == "ring" \
                else key.startswith("ring_")
            if gone and d.isVisible():
                d.close()
        self._apply_tile_filter(self._search.text())
        self._update_banner()
        shown = self._shown_results()
        # (the same run still shown — ring results arrived beside it: nothing to
        # draw again, and no zoom lost)
        if changed or shown is not getattr(self, "_refreshed_with", None):
            self._refresh(shown)
        if changed:
            self._restore_zoom(src)

    def _zoom_owner(self, src: str):
        return getattr(self.state, "results" if src == "linac" else "ring_results", None)

    def _remember_zoom(self, src: str) -> None:
        """Each open window's view ranges on the run shown (``src``), for when
        that run is shown again."""
        import pyqtgraph as pg

        from linac_gen_gui.interphase.plots.lattice_strip import LatticeStripWidget
        mem = {}
        for key, d in self._popups.items():
            try:
                if not d.isVisible():
                    continue
                vbs = [pw.getPlotItem().getViewBox() for pw in d.findChildren(pg.PlotWidget)
                       if not isinstance(pw, LatticeStripWidget)]
                for glw in d.findChildren(pg.GraphicsLayoutWidget):
                    vbs += [it.getViewBox() for it in list(glw.ci.items)
                            if isinstance(it, pg.PlotItem)]
                mem[key] = [(vb, [list(r) for r in vb.viewRange()],
                             tuple(vb.autoRangeEnabled())) for vb in vbs]
            except RuntimeError:
                continue
        self.__dict__.setdefault("_zoom_memory", {})[src] = (self._zoom_owner(src), mem)

    def _restore_zoom(self, src: str) -> None:
        """The view ranges the windows had when this run was last shown (the
        same run only; a window opened since keeps its new frame)."""
        import pyqtgraph as pg
        owner, mem = self.__dict__.get("_zoom_memory", {}).get(src, (None, {}))
        if owner is None or owner is not self._zoom_owner(src):
            return
        for key, items in mem.items():
            d = self._popups.get(key)
            try:
                if d is None or not d.isVisible():
                    continue
                # (a plot x-linked to another follows it on the screen: its x
                # is the leader's, set exactly; its own y is set)
                for vb, (xr, yr), (ax, ay) in items:
                    linked = vb.linkedView(pg.ViewBox.XAxis) is not None
                    if linked:
                        # (no x fit of its own: it would move the leader)
                        vb.enableAutoRange(axis=pg.ViewBox.XAxis, enable=False)
                        vb.setYRange(*yr, padding=0.0)
                    else:
                        vb.setRange(xRange=xr, yRange=yr, padding=0.0)
                        if ax:
                            vb.enableAutoRange(axis=pg.ViewBox.XAxis, enable=ax)
                    if ay:
                        vb.enableAutoRange(axis=pg.ViewBox.YAxis, enable=ay)
            except RuntimeError:
                continue

    def _card_of(self, key):
        for c in self._cards:
            if getattr(c, "_key", None) == key:
                return c
        return None

    def _apply_gates(self) -> None:
        """Which tiles open for the run shown.  A ring run: the tiles of
        ``_RING_OFF`` off with their reason, the turn tiles off if the run has
        no statistics row; the RING RUN tiles on where the run has their data
        (in the linac view too, hidden: opening one shows the ring run); a
        linac run: as before (the IBS tile for an H⁻ beam only)."""
        ring = self._ring_shown()
        view = self._shown_results() if ring else None
        rr = getattr(self.state, "ring_results", None)
        for card in self._cards:
            key = getattr(card, "_key", "")
            if key.startswith("ring_"):
                why = _ring_tile_unavailable(key, rr)
                self._gate(card, why is None, why)
            elif ring and key.startswith("rfq_"):
                self._gate(card, False, "Not for a ring run.  The RFQ panels belong to a "
                                        "linac run.")
            elif ring and key in _RING_OFF:
                self._gate(card, False, f"Not for a ring run.  {_RING_OFF[key]}")
            elif ring and key in _TURN_TILES and not (view is not None and view.s):
                self._gate(card, False, "The ring run has no statistics row to show.")
            else:
                self._gate(card, True, None)
        if not ring:
            self._update_ibs_tile_state(getattr(self.state, "beam_config", None))

    def _gate(self, card, enabled: bool, why) -> None:
        """Enable a card, or disable it with ``why`` as its tooltip and a dimmed
        look; its own tooltip and look come back when it is enabled again (a
        card this function never disabled is left as it is)."""
        from PyQt6.QtWidgets import QGraphicsOpacityEffect
        key = getattr(card, "_key", "")
        if enabled:
            if key in self._gate_tips:
                card.setToolTip(self._gate_tips.pop(key)[0])
                card.setGraphicsEffect(None)
                card.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                card.setEnabled(True)
            return
        if key not in self._gate_tips:
            self._gate_tips[key] = (card.toolTip(), why)
        else:
            self._gate_tips[key] = (self._gate_tips[key][0], why)
        card.setEnabled(False)
        card.setToolTip(why or "")
        eff = QGraphicsOpacityEffect(card)
        eff.setOpacity(0.4)
        card.setGraphicsEffect(eff)
        card.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    def _feed_cards(self, results) -> None:
        """Every card's sparkline and footer from ``results`` — except the
        cards disabled for a ring run, which get nothing (their functions
        would read a ring run as a linac channel) and keep their reason."""
        ring = self._ring_shown()
        # (the ring run's own tiles — turn by turn and RING RUN — depend on the
        # run only: a lattice edit or a Beam-tab apply leaves them as they are)
        same = ring and results is not None and results is getattr(self, "_fed_view", None)
        for card in self._cards:
            key = getattr(card, "_key", "")
            if same and (key in _TURN_TILES or key.startswith("ring_")):
                continue
            gated = key in self._gate_tips
            card.set_results(None if (ring and gated and not key.startswith("ring_"))
                             else results)
            if gated:
                card.setToolTip(self._gate_tips[key][1] or "")
        self._fed_view = results if ring else None

    def _update_banner(self) -> None:
        """While the ring run is shown, a line says what the tiles show (and
        the hint above it that the sparklines are turn by turn)."""
        linac_hint = getattr(self, "_hint_text", None)
        if linac_hint is None:
            linac_hint = self._hint_text = self._hint.text()
        hint = linac_hint if not self._ring_shown() else linac_hint.replace(
            "quantity along s.", "quantity, turn by turn for the ring run shown.")
        if self._hint.text() != hint:
            self._hint.setText(hint)
        if not self._ring_shown():
            self._ring_banner.setVisible(False)
            return
        rr = self.state.ring_results
        meta = rr.meta or {}
        every = int(meta.get("stats_every", 1) or 1)
        rows = "every turn" if every <= 1 else f"every {every} turns"
        self._ring_banner.setText(
            f"Ring run — {int(rr.turns_done)} turn(s), {meta.get('n_particles', '?')} "
            f"particles: the tiles show the beam turn after turn at the start of the ring "
            f"(s = 0), {rows}; RING RUN adds the ramp, the bunch in eV s, the losses, the "
            "tunes, phase space, the optics and the injection.")
        self._ring_banner.setVisible(True)

    def _refresh_popup(self, key, dlg, results) -> None:
        """Refresh one popup with ``results``.  A turn tile follows their x
        domain — a ring run's: x = turn (the popup cleared first when the
        domain changes: most refreshes only replace data of matching length);
        an empty plot is framed on the lattice on s only."""
        dom = getattr(results, "x_domain", "s")
        cur = getattr(dlg, "_x_domain", "s")
        if key in _TURN_TILES and (dom == "turn" or cur == "turn"):
            if cur != dom:
                dlg.refresh(None)
            dlg.set_x_domain(dom)
            dlg.refresh(results)
            dlg.set_x_domain(dom)
        else:
            dlg.refresh(results)
        _frame_empty_strip(dlg)

    def _import_ring(self, path) -> None:
        """A ring results file: shown as the ring run (refused while a ring run
        is going — it would replace that run's results)."""
        running = self.ring_running_provider
        if callable(running) and running():
            QMessageBox.warning(self, "Ring run in progress",
                                "A ring run is going on: import the file when it has ended.")
            return
        try:
            from linac_gen.ring.results import load_ring_hdf5
            res = load_ring_hdf5(path)
        except Exception as exc:                             # noqa: BLE001
            QMessageBox.critical(self, "Import failed", str(exc))
            return
        res.meta = dict(res.meta or {})
        res.meta["dump_path"] = str(path)
        lat = getattr(self.state, "lattice", None)
        names = [str(getattr(e, "name", "")) for e in (getattr(lat, "elements", None) or [])]
        file_names = [str(n) for n in (res.meta.get("element_names") or [])]
        if file_names and names != file_names:
            self.state.status_message.emit(
                f"{Path(path).name}: a ring run of another lattice than the one loaded")
        self.state.set_ring_results(res)
        self.show_ring_run()                      # (asked for: shown, ring mode or not)
        self.state.status_message.emit(f"Loaded the ring run {Path(path).name}")

    # ------------------------------------------------------------------
    # Load a previously-saved HDF5 run and feed it back through the
    # same AppState.set_results path that a live simulation uses, so the
    # KPI cards, sparklines, and popups all re-populate automatically.
    def _import_results(self) -> None:
        from PyQt6.QtCore import QSettings as _QS

        from linac_gen.io.hdf5_output import load_results_hdf5
        from linac_gen.io.openpmd_output import (
            load_results_openpmd, is_openpmd_file,
        )

        s = _QS("Linac_Gen", "Interphase")
        # Default to the configured calc dir (same setting used by
        # auto-save) so users land where their dumps live.
        calc_dir = str(s.value("calcDir", "")) or str(Path.cwd() / "runs")
        path, _ = QFileDialog.getOpenFileName(
            self, "Import results…",
            calc_dir,
            "All results (*.h5 *.opmd.h5);;"
            "HELIX HDF5 (*.h5);;openPMD HDF5 (*.opmd.h5);;All files (*)",
        )
        if not path:
            return
        try:
            # Multibunch train files carry none of the single-bunch
            # groups — loading one here would silently show "empty".
            # Open them in their own consumer: the per-bunch summary
            # window, fed by the train loader (live-use feedback
            # 2026-08-11: a finished study's file was unreachable from
            # the GUI once the summary window moved on to a later run).
            import h5py as _h5
            with _h5.File(path, "r") as _f:
                is_train = "train" in _f
                is_ring = _f.attrs.get("run_type") == "ring"
            if is_ring:
                self._import_ring(path)
                return
            if is_train:
                from linac_gen.train import load_train_results
                from linac_gen_gui.interphase.dialogs.train_dialog import (
                    TrainSummaryDialog,
                )
                loaded = load_train_results(path)
                dlg = TrainSummaryDialog(self.window())
                dlg.setWindowTitle(
                    f"Multibunch summary — {Path(path).name}")
                dlg.set_results(loaded)
                dlg.show()
                dlg.raise_()
                dlg.activateWindow()
                # Keep a reference: a purely local dialog would be
                # garbage-collected (and vanish) when this method
                # returns.
                self._train_summary_popups = getattr(
                    self, "_train_summary_popups", [])
                self._train_summary_popups.append(dlg)
                return
            # Auto-detect format: openPMD files carry a root-level
            # ``openPMD`` attribute we can sniff cheaply.
            if is_openpmd_file(path):
                data = load_results_openpmd(path)
            else:
                data = load_results_hdf5(path)
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", str(exc))
            return
        if not data:
            QMessageBox.warning(self, "Empty file",
                                f"{Path(path).name} contained no recognised "
                                "envelope or reference data.")
            return
        # Wrap the dict as an attribute object so every plot's
        # ``getattr(results, "sigma_x", [])`` lookup just works.
        loaded = _LoadedResults(data, Path(path))
        self.state.set_results(loaded)
        self.state.status_message.emit(f"Loaded {Path(path).name}")

    def _update_ibs_tile_state(self, cfg) -> None:
        """Enable the IBS tile only when the active beam is H⁻ (and a linac
        run is shown: a ring run keeps it off, see :meth:`_apply_gates`)."""
        if self._ibs_card is None or self._ring_shown():
            return
        is_hminus = (cfg is not None
                     and getattr(cfg, "species", None) == "H-")
        self._ibs_card.setEnabled(is_hminus)
        if is_hminus:
            self._ibs_card.setToolTip(
                "Lebedev intra-beam stripping (H⁻).  Click to open the "
                "popup with per-step loss curves."
            )
        else:
            cur = (getattr(cfg, "species", "—") if cfg is not None
                   else "—")
            self._ibs_card.setToolTip(
                f"Intra-beam stripping applies to H⁻ beams only "
                f"(current species: {cur!r}).\n"
                f"Set Species → H- in the Beam tab and click Apply."
            )

    # ------------------------------------------------------------------
    def shutdown_begin(self) -> list:
        """App teardown: signal every popup-owned σ₀ worker plus any
        parked stragglers from earlier popup closes, and hand them to
        the window's bounded-wait loop."""
        out = []
        popups = list(getattr(self, "_popups", {}).values())
        live = [w for dlg in popups if hasattr(dlg, "_live_workers")
                for w in dlg._live_workers()]
        live += [w for w in _COUPLED_PENDING.values()
                 if hasattr(w, "isRunning") and w.isRunning()]
        for w in live:
            if w in out:
                continue
            if hasattr(w, "request_stop"):
                w.request_stop()
            w.requestInterruption()
            out.append(w)
        for w in list(_ZOMBIE_WORKERS):
            if hasattr(w, "isRunning") and w.isRunning() and w not in out:
                out.append(w)
        return out

    def cancel_background_walks(self) -> None:
        """Called by the app before an envelope / multi-particle run: the run
        takes the walk lock, so stop every popup walk in flight (they poll
        their stop hook per cell) rather than make the run wait a whole walk
        out.  results_changed refreshes the popups after the run."""
        for dlg in getattr(self, "_popups", {}).values():
            for w in (dlg._live_workers() if hasattr(dlg, "_live_workers") else []):
                if hasattr(w, "request_stop"):
                    w.request_stop()
        _coupled_stop_pending()

    def plot_catalog(self):
        """[(key, label)] of every result plot card (from _SECTIONS) — the
        catalogue the assistant resolves plot names against.  The RING RUN
        plots are in it only with ring mode on or a ring run present: a linac
        session resolves names as before ring mode."""
        state = getattr(self, "state", None)
        ring = (bool(getattr(state, "ring_mode", False))
                or getattr(state, "ring_results", None) is not None)
        return [(c[0], c[1]) for _sec, cards in _SECTIONS for c in cards
                if ring or not c[0].startswith("ring_")]

    def open_plot(self, key) -> bool:
        """Open a result plot by its card key, routed EXACTLY like a user
        card click (popup dialog or classic viewer) — including the card's
        enabled state (a disabled card, e.g. IBS for a non-H⁻ beam, never
        receives clicks, so the assistant must not bypass it either).
        GUI thread only."""
        valid = {c[0] for _sec, cards in _SECTIONS for c in cards}
        if key not in valid:
            return False
        if str(key).startswith("ring_"):
            # (a RING RUN tile: refused without its data — before anything is
            # switched; else the ring run shown first, the assistant's way to it)
            rr = getattr(getattr(self, "state", None), "ring_results", None)
            if rr is None or _ring_tile_unavailable(key, rr) is not None:
                return False
            if not self._ring_shown():
                self._set_source("ring")
        for card in self._cards:
            if getattr(card, "_key", None) == key:
                if not card.isEnabled():
                    return False                # gated off, like a real click
                card.clicked.emit(key)          # -> _open_popup or classic cb
                return True
        return False

    def _open_popup(self, key: str) -> None:
        dlg = self._popups.get(key)
        if dlg is None:
            if key == "rms":       dlg = _RmsPopup(self)
            elif key == "emit":    dlg = _EmittancePopup(self)
            elif key == "emit_n":  dlg = _NormEmittancePopup(self)
            elif key == "twiss":   dlg = _TwissPopup(self)
            elif key == "phase_adv": dlg = _PhaseAdvancePopup(self, self.state)
            elif key == "tune_depr": dlg = _TuneDepressionPopup(self, self.state)
            elif key == "hofmann":   dlg = _HofmannPopup(self, self.state)
            elif key == "footprint": dlg = _FootprintPopup(self, self.state)
            elif key == "scc":       dlg = _SccPopup(self, self.state)
            elif key == "field_map": dlg = _FieldMapPopup(self, self.state)
            elif key == "ttf":     dlg = _TtfPopup(self, self.state)
            elif key == "energy":  dlg = _EnergyPopup(self)
            elif key == "loss":    dlg = _LossPopup(self)
            elif key == "aperture_loss": dlg = _ApertureLossPopup(self, self.state)
            elif key == "loss_power": dlg = _LossPowerPopup(self, self.state)
            elif key == "ibs":     dlg = _IbsPopup(self, self.state)
            elif key == "magstrip":dlg = _MagStripPopup(self, self.state)
            elif key == "ensemble":dlg = _EnsemblePopup(self, self.state)
            elif key == "centroid":dlg = _CentroidPopup(self, self.state)
            elif key == "phase":   dlg = _PhaseSpacePopup(self, self.state)
            elif key == "bmag_s":  dlg = _BmagPopup(self, self.state)
            elif key == "density_s": dlg = _DensityPopup(self)
            elif key == "bpms":    dlg = _BpmsPopup(self, self.state)
            elif key == "long_twiss":  dlg = _LongTwissPopup(self)
            elif key == "halo":        dlg = _HaloPopup(self)
            elif key == "halo_scan":
                # Own module (keeps matplotlib, used by its 3D view, out of
                # this one); imported on first open.
                from linac_gen_gui.interphase.tabs.halo_scan_popup import (
                    HaloActionScanPopup)
                dlg = HaloActionScanPopup(self, self.state)
            elif key == "sigma":
                # Own module, imported on first open.
                from linac_gen_gui.interphase.tabs.sigma_popup import (
                    SigmaTermsPopup)
                dlg = SigmaTermsPopup(self, self.state)
            elif key == "partran":     dlg = _PartranComparePopup(self, self.state)
            elif key == "divergence":  dlg = _DivergencePopup(self)
            elif key == "peak":        dlg = _PeakExcursionPopup(self)
            elif key == "long_offset": dlg = _LongOffsetPopup(self)
            elif key == "dispersion":  dlg = _DispersionPopup(self, self.state)
            elif key == "dpp":         dlg = _DpPRmsPopup(self)
            elif key == "emit6d":      dlg = _Emit6DPopup(self)
            elif key == "emit4d":      dlg = _Emit4DPopup(self)
            elif key == "eigenemit":   dlg = _EigenEmitPopup(self)
            elif key == "eigen_canon": dlg = _CanonEigenPopup(self)
            elif key == "power":       dlg = _BeamPowerPopup(self, self.state)
            elif key == "quad_grad":
                from linac_gen.elements.quadrupole import Quadrupole
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title="Quadrupole gradient  —  G [T/m] per QUAD",
                    element_types=(Quadrupole,), attr="gradient",
                    ylabel="G", yunits="T/m",
                    color=theme.ACCENT, type_name="quadrupole",
                )
            elif key == "quad_gl":
                from linac_gen.elements.quadrupole import Quadrupole
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title="Quadrupole gradient integral  —  ∫G·ds per QUAD",
                    element_types=(Quadrupole,), attr="gradient",
                    ylabel="∫G·ds", yunits="T",
                    color="#a3e635", type_name="quadrupole",
                    # G[T/m] × length[mm] → T·m needs L in metres
                    transform=lambda el, v: v * (el.length * 1e-3),
                )
            elif key == "rf_volt":
                from linac_gen.elements.rf_gap import RFGap
                from linac_gen.elements.field_map import FieldMap
                from linac_gen.elements.field_map_3d import FieldMap3D
                from linac_gen.elements.ncells import NCells
                from linac_gen.elements.rfq_cell import RfqCell
                def _rf_volt(el):
                    if isinstance(el, RfqCell):
                        return abs(float(el.voltage_V)) * 1e-6
                    if isinstance(el, NCells):
                        # multi-gap cavity: V₀ = Σ|per-gap EoT·Lc|
                        return _ncells_v0_MV(el)
                    # Lumped RFGap carries a flat ``voltage`` attribute (MV);
                    # FieldMap / FieldMap3D store the raw axial profile, so
                    # we compute V_0 = |ke| · ∫|E_z|·dz / |norm| from the map.
                    # ``voltage`` can be negative on a TraceWin GAP card whose
                    # E0TL was set negative to encode a 180° phase flip — we
                    # take abs here because this plot is "RF amplitude".
                    v = getattr(el, "voltage", None)
                    if v is not None:
                        return abs(float(v))
                    return _fieldmap_vgap_MV(
                        el, _group_rf_phases(self.state, el, self._shown_results))
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title="RF voltage  —  V₀ [MV] per RF cavity / gap",
                    element_types=(RFGap, FieldMap, FieldMap3D, NCells,
                                   _SuperposedFieldMap(), RfqCell),
                    attr=None,
                    value_fn=_rf_volt,
                    ylabel="V₀", yunits="MV",
                    color="#fbbf24", type_name="RF",
                )
            elif key == "eacc":
                from linac_gen.elements.field_map import FieldMap
                from linac_gen.elements.field_map_3d import FieldMap3D
                from linac_gen.elements.ncells import NCells
                def _eacc(el):
                    if isinstance(el, NCells):
                        return float(el.eot_v_per_m) * 1e-6   # EoT [MV/m]
                    return _fieldmap_eacc_MV_per_m(
                        el, _group_rf_phases(self.state, el, self._shown_results))
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title="Peak accelerating gradient  —  E_acc / EoT [MV/m] per cavity",
                    element_types=(FieldMap, FieldMap3D, NCells,
                                   _SuperposedFieldMap()), attr=None,
                    value_fn=_eacc,
                    ylabel="E_acc", yunits="MV/m",
                    color="#fbbf24", type_name="cavity",
                )
            elif key == "bpeak":
                from linac_gen.elements.field_map import FieldMap
                from linac_gen.elements.field_map_3d import FieldMap3D
                from linac_gen.elements.solenoid import Solenoid
                def _bpeak(el):
                    # Lumped ``Solenoid`` stores its axis field in
                    # ``el.field`` (attribute name chosen to match the
                    # TraceWin SOLENOID card); magnetic field-map has a
                    # raw on-axis B_z profile we evaluate at peak.  We
                    # abs() the result because TraceWin uses negative
                    # ``field`` / ``kb`` to encode a polarity flip; the
                    # physical *amplitude* is always positive.
                    for a in ("field", "Bz", "B0"):
                        v = getattr(el, a, None)
                        if v is not None:
                            return abs(float(v))
                    return _fieldmap_bpeak_T(el)
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title="Peak solenoid field  —  |B_z| [T] per solenoid",
                    element_types=(Solenoid, FieldMap, FieldMap3D,
                                   _SuperposedFieldMap()), attr=None,
                    value_fn=_bpeak,
                    ylabel="|B_z|", yunits="T",
                    color="#60a5fa", type_name="solenoid",
                )
            elif key == "int_b2":
                from linac_gen.elements.field_map import FieldMap
                from linac_gen.elements.field_map_3d import FieldMap3D
                from linac_gen.elements.solenoid import Solenoid
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title="Solenoid focusing strength  —  ∫B_z²·dz [T²·m] per solenoid",
                    element_types=(Solenoid, FieldMap, FieldMap3D,
                                   _SuperposedFieldMap()), attr=None,
                    value_fn=_solenoid_int_b2,
                    ylabel="∫B_z²·dz", yunits="T²·m",
                    color="#38bdf8", type_name="solenoid",
                )
            elif key == "floorplan":
                dlg = _FloorPlanPopup(self, self.state)
            elif key == "bend_b":
                from linac_gen.elements.dipole import Dipole
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title="Dipole field  —  |B| = Bρ/|ρ| [T] per BEND "
                          "(rigidity: per-element from the run, "
                          "entrance energy before one)",
                    element_types=(Dipole,), attr=None,
                    value_fn=_bend_field_T(self.state, self._shown_results),
                    ylabel="|B|", yunits="T",
                    color="#f97316", type_name="dipole (BEND)",
                )
            elif key == "bend_bl":
                from linac_gen.elements.dipole import Dipole
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title="Dipole field integral  —  ∫B·dl = B·L [T·m] per BEND",
                    element_types=(Dipole,), attr=None,
                    value_fn=_bend_field_T(self.state, self._shown_results),
                    # B[T] × arc length[mm] → T·m needs L in metres
                    transform=lambda el, v: v * (float(el.length) * 1e-3),
                    ylabel="∫B·dl", yunits="T·m",
                    color="#fb7185", type_name="dipole (BEND)",
                )
            elif key == "sync_phase":
                from linac_gen.elements.rf_gap import RFGap
                from linac_gen.elements.field_map import FieldMap
                from linac_gen.elements.field_map_3d import FieldMap3D
                from linac_gen.elements.ncells import NCells
                dlg = _LatticeParamPopup(
                    self, self.state,
                    title=("Synchronous phase  —  φ_s [deg] per RF element "
                           "(from the run: NCELLS P=1 at gap 1, FIELD_MAP "
                           "without SET_SYNC_PHASE)"),
                    element_types=(RFGap, FieldMap, FieldMap3D, NCells,
                                   _RfqCell()),
                    attr=None,
                    value_fn=_sync_phase_deg(self.state, self._shown_results),
                    ylabel="φ_s", yunits="deg",
                    color="#f472b6", type_name="RF or field-map",
                )
            elif key.startswith("rfq_"):
                # Own module, imported on first open.
                from linac_gen_gui.interphase.tabs.rfq_popups import POPUPS
                dlg = POPUPS[key](self, self.state)
            elif key.startswith("ring_"):
                # Own module, imported on first open (a ring run only).
                from linac_gen_gui.interphase.tabs.ring_popups import POPUPS as RING
                dlg = RING[key](self, self.state)
            else:
                QMessageBox.warning(self, "Unknown", f"No popup for {key}")
                return
            if not key.startswith("ring_"):
                # (the match preview streams linac iterates: not into ring plots)
                self._install_live_preview_toggle(dlg)
            self._popups[key] = dlg
        if not dlg.isVisible():
            # Opening a popup draws a new plot: fit all its data.  An
            # already-open one (its card clicked again) keeps the zoom.
            rearm_autorange(dlg)
            for _owner, mem in getattr(self, "_zoom_memory", {}).values():
                mem.pop(key, None)              # (and no zoom of before comes back)
        try:
            self._refresh_popup(key, dlg, self._shown_results())
        except Exception as exc:
            # Refresh failures should NOT prevent the popup from showing —
            # the user can still close it cleanly and an error message is
            # better than a silently broken click.
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, f"{key} refresh failed",
                f"{type(exc).__name__}: {exc}",
            )
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _refresh(self, results) -> None:
        self._refreshed_with = results
        # Update KPIs
        def _fmt(arr, fmt="{:.3f}"):
            try: return fmt.format(arr[-1])
            except Exception: return "—"
        def _has(x, n=1):
            # Length-aware truthiness usable for BOTH python lists and numpy
            # arrays.  A bare ``if array:`` raises "truth value of an array
            # is ambiguous" — which it does when results are loaded from HDF5
            # (the loader returns ndarrays, whereas a live run yields lists).
            try: return x is not None and len(x) >= n
            except TypeError: return bool(x)
        kpis = (self._k_sx, self._k_sy, self._k_sz, self._k_ex, self._k_loss, self._k_trans)
        if results is None:
            for k in kpis:
                kpi_set(k, "—")
        elif getattr(results, "is_ring_view", False):
            # a ring run: the beam at the end of the run (s = 0), the betatron
            # emittance's growth over the run, the survival
            kp = getattr(results, "kpi", None) or {}

            def _kv(name, fmt):
                v = kp.get(name)
                return "—" if v is None else fmt.format(v)
            kpi_set(self._k_sx, _kv("sigma_x_mm", "{:.3f}"))
            kpi_set(self._k_sy, _kv("sigma_y_mm", "{:.3f}"))
            kpi_set(self._k_sz, _kv("sigma_z_mm", "{:.3f}"))
            kpi_set(self._k_ex, _kv("ex_growth", "{:.2f}×"))
            kpi_set(self._k_trans, _kv("transmission", "{:.2f}"))
            kpi_set(self._k_loss, _kv("loss", "{:.2f}"))
        else:
            # (a value this run does not have shows "—", not the last run's)
            for k in kpis:
                kpi_set(k, "—")
            sx = getattr(results, "sigma_x", [])
            sy = getattr(results, "sigma_y", [])
            sphi = getattr(results, "sigma_phi", [])
            # growth of the NORMALISED emittance: the geometric one shrinks
            # with acceleration (an RFQ: x0.14), which is not growth
            ex = getattr(results, "emit_nx", None)
            if not _has(ex, 2) or not float(ex[0]) > 0.0:
                # an envelope run records only the geometric one: ε × βγ
                from linac_gen_gui.interphase.panels.result_card import (
                    _derive_envelope_fallback,
                )
                ex = _derive_envelope_fallback(
                    "emit_nx", results,
                    np.asarray(getattr(results, "s", []), dtype=float))
            if not _has(ex, 2) or not float(ex[0]) > 0.0:
                ex = getattr(results, "emit_x", [])
            trans = getattr(results, "transmission", [])
            kpi_set(self._k_sx, _fmt(sx))
            kpi_set(self._k_sy, _fmt(sy))
            # σ_z from σ_φ * β * λ /360
            sz_end = "—"
            try:
                if _has(sphi) and hasattr(results, "ref_beta") and hasattr(results, "ref_frequency"):
                    from linac_gen.core.constants import C_LIGHT
                    _f = results.ref_frequency
                    _f = float(_f[-1]) if hasattr(_f, "__len__") else float(_f)
                    wl_mm = C_LIGHT / (_f * 1e6) * 1000.0
                    sz_end = f"{sphi[-1] * results.ref_beta[-1] * wl_mm / 360.0:.3f}"
            except Exception: pass
            kpi_set(self._k_sz, sz_end)
            if _has(ex, 2):
                growth = ex[-1] / max(ex[0], 1e-12)
                kpi_set(self._k_ex, f"{growth:.2f}×")
            if _has(trans):
                kpi_set(self._k_trans, f"{trans[-1]:.2f}")
                kpi_set(self._k_loss, f"{100 - trans[-1]:.2f}")
        # Refresh sparklines + footer values on every result card
        self._feed_cards(results)
        # Refresh any open popups.  Isolate each so one popup raising (e.g. a
        # degenerate ensemble seed with an empty transmission array) can't
        # abort the loop and leave every later popup stale for this cycle.
        for key, d in list(self._popups.items()):
            if not d.isVisible():
                continue
            try:
                rearm_autorange(d)      # a new run: a new plot
                self._refresh_popup(key, d, results)
            except Exception:   # noqa: BLE001 — best-effort live refresh
                # Keep the loop isolation but preserve observability: before
                # this guard these exceptions reached the excepthook (stderr
                # traceback + dialog); silent swallowing would turn any
                # future popup bug into an invisibly stale plot.
                import traceback
                traceback.print_exc()

    # ------------------------------------------------------------------
    # Live match preview — stream the matcher's current iterate into
    # popups that opted in.  End-of-run refresh (above) is always-on and
    # unchanged; the preview channel is per-popup opt-in (default OFF)
    # and NEVER goes through state.set_results (it must not clobber the
    # committed results the rest of the tab reads).
    # ------------------------------------------------------------------
    def _install_live_preview_toggle(self, dlg) -> None:
        """Insert the per-popup 'live match preview' checkbox (row 0).

        Every popup's root layout is a ``QVBoxLayout(self)`` (verified
        across the file), so a uniform ``insertWidget(0, …)`` works; a
        popup with an exotic layout simply gets no toggle (preview off).
        """
        from PyQt6.QtWidgets import QBoxLayout, QCheckBox
        lay = dlg.layout()
        if not isinstance(lay, QBoxLayout):
            dlg._live_cb = None
            return
        cb = QCheckBox("live match preview")
        cb.setChecked(False)
        cb.setToolTip(
            "While a Matching-tab optimization runs, stream its current "
            "iterate into this plot (~1 update/s).  Off: the plot stays "
            "still during the match.  Either way it refreshes with the "
            "final committed results — end-of-run sync is always on."
        )
        cb.setStyleSheet(
            f"QCheckBox {{ color:{theme.TEXT_1}; font-size:11px; }}")
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(cb)
        lay.insertLayout(0, row)
        dlg._live_cb = cb

    def preview_refresh(self, results, iter_idx: int) -> None:
        """Fan a mid-match iterate out to visible, opted-in popups (none while
        a ring run is shown: the iterates are a linac run's)."""
        if results is None or getattr(self, "_source", "linac") == "ring":
            return
        for d in self._popups.values():
            try:
                cb = getattr(d, "_live_cb", None)
                if cb is None or not cb.isChecked() or not d.isVisible():
                    continue
                d.refresh(results)
                d.setWindowTitle(
                    f"{getattr(d, '_raw_title', d.windowTitle())}"
                    f"  —  LIVE match iter {int(iter_idx)}")
                d._previewing = True
            except RuntimeError:
                continue        # C++ side deleted — skip, never crash
            except Exception:   # noqa: BLE001 — same policy as _refresh
                import traceback
                traceback.print_exc()

    def end_preview(self, *_args) -> None:
        """Match ended (finished/failed/stopped): restore titles and put
        previewed popups back on the committed results so none lingers
        on a mid-match iterate."""
        for d in self._popups.values():
            try:
                if not getattr(d, "_previewing", False):
                    continue
                d._previewing = False
                raw = getattr(d, "_raw_title", None)
                if raw:
                    d.setWindowTitle(f"{raw}  —  Ctrl+S to save")
                if d.isVisible():
                    # back on the committed results: a new plot (the live
                    # iterates before it kept any zoom)
                    rearm_autorange(d)
                    d.refresh(getattr(self, "_shown_results",
                                      lambda: self.state.results)())
                    _frame_empty_strip(d)
            except RuntimeError:
                continue
            except Exception:   # noqa: BLE001
                import traceback
                traceback.print_exc()
