"""Envelope-mode comparison: baseline (RK4) vs. surrogate-enabled.

M4 wires :func:`compare_envelope` to actually engage / disengage the
registry between the two runs.  Returns a :class:`CompareReport`
dataclass with the σ curves, end-of-line table, wall-clock, scope-
compliance flag, and helpers for the CLI / GUI (M5, M6).

Reusable from CLI and GUI.  Regimes: at ``current = 0`` (no per-sub-
step recording) the envelope's pure-linear path serves each surrogated
FieldMap's FULL-element matrix from the NN — expect a real speedup and
non-zero diffs at NN accuracy.  At ``current > 0`` the SC bundle walk
requests partial slices, which ``SurrogateFieldMap.fitted_matrix_slice``
delegates to the wrapped RK4 — zero NN queries, near-zero diff, no
speedup (by design).  ``CompareReport.nn_calls`` counts the NN full-
element queries of the surrogate run so 'registered' is never mistaken
for 'engaged'.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from linac_gen.surrogates import registry
from linac_gen.surrogates.base import SurrogateFieldMap, accuracy_refusals_suspended, tally

# Both compare paths swap the PROCESS-GLOBAL surrogate registry for the
# duration of their two runs.  Any solve running concurrently (toolbar
# envelope/MP, matching, a scan) would silently compute with the wrong
# registry.  Callers must not run compares next to other solves (the
# GUI excludes them via its running flag); this lock is the in-library
# backstop so two compares can never interleave their swaps.
_COMPARE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
@dataclass
class CompareReport:
    """Structured envelope-vs-envelope diff report."""
    s: np.ndarray                          # arc length (mm)
    sigma_baseline: dict[str, np.ndarray]  # {"x", "y", "phi", "w"}
    sigma_surrogate: dict[str, np.ndarray]
    end_of_line: dict[str, float]
    wall_baseline_s: float
    wall_surrogate_s: float
    scope_ok: bool                         # True if every query was in scope
    surrogate_names: list[str]             # names of engaged surrogates
    notes: list[str] = field(default_factory=list)
    # NN full-element queries made during the surrogate run (delta of
    # the engaged surrogates' cumulative ``nn_calls``).  0 with
    # surrogates engaged means the run never consulted the NN (e.g.
    # current > 0: SC bundles slice-walk RK4).
    nn_calls: int = 0

    def speedup(self) -> float:
        return (self.wall_baseline_s / self.wall_surrogate_s
                if self.wall_surrogate_s > 0 else float("nan"))

    def worst_rel_diff(self) -> float:
        return max(
            self.end_of_line.get("rel_diff_x", 0.0),
            self.end_of_line.get("rel_diff_y", 0.0),
            self.end_of_line.get("rel_diff_phi", 0.0),
            self.end_of_line.get("rel_diff_w", 0.0),
        )

    def summary_text(self) -> str:
        """Multi-line, CLI-friendly summary."""
        lines = [
            f"Surrogates engaged: {len(self.surrogate_names)} "
            f"({', '.join(self.surrogate_names) or 'none'})",
            f"Wall-clock: baseline {self.wall_baseline_s:.3f} s  "
            f"surrogate {self.wall_surrogate_s:.3f} s  "
            f"speedup {self.speedup():.2f}x",
            "End-of-line sigma moments:",
        ]
        for k, lbl, unit in [("x", "sigma_x", "mm"),
                             ("y", "sigma_y", "mm"),
                             ("phi", "sigma_phi", "deg"),
                             ("w", "sigma_w", "MeV")]:
            base = self.end_of_line.get(f"sigma_{k}_base", float('nan'))
            srr = self.end_of_line.get(f"sigma_{k}_surr", float('nan'))
            rel = self.end_of_line.get(f"rel_diff_{k}", float('nan'))
            lines.append(f"  {lbl:>10s}  baseline={base:11.4e}  "
                         f"surrogate={srr:11.4e}  rel.diff={rel:.2e}  {unit}")
        lines.append(f"Worst rel.diff: {self.worst_rel_diff():.2e}")
        lines.append(f"NN full-element queries: {self.nn_calls}")
        lines.append(f"Scope OK: {self.scope_ok}")
        if self.notes:
            lines.append("Notes: " + "; ".join(self.notes))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
def _calls(surrogates) -> dict:
    """{id of a load's call count: its value}: views share one count."""
    return {id(c): c[0] for c in (getattr(s, "_calls", None) for s in surrogates) if c is not None}


def _check_seconds(surrogates) -> float:
    """The time the loads' one-time accuracy checks have taken so far."""
    metas = {id(m): m for m in (getattr(s, "metadata", None) for s in surrogates) if m is not None}
    return sum(float(getattr(m, "accuracy_seconds", 0.0) or 0.0) for m in metas.values())


def _refusal_notes(counted) -> list[str]:
    """The traversals the surrogate run left to the native element, by reason (a setting
    the weights hold changed, out of their range, ...)."""
    if not counted.refused:
        return []
    from linac_gen.surrogates.study_check import refusal_text
    return [f"traversals the weights left to the native element: {refusal_text(counted.refused)}"]


def accuracy_notes(surrogates, calls_before: dict) -> list[str]:
    """What the report says of compared weights that failed their accuracy check
    (``SurrogateFieldMap._accuracy_refusal``): every run but a compare has the native element
    in their place; here they answered, to show how far off they are, or did not (a current
    slices the map, a multiparticle compare without the fast path, outside their range)."""
    out = []
    for s in surrogates:
        meta = getattr(s, "metadata", None)
        if not getattr(meta, "accuracy_check", None):
            continue
        calls = getattr(s, "_calls", None)
        answered = calls is not None and calls[0] > calls_before.get(id(calls), 0)
        out.append(f"{meta.element_key}: refused in runs by its accuracy check (largest 2x2-block "
                   f"error {meta.accuracy_block:.2g}, determinant error {meta.accuracy_det:.2g}); "
                   + ("it answered in this compare only to show how far it is from its native "
                      "element" if answered else "it did not answer in this compare either"))
    return out


def _envelope_run(lattice, ref, init_twiss: dict, current: float,
                  should_abort=None):
    from linac_gen.tracking.envelope import EnvelopeSolver
    solver = EnvelopeSolver(lattice, ref, init_twiss, current=current,
                            should_abort=should_abort)
    res = solver.run()
    if getattr(solver, "aborted", False):
        # The solver's abort contract is "return partial results" — a
        # report diffing two differently-truncated runs would be
        # meaningless, so cancellation must raise, never return.
        from linac_gen.core.cancelled import OperationCancelled
        raise OperationCancelled("surrogate compare cancelled")
    return res


def _extract(res) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    return np.asarray(res.s), {
        "x": np.asarray(res.sigma_x),
        "y": np.asarray(res.sigma_y),
        "phi": np.asarray(res.sigma_phi),
        "w": np.asarray(res.sigma_w),
    }


def compare_envelope(
    lattice,
    ref,
    init_twiss: dict,
    current: float = 0.0,
    surrogates: Iterable[SurrogateFieldMap] | None = None,
    should_abort=None,
) -> CompareReport:
    """Run the envelope solver twice and produce a diff report.

    Baseline: registry temporarily cleared, RK4 throughout.
    Surrogate: surrogates from ``surrogates`` arg (or whatever is
    currently registered if ``surrogates=None``) registered and the
    envelope hook (M3) engages.

    The whole-process registry state is preserved across the call.
    ``should_abort`` (optional zero-arg callable) is polled per element
    inside both solver runs; cancellation raises
    :class:`~linac_gen.core.cancelled.OperationCancelled`.
    """
    with _COMPARE_LOCK:
        saved_registry = dict(registry._REGISTRY)
        saved_by_name = dict(registry._BY_NAME)

        try:
            # ---- baseline (no surrogates) ------------------------------
            registry.clear(groups=False)
            t0 = time.time()
            res_b = _envelope_run(lattice, ref, init_twiss, current,
                                  should_abort)
            wall_b = time.time() - t0

            # ---- surrogate-enabled --------------------------------------
            registry.clear(groups=False)
            if surrogates is not None:
                for s in surrogates:
                    registry.register(s)
            else:
                registry._REGISTRY.update(saved_registry)
                registry._BY_NAME.update(saved_by_name)
            engaged_names = [k[1] for k in registry.list_registered()]
            # Snapshot the engaged surrogates' cumulative NN counters so
            # the report can carry the per-run delta (the counter itself
            # is cumulative across modes for the object's lifetime).
            engaged = [registry.get(lh, ek)
                       for (lh, ek) in registry.list_registered()]
            n0 = sum(getattr(s, "nn_calls", 0) for s in engaged)
            calls0, checks0 = _calls(engaged), _check_seconds(engaged)

            t0 = time.time()
            # weights that failed their accuracy check answer here, to show how far off
            # they are; every other run has them go native
            with accuracy_refusals_suspended(), tally() as counted:
                res_s = _envelope_run(lattice, ref, init_twiss, current,
                                      should_abort)
            # the run's time, not the one-time checks of weights met first here
            checked = _check_seconds(engaged) - checks0
            wall_s = time.time() - t0 - checked
            nn_calls = sum(getattr(s, "nn_calls", 0)
                           for s in engaged) - n0
        finally:
            # Restore the original registry state regardless of outcome.
            registry._REGISTRY.clear()
            registry._BY_NAME.clear()
            registry._REGISTRY.update(saved_registry)
            registry._BY_NAME.update(saved_by_name)
            # A raw dict restore does not bump the registry generation
            # the way registry.clear() does, so per-element pinned
            # decisions (element._surr_binding) created during the
            # surrogate leg would stay valid and a LATER 0 mA run could
            # silently serve this compare's surrogate instead of the
            # one the restored registry reports.  Invalidate them.
            registry._GENERATION[0] += 1

    s_b, sig_b = _extract(res_b)
    _, sig_s = _extract(res_s)
    end: dict[str, float] = {}
    for k in ("x", "y", "phi", "w"):
        b = float(sig_b[k][-1])
        srr = float(sig_s[k][-1])
        end[f"sigma_{k}_base"] = b
        end[f"sigma_{k}_surr"] = srr
        end[f"rel_diff_{k}"] = (abs(b - srr) / max(abs(b), 1e-12))

    notes: list[str] = accuracy_notes(engaged, calls0)
    if checked > 0.0:
        notes.append(f"the surrogate run's time leaves out {checked:.2g} s of one-time accuracy "
                     "checks")
    notes += _refusal_notes(counted)
    if not engaged_names:
        notes.append("no surrogate engaged (registry empty)")
    elif nn_calls == 0 and not counted.refused:
        notes.append(
            "surrogates registered but never queried — at current > 0 "
            "the envelope slice-walks FieldMaps with RK4; surrogates "
            "serve the full-element matrix at current = 0 only")
    return CompareReport(
        s=s_b,
        sigma_baseline=sig_b,
        sigma_surrogate=sig_s,
        end_of_line=end,
        wall_baseline_s=wall_b,
        wall_surrogate_s=wall_s,
        scope_ok=True,    # admissibility is enforced inside the hook;
                          # any OOD silently falls back, so the run as
                          # a whole is always scope-correct.
        surrogate_names=engaged_names,
        notes=notes,
        nn_calls=nn_calls,
    )


# ---------------------------------------------------------------------------
def plot_compare_report(report: CompareReport, path: str | Path,
                         title: str | None = None) -> Path:
    """Write a 2x2 σ-curves PNG for visual inspection.

    Lazy-imports matplotlib so this module stays importable from
    environments without it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    s_m = report.s * 1e-3  # mm -> m for plot

    pairs = [
        ("x",   r"$\sigma_x$ [mm]"),
        ("y",   r"$\sigma_y$ [mm]"),
        ("phi", r"$\sigma_\phi$ [deg]"),
        ("w",   r"$\sigma_W$ [MeV]"),
    ]
    for ax, (k, label) in zip(axes.flat, pairs):
        ax.plot(s_m, report.sigma_baseline[k], "C0-", lw=1.4,
                label="baseline (RK4)")
        ax.plot(s_m, report.sigma_surrogate[k], "C3--", lw=1.1,
                label="surrogate")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("s [m]")
    axes[1, 1].set_xlabel("s [m]")

    base_title = (title
                  or "Envelope comparison: baseline vs surrogate-enabled")
    fig.suptitle(
        f"{base_title}\n"
        f"speedup={report.speedup():.2f}x   "
        f"worst rel.diff={report.worst_rel_diff():.2e}   "
        f"engaged: {len(report.surrogate_names)}",
        fontsize=11)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
@dataclass
class CompareMpReport:
    """Structured multi-particle baseline-vs-hybrid diff report (M7)."""
    s: np.ndarray                          # arc length (mm)
    sigma_baseline: dict[str, np.ndarray]  # {"x", "y", "z"}  mm / deg
    sigma_surrogate: dict[str, np.ndarray]
    emit_baseline: dict[str, np.ndarray]   # {"nx", "ny"} mm-mrad
    emit_surrogate: dict[str, np.ndarray]
    transmission_baseline: np.ndarray
    transmission_surrogate: np.ndarray
    end_of_line: dict[str, float]
    wall_baseline_s: float
    wall_surrogate_s: float
    surrogate_names: list[str]
    residual_n_steps: int
    notes: list[str] = field(default_factory=list)
    # Process-global registry flag captured at run time: the experimental
    # linear-matrix fast path changes what _mp_run measures, so a report
    # that omitted it was not reproducible from its own contents.
    fast_path_enabled: bool = False

    def speedup(self) -> float:
        return (self.wall_baseline_s / self.wall_surrogate_s
                if self.wall_surrogate_s > 0 else float("nan"))

    def worst_rel_diff(self) -> float:
        return max(
            self.end_of_line.get("rel_diff_sigma_x", 0.0),
            self.end_of_line.get("rel_diff_sigma_y", 0.0),
            self.end_of_line.get("rel_diff_sigma_z", 0.0),
            self.end_of_line.get("rel_diff_emit_nx", 0.0),
            self.end_of_line.get("rel_diff_emit_ny", 0.0),
        )

    def summary_text(self) -> str:
        lines = [
            f"Surrogates engaged: {len(self.surrogate_names)} "
            f"({', '.join(self.surrogate_names) or 'none'})",
            f"Residual RK4 substeps: {self.residual_n_steps}",
            f"Wall-clock: baseline {self.wall_baseline_s:.2f} s  "
            f"surrogate {self.wall_surrogate_s:.2f} s  "
            f"speedup {self.speedup():.2f}x",
            "End-of-line moments:",
        ]
        for k, lbl, unit in [
            ("sigma_x", "sigma_x", "mm"),
            ("sigma_y", "sigma_y", "mm"),
            ("sigma_z", "sigma_z", "mm"),
            ("emit_nx", "emit_nx", "pi.mm.mrad"),
            ("emit_ny", "emit_ny", "pi.mm.mrad"),
            ("trans",   "trans  ", "frac"),
        ]:
            base = self.end_of_line.get(f"{k}_base", float("nan"))
            srr = self.end_of_line.get(f"{k}_surr", float("nan"))
            rel = self.end_of_line.get(f"rel_diff_{k}", float("nan"))
            lines.append(f"  {lbl:>9s}  baseline={base:11.4e}  "
                         f"surrogate={srr:11.4e}  rel.diff={rel:.2e}  {unit}")
        lines.append(f"Worst rel.diff: {self.worst_rel_diff():.2e}")
        if self.notes:
            lines.append("Notes: " + "; ".join(self.notes))
        return "\n".join(lines)


def _mp_run(lattice, beam):
    """Run a single Simulation on a deep-copy of ``beam`` so the
    second run starts from the same initial state.
    """
    import copy as _copy
    from linac_gen.core.simulation import Simulation
    return Simulation(lattice, _copy.deepcopy(beam)).run()


def _extract_mp(res):
    """Pull (s, sigma_*, emit_*, transmission) from a DiagnosticRecorder."""
    return (
        np.asarray(res.s, dtype=np.float64),
        {
            "x": np.asarray(getattr(res, "sigma_x", []), dtype=np.float64),
            "y": np.asarray(getattr(res, "sigma_y", []), dtype=np.float64),
            "z": np.asarray(getattr(res, "sigma_phi", []), dtype=np.float64),
        },
        {
            "nx": np.asarray(getattr(res, "emit_nx", []), dtype=np.float64),
            "ny": np.asarray(getattr(res, "emit_ny", []), dtype=np.float64),
        },
        np.asarray(getattr(res, "transmission", []), dtype=np.float64),
    )


def compare_mp(
    lattice,
    beam,
    surrogates: Iterable[SurrogateFieldMap] | None = None,
    residual_n_steps: int = 15,
) -> CompareMpReport:
    """Run the multi-particle tracker twice and produce a diff report.

    Baseline: registry temporarily cleared AND MP-engagement off
    -> pure wrapped-RK4 throughout.
    Surrogate: surrogates registered, MP-engagement on.  With the
    registry fast-path flag OFF the surrogate is a safe delegate
    (bit-identical to the baseline); with it ON the linear-matrix fast
    path runs (``SurrogateFieldMap.track_rk4``).  The flag is captured,
    not toggled, so it applies to BOTH runs.  ``residual_n_steps`` is
    set on each surrogate and restored afterwards, but it is RESERVED:
    no tracking path reads it (the planned hybrid linear-anchor +
    RK4-residual mode is not implemented).

    Whole-process registry + MP-flag state is restored after the
    call regardless of outcome, so this is safe to invoke from a
    long-running GUI session.
    """
    with _COMPARE_LOCK:
        saved_registry = dict(registry._REGISTRY)
        saved_by_name = dict(registry._BY_NAME)
        saved_mp = registry.is_mp_enabled()
        # Captured (not toggled): the fast path applies to BOTH runs
        # identically, so the comparison stays internally consistent —
        # but any number in the report depends on it, so it must be
        # recorded rather than left as ambient process state.
        fast_path = registry.is_fast_path_enabled()
        saved_residuals: dict[int, int] = {}

        try:
            # ---- baseline (RK4) -----------------------------------------
            # (the networks of groups of superposed maps take no part in either run, and
            # stay registered: another thread may be using them)
            registry.clear(groups=False)
            registry.set_mp_enabled(False)
            t0 = time.time()
            with registry.groups_only(()):
                res_b = _mp_run(lattice, beam)
            wall_b = time.time() - t0

            # ---- surrogate-enabled hybrid -------------------------------
            registry.clear(groups=False)
            if surrogates is not None:
                for s in surrogates:
                    # Remember the caller's prior residual setting so we
                    # can restore it after the run (this routine should
                    # not silently mutate the user's surrogate instances).
                    saved_residuals[id(s)] = int(s.residual_n_steps)
                    s.residual_n_steps = int(residual_n_steps)
                    registry.register(s)
            else:
                registry._REGISTRY.update(saved_registry)
                registry._BY_NAME.update(saved_by_name)
            registry.set_mp_enabled(True)
            engaged_names = [k[1] for k in registry.list_registered()]
            engaged = [registry.get(lh, ek)
                       for (lh, ek) in registry.list_registered()]
            calls0, checks0 = _calls(engaged), _check_seconds(engaged)

            t0 = time.time()
            with registry.groups_only(()), accuracy_refusals_suspended(), \
                    tally() as counted:                               # as in compare_envelope
                res_s = _mp_run(lattice, beam)
            checked = _check_seconds(engaged) - checks0
            wall_s = time.time() - t0 - checked
        finally:
            registry._REGISTRY.clear()
            registry._BY_NAME.clear()
            registry._REGISTRY.update(saved_registry)
            registry._BY_NAME.update(saved_by_name)
            # See compare_envelope: the raw restore never bumps the
            # generation, so pins created during the surrogate leg must
            # be invalidated explicitly (clear() semantics).
            registry._GENERATION[0] += 1
            registry.set_mp_enabled(saved_mp)
            if surrogates is not None:
                for s in surrogates:
                    if id(s) in saved_residuals:
                        s.residual_n_steps = saved_residuals[id(s)]

    s_b, sig_b, emit_b, trans_b = _extract_mp(res_b)
    _,   sig_s, emit_s, trans_s = _extract_mp(res_s)

    end: dict[str, float] = {}
    for k in ("x", "y", "z"):
        b = float(sig_b[k][-1]) if len(sig_b[k]) else 0.0
        srr = float(sig_s[k][-1]) if len(sig_s[k]) else 0.0
        end[f"sigma_{k}_base"] = b
        end[f"sigma_{k}_surr"] = srr
        end[f"rel_diff_sigma_{k}"] = (abs(b - srr) / max(abs(b), 1e-12))
    for k in ("nx", "ny"):
        b = float(emit_b[k][-1]) if len(emit_b[k]) else 0.0
        srr = float(emit_s[k][-1]) if len(emit_s[k]) else 0.0
        end[f"emit_{k}_base"] = b
        end[f"emit_{k}_surr"] = srr
        end[f"rel_diff_emit_{k}"] = (abs(b - srr) / max(abs(b), 1e-12))
    tb = float(trans_b[-1]) if len(trans_b) else 1.0
    ts = float(trans_s[-1]) if len(trans_s) else 1.0
    end["trans_base"] = tb
    end["trans_surr"] = ts
    end["rel_diff_trans"] = abs(tb - ts) / max(abs(tb), 1e-12)

    notes: list[str] = accuracy_notes(engaged, calls0)
    if checked > 0.0:
        notes.append(f"the surrogate run's time leaves out {checked:.2g} s of one-time accuracy "
                     "checks")
    notes += _refusal_notes(counted)
    if not engaged_names:
        notes.append("no surrogate engaged (registry empty)")
    if fast_path:
        notes.append("linear-matrix fast path was ENABLED during both runs")

    return CompareMpReport(
        s=s_b,
        sigma_baseline=sig_b, sigma_surrogate=sig_s,
        emit_baseline=emit_b, emit_surrogate=emit_s,
        transmission_baseline=trans_b, transmission_surrogate=trans_s,
        end_of_line=end,
        wall_baseline_s=wall_b, wall_surrogate_s=wall_s,
        surrogate_names=engaged_names,
        residual_n_steps=int(residual_n_steps),
        notes=notes,
        fast_path_enabled=fast_path,
    )


# ---------------------------------------------------------------------------
#: what a comparison of a run with networks of groups of superposed maps shows along the
#: line: attribute of the recorder -> (name, unit)
GROUP_COLUMNS = {
    "sigma_x": ("rms size x", "mm"), "sigma_y": ("rms size y", "mm"),
    "sigma_phi": ("rms phase width", "deg"), "sigma_w": ("rms energy spread", "MeV"),
    "emit_nx": ("normalised emittance x", "mm mrad"),
    "emit_ny": ("normalised emittance y", "mm mrad"),
    "emit_nz": ("normalised emittance z", "mm mrad"),
}

#: and the beam's centre: column of ``recorder.centroid``, its name, the rms width it is
#: compared with
CENTRE_COLUMNS = {
    "mean_x": (0, "centre x / rms size x", "sigma_x"),
    "mean_y": (2, "centre y / rms size y", "sigma_y"),
    "mean_phi": (4, "centre phase / rms width", "sigma_phi"),
    "mean_w": (5, "centre energy / rms width", "sigma_w"),
}


@dataclass
class CompareGroupsReport:
    """A multiparticle run with the networks of groups of superposed maps against the same run
    through the field maps, row by row along the line."""
    s: np.ndarray                          # mm
    names: list[str]                       # of the rows' elements
    maps: dict[str, np.ndarray]            # GROUP_COLUMNS, CENTRE_COLUMNS, "left" (part of the beam)
    networks: dict[str, np.ndarray]
    wall_maps_s: float
    wall_networks_s: float
    particles: int
    current_mA: float
    said: tuple = ()                       # recorder.group_networks of the run with networks
    space_charge: bool = True

    def difference(self, key: str) -> np.ndarray:
        """The run with networks against the one through the maps, in per cent, along the line
        (a centre: in per cent of the rms width there); NaN where there is nothing to compare."""
        a, b = self.maps[key], self.networks[key]
        whole = self.maps[CENTRE_COLUMNS[key][2]] if key in CENTRE_COLUMNS else a
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(whole) > 1e-9, 100.0 * (b - a) / whole, np.nan)

    def used(self) -> int:
        """How many groups used their network."""
        return sum(bool(q["used"]) for q in self.said)

    def largest(self, key: str) -> tuple[float, float, str]:
        """``(difference in per cent, s in mm, element)`` where it is largest."""
        d = self.difference(key)
        if not np.isfinite(d).any():
            return 0.0, 0.0, ""
        i = int(np.nanargmax(np.abs(d)))
        return float(d[i]), float(self.s[i]), self.names[i]

    def speedup(self) -> float:
        return self.wall_maps_s / self.wall_networks_s if self.wall_networks_s > 0 else float("nan")

    def summary_text(self) -> str:
        from linac_gen.surrogates.groups import summary
        if not self.used():
            return "; ".join(["nothing to compare: no group of superposed maps used a network, both "
                              "runs went through the field maps",
                              *(f"{q['element']}: {q['why']}" for q in self.said)])
        lines = [f"{self.particles} particles, {self.current_mA:g} mA"
                 + ("" if self.space_charge else ", no space charge"),
                 f"time: {self.wall_maps_s:.1f} s through the field maps, {self.wall_networks_s:.1f} s "
                 f"with the networks ({self.speedup():.1f} times faster)",
                 f"particles left: {round(self.maps['left'][-1] * self.particles)} through the field "
                 f"maps, {round(self.networks['left'][-1] * self.particles)} with the networks",
                 "difference (networks against field maps): rms along the line, largest, at the end"]
        named = {**{k: q[0] for k, q in GROUP_COLUMNS.items()},
                 **{k: q[1] for k, q in CENTRE_COLUMNS.items()}}
        for key, name in named.items():
            d = self.difference(key)
            if not np.isfinite(d).any():
                continue
            worst, where, element = self.largest(key)
            lines.append(f"  {name:<25s} {np.sqrt(np.nanmean(d ** 2)):6.3f} %  {worst:+7.3f} % at "
                         f"{1e-3 * where:.3f} m ({element})  {d[-1]:+7.3f} %")
        return "\n".join([*lines, summary(self.said)])


def compare_groups(lattice, beam_config, *, sc_config=None, seed: int = 42, should_abort=None,
                   progress_callback=None) -> CompareGroupsReport:
    """Track the beam ``beam_config`` through ``lattice`` twice, through its field maps and with
    the networks of its groups of superposed maps in use now (``registry.register_group``): the
    same particles, the steps of ``lattice.step_config``, the space charge ``sc_config`` (None:
    off).  Nothing else of the registry engages.  ``should_abort``: as in
    :func:`compare_envelope`; ``progress_callback(run, i, n)``: element ``i`` of ``n`` is done
    in run 0 (field maps) or 1 (networks)."""
    import copy

    from linac_gen.core.cancelled import OperationCancelled
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    from linac_gen.surrogates.groups import copy_lattice, outside_rule
    runs, networks_now = [], registry.networks_in_use()
    rule = outside_rule() if networks_now else None           # (the comparison's, from here on)
    for n, engaged in enumerate((registry.suspended(), registry.networks_only(networks_now, rule))):
        tell = None if progress_callback is None else (
            lambda _s, i, total, n=n: progress_callback(n, i, total))
        with engaged:
            beam = create_beam(copy.deepcopy(beam_config), seed=seed)
            t0 = time.time()
            recorder = Simulation(copy_lattice(lattice), beam, should_abort=should_abort,
                                  progress_callback=tell,
                                  space_charge=copy.deepcopy(sc_config) or "off").run()
            wall = time.time() - t0
        if should_abort is not None and should_abort():
            raise OperationCancelled("surrogate compare cancelled")
        columns = {k: np.asarray(getattr(recorder, k), dtype=float) for k in GROUP_COLUMNS}
        centre = np.asarray(recorder.centroid, dtype=float)
        columns.update({k: centre[:, i] for k, (i, _name, _width) in CENTRE_COLUMNS.items()})
        columns["left"] = np.asarray(recorder.transmission, dtype=float) / 100.0
        runs.append((recorder, columns, wall))
    (a, maps, wall_a), (b, networks, wall_b) = runs
    if len(a.s) != len(b.s) or np.abs(np.asarray(a.s) - np.asarray(b.s)).max() > 1e-6:
        raise RuntimeError("the two runs do not have the same rows")
    return CompareGroupsReport(
        s=np.asarray(a.s, dtype=float), names=[str(q) for q in a.element_names], maps=maps,
        networks=networks, wall_maps_s=wall_a, wall_networks_s=wall_b,
        particles=int(beam.n_particles), current_mA=float(beam_config.current),
        said=tuple(getattr(b, "group_networks", ())), space_charge=sc_config is not None)


def plot_compare_groups(report: CompareGroupsReport, path: str | Path, title: str | None = None) -> Path:
    """The comparison as a figure: sizes, emittances and phase width along the line, and under
    each the difference in per cent."""
    from matplotlib.figure import Figure  # (no pyplot: the window saves it too)

    columns = [("sigma_x", "sigma_y"), ("emit_nx", "emit_ny"), ("sigma_phi",)]
    s = report.s * 1e-3
    fig = Figure(figsize=(15, 7))
    axes = fig.subplots(2, 3, sharex=True, gridspec_kw={"height_ratios": (2, 1)})
    for (top, below), keys in zip(axes.T, columns, strict=True):
        for key, colour in zip(keys, ("C0", "C3"), strict=False):
            name, _unit = GROUP_COLUMNS[key]
            top.plot(s, report.maps[key], color=colour, lw=1.8, label=f"{name}, field maps")
            top.plot(s, report.networks[key], color="k", lw=1.0, ls=(0, (4, 3)),
                     label="with networks" if key == keys[-1] else None)
            below.plot(s, report.difference(key), color=colour, lw=1.4, label=name)
        name, unit = GROUP_COLUMNS[keys[0]]
        top.set_ylabel(f"{name.removesuffix(' x')} ({unit})", fontweight="bold")
        below.set_ylabel("difference (%)", fontweight="bold")
        below.set_xlabel("s (m)", fontweight="bold")
        for ax in (top, below):
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle((title + "\n" if title else "")
                 + f"{report.particles} particles, {report.current_mA:g} mA: "
                 f"{report.wall_maps_s:.1f} s through the field maps, {report.wall_networks_s:.1f} s "
                 "with the networks of the groups of superposed maps", fontsize=11)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    return out


# ---------------------------------------------------------------------------
def plot_compare_mp_report(report: CompareMpReport, path: str | Path,
                            title: str | None = None) -> Path:
    """Write a 2x3 PNG (sigma_{x,y,z}, emit_{nx,ny}, transmission)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    s_m = report.s * 1e-3

    panels = [
        (axes[0, 0], "x", r"$\sigma_x$ [mm]", report.sigma_baseline, report.sigma_surrogate),
        (axes[0, 1], "y", r"$\sigma_y$ [mm]", report.sigma_baseline, report.sigma_surrogate),
        (axes[0, 2], "z", r"$\sigma_\phi$ [deg]", report.sigma_baseline, report.sigma_surrogate),
        (axes[1, 0], "nx", r"$\varepsilon_{nx}$ [mm.mrad]", report.emit_baseline, report.emit_surrogate),
        (axes[1, 1], "ny", r"$\varepsilon_{ny}$ [mm.mrad]", report.emit_baseline, report.emit_surrogate),
    ]
    for ax, key, lbl, base_d, surr_d in panels:
        ax.plot(s_m, base_d[key], "C0-",  lw=1.4, label="baseline (RK4)")
        ax.plot(s_m, surr_d[key], "C3--", lw=1.1, label="hybrid surrogate")
        ax.set_ylabel(lbl); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.plot(s_m, report.transmission_baseline, "C0-",  lw=1.4, label="baseline")
    ax.plot(s_m, report.transmission_surrogate, "C3--", lw=1.1, label="hybrid")
    ax.set_ylabel("transmission"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("s [m]")
    axes[1, 1].set_xlabel("s [m]")
    axes[1, 2].set_xlabel("s [m]")

    base_title = (title
                  or "MP envelope comparison: baseline RK4 vs hybrid surrogate")
    fig.suptitle(
        f"{base_title}\n"
        f"residual substeps={report.residual_n_steps}  "
        f"speedup={report.speedup():.2f}x  "
        f"worst rel.diff={report.worst_rel_diff():.2e}  "
        f"engaged: {len(report.surrogate_names)}",
        fontsize=11)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out
