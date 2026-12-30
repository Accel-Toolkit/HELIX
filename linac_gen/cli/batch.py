"""``python -m linac_gen batch`` — a multi-run campaign from a job file.

The job file is JSON: either a list of jobs or ``{"jobs": [ … ]}``.  Each
job describes one simulation::

    {"name": "low_I",  "input": "cell.dat", "mode": "envelope",
     "beam": {"current": 2.0}, "set": {"QF.gradient": 8.5}, "sc": {}}

All jobs run through the same process-pool engine as ``scan``; a
``batch_summary.csv`` collects one row of end-of-lattice metrics per job.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from linac_gen.cli import common

_METRICS = ("sigma_x", "sigma_y", "sigma_phi", "sigma_w", "emit_x", "emit_y",
            "emit_z", "transmission", "ref_w_kin", "x_max", "y_max",
            "elapsed")


def add_arguments(p) -> None:
    """Populate the ``batch`` sub-parser."""
    p.add_argument("jobfile", help="JSON job file")
    p.add_argument("--out", default=".",
                   help="output directory for batch_summary.csv (default .)")
    p.add_argument("--parallel", type=int, default=1,
                   help="worker processes (>1 → process pool)")
    common.add_surrogates_argument(p)
    p.add_argument("-q", "--quiet", action="store_true")


#: what of a beam decides whether the networks of groups of superposed maps stand for it (the
#: rest -- its size, current and particles -- does not: they are for single particles)
_REFERENCE = ("species", "energy", "frequency", "source", "distribution_file")


def _with_surrogates(points, folders, quiet: bool = False) -> list:
    """The jobs' points with the surrogates of ``folders``, on the lattice without the jobs' own
    element settings: one check per input, mode, beam, steps and space charge; of multiparticle
    jobs, whose check costs two runs, one per input, steps and reference particle, with the
    beam and the space charge of the first job."""
    from dataclasses import replace

    def kind(p) -> str:
        p = replace(p, seed=42, element_overrides=())
        if p.mode == "mp":
            p = replace(p, nx=0, grid_extent=0.0, use_gpu="", sc_overrides=(), lattice_beam=None,
                        beam_config={k: v for k, v in p.beam_config.items() if k in _REFERENCE})
        return repr(p)

    alike: dict = {}
    for n, p in enumerate(points):
        alike.setdefault(kind(p), []).append(n)
    out = list(points)
    for members in alike.values():
        design = replace(points[members[0]], seed=42, element_overrides=())
        done = common.use_surrogates([points[n] for n in members], design, folders,
                                     f"batch: {Path(design.lattice_path).name}, {design.mode}", quiet)
        for n, p in zip(members, done, strict=True):
            out[n] = p
    # (every point sets the registry it runs with, also in this process)
    return [replace(p, in_pool=True) for p in out]


def _load_jobs(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    jobs = data.get("jobs", data) if isinstance(data, dict) else data
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("job file must contain a non-empty list of jobs")
    return jobs


def run(args) -> int:
    """Execute the ``batch`` subcommand; return a process exit code."""
    jobfile = Path(args.jobfile)
    if not jobfile.is_file():
        print(f"error: job file not found: {args.jobfile}", file=sys.stderr)
        return 2
    try:
        jobs = _load_jobs(jobfile)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    names, inputs, modes, points = [], [], [], []
    for i, job in enumerate(jobs):
        try:
            name = str(job.get("name", f"job{i + 1}"))
            inp = job["input"]
            # A relative job input is resolved CWD-relative first, then
            # against the job-file directory (so job files stay portable).
            ipath = Path(inp)
            if not ipath.is_absolute():
                for base in (Path.cwd(), jobfile.parent):
                    if (base / inp).exists():
                        ipath = base / inp
                        break
                else:
                    ipath = jobfile.parent / inp
            mode = str(job.get("mode", "envelope"))
            elem = list(job.get("set", {}).items())
            # "tracewin_ini": true | "auto" | "path.ini" — a relative
            # path resolves like the input (CWD, then the job-file dir).
            twini = job.get("tracewin_ini")
            if isinstance(twini, str) and twini.strip().lower() != "auto" \
                    and not Path(twini).is_absolute():
                for base in (Path.cwd(), jobfile.parent):
                    if (base / twini).is_file():
                        twini = str(base / twini)
                        break
            sc_notes: list = []
            point = common.build_scan_point(
                str(ipath),
                beam_overrides=dict(job.get("beam", {})),
                element_overrides=elem,
                sc_overrides=dict(job.get("sc", {})),
                mode=mode,
                env_solver=str(job.get("env_solver", "matrix")),
                seed=int(job.get("seed", 42)),
                tracewin_ini=twini,
                notes=sc_notes,
            )
            for note in sc_notes:
                print(f"note: job {i + 1} ({name}): {note}", file=sys.stderr)
        except (KeyError, ValueError) as exc:
            print(f"error: job {i + 1} ({job.get('name', '?')}): {exc}",
                  file=sys.stderr)
            return 2
        names.append(name)
        inputs.append(str(ipath))
        modes.append(mode)
        points.append(point)

    if not args.quiet:
        print(f"[batch] {len(points)} job(s), parallel={args.parallel}")
    import contextlib
    kept = contextlib.nullcontext()
    if args.surrogates:
        try:
            points = _with_surrogates(points, args.surrogates, args.quiet)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: surrogates: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:                            # noqa: BLE001 - its runs, as below
            print(f"error: batch failed: {exc}", file=sys.stderr)
            return 1
        from linac_gen.surrogates import registry
        kept = registry.kept()
    try:
        from linac_gen.parallel.scan_pool import (
            run_scan_points, run_scan_points_serial,
        )
        with kept:
            if args.parallel > 1:
                results = run_scan_points(points, max_workers=args.parallel)
            else:
                results = run_scan_points_serial(points)
    except Exception as exc:                                # noqa: BLE001
        print(f"error: batch failed: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / "batch_summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        asked = any(p.surrogates for p in points)      # (a column only a batch with them has)
        w.writerow(["name", "input", "mode", *_METRICS, *(["surrogate_calls"] if asked else [])])
        for name, inp, mode, res in zip(names, inputs, modes, results):
            row = [name, inp, mode]
            for m in _METRICS:
                v = res.get(m)
                row.append("" if v is None else f"{v:.8g}")
            w.writerow([*row, *([res.get("surrogate_calls", 0)] if asked else [])])
    if not args.quiet:
        print(f"[batch] wrote {summary}  ({len(results)} jobs)")
    return 0
