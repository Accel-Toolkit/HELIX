# Batch-mode CLI — overview

HELIX runs headless from the shell via `python -m linac_gen`. No GUI,
no hand-written driver scripts — the CLI drives the very same
`Simulation` / `EnvelopeSolver` / scan-pool engines the GUI uses, so a
batch run is **bit-identical** to the equivalent GUI run.

```
python -m linac_gen <subcommand> …
```

Every subcommand takes `--threads N|all`, the CPU threads for the
space-charge FFT, the field maps and the charge deposition (default
`$HELIX_THREADS`, else `$OMP_NUM_THREADS`, else every CPU; results are the
same for any number —
[CPU threads](15_threads.md)).

| Subcommand | Purpose | Page |
|---|---|---|
| `run` | one headless simulation (envelope / mp / matrix) | [CLI: run](07_cli_run.md) |
| `scan` | sweep one or more variables → CSV summary | [CLI: scan](08_cli_scan.md) |
| `batch` | a multi-run campaign from a JSON job file | [CLI: batch](09_cli_batch.md) |
| `study` | parameter study — per-run folders, resume, oat/zip/grid/random/lhs strategies | [CLI: study](12_cli_study.md) |
| `twiss` | matched Twiss — whole-lattice or FODO-cell input match | [CLI: twiss](10_cli_twiss.md) |
| `backtrack` | backward tracking — reconstruct an upstream distribution from a downstream state | [CLI: backtrack](11_cli_backtrack.md) |
| `mo` | multi-objective design — Pareto front over `ADJUST` knobs | [Multi-objective](../07_matching/08_multiobjective.md) |
| `failures` | element failure impact + recovery → CSV | [Failure studies](../10_gui/06c_failures_tab.md) |
| `match` | the matcher — delegates to `python -m linac_gen.matching` | [Matching CLI](../07_matching/04_cli.md) |
| `assist` | AI assistant chat (optional — local or cloud LLM; the rest of HELIX never needs it) | [Assistant](../14_assistant/01_assistant.md) |
| `export` | write the lattice in another code's format — MAD-X `SEQUENCE`, the exact inverse of the MAD-X importer | [Exporting to MAD-X](02_tracewin_dat.md#exporting-to-mad-x) |
| `orm` | orbit-response matrix — compare a measurement with the model, LOCO-style calibration of quads, trims and BPM gains, recalibrated-deck export | [CLI: orm](13_cli_orm.md) |
| `reliability` | Reliability Study mode — fault tolerance with compensation, imperfections with faults on error seeds, foil scenarios and availability as one resumable campaign with a report; job export/import; self-test | [CLI: reliability](14_cli_reliability.md) |
| `twini` | TraceWin project options file (`.ini`) — the converted beam, a decode report, or a `.lgproj` for the deck | [Importing TraceWin project settings](02_tracewin_dat.md#importing-tracewin-project-settings-ini) |
| `ring` | ring mode — `ring optics`: tunes with their integer part, chromaticity, momentum compaction, transition, periodic Twiss and dispersion (`--twiss-out`), with `--six-d` the synchrotron tune and RF bucket; `ring run`: turns of a bunch at fixed energy or through a ramp (`--ramp`), with space charge (`--space-charge`, `--intensity`), filled through a stripping foil (`--injection`) — statistics, snapshots, losses, NAFF tunes, checkpoints and `--restart` → `<stem>_ring.h5`; `ring ramp`: the reference particle through a ramp | [Ring optics](../17_ring/02_optics.md#from-the-command-line), [Ring runs](../17_ring/04_run.md#from-the-command-line), [The ramp](../17_ring/05_programs.md#from-the-command-line), [Space charge](../17_ring/06_space_charge.md#from-the-command-line), [Injection](../17_ring/07_injection.md#from-the-command-line) |

## The input model

Every subcommand takes an **input** that is either:

* a **lattice file** — `.dat` (TraceWin), `.madx` / `.seq` (MAD-X),
  `.lat` / `.flat` / `.mad8` (MAD8), `.lte` (Elegant), or — through the optional
  lattix translator — `.bmad` (Bmad), `.jl` / `.scibmad` (SciBmad) and
  `.pals.yaml` / `.pals.json` (PALS);
  the beam then starts from `BeamConfig` defaults — or, with
  `--tracewin-ini`, from beam 1 of the deck's TraceWin `.ini` options
  file ([Importing TraceWin project settings](02_tracewin_dat.md#importing-tracewin-project-settings-ini)); or
* a **`.lgproj` project** — beam and convergence settings are read from
  the file (it is the same project the GUI saves).

Command-line options then **override individual scalars** on top of
that — the "configure once, override per run" model.  The resolution
priority for any setting is:

```
   command-line option   >   project (.lgproj) value  |  --tracewin-ini beam   >   built-in default
```

`--tracewin-ini` is for a bare lattice only: a project's saved beam
always wins and the flag is refused with a `.lgproj`.  An energy,
frequency or species override on top of an `.ini` beam is warned
about — `emit_z`/`beta_z` were converted at the `.ini` values and are
not re-derived.

This is what makes parameter scans and campaigns possible: keep a
project file as the baseline, and vary only what changes from the shell.

## Three kinds of override

| Mechanism | Targets | Example |
|---|---|---|
| **Beam** | any `BeamConfig` field | `--current 5` · `--beam emit_nx=0.3` |
| **Element** | any element parameter | `--set QF.gradient=8.5` · `--set @12.angle=10` |
| **Convergence / PIC** | step density, grid, kernel, backend | `--nx 64` · `--step1 100` · `--sc green_kind=point` (the single-push drift option and the RFQ solver come from the project file's `drift_single_push` and `rfq_solver` keys) |

Every linac subcommand (all but `ring`) also takes `--one-matrix`: magnets and field maps push every particle
with the reference particle's matrix (and β, γ), and static magnetic maps in the small-angle form, as HELIX did
before each particle got its own momentum; it reproduces earlier results bit for bit and wins over a project's
`per_particle_momentum` key (see *Tracking modes → Each particle's own momentum*).  Scan workers inherit the choice;
in a batch each job runs with its own project's push.

An **element selector** is `NAME.attr` (the element whose `.name` is
`NAME`) or `@N.attr` (the N-th element, 1-based, over `lattice.elements`);
`@N.J.attr` is the J-th map, in card order, of a `SUPERPOSE_MAP` group that is
the N-th element.

## Output

`run` writes a results file per the `--format` flag; `scan` and `batch`
write a CSV summary.  All formats are the same writers the GUI uses —
see [Reading results](04_results.md).

## Exit codes

The process exit code lets shell scripts and CI branch on the outcome:

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | the run / scan / batch failed, or a `--fail-under-transmission` threshold was breached |
| `2` | bad arguments, or a missing input file |

## Worked examples

The folder [`examples/batch_mode/`](https://github.com/Abhishek-Pathak-90/HELIX/tree/master/examples/batch_mode) holds
one self-contained, runnable case per feature
(`01_run_envelope` … `09_batch`), each with a commented `run.sh`.  Run
any of them from the repository root:

```sh
sh examples/batch_mode/01_run_envelope/run.sh
```

## Cross-references

* [CLI: run](07_cli_run.md) · [CLI: scan](08_cli_scan.md) ·
  [CLI: batch](09_cli_batch.md) · [CLI: twiss](10_cli_twiss.md) — the
  per-subcommand reference.
* [Python API](01_python_api.md) — the same engines, called directly.
* [From the GUI](05_gui.md) — the interactive equivalent.

← [From the GUI](05_gui.md) ·
[Continue to CLI: run →](07_cli_run.md)
