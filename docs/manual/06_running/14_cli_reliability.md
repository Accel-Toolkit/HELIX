# CLI: reliability

`python -m linac_gen reliability` runs the Reliability Study mode headless: the
four legs of a reliability study — fault tolerance with compensation,
imperfections with faults on error seeds, foil scenarios and availability — as
one resumable, folder-backed campaign that ends in per-leg CSV files, a
`summary.json` with the verdicts against the study rule, PNG figures and one
self-contained HTML report.  The same engine drives the GUI window
(*Tools → Reliability Study…*) and the assistant tool `run_reliability`; the
chapter [Reliability studies](../16_reliability/01_overview.md) explains what
each leg computes.

```
python -m linac_gen reliability VERB [TARGET] [options]
```

| Verb | Target | What it does |
|---|---|---|
| `plan` | deck / `.lgproj` (or a campaign dir) | print the static plan — items per leg — for a preset; `--write-spec FILE` saves the filled spec; nothing runs |
| `run` | deck / `.lgproj`, campaign dir or job dir | create-if-needed, then execute every pending item; **resume-by-default** |
| `resume` | campaign dir or job dir | alias of `run` for an existing campaign |
| `summarize` / `report` | campaign dir | rebuild the CSVs, `summary.json`, figures and `report.html` from the per-item facts |
| `export` | campaign dir, `--to DIR` | write a job folder for another machine (`--legs`, `--bundle-fields`) |
| `import` | job dir, `--into CAMPAIGN` | bring a job folder's results back (`--allow-partial`) |
| `selftest` | — | the built-in self-test on the shipped demo deck (`--quick`, `--regression --before DIR`, `--json`) |

Options: `--preset quick|full|custom` (a new campaign), `--spec campaign.json`
(start from a saved spec), `--name`, `--circuits circuits.json` (default: the
one next to the deck), `--dir` (default `<input dir>/reliability/<name>/`),
`--legs faults,imperfections,foil,availability`, `--parallel N`, `--serial`,
`--force` (wipe `legs/`), `--retry-failed`, `-q`, `--tracewin-ini` (beam 1 of
the deck's TraceWin options file for a bare deck; a project refuses it), and
`--surrogates DIR[,DIR...]|auto`: surrogate weights for the campaign's envelope
runs, where the design lattice with them agrees with the native run (see
[A study and its surrogates](../13_surrogates/01_overview.md#a-study-and-its-surrogates));
in its multiparticle runs, the networks of
[groups of superposed field maps](../13_surrogates/06_groups.md#in-studies);
orbit corrections and compensations run native.  The
campaign records the choice in `surrogates.json` (and `summary.json`); a resume
with another choice stops with exit code 2, and `--force` starts over.

A job folder holds the input below `lattice/`: the deck or the project file,
a project's deck, and the TraceWin options file of a deck given by itself (as
the deck's `.ini`, whatever its name was).  `export --bundle-fields` adds the
files the lattice is read from: every field map (each map of a group of
superposed maps too) with its aperture and compensation tables, the vane file
of an `RFQ_GEOM` card, and the beam's distribution file where the project file
names it by a relative path.

The copies are the originals byte for byte, so each file lies at the same
place relative to the input as in your folders: next to the deck, or where a
relative `FIELD_MAP_PATH` points.  Where a name climbs above the input's
folder, the job keeps those folders: a deck `site/area/line/line.dat` with
`FIELD_MAP_PATH ../../Fields` becomes `lattice/area/line/line.dat` beside
`lattice/Fields/`.  A job made this way runs on a machine that has nothing
but the job folder (and the surrogates' folders, if the campaign uses them).

What cannot be taken along is a file that the input names by an absolute
path: the copied input looks for it at that one place.  That holds for a map
or a vane file in the deck, for a beam file, and for a project that names its
deck so (then the deck's own files too).  The export warns, and the job's
`README.txt` lists these files.  (Up to 1.28.1 the option copied no field
file, and a project's deck path that climbs two folders was written outside
the job folder.)

Exit codes: 0 success / self-test PASS, 1 execution failure / self-test FAIL,
2 bad input.

Like every subcommand, `reliability` takes `--threads N|all`, the CPU threads for the space-charge FFT, the field maps and the charge deposition; worker processes share them ([CPU threads](15_threads.md)).

## A first campaign

```
PYTHONPATH=.:gui python -m linac_gen reliability plan examples/reliability_demo/reliability_demo.lgproj
PYTHONPATH=.:gui python -m linac_gen reliability run  examples/reliability_demo/reliability_demo.lgproj --parallel 4
```

`plan` prints the items per leg (the quick preset on the demo deck: 2
baselines + 14 fault cases, 3 seed draws + 3 seed runs, 7 foil scenarios, 1
availability Monte Carlo) and notes that the compensation, MP-verification and
faults-on-seeds waves are planned from the fault ranking at run time.  `run`
creates `examples/reliability_demo/reliability/reliability_quick/` and
executes; run it again and completed items are skipped.  Open `report.html`
when it finishes.

## The campaign folder

```
<dir>/campaign.json   circuits.json   pins.json   lattice/<deck copy>
  plan/manifest.json  plan/manifest_comp.json  plan/manifest_mp.json  plan/manifest_fos.json
  legs/faults/runs/<id>/{results.h5,status.json}   legs/faults/compensation/<case>_<strategy>.json
  legs/faults/{faults.csv,compensation.csv,criticality_map.csv,unrecoverable.json}
  legs/imperfections/{draws/seed_NNNN.json, runs/…, seeds.csv, faults_on_seeds.csv, robustness.csv}
  legs/foil/{runs/…, foil.csv}
  legs/availability/{blocks.csv, fault_classes.json, availability.json, availability.csv, trip_histogram.csv, sensitivity.csv}
  figures/*.png   summary.json   report.html
```

`campaign.json` is the spec: its `lattice_sha256` pins the deck (for a
`.lgproj`, the deck it points to as well), `spec_sha256` the spec itself and
`circuits_sha256` the circuit map; `run` refuses a campaign whose deck, spec
or circuit map changed, and does not add multiparticle runs to finished ones that
took static magnetic field maps with [the other equation of
motion](../02_concepts/03_tracking_modes.md#large-angles-in-static-magnetic-maps)
(HELIX up to 1.26.2, or `--one-matrix`); it says which legs to force, before it deletes
or runs anything (with `--retry-failed` it can come after the failed scenarios have run
again, when their results call for new multiparticle runs).  `--force` wipes only the legs named by `--legs` (all
of them without it) and keeps `legs/availability/blocks.csv`; `--retry-failed`
re-plans the compensation, verification and faults-on-seeds waves when a fault
scenario is re-queued, since they were planned from the ranking.  Every scan-pool item's
`status.json` holds the worker row (`metrics`) and the per-run observables
(`extras`: exit clock, treaty-point energy and phase, loss power per section,
foil-plane spot and stripping populations); deltas, criticality and rankings
are derived when the summary is rebuilt, so `summarize` can be re-run at any
time.

## Presets

| | quick | full |
|---|---|---|
| forward model | envelope | envelope, then multiparticle verification of every critical case (+ the top 30 non-critical) and of every recovered compensation |
| scenario classes | S1 single cavity off, S2 single magnet off, S5 steerer off, S10 = S1 with the RF phases frozen | S1–S10 (adds detuned cavities, partial magnets, adjacent pairs, cryomodule / RF-station / magnet-circuit trips) |
| compensation | top 5 critical cases, k-out-of-n neighbours | top 20, plus spares and section re-match |
| error seeds | 5, faults on seeds 3 cases × 2 seeds | 200, faults on seeds 20 × 50 |
| availability | 200 trials | 2 000 trials |
| foil | envelope spot + the analytic stripping curve | tracked scenarios with snapshots at the foil |

`custom` keeps the quick shape and takes the classes you list.  `plan
--write-spec` writes the filled spec; edit it and start from it with `run --spec`.
Three spec details worth knowing: a threshold of `criticality.rule` set to
`null` switches that term off (the [two rule sets](../16_reliability/02_fault_tolerance.md#two-rule-sets-and-the-pip-ii-reconciliation));
`error_budget` may name a JSON file next to the spec instead of holding the
rows (inlined on load); and `correction.pairing` = `cards` (the deck's
`ADJUST_STEERER` cards) or `auto` (every steerer against every BPM — see
[Leg C](../16_reliability/04_imperfections.md#draws-as-overrides)).

## Job export and import

The full preset on a real linac is hundreds of core-hours: `export` writes a
self-contained job folder (spec, manifests, pins, circuits, error draws, the
items of the exported legs already completed so the remote resumes rather than
re-runs, a copy of the deck at the same relative depth, optionally the field
maps) with a `README.txt` holding the exact command.  On the compute machine
the job folder IS a campaign — `reliability run <job> --parallel N` runs the
job's own legs unless `--legs` says otherwise — and `import <job> --into
<campaign>` checks the deck and spec hashes and every item's `status.json`,
`results.h5` and provenance before copying anything (a refused import copies
nothing): everything the job's own plan lists for its legs is brought back,
including the compensation, verification and faults-on-seeds waves it planned
while running; an item the campaign already completed is never overwritten,
and a job with missing items is refused unless `--allow-partial`.  The
[Reliability Study window](../10_gui/10_reliability_dialog.md) has the same
two steps as **Export job…** and **Import results…**.

## Self-test

`python -m linac_gen reliability selftest` runs every leg on the shipped demo
deck (`examples/reliability_demo/`) and compares against `truth.json`, whose
answers come from the generator's own kinematics; `--regression --before DIR`
additionally re-runs the public control cases of `scripts/physics_fix_report.py`
and compares them bit for bit with a snapshot of the reference tree.  See
[Verifying an installation](../16_reliability/07_selftest.md).
