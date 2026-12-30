# CLI: `scan`

A native parameter scan — sweep one or more variables and collect a CSV
summary, one row per point.  Scans reuse HELIX's process-pool engine,
so they parallelise across cores.

```
python -m linac_gen scan <input> --vary VAR=SPEC [options]
```

## The `--vary` option

`--vary` is **required** and **repeatable**.  Each `--vary VAR=SPEC`
declares one swept variable; repeating it forms the **Cartesian
product** of the value sets.

`SPEC` is one of:

| Form | Meaning | Example |
|---|---|---|
| `start:stop:step` | inclusive range | `current=0:8:2` → 0, 2, 4, 6, 8 |
| `v1,v2,v3` | explicit value list | `nx=32,48,64` |

`VAR` may be:

| Kind of `VAR` | Example | What it sweeps |
|---|---|---|
| a beam field | `current`, `energy`, `emit_nx` | a `BeamConfig` scalar |
| a grid / step parameter | `nx`, `grid_extent`, `step1`, `step2`, `drift_single_push` (0 or 1), `rfq_td_steps` | a PIC / integration setting (`rfq_td_steps`: time steps per RF period of the time-domain RFQ solver) |
| an element parameter | `QF.gradient`, `@12.angle`, `@3.1.kb` | one element's parameter (`@3.1.kb`: `kb` of the first map of the superposed group that is element 3) |

## Options

| Option | Argument | Default | Meaning |
|---|---|---|---|
| `--threads` | N \| `all` | `$HELIX_THREADS`, else `$OMP_NUM_THREADS`, else all | CPU threads for the space-charge FFT, field maps and charge deposition; results are identical for any number ([CPU threads](15_threads.md)) |
| `--vary` | `VAR=SPEC` | (required) | a swept variable — repeatable |
| `--out` | `FILE` | `scan.csv` | CSV summary path |
| `--mode` | `envelope` \| `mp` | `envelope` | solver mode for every point |
| `--parallel` | int | `1` | worker processes; `>1` runs the points in a process pool |
| `--seed` | int | `42` | RNG seed |
| `--env-solver` | `matrix` \| `sacherer` | `matrix` | envelope solver kind |
| `--surrogates` | `DIR[,DIR...]` \| `auto` | off | use surrogates where the design lattice (the scan's fixed settings) with them agrees with the run through the field maps: in `envelope` mode the weights of [single field maps](../13_surrogates/01_overview.md), in `mp` mode the networks of [groups of superposed field maps](../13_surrogates/06_groups.md); where they are used, the CSV has the column `surrogate_calls`, the network answers of each row |

### Fixed overrides

Every `run`-style override is also accepted by `scan` and is held
**fixed** for every point.  A variable that is *swept* by `--vary`
takes precedence over its fixed value at that point.

| Option | Argument | Meaning |
|---|---|---|
| `--tracewin-ini [INI]` | flag or path | bare lattice only: every point starts from beam 1 of the deck's TraceWin `.ini` (`<deck>.ini`, or `INI`); the fixed and swept overrides apply on top (energy/frequency/species overrides are warned about — `emit_z`/`beta_z` are not re-derived); refused with a `.lgproj` |
| `--energy` | MeV | reference kinetic energy |
| `--current` | mA | beam peak current |
| `--freq` | MHz | RF frequency |
| `--n-particles` | int | macroparticle count (`mp` mode only) |
| `--species` | `proton` \| `H-` \| `deuteron` | particle species |
| `--beam` | `NAME=VALUE` | repeatable; any `BeamConfig` scalar (e.g. `--beam duty_cycle=100`) |
| `--set` | `ELEM.attr=VALUE` | repeatable; one element parameter (selector `NAME.attr` or `@N.attr`) |
| `--nx` | int | PIC grid points per axis (`nx=ny=nz`) |
| `--grid-extent` | float | PIC grid extent in σ |
| `--step1` | float | integration steps / m |
| `--step2` | float | space-charge kicks / m |
| `--drift-single-push` | `on` \| `off` | single push of field-free drifts, as in [`run`](07_cli_run.md) (applies to every point) |
| `--rfq-solver` | `auto` \| `cells` \| `time_domain` | RFQ model for every `mp` point, as in [`run`](07_cli_run.md) |
| `--rfq-td-steps` | int ≥ 8 | time-domain RFQ: leapfrog steps per RF period (every point) |
| `--rfq-stats` | `accelerated` \| `all` | time-domain RFQ: whom the statistics describe (every point), as in [`run`](07_cli_run.md) |
| `--backend` | `auto` \| `cpu` \| `gpu` | compute backend (forced to `cpu` when `--parallel > 1`) |
| `--kernel` | `cic` \| `tsc` | PIC deposit kernel (every point) |
| `--sc-method` | name \| `list` | a named [space-charge method](../05_space_charge/08_methods.md) for every point, as in [`run`](07_cli_run.md) |
| `--sc` | `NAME=VALUE` | repeatable; any `SpaceChargeConfig` field — e.g. `--sc reuse_every=2` |
| `-q`, `--quiet` | flag | suppress per-point progress |

## The CSV summary

One row per scan point.  Columns are the swept variable(s) followed by
the end-of-lattice metrics:

```
sigma_x, sigma_y, sigma_phi, sigma_w, emit_x, emit_y, emit_z,
transmission, ref_w_kin, x_max, y_max, elapsed
```

Cells that a mode does not produce are left blank (e.g. the envelope
solver records no `transmission`).

## Parallelism

`--parallel N` (N > 1) runs the points across `N` worker processes.
Each point is an independent simulation, so the speed-up is near-linear
in cores.  When parallel workers are requested and any point would use
a GPU backend, all points fall back to CPU — one GPU cannot be shared
across processes.  Results are always returned in input order.

## Examples

```sh
# Sweep beam current 0→8 mA, envelope mode
python -m linac_gen scan cell.lgproj --vary current=0:8:2 \
    --out scan_current.csv

# Sweep a quadrupole gradient over an explicit list
python -m linac_gen scan cell.dat --vary QF.gradient=4,5,6,7,8 \
    --energy 800 --species H- --out scan_grad.csv

# 2-D scan (current × gradient = 9 points), 4 workers
python -m linac_gen scan cell.lgproj \
    --vary current=0:4:2 --vary @12.gradient=4:8:2 \
    --parallel 4 --out scan_2d.csv

# Multi-particle convergence scan over the PIC grid size
python -m linac_gen scan cell.lgproj --vary nx=24:64:8 \
    --mode mp --out scan_nx.csv
```

Runnable versions are in
[`examples/batch_mode/06_scan_beam`](https://github.com/Abhishek-Pathak-90/HELIX/tree/master/examples/batch_mode/06_scan_beam),
[`07_scan_element`](https://github.com/Abhishek-Pathak-90/HELIX/tree/master/examples/batch_mode/07_scan_element) and
[`08_scan_2d_parallel`](https://github.com/Abhishek-Pathak-90/HELIX/tree/master/examples/batch_mode/08_scan_2d_parallel).

## Cross-references

* [Batch-mode overview](06_batch_cli.md) — the input / override model.
* [CLI: run](07_cli_run.md) — a single run with the same overrides.
* [CLI: batch](09_cli_batch.md) — heterogeneous multi-run campaigns.

← [CLI: run](07_cli_run.md) ·
[Continue to CLI: batch →](09_cli_batch.md)
