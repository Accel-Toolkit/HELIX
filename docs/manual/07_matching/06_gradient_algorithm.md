# Gradient algorithm

The `gradient` matcher is a local Levenberg–Marquardt solve driven by
an **exact** Jacobian from differentiable tracking, instead of the
finite-difference Jacobian `least_squares` uses.

## TL;DR

```python
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.core.config import BeamConfig
from linac_gen.matching import match

lattice, _ = parse_tracewin("examples/matching_demo.dat")
beam_cfg = BeamConfig(n_particles=1000)

# No space charge (matrix tracking residual):
r = match(lattice, beam_cfg, algorithm="gradient", max_iter=80)
```

```{.python .skip}
# With non-linear PIC space charge (differentiable PIC residual) —
# long-running; needs torch and a beam current > 0:
r = match(lattice, beam_cfg, algorithm="gradient",
          space_charge=True, max_iter=80)
```

In the GUI: **Matching tab → Algorithm = `gradient`** (and tick
**Space charge** to match through the differentiable PIC).

## How it differs from `least_squares`

Both algorithms feed `scipy.optimize.least_squares` (TRF method), so
they solve the *same* optimisation problem with the same trust-region
step rules.  The only difference is the Jacobian:

| algorithm | Jacobian | exactness | typical iter count |
|---|---|---|---|
| `least_squares` | scipy `2-point` finite differences (N+1 forwards per Jacobian) | approximate | reference |
| `gradient` | `torch.autograd.functional.jacobian` on a differentiable residual | exact | ≈ half |

On a single-knob test the two land on identical solutions; the
exact Jacobian just gets there in fewer iterations (12 → 6 in our
benchmark).

## Scope

`gradient` works on:

* **Variables** — ADJUST cards on Quadrupole `gradient`, Solenoid
  `field`, or Dipole `angle`.  The angle is varied at the bend's radius,
  as in the other algorithms, so its arc follows it; until 2026-11 the
  gradient path varied the field of a magnet of fixed length instead and
  did not land where `least_squares` does.
* **Constraints** — `SET_TWISS` / `SET_SIZE`.  `SET_SIZE_MAX/MIN`
  and `SET_BEAM_PHASE_ADV` are not supported and the matcher
  raises — use `least_squares` for those.  Centroid constraints
  (`SET_POSITION`, `DIAG_POSITION` targets) are also refused: the
  torch mirror propagates the envelope only, with no first moment
  (no steerer kicks, no misalignment feed-down) — use
  `least_squares`, `bo`, `cmaes` or `sequential_scan`.
* **Elements** — drift, quadrupole, solenoid, dipole, edge (the
  five linear element types).  RF gaps / field maps are
  unsupported and fail loud — also use `least_squares` there.
* **Control cards** — passive `SET_*` / `ADJUST_*` markers pass
  through.  The cards that set the reference, `FREQ` and the HELIX
  energy card (`; HELIX_SET_ENERGY`), are followed as in the other linac
  modes: the torch mirror moves its clock and energy at the card, with and
  without space charge.  The matching criteria `SET_BEAM_ENERGY` and
  `SET_BEAM_E0_P0` are refused — use `least_squares`.  Longitudinal
  `SET_TWISS` flags (`kaz`/`kbz`) are also refused: no tracking mode
  records longitudinal Twiss, so the residual would be a
  zero-gradient constant.

Outside the supported scope the matcher raises a `ValueError`
naming the offending variable / constraint / element.

## With vs without space charge

* **Without SC** — the residual is the end-of-lattice σ matrix from
  `compute_transfer_matrix_torch` (differentiable matrix tracking).
  Cheap; the matrix tracking is essentially free.
* **With SC** — `build_torch_residual_sc` tracks a macro-particle
  bunch through the differentiable PIC step tracker
  (`track_beam_torch_stepwise`) and forms residuals from
  `cov(tracked)`.  The bunch is pushed as the multiparticle tracker
  pushes it — each particle with its own momentum, or every particle
  with the reference's matrix under `--one-matrix`
  ([tracking modes](../02_concepts/03_tracking_modes.md#each-particles-own-momentum))
  — with the space-charge kicks in the same places, so a matched
  setting meets its targets when the same bunch is tracked with the
  same mesh.  The push is taken when the match starts and kept to its
  end.  This is the only way to match *through* non-
  linear PIC space charge in HELIX — the classic
  `least_squares` + space-charge path uses the *envelope* SC model,
  which is a fundamentally different (linear-ish, analytic)
  physics approximation.  The solve honours `mp_sc_config` (grid,
  extent, kernel) and `mp_n_particles` when you pass them (2026-07:
  they used to be silently ignored here); the defaults are a
  CPU-friendly 32³ grid, ±4σ extent, 1500 particles, and from release
  1.28.0 the Green's function built from one octant and mirrored
  (`green_build="symmetric"`: the same kernel to rounding, see
  [Differentiable PIC](../05_space_charge/06_differentiable.md#the-greens-function-exact-or-mirrored));
  settings you pass keep the build they name (the window passes the
  Numerics tab's, the command line's `--mp-grid` and `--mp-extent`
  keep the mirrored one), and the result says which build ran
  (`MatchResult.sc_green_build`).  A configuration that keeps one field
  solve for several kicks (`reuse_every` above 1) is matched with a
  solve at every kick, with a warning, like a fixed grid.  Kicks the step
  tracker does not have are refused, with the element's name, and
  not left out of the model: a misaligned element, space-charge
  compensation (`SPACE_CHARGE_COMP`), a quadrupole with higher
  multipoles (G3..G6 of its `QUAD` card), a thin multipole and a
  steerer with a kick, a matrix element with an offset, and a
  `HELIX_SC_GRID` card unless the space-charge configuration ignores
  it (`grid_card="ignore"`, or `"auto"` on an adaptive grid);
  `least_squares` with the multiparticle cost (`cost_solver="mp"`)
  uses the tracker itself.  The model has its limits, which are not
  refused: the bunch is the matcher's own (a Gaussian sample of the
  input beam matrix about the axis, whatever the distribution type
  and the centroid offsets of the beam configuration), there are no
  apertures and no losses, and the space-charge kick re-fits its
  grid to the beam at every kick: a fixed grid (the match then
  gives an `AdaptiveOnlyBackendWarning`), the reuse of a solve over
  several kicks, bunch-train images and CSR are not in it.
  Continuous
  (DC) beams are refused — the torch model has no DC SC branch.

## Performance

Per-Jacobian cost vs number of knobs `N` (no SC, matrix tracking):

| N | finite diff | autograd | speedup |
|---|---|---|---|
| 1  | 0.4 ms  | 1.0 ms | 0.4× — FD wins (autograd overhead) |
| 4  | 2.7 ms  | 3.3 ms | 0.8× |
| 8  | 10 ms   | 7 ms   | **1.4×** |
| 16 | 37 ms   | 13 ms  | **2.8×** |

Crossover ~5 knobs without space charge.  With space charge it lies
higher (the table below).  From 1.26.2 the space-charge Jacobian builds
its Green function once per cell vertex also under a gradient.  On
small test lines (16³ to 32³ grid, 1500 particles, runs made one after
the other on the same machine) a one-knob match of three iterations
and a two-knob residual with its Jacobian took between a fifth and two
fifths of the time, the larger grid gaining more, and the match at 32³
a quarter to a third of the peak resident memory; the matched values
are the same.

From release 1.28.0 the matcher's own settings build the Green function
from one octant and mirror it
([Differentiable PIC](../05_space_charge/06_differentiable.md#the-greens-function-exact-or-mirrored)):
the same kernel to rounding, so the same model.  On a line of N
quadrupoles with every gradient adjustable (1,500 particles, 32³ grid,
four exit conditions; one call each, started from an empty solver
cache; 14-core Mac, 2026-12-31):

| N | build | residual | reverse-mode Jacobian | finite-difference Jacobian |
|---|---|---|---|---|
| 2 | exact | 0.13 s | 1.17 s | 0.26 s |
| 2 | symmetric | 0.07 s | 0.52 s | 0.14 s |
| 6 | exact | 0.33 s | 3.48 s | 2.01 s |
| 6 | symmetric | 0.20 s | 1.56 s | 1.15 s |
| 16 | exact | 0.90 s | 9.48 s | 13.20 s |
| 16 | symmetric | 0.51 s | 4.25 s | 8.12 s |

The reverse-mode Jacobian gains more than the finite-difference one,
because the Green function is a larger part of a recorded kick: at six
gradients finite differences are still the cheaper Jacobian, at sixteen
the reverse-mode one costs half.

Internally the engine calls
`torch.autograd.functional.jacobian(..., vectorize=True)` and
`build_torch_residual_sc` enables gradient checkpointing in the
step tracker — without those the autograd path memory-thrashes on
lattices with ≳ 4 SC-coupled knobs.

## Implementation

* `linac_gen.matching.engine.match` — the `gradient` branch builds
  a torch residual and calls `scipy.least_squares` with the
  autograd Jacobian.
* `linac_gen.matching.torch_objective.build_torch_residual`
  — no-SC residual (matrix tracking).
* `linac_gen.matching.torch_objective.build_torch_residual_sc`
  — SC residual (differentiable PIC step tracker, checkpointed).
* `linac_gen.matching.torch_objective.check_gradient_supported`
  — the scope check that raises a clear error before the solve
  starts.

## Cross-references

* [Overview](01_overview.md)
* [SET / ADJUST cards](02_set_adjust.md)
* [Python API](03_python_api.md)
* [Differentiable PIC](../05_space_charge/06_differentiable.md)
* GUI: [Matching tab](../10_gui/05_matching_tab.md)

← [Recipes](05_recipes.md) ·
[Continue to Emittance minimisation →](07_emittance_min.md)
