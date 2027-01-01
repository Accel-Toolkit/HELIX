# Tracking modes

HELIX offers three complementary simulation modes.  Picking the right
one is the single biggest decision for any HELIX run — wrong choice
either wastes hours or gives misleading results.

## TL;DR — when to use which

| Goal | Mode | Speed | Output fidelity |
|---|---|---|---|
| Match Twiss / scan parameters | **Envelope** | fast | RMS only |
| Predict transmission, halo, loss | **Multi-particle + SC** | slow | full |
| Pre-RFQ continuous (DC) beam | **Sacherer ODE** or **MP+2D-DC** | medium | RMS or full |
| Linear-optics sanity check | **Envelope no-SC** | fastest | RMS only, ignores SC |
| Tolerance / error ensemble | **Envelope** (cheap) or **MP** (slow but accurate) | varies | RMS / full |

If unsure, run **envelope first** to verify Twiss / focusing strengths,
then **MP+SC** for the production result.

## The three modes

### 1. Envelope (RMS) tracking

`linac_gen.tracking.envelope.EnvelopeSolver` propagates the 6×6
σ-matrix element-by-element.  Space charge is a thin defocusing
lens built from the Lapostolle / Wangler uniform-triaxial-ellipsoid
model with rms-equivalent semi-axes (√5 σ_x, √5 σ_y, √5 γ σ_z) and
Maxwell depolarisation factors (Carlson R_D elliptic integral).

It also propagates the **beam centroid** (first moment) alongside Σ —
seeded from the beam's centroid offsets and driven by steerer kicks,
`dx`/`dy`/`tilt` misalignment feed-down, dispersion and freq-jump
rescales — so envelope results expose the same `centroid` arrays the
MP recorder does (orbit plots, diagnostic matching, orbit correction
all work in envelope mode).  Linear space charge does not move the
centroid (the beam's own field is centred on it — TraceWin's
approximation too), and particle loss is still invisible: transmission
observables remain MP-only.

**Pros**:

* 20–100× faster than multi-particle.
* Deterministic — no shot noise.
* Smooth gradients for matching / optimisation.

**Cons**:

* No halo, no loss, no non-Gaussian information.
* Linear in σ — wrong for strong nonlinear regimes (mismatched
  transport, large dispersion-energy coupling).

```python
from linac_gen.tracking.envelope import EnvelopeSolver
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.drift import Drift
from linac_gen.elements.quadrupole import Quadrupole

# A small FODO to track through:
lattice = Lattice()
for c in range(2):
    lattice.add(Quadrupole(name=f"QF_{c}", length=100.0, gradient=+10.0))
    lattice.add(Drift(name=f"D1_{c}", length=200.0))
    lattice.add(Quadrupole(name=f"QD_{c}", length=100.0, gradient=-10.0))
    lattice.add(Drift(name=f"D2_{c}", length=200.0))

ref = ReferenceParticle(species=PROTON, w_kin=2.5, frequency=162.5)
initial = dict(
    emit_x=0.21 / ref.bg, alpha_x=1.23, beta_x=0.32,
    emit_y=0.21 / ref.bg, alpha_y=-0.1, beta_y=0.11,
    emit_z=0.06,           alpha_z=0.0,  beta_z=819.0,
)
solver = EnvelopeSolver(lattice, ref, initial, current=5.0)
results = solver.run()
print(results.sigma_x[-1])
```

See full reference: [Python API → EnvelopeSolver](../06_running/01_python_api.md#envelopesolver-direct-envelope-path).

### 2. Multi-particle (MP) tracking

`linac_gen.tracking.tracker.Tracker` propagates a macroparticle
ensemble.  Each element exposes a `track(beam)` method; thin elements
apply momentum kicks, thick elements integrate via 6×6 transfer
matrices or a substepped field push (for field maps).  A field-free
drift is pushed once unless space-charge kicks, sub-step diagnostics
or the bunch-train phase fold need its sub-steps
(`StepConfig.drift_single_push`, default on; losses inside such a
drift are located exactly on the particle's straight line).

Without space charge, MP tracking is exact for its element class
(magnets: each particle with its own momentum, see below; 1-D/2-D field
maps: first-order midpoint kick-drift; 3-D field maps: KD or DKD,
selectable — only DKD is symplectic).

#### Each particle's own momentum

By default the multiparticle push gives every particle its own momentum,
as TraceWin's PARTRAN does:

| Element | Per-particle push |
|---|---|
| Quadrupole | thick lens with k·p_ref/p; the phase from the particle's own time of flight and its path (second order in the slopes) |
| Dipole body (field index 0) | each particle on its own circle, radius ρ·(p/p_ref)/(1+field error), between the radial faces; the phase from its own path and speed |
| Solenoid | the hard-edge matrix with the particle's own k; the phase from its own speed along the axis (TraceWin leaves out the helix's longer path) |
| Corrector, multipole kicks | the kick × p_ref/p (electric correctors: × β_ref p_ref / (β p)) |
| Drift | the phase from the particle's own time of flight along its straight path, L·√(1+x′²+y′²)/β |
| Field maps (1-D, superposed, 3-D) | the particle's own β, γ in the damping (at the start of each step) and the transverse kick; its own time of flight for the phase; in static magnetic maps the exact equation of motion ([below](#large-angles-in-static-magnetic-maps)) |

A particle at the reference energy on the axis gets the push of the
reference.  Edges (EDGE) stay linear, as in TraceWin; a combined-function
dipole (field index ≠ 0) keeps one matrix and says so once.  Checked
particle by particle against TraceWin's own particles through one element of
each kind (quadrupole, dipole, solenoid, corrector, drift: below 0.001 µm,
0.001 µrad and 3·10⁻⁴ deg).

The other choice, **one matrix** — the reference's matrix, and β, γ, for
every particle, and the small-angle form of the equation of motion, as
HELIX did before — reproduces earlier results bit for
bit: `--one-matrix` on the command line (every linac subcommand, `match`
included), `per_particle_momentum: false` in a project's convergence
settings, the *Multiparticle push* box of the Convergence tab, or
`LINAC_GEN_PER_PARTICLE_MOMENTUM=0` in the environment.  `--one-matrix`
wins over the project; a project without the key gets the setting HELIX
started with.  In a batch or a scan each job runs with its own project's
push.  The box is locked while a run is going.

Analytic transfer matrices (quadrupoles, dipoles, solenoids, drifts), the
differentiable ones among them, do not depend on the setting.  The
differentiable step tracker, with which a gradient match tracks its bunch
through space charge, follows the setting as the multiparticle tracker does:
with it on, it lands on the tracker's particles to rounding on a line without
losses ([gradient algorithm](../07_matching/06_gradient_algorithm.md)).
A field map's matrix is built from pushed probe particles, so envelope runs,
matching and ORM/LOCO follow the setting there: the matrices move by at most
10⁻⁷ of their entries in the test maps.  The envelope's centroid also takes
the per-particle corrector and multipole kicks.  Surrogate weights of an
accelerating 1-D or superposed map record the push they were trained with;
weights trained before the setting existed count as one-matrix weights.

A DC beam's phases now move with each particle's time of flight upstream of
the buncher (a sloped particle arrives later), and nothing folds them back;
TraceWin's DC beams reach an RFQ with phases well beyond ±180° the same way.
A particle that arrives after +180° is captured one RF period over; fold the
phases (periodic phase) to see the bunch itself.

In a field map the damping of the slopes, p_in/p_out of each particle, is
taken with the particle's β, γ at the start of each step: the step error is
then ε²/(2γ²) with ε = dW/(β²γm), 10⁻⁶ of the slope for electrons gaining
3 MeV over 150 mm at 0.25 mm steps.  Through a travelling-wave electron
structure HELIX equals an independent Lorentz-force integrator to 0.06 µm
per particle, and TraceWin at a converged step to 0.21 µm, with the same
normalised emittance.

The difference grows with the momentum spread, the β function at the
magnets and their strength (for a quadrupole, as K1L·β·dp/p squared): in a
low-energy proton line with dp/p of a few 10⁻³ it is below 0.25 % of an
emittance per quadrupole, in a compressed electron beam with 2 % dp/p and β of 300 m it is tens of percent.

##### Large angles in static magnetic maps

A particle in a magnetic field follows

$$
\begin{aligned}
x'' &= \frac{q}{p}\,w\,\big[\,y'B_z - (1+x'^2)B_y + x'y'B_x\,\big] \\
y'' &= \frac{q}{p}\,w\,\big[-x'B_z + (1+y'^2)B_x - x'y'B_y\,\big],
\qquad w=\sqrt{1+x'^2+y'^2}
\end{aligned}
$$

The per-particle push takes this equation in static magnetic maps
(solenoids, correctors, quadrupoles and dipoles as maps); up to version
1.26.2 HELIX left out the squares of the slopes there (w = 1), as the
one-matrix push still does.  They matter where a slow beam spirals in a
solenoid: at 30 keV, with 70 mrad rms and up to 144 mrad inside the
solenoid, the beam size behind it was up to 1.5 % too large without space
charge, and up to 12 % at the end of a three-solenoid line with it.  With
the 12 mrad of a 2 MeV beam the change is below 0.1 %.  A particle that
the field turns back (a magnetic mirror) has no slope any more: it is
recorded as lost where it turns, and in backward tracking a particle that
cannot have come through the map is recorded the same way, with a warning.

An electric field in the same map, static or RF, acts by the whole
Lorentz force as well.  Its longitudinal part changes p_z and leaves p_x
and p_y as they are; its transverse part changes p_x and p_y, leaves p_z,
and does work on the particle.  A map that gives E_z on the axis only
(geometry 1) then also gets the part of E_z off the axis that belongs to
its radial field ([Field map](../03_elements/07_fieldmap.md)), so that an
electrostatic lens gives the energy back.  A particle that the longitudinal
field stops is lost there.  Maps without a static magnetic field (cavities, an
electrostatic element on its own) keep the small-angle push of every
version so far: the damping p_in/p_out acts on x′ and y′ as a whole, and
the work of the transverse field is left out.

No setting gives back the push of 1.26.0 to 1.26.2 in these maps (each
particle's own momentum, small angles).  A results file says which
equation it was made with (`provenance`, attribute `static_map_slopes`:
`exact` or `small-angle`; none in files of 1.26.2 and older), and a
multiparticle study or campaign does not mix the two.

**Pros**:

* Captures halo, loss, non-Gaussian behaviour.
* Produces full Σ-matrix and per-particle phase space at any s.
* Required for transmission, aperture loss, error studies.

**Cons**:

* Slower (typical: 100s for a 256m lattice with 5000 particles).
* Statistical noise floor ≈ 1/√N on σ.

### 3. Multi-particle + space charge (PIC)

Same `Tracker` but with a `SpaceChargeConfig` that activates the
`PicSolver`.  At every integration step, the PIC cycle:

1. Boost particles to the beam rest frame on z (γ on z only).
2. Deposit charge on a 3-D Cartesian grid (CIC or TSC kernel).
3. Solve Poisson via doubled-grid Hockney FFT (open BCs).
4. Gather E-field back to particles.
5. Apply transverse + longitudinal kicks directly to the lab-frame
   x′/y′/ΔW (the boost back is folded into the β²γ² kick factor;
   the reference particle is never modified).

```python
from linac_gen.core.config import BeamConfig, SpaceChargeConfig
from linac_gen.core.simulation import Simulation
from linac_gen.distributions.factory import create_beam

beam = create_beam(BeamConfig(current=5.0, n_particles=2000), seed=42)

sc = SpaceChargeConfig(
    nx=64, ny=64, nz=64,        # grid resolution
    grid_extent=5.0,            # ±5σ box
    kernel="tsc",               # quadratic 27-cell deposition
    green_kind="igf",           # Integrated Green Function
    use_gpu="auto",             # "cpu" / "gpu" / "auto"
)
sim = Simulation(lattice, beam, space_charge=sc)
results = sim.run()
```

For details on PIC kernels and convergence guidance see
[Space charge → PIC solver](../05_space_charge/02_pic_solver.md) and
[Convergence guide](../05_space_charge/05_convergence.md).

## DC (continuous-beam) modes

Pre-RFQ LEBTs operate on a *continuous* beam — there's no bunching
yet, so the longitudinal coordinate is undefined.  HELIX has two
DC-aware paths:

### Sacherer ODE solver

`linac_gen.tracking.sacherer` solves the continuous-beam envelope
equation:

$$
\sigma_x'' + \kappa_x(s)\,\sigma_x - \frac{\varepsilon_x^2}{\sigma_x^3}
- \frac{2K}{\sigma_x + \sigma_y} = 0
$$

with generalised perveance K = qI / (2π ε₀ m c³ (βγ)³) and a focusing
function κ(s) read off element-by-element.  Scope: drifts, hard-edge
quadrupoles and solenoids, and solenoid field maps (1-D, 2-D
cylindrical or 3-D, alone or in a `SUPERPOSE_MAP` cluster); a map is
read at the amplitude every other mode uses (kb, scale, the file's
normalisation, a `voltage_rel` error or failure).  A steering-corrector
map (a 3-D dipole field on the axis), standing alone or in a cluster,
is left out, as a `STEERER` card is (a B_z it holds on the axis focuses
as a solenoid's), while the correctors of the map or
of the cluster together bend the beam by at most 20 mrad and their
gradient, as the beam sees it in a solenoid's rotation, focuses it by
at most 1/f = 0.0088 /m: the LEBT example's first two corrector pairs up
to 2.4 to 2.5 mrad.
A map it has no model of (a G(z) gradient, a 3-D quadrupole map
centred on its grid, a 3-D map whose grid point nearest the axis reads
a solenoid's field the axis does not hold, or the other way round, a
multipole map, correctors that bend or focus the beam by more, a static
electric map) is refused with a pointer to `env_solver='matrix'`.  RF
cavities count as drifts; acceleration is out of scope.  See
[DC mode](../05_space_charge/04_dc_mode.md#dc-aware-envelope-solver).

### 2-D analytic DC kick (in MP mode)

`linac_gen.pic.pic_solver.kick_continuous_2d` applies the closed-form
transverse kick for a uniform-density elliptical-cylinder beam.
Activated automatically when the beam is continuous (`Beam.continuous
== True`).  Faster than 3-D PIC, matches TraceWin's continuous-beam
formula.

For full DC-mode coverage see
[DC mode](../05_space_charge/04_dc_mode.md) and
[LEBT DC worked example](../11_examples/03_lebt_dc.md).

## Decision matrix

| Question | Envelope | MP no-SC | MP + 3D PIC | Sacherer ODE | MP + 2D DC |
|---|:---:|:---:|:---:|:---:|:---:|
| Bunched (post-RFQ) beam? | Yes | Yes | Yes | No | No |
| Continuous (pre-RFQ) beam? | Yes (ε_z=0) | No | No | Yes | Yes |
| Need halo / loss? | No | Yes | Yes | No | Yes |
| Need transmission? | No | Yes (aperture) | Yes | No | Yes |
| SC effects matter? | rough | No | Yes | Yes | Yes |
| Need fast iteration? | Yes | Partly | No | Yes | Partly |
| Used in matcher? | Yes (default) | No | occasional | No | No |

## Performance reference

A 256-m PIP-II lattice (mebt+hwr+ssr1+ssr2+lb650+hb650, 1763 steps),
5 mA H⁻ beam, 5000 macroparticles, 48³ grid, TSC kernel, on a
modern laptop:

| Mode | Wall time |
|---|---|
| Envelope, no-SC | ~5 s |
| Envelope, SC | ~10 s |
| MP, no-SC | ~6 min |
| MP + 3D PIC SC | ~9 min |

The envelope solver is the right tool for matching and parameter
sweeps; multi-particle is the right tool for the production answer.

## Backward tracking

All three modes above walk the beam downstream.  HELIX can also walk a
distribution **backwards** — from the exit of any element range to its
entrance — with `backtrack_distribution` (multi-particle) and
`backtrack_envelope` (RMS σ-matrix).  Two workflows:

* **Reconstruction** — a measured (or exported) distribution at a
  downstream point, e.g. a `.dst` at a diagnostic station, walked
  upstream to recover the distribution that entered the line;
* **Design targeting** — a *desired* exit distribution backtracked to
  find the required input, then validated by a forward re-run
  (the classic backward → forward closure loop).

### How it works

Each forward operation Φ is undone by applying its exact algebraic
inverse Φ⁻¹ in reverse element / sub-step order (a drift the forward
tracker pushed once is undone with one inverse map — the backtracker
evaluates the same `drift_single_push` rule) — no coordinate flips,
no field-sign games, and every mid-walk diagnostic (σ, ε, Twiss) stays
directly physical.  Matrix inverses use a true `inv(M)` (HELIX matrices
in mm/mrad/deg/MeV are *not* symplectic — RF adiabatic damping sits on
the diagonal — so the cheap symplectic inverse would be wrong at every
accelerating element).

The reference particle is never advanced in reverse.  Instead the
design reference is **replayed forward once** over the range, recording
energy / phase / frequency / SC-compensation at every element boundary
(the *replay table*); the backward walk restores the reference from the
table at each boundary.  `SET_SYNC_PHASE` cavities calibrate during the
replay with normal forward semantics and the calibration is reused.

Space-charge kicks depend only on particle positions, which the inverse
of each Strang half-map recovers — so the backward bundle
`inv(M₂) → SC subtracted → inv(M₁)` undoes the forward
`M₁ → SC added → M₂` kick-for-kick, with the same kernels, each kick
at the reference energy of its own place.  Where the way back has what
the forward run had (no losses, its mesh, a field solve at every kick,
and a beam with the run's bunch rate and neighbouring bunches) this is
exact for every particle, over a long line with acceleration as over a
short one: the way back closes to round-off (see the space-charge row
below, and [what is not exact](../12_validation/03_known_limitations.md#the-way-back-backtrack-what-is-not-exact) for the cases where it does
not).  Up to 1.28.1 the kicks
inside an accelerating field map were undone at the energy of the map's
exit, which left residuals at the per-cent level; this page used to put
them down to the space-charge dynamics, which was wrong.

### What cannot be undone

| Limitation | Behaviour |
|---|---|
| Aperture losses | non-invertible — no cuts are applied backward; a warning notes the reconstruction covers **survivors only** |
| Field maps (cavities, solenoid maps) | undone **exactly** by default (`field_map_mode="rk4"`): each forward kick–drift step is closed-form invertible, and a zero-particle replay of the literal tracker schedule supplies bit-identical per-step references and SET_SYNC_PHASE calibration — full-MEBT round trips close at ~1e-13.  `field_map_mode="linear"` keeps the v1 fitted-matrix inverse (~2 % through strong bunchers); RFQ cells and NCELLS cavities always fall back to it.  A push through surrogate weights (the multiparticle fast path) is undone exactly too, call by call, from the record the forward run leaves on the beam, while the element's settings (its structure among them, such as its step count and aperture, whose change has the weights refuse it; its misalignment aside, which the walk undoes as it stands), its step schedule and the reference at its entrance are still those of the run.  The record of a traversal the native element made alone is taken the same way.  An edit that changes none of them (a marker added, a BPM deleted) leaves the record valid; after one that does (the element's own settings, the step density, an edit upstream that moves the reference at its entrance, the beam's entrance energy) the element is undone as the weights would push it with the current settings, with a caveat that says what changed, unless the native element pushes it both in the run and now.  A beam read from a file carries no record and is undone the same way, with a caveat wherever the weights push the element now or, with the fast path off, would push it with the fast path on |
| Quadrupole g3–g6 multipole content | undone exactly (position-only kicks re-applied with the opposite sign at the same positions — an IEEE-exact subtraction) |
| Fixed-grid PIC space charge | a fresh backward solver cannot rebuild the forward run's frozen grid — reuse the forward `pic_solver` (exact) or accept the adaptive-grid fallback (warned).  A beam from a file, or in a new `Beam` object without a copy of the reference particle, does not say that it was injected continuous: with the forward solver it needs `allow_dc_crossing=True`, also where the whole range is behind the first buncher, and there, if the part is a lattice of its own, a copy of the reference particle that the beam had at its entrance.  Nor does it say that it had neighbouring bunches (`train_images`): give it `bunch_train` and `bunch_train_frequency` of the run's beam too |
| Space charge (collective, per particle) | undone exactly, kick by kick, each at the reference energy of its place: without losses and with the forward run's mesh (its own solver, or an adaptive mesh) every particle returns to round-off, also through accelerating field maps (a made-up cavity, protons from 2.5 to 2.86 MeV at 40 mA: worst particle 2×10⁻¹³ of the rms size).  On a long line the errors of all kicks add up, to 10⁻⁹ of the rms size or less.  Not exact: a forward run with losses (the lost charge is not known backwards), a fixed mesh that a new solver has to fit again (row above), a forward run that keeps one field solve for several kicks (`reuse_every` above 1; HELIX warns), and a beam without the run's bunch rate or neighbouring bunches ([known limitations](../12_validation/03_known_limitations.md#the-way-back-backtrack-what-is-not-exact)) |
| DC ↔ bunched transition | a bunched beam inverts through RF elements exactly; reconstructing the **DC** beam upstream of the first buncher is an explicit opt-in (`allow_dc_crossing=True`).  Where the first RF has another frequency than the beam was created with, its one period and its charge are taken back with the opt-in, and without it for a beam straight from a run through the line, as in the GUI.  The bunches of a beam from a file have the rate of the line's first RF with the opt-in, unless another one is stated (`bunch_frequency_MHz`).  Of a part of the line kept as a lattice of its own the first RF is taken for the first of all, unless the reference particle of its entrance is a copy of the beam's from there |
| Lattice commands | not "executed" backward — their effects are honoured through the replay table |

Losses deserve emphasis: with space charge ON, particles lost forward
also shaped the SC fields their surviving neighbours felt — that part
of the history is unrecoverable, so heavy-loss ranges backtrack only
approximately.  Keep the range upstream of big loss points, or accept
the survivors-only reconstruction.

See [Python API → Backward tracking](../06_running/01_python_api.md#backward-tracking)
for runnable examples and [CLI: backtrack](../06_running/11_cli_backtrack.md)
for the shell workflow.

## Common pitfalls

!!! warning "Continuous=False on a pre-RFQ beam"
    If you forget to set `BeamConfig.continuous=True` for an LEBT
    run, the longitudinal coordinate gets a non-physical bunch
    structure imposed.  Symptoms: σ_φ blows up, ε_z grows non-physically.

!!! warning "Envelope alone for non-Gaussian distributions"
    The envelope solver propagates the second moment.  If your beam
    has heavy tails (thermal halo, post-RFQ filamentation), the RMS
    σ is correct but the *aperture-loss* prediction from a Gaussian
    extrapolation will be wrong by orders of magnitude.  Use MP for
    transmission.

!!! warning "Cutoff parameter under-samples halos"
    `BeamConfig.cutoff=3.0` (default) clips the Gaussian at 3σ.
    For high-current high-emittance regimes where halo extends beyond
    3σ, raise to 4.0-6.0 or use the `thermal` distribution.

## Diagram

![Tracking-mode decision tree](../_build/figures/fig_02_03_tracking_modes.png)

*Figure 2.3 — Picking the right tracker for your physics regime.*

← [Back to Data model](02_data_model.md) ·
[Continue to Elements →](../03_elements/00_overview.md)
