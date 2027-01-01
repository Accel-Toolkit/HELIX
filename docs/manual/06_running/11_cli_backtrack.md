# CLI: `backtrack`

Backward tracking from the shell — walk a distribution from the exit
of an element range to its entrance.  Physics background and
invertibility limits:
[Concepts → Backward tracking](../02_concepts/03_tracking_modes.md#backward-tracking).

```
python -m linac_gen backtrack <input> [options]
```

`<input>` is a `.dat` / `.madx` lattice or a `.lgproj` project.  Two
source modes:

* **`--dst EXIT.dst`** — *reconstruction*: the measured / exported exit
  distribution is loaded and walked upstream.  The file is
  authoritative for its reference energy and frequency (same
  convention as forward `.dst` input).
* **no `--dst`** — *design targeting*: the project's Twiss / emittance
  describe the **desired exit** beam; it is generated at the design
  exit energy (from the forward replay of the entrance reference) and
  backtracked to find the input that produces it.

## Options

| Option | Argument | Default | Meaning |
|---|---|---|---|
| `--threads` | N \| `all` | `$HELIX_THREADS`, else `$OMP_NUM_THREADS`, else all | CPU threads for the space-charge FFT, field maps and charge deposition; results are identical for any number ([CPU threads](15_threads.md)) |
| `--dst` | path | — | exit-plane `.dst` to reconstruct from (omit for design mode) |
| `--mode` | `mp` \| `envelope` | `mp` | multi-particle walk or RMS σ-matrix walk |
| `--from-element` | int | `0` | range start — the entrance the walk targets |
| `--to-element` | int | last | range end — the exit the walk starts from |
| `--write-dst` | path | — | write the reconstructed entrance distribution (mp) |
| `--fieldmap-inverse` | `rk4` \| `linear` | `rk4` | field-map inverse: `rk4` undoes each forward integration step in closed form (round trips close at float round-off, ~1e-13); `linear` is the v1 inverted fitted-matrix path (~2 % closure through strong bunchers), kept for comparison |
| `--validate` | flag | off | forward re-track the reconstruction and compare it with the supplied exit beam, particle for particle; exits non-zero if more than 5 % of the exit particles are lost in the re-track or a σ of the surviving particles is off by more than 5 % (mp) |
| `--allow-dc-crossing` | flag | off | assert the beam was DC (continuous) upstream of the first RF bunching element.  The exit beam itself is bunched: `--beam continuous=false` where the project's beam is continuous.  Its bunches have the rate of the line's first RF, unless `--beam bunch_frequency_MHz=…` states another |
| `--energy-tolerance` | rel. | `1e-3` | warn when the exit beam's energy deviates from the design exit by more |
| `--energy-hard-limit` | rel. | `5e-2` | refuse above this deviation |
| `--sc-on` | flag | off | enable space charge on the backward walk |
| `--out`, `--format` | | `.`, `hdf5` | results directory / format (as `run`) |
| `--tracewin-ini [INI]`, `--energy`, `--freq`, `--species`, `--current`, `--n-particles`, `--beam`, `--nx`, `--grid-extent`, `--step1`, `--step2`, `--drift-single-push`, `--kernel`, `--sc-method`, `--backend`, `--sc`, `--seed`, `-q` | | | same contract as [`run`](07_cli_run.md); the backward walk undoes a single-pushed drift with one inverse map |

The results file (`<stem>_backtrack.h5`) is an ordinary HELIX results
file with `s` **increasing**: index 0 is the reconstructed entrance,
the last row is the supplied exit distribution.  It opens in the GUI
Results tab and all exporters unchanged.

## Example: reconstruct the PIP-II MEBT input from an exit `.dst`

Produce an exit distribution with a forward run, then walk it back and
check the closure (run from the repository root):

```bash
# 1. forward run -> writes mebt_final.dst at the MEBT exit
python -m linac_gen run examples/pipii/mebt/mebt.dat --mode mp \
    --species H- --energy 2.1 --freq 162.5 --n-particles 1000 \
    --beam emit_nx=0.21 --beam alpha_x=1.228  --beam beta_x=0.316 \
    --beam emit_ny=0.21 --beam alpha_y=-0.095 --beam beta_y=0.113 \
    --beam emit_z=0.0623 --beam beta_z=819.05 \
    --write-dst --out /tmp/bt -q

# 2. backtrack the exit .dst to the entrance + forward closure check
python -m linac_gen backtrack examples/pipii/mebt/mebt.dat \
    --dst /tmp/bt/mebt_final.dst \
    --species H- --energy 2.1 --freq 162.5 \
    --beam emit_nx=0.21 --beam alpha_x=1.228  --beam beta_x=0.316 \
    --beam emit_ny=0.21 --beam alpha_y=-0.095 --beam beta_y=0.113 \
    --beam emit_z=0.0623 --beam beta_z=819.05 \
    --write-dst /tmp/bt/mebt_entrance.dst --validate --out /tmp/bt
```

Typical output of step 2 with `--fieldmap-inverse linear` added to the
command (427 elements, 4 bunchers):

```
[backtrack] mode=mp  input=examples/pipii/mebt/mebt.dat  source=/tmp/bt/mebt_final.dst
  range          = [0, 426] (exit → entrance)
  entrance s     = 0.000 mm
  entrance W_kin = 2.100000 MeV
  reconstructed sigma: x=0.9745 mm  y=0.5992 mm  dphi=7.2085 deg  dW=0.008582 MeV   (1000 particles)
[validate] forward closure over [0, 426]: 1000 of 1000 exit particles survive the re-track (field-map inverse: linear)
  sigma_x/mm     recovered=1.57657  original=1.57847  rel=1.200e-03
  sigma_y/mm     recovered=1.6284  original=1.6248  rel=2.214e-03
  sigma_phi/deg  recovered=6.05733  original=5.93285  rel=2.098e-02
  sigma_w/MeV    recovered=0.0102237  original=0.0104318  rel=1.995e-02
  per-particle rms residual / sigma: x=1.455e-02  y=1.064e-01  phi=7.230e-02  w=8.605e-02
  ref W_kin      recovered=2.099994 MeV  original=2.099994 MeV  |dW|=0.000e+00
[validate] OK (worst relative sigma residual 2.098e-02)
```

The sample output above was measured with `--fieldmap-inverse linear`
(the v1 path): the ~2 % longitudinal residual is the linear-inverse
fidelity of the four bunchers.  With the default **`rk4` exact
inverse** the same `.dst` round trip closes at float round-off —
measured worst relative σ residual **3×10⁻¹⁵** on the MEBT and a
per-particle rms residual of 1×10⁻¹⁴ σ — because every forward
integration step is undone in closed form.  The
`--validate` gate (5 %) is then only ever tripped by genuine input
problems (heavy losses, wrong energy, unmatched design-mode Twiss).

!!! note "With space charge the exact inverse closes to round-off too"
    A space-charge kick changes the angles and the energy as a function of
    the particles' positions alone, so the way back subtracts exactly what
    the forward run added, kick by kick, each at the reference energy of
    its own place.  Without losses, and with the mesh of the forward run
    (its own solver, or an adaptive mesh), every particle returns to
    round-off.  Measured on a made-up accelerating cavity (protons from
    2.5 to 2.86 MeV, 40 mA, 12 kicks inside the map): worst particle
    2×10⁻¹³ of the rms size with the run's own solver, 7×10⁻¹² with a new
    solver and an adaptive mesh.

    Up to 1.28.1 this held only where the energy does not change inside a
    field map.  The kicks inside an accelerating map were undone at the
    energy of the map's exit, which left residuals at the per-cent level;
    an earlier version of this page put them down to the space-charge
    dynamics.  That was wrong.

    What does not close: a forward run with losses (the lost charge is
    not known on the way back, see below), a fixed mesh that a new
    solver has to fit again (HELIX says so and uses an adaptive mesh), a
    forward run that keeps one field solve for several kicks
    (`reuse_every` above 1; HELIX warns), and a beam that does not carry
    the run's bunch rate or its neighbouring bunches.  The page of
    [known limitations](../12_validation/03_known_limitations.md#the-way-back-backtrack-what-is-not-exact)
    has these cases one by one.

The σ are compared on the same particles: those of the supplied exit
beam that survive the re-track.  Particles the re-track loses at an
aperture (the backward walk applies no cuts), and particles lost on the
way back already because they cannot have come through a static magnetic map,
are counted on their own, each kind by itself, and fail the check above 5 %
of the exit beam together.  A beam that lost
particles upstream in the run that produced it cannot close exactly
with space charge on: the backward walk puts the run's whole current on
the surviving particles (a `.dst` holds only those), so its space charge
upstream of the losses is not the forward run's — expect particles lost
in the re-track and, with heavy upstream losses, a FAIL.

!!! warning "Use the real machine Twiss"
    Design mode and the `--validate` interpretation both assume the
    beam is reasonably matched.  An unmatched beam debunches, drives
    the bunchers far outside their linear range, and the linear
    backward inverse (like any linearisation) becomes meaningless —
    σ_φ in the thousands of degrees is the telltale.

## Example: design targeting (what input gives this exit beam?)

The project Twiss is read as the **desired exit** state:

```bash
python -m linac_gen backtrack examples/pipii/mebt/mebt.dat \
    --mode envelope --species H- --energy 2.1 --freq 162.5 \
    --beam emit_nx=0.21 --beam alpha_x=1.228  --beam beta_x=0.316 \
    --beam emit_ny=0.21 --beam alpha_y=-0.095 --beam beta_y=0.113 \
    --beam emit_z=0.0623 --beam beta_z=819.05 --out /tmp/bt
```

```
[backtrack] mode=envelope  input=examples/pipii/mebt/mebt.dat  range=[0, 425]
  entrance Twiss: alpha_x=-0.9483  beta_x=0.1240  alpha_y=+2.9056  beta_y=0.2222
  entrance sigma: x=0.6237 mm  y=0.8349 mm
```

`--mode mp` on the same design-mode inputs generates the exit
distribution from the Twiss and walks the particles back instead —
use it when you want the full reconstructed distribution
(`--write-dst`) rather than the RMS answer.

## Guards you may encounter

| Message | Meaning |
|---|---|
| `aperture losses are non-invertible …` | reconstruction is valid for surviving particles only |
| `… particles cannot have come through the static magnetic map …` | followed backwards, the map's field turns them to 90° or further, or stops them: no particle in front of the map leads to them; the reconstructed beam is without them |
| `backtrack skips N lattice command(s) …` | SET_* / ADJUST_* effects are honoured via the replay table, not re-executed |
| `… uses grid_mode='fixed' … ADAPTIVE grids instead` | SC undo is approximate without the forward run's solver — see the tip in [Python API](01_python_api.md#backward-tracking) |
| `… crosses the DC↔bunched transition …` | pass `--allow-dc-crossing` if the machine really has a DC front end |
| `… deviates … from the design exit energy` | the `.dst` and the lattice/energy pairing disagree — check `--energy` |
| `… tracked with periodic phase coordinates … non-invertible` | **hard error, not a warning.** The run used [`periodic_phase`](../04_beam/03_beam_config.md), which discards which bunch of the train each particle landed in, so the undo would be wrong by whole bunch spacings.  Re-run the forward pass with `periodic_phase=False` to backtrack it. |

## See also

* [Python API → Backward tracking](01_python_api.md#backward-tracking)
* [Concepts → Backward tracking](../02_concepts/03_tracking_modes.md#backward-tracking)
* [.dst I/O](../04_beam/04_dst_io.md) — the exchange format both ends use

← [CLI: twiss](10_cli_twiss.md) ·
[Continue to Matching →](../07_matching/01_overview.md)
