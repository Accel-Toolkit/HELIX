# BeamConfig field reference

`BeamConfig` is the dataclass passed to `create_beam()`.  It carries
every parameter needed to specify a beam.  This page lists every
field, default, units, and meaning.

## Reference

```{.python .skip}
@dataclass
class BeamConfig:
    # Species & energy
    species: str = "proton"             # "proton" | "deuteron" | "H-"
    energy: float = 3.0                 # MeV (kinetic)
    frequency: float = 352.21           # MHz

    # Current & duty cycle
    current: float = 0.0                # mA (peak)
    bunch_frequency_MHz: float = 0.0    # bunch rate; 0 = the frequency
    duty_cycle: float = 100.0           # % (<100 → pulsed operation)

    # Particles & distribution
    n_particles: int = 10000
    distribution: str = "waterbag"
    cutoff: float = 3.0                 # σ truncation (gaussian + thermal)

    # Transverse Twiss (normalised emittance)
    emit_nx: float = 0.25               # mm·mrad (NORMALISED, βγ·ε)
    alpha_x: float = 0.0
    beta_x: float = 0.1                 # mm/mrad = m

    emit_ny: float = 0.25
    alpha_y: float = 0.0
    beta_y: float = 0.1

    # Longitudinal Twiss
    emit_z: float = 0.3                 # deg·MeV (NATIVE)
    alpha_z: float = 0.0
    beta_z: float = 1.0                 # deg/MeV

    # Centroid offsets (deterministic; per-seed jitter via BeamErrorDef)
    centroid_x: float = 0.0             # mm
    centroid_xp: float = 0.0            # mrad
    centroid_y: float = 0.0
    centroid_yp: float = 0.0
    centroid_dphi: float = 0.0          # deg
    centroid_dw: float = 0.0            # MeV

    # Input dispersion (generate path only; x += disp_x·ΔW before the
    # centroid offsets; the envelope of a bunched beam starts from the
    # same beam).  The matched beam of a bending line (arc FODO /
    # transfer line) carries these — the matching dialog's Apply fills
    # them.
    disp_x: float = 0.0                 # mm/MeV
    disp_xp: float = 0.0                # mrad/MeV
    disp_y: float = 0.0                 # mm/MeV
    disp_yp: float = 0.0                # mrad/MeV

    # Mismatch (% emittance scaling, generate path only)
    mismatch_x: float = 0.0
    mismatch_y: float = 0.0
    mismatch_z: float = 0.0

    # File source
    source: str = "generate"            # "generate" | "file"
    distribution_file: Optional[str] = None
    reshape_to_twiss: bool = False      # file only: re-shape onto alpha/beta

    # DC (continuous, pre-RFQ) mode
    continuous: bool = False
    dc_energy_spread_keV: float = 0.0
    periodic_phase: bool = False

    # Thermal halo (only used when distribution="thermal")
    halo_fraction: float = 0.05
    halo_ratio: float = 5.0
```

## Field-by-field

### Species & energy

| Field | Default | Notes |
|---|---|---|
| `species` | `"proton"` | string lookup; see `SPECIES_MAP` in `linac_gen/distributions/factory.py:31` for valid keys (`proton`, `deuteron`, `H-`) |
| `energy` | `3.0` | kinetic energy in MeV |
| `frequency` | `352.21` | RF frequency at lattice entrance, in MHz; updates per-FREQ-card |

### Current

| Field | Default | Notes |
|---|---|---|
| `current` | `0.0` | peak beam current in mA — **0.0 disables space charge** |
| `duty_cycle` | `100.0` | percentage; <100 ⇒ pulsed (effective current is reduced) |
| `bunch_frequency_MHz` | `0.0` | bunch rate f in MHz: a bunch carries the charge I/f, whatever the RF frequency where it is.  0 = the `frequency` (of a `.dst` file: the one in its header); a [continuous beam](../05_space_charge/04_dc_mode.md#the-rf-frequency-and-the-charge) then takes the frequency of the first RF, or of the main RF behind a harmonic buncher.  For scripts and the command line (`--beam bunch_frequency_MHz=…`): the Beam tab has no field for it and drops a value from the project file |

### Particles

| Field | Default | Notes |
|---|---|---|
| `n_particles` | `10000` | number of macroparticles to generate (ignored when `source="file"` — the file's full count is used) |
| `distribution` | `"waterbag"` | one of: `gaussian`, `waterbag`, `kv`, `parabolic`, `uniform`, `thermal` — file loading is `source="file"`, not a distribution |
| `cutoff` | `3.0` | σ truncation, applied by `gaussian` **and** `thermal` |

### Transverse Twiss

| Field | Default | Units | Notes |
|---|---|---|---|
| `emit_nx` | `0.25` | mm·mrad | **normalised** ε_n = βγ·ε |
| `alpha_x` | `0.0` | — | Courant-Snyder α |
| `beta_x` | `0.1` | mm/mrad ≡ m | Courant-Snyder β |
| `emit_ny` | `0.25` | mm·mrad | normalised |
| `alpha_y` | `0.0` | — | |
| `beta_y` | `0.1` | mm/mrad | |

### Longitudinal Twiss

| Field | Default | Units | Notes |
|---|---|---|---|
| `emit_z` | `0.3` | deg·MeV | native (TraceWin convention) |
| `alpha_z` | `0.0` | — | |
| `beta_z` | `1.0` | deg/MeV | |

### Centroid offsets (deterministic)

| Field | Units |
|---|---|
| `centroid_x`, `centroid_y` | mm |
| `centroid_xp`, `centroid_yp` | mrad |
| `centroid_dphi` | deg |
| `centroid_dw` | MeV |

These offsets are applied to the generated beam centroid.  For
**random** centroid jitter (one draw per seed in an error study),
use `BeamErrorDef` instead — see
[Errors → Beam errors](../08_errors/04_beam_errors.md).

### Mismatch

| Field | Units | Effect |
|---|---|---|
| `mismatch_x`, `mismatch_y`, `mismatch_z` | % | scales ε in that plane: `ε_eff = ε · (1 + mismatch/100)` |

Used to inject deliberate Twiss mismatch for stability studies.

### File source

| Field | Notes |
|---|---|
| `source` | `"generate"` (default) or `"file"` |
| `distribution_file` | path to `.dst` (TraceWin binary) or ASCII text file — required when `source="file"` |
| `reshape_to_twiss` | `False` (default): the file is used as it is.  `True`: each transverse plane of the file's particles is re-shaped linearly onto `alpha_x`/`beta_x` and `alpha_y`/`beta_y`, keeping the file's rms emittance, centroid and normalised phase-space shape (`linac_gen.distributions.factory.reshape_to_twiss`) |

When `source="file"`, the file's metadata (energy, frequency, ε,
Twiss, current) **overrides** the corresponding BeamConfig fields.
This matches TraceWin's behaviour with input `.dst` files.  With
`reshape_to_twiss` the transverse α / β are the exception: they are the
target the particles are re-shaped onto, and stay as set.

### DC mode

| Field | Default | Notes |
|---|---|---|
| `continuous` | `False` | True = continuous (DC) beam, no longitudinal bunching |
| `dc_energy_spread_keV` | `0.0` | for continuous beams: σ_W in keV |
| `periodic_phase` | `False` | fold Δφ into one bunch spacing while tracking |

For pre-RFQ LEBT runs always set `continuous=True` — see
[DC mode](../05_space_charge/04_dc_mode.md).

`periodic_phase` matters once that DC beam is bunched by an RFQ or
buncher.  The result is one period of a *bunch train*, and particles
that space charge pushes across a bucket boundary would otherwise be
stored a full bunch spacing away, inflating every reported σ_φ / ε_z.
With the flag on, `Tracker._fold_phase` folds Δφ into one bunch
spacing (period 360·f_local/f_bunch — **720° after a 162.5 → 325 MHz
jump**) after every element and before every space-charge kick, so the
train never forms.  Inside an RFQ tracked by the
[time-domain solver](../03_elements/20_rfq_time_domain.md) the recorded
statistics count one RF period with or without the flag; behind the RFQ
the flag decides.

It applies only to a beam that was injected DC and has since been
bunched by a **time-varying RF** element; a beam born bunched, or one
that only passed a static electrostatic column, is never touched.  The
period comes from the buncher's own clock
(`Beam.bunch_train_frequency`), not from `frequency` above — a beam
configured at 162.5 MHz and bunched by a 325 MHz gap folds at 360°.

Refusals: backtracking a folded run, `csr_enabled`, and an imported
`MATRIX` whose column 4 couples Δφ all raise.  A non-harmonic
frequency warns and skips if nothing has been folded yet, and raises
if folds are already in flight.  See
[RFQ cell → bunch train](../03_elements/09_rfqcell.md).

### Thermal halo

| Field | Default | Used for |
|---|---|---|
| `halo_fraction` | `0.05` | `distribution="thermal"` only |
| `halo_ratio` | `5.0` | halo σ multiplier |

See [Distributions → thermal](01_distributions.md#thermal-bi-gaussian-halo).

## Source

`linac_gen/core/config.py:7` (BeamConfig dataclass).

## See also

* [Distributions](01_distributions.md)
* [Twiss & emittance](02_twiss.md)
* [.dst loading](04_dst_io.md)

← [Twiss & emittance](02_twiss.md) ·
[Continue to .dst loading →](04_dst_io.md)
