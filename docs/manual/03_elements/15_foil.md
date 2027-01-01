# Foil

A thin material foil that scatters and slows the beam.  Used to model
stripper foils (H⁻ → p⁺ charge exchange is the canonical PIP-II use)
and any degrader / scattering foil in a beam line.

## TL;DR (TraceWin users)

TraceWin has no foil card, so HELIX declares one with a
comment-prefixed extension that stays invisible to TraceWin:

```
; HELIX_FOIL <name> <material> <thickness_ug_cm2>
; HELIX_FOIL STRIP C 600
```

| Field | Meaning |
|---|---|
| `material` | `C`, `Be`, `Al`, `Cu`, `Mo`, or `W` (chemical symbol) |
| `thickness_ug_cm2` | areal density in μg/cm² (PIP-II strippers: 300–700) |
| optional tail | `[auto|landau|gaussian] [strip_model=two_step] [dedx_model=bethe] [dx=… dy=…] [extent_mm=x,y] [seed=N]` — written only when non-default (see [Foil scenarios](../16_reliability/05_foil.md)) |

The foil is a zero-length [ThinKickElement](00_overview.md): it applies
its kick at one s-position and adds no length to the lattice.

## Tutorial (newcomers)

A foil does two things to each macroparticle:

1. **Multiple Coulomb scattering** — many small-angle deflections add
   up to a random transverse kick on `xp`, `yp`.  HELIX uses Highland's
   RMS-angle formula in the form of Lynch & Dahl (1991) that the Particle
   Data Group's review gives:

   $$
   \theta_0 = \frac{13.6\ \text{MeV}}{\beta c p}\,|z|\,
   \sqrt{x/X_0}\,\bigl[1 + 0.038\ln\bigl(x z^2/(X_0 \beta^2)\bigr)\bigr]
   $$

   where `x/X₀` is the foil thickness in radiation lengths, `z` the
   particle's charge number and `β` its speed.  (Before 2026-10-24 the
   logarithm was of `x/X₀` alone; with `z²/β²` in it θ0 is 2.3 % larger for
   800 MeV protons and 20 % larger for 24 MeV ones.)

2. **Energy loss** — the mean ionisation loss (Bethe–Bloch, tabulated
   at minimum-ionising rates per material) is subtracted from `dw`, and
   the loss of each particle scatters about that mean (**straggling**):
   by Landau's law in a thin foil, by a Gaussian in a thick one.
   `auto`, the default, chooses by the ratio κ = ξ/T_max of the two
   energies defined below (Landau below 0.01); `landau` and `gaussian`
   force one of the two.

Both effects scale with charge² and with thickness; the scattering
also grows for low-momentum (low-βcp) beams.  In multi-particle
tracking every particle draws its own kicks.  The envelope solver adds
their second moments to Σ — θ0² to the two angle variances and σ_E² to
the energy variance — and takes the mean loss from the reference
energy.

### The rms energy spread

The Gaussian model draws the loss with the width σ_E, and the envelope
solver adds σ_E² to the energy variance in every straggling mode.  σ_E
is Bohr's formula with its relativistic factor:

$$
\sigma_E^2 = \xi\,T_\text{max}\,\bigl(1 - \beta^2/2\bigr),\qquad
\xi = \frac{K}{2}\,z^2\,\frac{Z}{A}\,\frac{x}{\beta^2},\qquad
T_\text{max} = \frac{2 m_e c^2\,\beta^2\gamma^2}{1 + 2\gamma\,m_e/M + (m_e/M)^2}
$$

with `K` = 0.307075 MeV cm²/mol, `x` the areal density in g/cm², `Z/A`
of the foil, `z` the particle's charge number and `M` its mass.  For a
particle much heavier than the electron this is
0.1569 MeV² cm²/g · z² (Z/A) x · γ² (1 − β²/2): Bohr's non-relativistic
value times (1 − β²/2)/(1 − β²).  The formula holds while the particle's
velocity changes little in the foil.  It is not valid for electrons and
positrons.

| H⁻ energy (MeV) | 1 | 10 | 100 | 400 | 800 | 1000 | 3000 |
|---|---|---|---|---|---|---|---|
| σ_E of 600 μg/cm² of carbon (keV) | 6.86 | 6.89 | 7.23 | 8.44 | 10.19 | 11.11 | 20.86 |
| the same up to HELIX 1.28.0 (keV) | 6.78 | 6.78 | 6.78 | 6.78 | 6.78 | 6.78 | 6.78 |

Up to HELIX 1.28.0 the width was √(0.1535 z² (Z/A) x) at every energy,
without the factor γ² (1 − β²/2).  In an envelope run through a foil,
and in a multi-particle run with the Gaussian model, those versions
added the value of the last row where the row above it belongs.
Multi-particle runs with the Landau model did not change.

In a thin foil σ_E² is carried by rare hard collisions: in Landau's law
the core of the loss distribution is only 4 ξ wide (0.26 keV in the
800 MeV column).  The Landau model samples Landau's law cut at T_max.
Its tail has no factor (1 − β² T/T_max), so its own rms is √(ξ T_max),
12.7 keV in that column, and a run comes close to it only with many
particles (see the note on the particle count below).  For a foil as
thin as that one, with ξ (65 eV) below the mean excitation energy of
carbon (78 eV), Landau's law is itself only a rough picture of the
core, which is wider in reality; σ_E² does not depend on the core.

### Example

```python
from linac_gen.elements.foil import Foil

# A 600 μg/cm² carbon stripper foil.
foil = Foil(name="STRIP", material="C", thickness_ug_cm2=600.0,
            seed=1234)        # fixed seed → reproducible kicks
```

Without a `seed` (the default) the foil follows the run: a beam made by
`create_beam` with a seed — the GUI and the CLI always give one, also for
a beam read from a file — draws the foil's kicks from a stream seeded by
that seed and the foil's name, so a run repeats exactly and two foils draw
different numbers.  A `seed` on the foil itself fixes the stream instead,
whatever the beam's seed.  Either way every new beam starts the stream
afresh, so a run that reuses the lattice (as the GUI does) repeats too.  A
beam built by hand without a seed, through a foil without one, draws a
fresh random stream each run.  The bunches of a
[bunch train](../15_multibunch/01_multibunch.md) share their seed, so they
all see the same foil kicks, as they share their macroparticles.

The rms energy loss is small, but it is uncorrelated with the beam: on a
long, strongly chirped bunch — a phase–energy correlation of −0.9998, say —
it widens the thin longitudinal ellipse a lot.  The Landau tail then makes
the post-foil longitudinal emittance converge slowly with the particle
count: in such a case it grew by between 5 % and 190 % over 20 foil seeds
with 5 000 particles, and by 40–67 % with 500 000.  Use 50 000 particles or
more when that number matters.

## API reference (developers)

```{.python .skip}
linac_gen.elements.foil.Foil(
    name: str,
    material: str = "C",            # C, Be, Al, Cu, Mo, W
    thickness_ug_cm2: float = 600.0,
    aperture: float = 0.0,          # mm; 0 = unrestricted
    seed: int | None = None,        # RNG seed for the per-particle kicks
)
```

| Parameter | Default | Units | Notes |
|---|---|---|---|
| `name` | (required) | — | |
| `material` | `"C"` | — | one of C / Be / Al / Cu / Mo / W |
| `thickness_ug_cm2` | 600.0 | μg/cm² | areal density |
| `aperture` | 0.0 | mm | round aperture (0 = none) |
| `seed` | `None` | — | `None`: follow the beam's seed (see above); an integer fixes the stream, restarted for every beam |
| `strip_model` | `"off"` | — | `"two_step"`: H⁻ → H⁰ → p with cross sections calibrated to the PIP-II anchors; unconverted ions on `Beam.unstripped_table` (not a loss) |
| `dedx_model` | `"mip"` | — | `"bethe"`: β-dependent Bethe mean loss instead of the MIP floor |
| `dx`, `dy` | 0.0 | mm | foil offset (the tracker/envelope wrap translates the beam into the foil frame) |
| `extent_mm` | `None` | mm | half-size (one value or `(x, y)`); particles outside miss the foil |

The material database (radiation length X₀ and minimum-ionising
dE/dx) is taken from PDG 2024.

### Source

`linac_gen/elements/foil.py:1`

## See also

* [Element overview](00_overview.md).
* [Stripping diagnostics](../09_diagnostics/05_stripping.md) — H⁻
  stripping loss elsewhere in the line.

← [Steerer](14_steerer.md) ·
[Continue to ThinLens →](16_thinlens.md)
