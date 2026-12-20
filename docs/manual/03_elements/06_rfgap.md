# RFGap

A thin RF gap kick: accelerates the beam, applies adiabatic damping
to the transverse divergences, and provides transverse RF
defocusing (Panofsky-Wenzel).  Used when you want the *effect* of an
accelerating cavity without the cost of a full field-map integration.

## TL;DR (TraceWin users)

| | TraceWin | HELIX |
|---|---|---|
| Keyword | `GAP V φ_s aperture [p_flag]` | `RFGap(name, voltage, phase, frequency, ...)` |
| V | peak voltage (MV) — `e0tl = V·T` | same `voltage` |
| φ_s | synchronous phase (deg); with `P = 1` absolute | same `phase`, with `p_flag=1` |
| frequency | inferred from current FREQ card | passed explicitly |
| TTF | implicit (folded into V) | explicit `ttf` parameter |

Conventions:

* HELIX `voltage` is the **peak** voltage V₀ — the gap's
  energy-gain-per-particle is q·V₀·T·cos(φ_s) where T is the transit-
  time factor.
* The **charge**: a gap from a TraceWin `GAP` card takes |q|, as TraceWin
  does, so φ_s = −30° accelerates H⁻ and protons alike
  (`abs_charge=True`; until 1.24.1 such a card slowed H⁻ down).  A gap
  built in Python, or by the MAD-X, MAD8 and elegant importers, takes the
  signed charge unless told otherwise: H⁻ gains at 180°.  Saved as a
  `.dat`, an H⁻ gap from a MAD-X or MAD8 file is written half a turn away,
  so its card gives the same kick.
* With **`P = 1`** (`p_flag=1`) the card's phase is absolute: the gap fires at
  the phase of the line's clock as the beam reaches it, minus φ_s, as in
  TraceWin and as an [NCELLS](18_ncells.md) with `P = 1`.  HELIX read it as
  `P = 0` until 1.24.1.  φ_s counts in degrees of the input beam's frequency:
  behind a `FREQ` change it is multiplied by the ratio of the gap's frequency to
  the beam's, as in TraceWin and as an NCELLS's.  The beam's frequency is the one
  set for the beam of the run, also where the run starts in the middle of a
  line.  Where it
  does not fit the gap's, no whole multiple or fraction of it, φ_s is taken in
  the gap's own degrees instead: such a frequency was mistyped or never set, as
  in a run of a bare deck without `--freq`.  A run says which of the two it
  does.  At another frequency `phase`, and with it a knob or an error on it,
  counts in the card's degrees, `phase_offset` (`ERROR_CAV`) in the gap's.
  `SET_SYNC_PHASE` before it changes nothing, in
  TraceWin too.  `P = 2` and `3` are not implemented: the deck reader warns and
  reads them as 0.  The gap itself then gains what it gains in TraceWin, which
  also moves the clock of later cavities with `P = 1`.  A ring has no such clock,
  so ring mode refuses the gap.
* `ttf=1.0` is the default; the TraceWin convention often folds
  T into V₀ giving a smaller "effective" V₀.
* `voltage_rel`, `phase_offset`, `frequency_offset` are the
  FieldError-mixin knobs for cavity LLRF jitter.

## Tutorial (newcomers)

The thin RF gap kick has three components per particle:

1. **Energy kick** — ΔW = q·V₀·T·cos(φ_s + Δφ), where Δφ is the
   particle's phase offset from the synchronous reference.  For
   matched bunches Δφ → 0 and the kick is just q·V₀·T·cos(φ_s).
2. **Adiabatic damping** — divergences x', y' scale by the ratio of
   incoming to outgoing momentum: x'_out = x'_in · p_in / p_out.
   The beam "shrinks" in divergence as it accelerates.
3. **Transverse RF defocusing** — the time-varying longitudinal
   field has a small radial component.  Standard Panofsky-Wenzel:
   the radial kick is Δr' = -π·q·V₀·T·sin(φ_s) / (m·c²·(βγ)³·λ_RF) · r,
   evaluated at the post-acceleration βγ.

The reference particle's W and φ_s update after each gap.

### Linearized 6×6 transfer matrix

A thin RF gap is **non-linear** in (Δφ, ΔW) — the energy gain
folds in cos(φ_s + Δφ).  Linearizing around the synchronous
particle (Δφ → 0), and writing α_p = p_in/p_out for the
adiabatic-damping ratio, the 6×6 transfer matrix is:

$$
M_{\text{RFgap}} =
\begin{pmatrix}
1     & 0       & 0     & 0       & 0    & 0 \\
-k_r  & \alpha_p & 0     & 0       & 0    & 0 \\
0     & 0       & 1     & 0       & 0    & 0 \\
0     & 0       & -k_r  & \alpha_p & 0    & 0 \\
0     & 0       & 0     & 0       & 1    & 0 \\
0     & 0       & 0     & 0       & k_\phi & 1
\end{pmatrix}
$$

with

$$
k_r = \frac{\pi\,q\,V_0\,T\,\sin\phi_s}{m c^2\, (\beta\gamma)^3\, \lambda_{\text{RF}}},
\qquad
k_\phi = -q\,V_0\,T\,\sin\phi_s \cdot \frac{\pi}{180}
\quad [\text{MeV/deg}]
$$

(k_r uses the post-acceleration βγ; the π/180 in k_φ converts the
phase deviation from degrees to radians before the sine
linearization.)

| Block | Effect |
|---|---|
| (x, x') 2×2 | RF transverse defocusing (k_r) + adiabatic damping (α_p < 1) |
| (y, y') 2×2 | identical to (x, x') — axisymmetric thin gap |
| (Δφ, ΔW) 2×2 | longitudinal focusing (k_φ); off-phase particles gain less energy |
| Cross blocks | all zero (no skew, no dispersion in a thin gap) |

For φ_s = 0 (peak crest, no longitudinal focus), k_r = k_φ = 0 and
the gap becomes pure adiabatic damping with no focusing.

For a more accurate cavity model — including off-axis effects,
finite gap length, and asymmetric field profiles — use a
[FieldMap](07_fieldmap.md) or [FieldMap3D](08_fieldmap3d.md), which
integrates the full Lorentz force step-by-step instead of relying
on this linearization.

### Example

A single gap with ϕ_s = -30° (early acceleration phase):

```python
from linac_gen.elements.rf_gap import RFGap
from linac_gen.elements.drift import Drift
from linac_gen.core.lattice import Lattice

lat = Lattice()
lat.add(Drift(name="D0", length=200.0))
lat.add(RFGap(name="GAP1", voltage=1.0, phase=-30.0, frequency=325.0))  # 1 MV
lat.add(Drift(name="D1", length=200.0))
print(f"Gap energy gain at φ_s: ΔW ≈ V·cos(φ_s) = "
      f"{1.0 * 0.866:.3f} MeV (= 1·cos(30°) ≈ 0.866)")
```

For a more accurate cavity model — including off-axis effects and
asymmetric field profiles — use a [FieldMap](07_fieldmap.md)
or [FieldMap3D](08_fieldmap3d.md).

## API reference (developers)

```{.python .skip}
linac_gen.elements.rf_gap.RFGap(
    name: str,
    voltage: float,               # peak V₀ (MV)
    phase: float,                 # synchronous phase φ_s (deg)
    frequency: float,             # MHz
    ttf: float = 1.0,             # transit-time factor T
    aperture: float = 0.0,        # mm
    p_flag: int = 0,              # 1: absolute phase (the clock minus it)
    dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
    tilt_deg: float = 0.0,
    pitch_deg: float = 0.0, yaw_deg: float = 0.0,
    voltage_rel: float = 0.0,
    phase_offset: float = 0.0,    # deg, additive
    frequency_offset: float = 0.0,
    abs_charge: bool = False,     # True: |q| in the gain (a TraceWin GAP card)
)
```

| Parameter | Default | Units | Notes |
|---|---|---|---|
| `voltage` | (required) | MV | peak voltage; e.g. 1.0 for 1 MV (the parser converts TraceWin's e0tl volts → MV) |
| `phase` | (required) | deg | synchronous phase; -30° is a typical proton-linac value |
| `frequency` | (required) | MHz | local RF frequency |
| `ttf` | 1.0 | — | transit-time factor |
| `p_flag` | 0 | — | 0: `phase` is the phase the gap fires at; 1: it fires at the line's clock minus `phase` |
| `voltage_rel` | 0.0 | — | LLRF amplitude error (gaussian σ for tolerance studies) |
| `phase_offset` | 0.0 | deg | LLRF phase error |
| `abs_charge` | False | — | the gain and the RF defocusing take \|q\| instead of the signed charge |
| `frequency_offset` | 0.0 | MHz | LLRF frequency error: the cavity beats against the clock from its own entrance; the reference phase does not move |

### Properties

* `effective_voltage` — `voltage * (1 + voltage_rel)`
* `effective_phase` — `phase + phase_offset`
* `effective_frequency` — `frequency + frequency_offset`

### Source

`linac_gen/elements/rf_gap.py:1`

## See also

* [FieldMap](07_fieldmap.md) — full cavity field model.
* [Errors → Element-level errors](../08_errors/03_element_errors.md) —
  cavity RF-jitter studies.

← [Edge](05_edge.md) ·
[Continue to FieldMap →](07_fieldmap.md)
