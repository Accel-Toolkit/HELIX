# FieldMap (1-D / 2-D)

A `FieldMap` element integrates particles through a tabulated field
(static B/E or RF B/E) read from external files.  Used for
realistic cavity and solenoid models that go beyond the hard-edge
analytical matrices.  HELIX implements the *full* TraceWin FIELD_MAP
spec including the 5-digit `geom` encoding, every channel
(static/RF × electric/magnetic), file-naming convention, and the
`FIELD_MAP_PATH` directive.

!!! note "Multiparticle push"
    In multiparticle runs each particle's damping and transverse kick use its own β, γ, and its phase its own time of flight. See [Tracking modes → Each particle's own momentum](../02_concepts/03_tracking_modes.md#each-particles-own-momentum);
    `--one-matrix` (CLI), `per_particle_momentum: false` (project) or the Convergence tab restores the reference's
    matrix for every particle.

## TL;DR (TraceWin users)

```
FIELD_MAP  geom  L  θᵢ  R  kb  ke  Ki  Ka  FileName  [P]
```

| Param | Meaning | HELIX kw |
|---|---|---|
| `geom` | 5-digit channel encoding (see below) | `geom` (int) |
| `L` | element length (mm) | `length` |
| `θᵢ` | RF phase (deg); what it means depends on `P` and `SET_SYNC_PHASE`, [see below](#what-the-phase-means) | `phase` |
| `R` | aperture radius (mm) | `aperture` |
| `kb` | B-field amplitude scale | `kb` |
| `ke` | E-field amplitude scale | `ke` |
| `Ki` | space-charge compensation scale | `ki` |
| `Ka` | aperture flag (0/1/2) | `ka` |
| `FileName` | field-data file prefix | resolved by the parser; stored as `field_file` |
| `P` | 0 (or left out) = θᵢ is the RF phase at the map's entrance, 1 = absolute phase | `p_flag`, with HELIX's own numbers |

HELIX honours every parameter exactly as TraceWin specifies them.
One that deserves a closer look:

* **Ki** only *rescales space-charge kicks*: when `Ki > 0` **and** a
  `FileName.scc` compensation table is present, the tracker applies
  a local SC fraction `1 − Ki·scc(z)` inside the map.  It therefore
  needs an **active space-charge solver** to have any effect — with
  no SC solver (or no `.scc` file) Ki is a no-op.

### What the phase means

| Card | `θᵢ` is | RF force | `p_flag` |
|---|---|---|---|
| `P = 0` or no P | the RF phase as the reference enters this map, whatever its arrival; [in a `SUPERPOSE_MAP` group](19_superposedfieldmap.md), at the map's own start | \|q\|: H⁻ and protons gain alike | 2 (`P_ENTRANCE`) |
| `P = 1` | added to the phase the line's clock has reached since its start; [in a `SUPERPOSE_MAP` group](19_superposedfieldmap.md), the clock at the group's start for all its maps | the signed charge | 0 (`P_CLOCK`) |
| `SET_SYNC_PHASE` before the card (P is then ignored) | the synchronous phase: HELIX fits the entrance phase that gives it | H⁻ and protons gain alike | 1 (`P_SYNC`) |

In a `SUPERPOSE_MAP` group the `P` of the **first card** holds for every map without
`SET_SYNC_PHASE`, also when that card is a solenoid map; the `P` of the later cards is not used.

These are TraceWin's rules, checked with TraceWin 2.28 for H⁻ and for charge +1 in
`tests/io/test_tracewin_phase_rules.py`.  A static map has no phase.

!!! warning "Until 1.24.1 HELIX read two of them differently"
    A card with `P = 0` was read by the rule of `P = 1`, and one with `P = 1` as a
    synchronous phase.  Decks whose cavities have no `SET_SYNC_PHASE` give other, right
    results now: in one MEBT's deck the second buncher gave 41 keV where TraceWin has
    0.12 keV.  Decks with `SET_SYNC_PHASE` before every cavity give the same results bit
    for bit.

A map built in Python has `p_flag=0` unless you pass another: 1 for a synchronous phase,
2 for the phase at its entrance.  `synchronous_phase_deg(fmap, ref)` in
`linac_gen.elements.field_map` gives the synchronous phase a map works at for a reference
that enters it.

## Tutorial

### The `geom` 5-digit encoding

```
geom = aper·10⁴ + rf_B·10³ + rf_E·10² + stat_B·10 + stat_E
```

Each digit selects the geometry of one of five channels:

| Digit | Value | Channel | Common geometry |
|:---:|:---:|---|---|
| 10⁰ | E_static | static electric | 0 (absent), 1 (on-axis), 4 (2-D Er/Ez) |
| 10¹ | B_static | static magnetic | 0, 1 (on-axis Bz), 5 (2-D Br/Bz), 9 (quad gradient) |
| 10² | E_RF | RF electric | 0, 1 (on-axis Ez(z)), 4 (2-D Er, Ez) |
| 10³ | B_RF | RF magnetic | 0, 5 (2-D Br, Bz) |
| 10⁴ | aperture | aperture profile from `.ouv` file | 0 or 1 |

**Examples:**

* `geom = 100` — RF electric on-axis only.  Common for SRF cavities
  modeled by Ez(z).
* `geom = 7700` — full 3-D RF, both E and B from 3-D Cartesian
  files.  See [FieldMap3D](08_fieldmap3d.md).
* `geom = 50` — 2-D static B-type (solenoid Br, Bz).
* `geom = 90` — 1-D static B as quad gradient G(z) — used to model
  PMQs (permanent magnet quadrupoles).

### File naming

For a `FileName` of `MyCavity` and `geom = 100` (RF electric on-axis),
HELIX expects:

```
MyCavity.edz       # 1-D E_z(z) RF electric
```

Suffixes follow the three-letter TraceWin scheme
`.{e|b}{s|d}{x|y|z|r|q}` — field letter (`e` electric / `b`
magnetic), type letter (`s` static / `d` dynamic = RF), then the
component (`x`, `y`, `z`, `r`, or `q` = θ):

| Channel | Type letter | 1-D on-axis suffix |
|---|:---:|---|
| static E | `s` | `.esz` |
| static B | `s` | `.bsz` (also digit 9, quad gradient G(z)) |
| RF E | `d` | `.edz` |
| RF B | `d` | `.bdz` |

For a 2-D cylindrical RF E (geom digit 4), expect `MyCavity.edr`
and `MyCavity.edz` (plus `MyCavity.bdq` for the TM-mode Bθ).  A 2-D
cylindrical B channel (digit 5) uses `.b{s,d}r` / `.b{s,d}z` (plus
`.edq` for the TE-mode Eθ when RF).

The aperture file (when geom 10⁴ digit is 1) is `MyCavity.ouv`.

### ASCII and binary map files

TraceWin writes field maps in ASCII or, after a conversion on its Chart
page, in a **binary** form with the same file extensions.  HELIX reads
both and detects the binary form from the file content (an ASCII map is
plain text; a binary map starts with a 4-byte integer).  The binary
layout is the one in the TraceWin manual — little-endian, packed:

| Map | Header | Data |
|---|---|---|
| 1-D | `int32 nz`, `float64 zmax`, `float64 norm` | `(nz+1)` × `float32` |
| 2-D cylindrical | `int32 nz`, `float64 zmax`, `int32 nr`, `float64 rmax`, `float64 norm` | z outer, r inner, `float32` |
| 3-D Cartesian | `int32 nz`, `float64 zmax`, `int32 nx`, `float64 xmin`, `float64 xmax`, `int32 ny`, `float64 ymin`, `float64 ymax`, `float64 norm` | z outer, y, x inner, `float32` |

The file size must match the header exactly; a truncated file is
refused with an error naming it.  The manual gives no binary layout for
2-D Cartesian maps, so a binary file of that type is refused rather
than guessed — use its ASCII version.  Binary values are single
precision: the PIP-II maps read in binary agree with their ASCII
originals to within 1 × 10⁻⁷ of the peak field.

### A missing map on a card with no field

A `FIELD_MAP` card whose map files are missing is dropped from the
lattice with a warning — its field, and therefore the downstream
energy and optics, would be wrong.  The exception is a card with
`kb = ke = 0` and `Ki = Ka = 0` (an unpowered corrector placeholder,
common on PIP-II solenoids): it carries nothing but its length, so HELIX
keeps that — as a drift, or as the span of the `SUPERPOSE_MAP` cluster
it belongs to (at position 0 it still supplies the cluster aperture) —
and reports the missing files once.  Strict parsing still refuses any
missing map file.

### `FIELD_MAP_PATH` directive

Field-map files often live in a separate directory.  The TraceWin
`FIELD_MAP_PATH` directive sets the search path:

```
FIELD_MAP_PATH ../Fields
FIELD_MAP 100  300  -30  0  1.0  1.0  0  1  HWR_cavity
```

HELIX honours this directive — paths are resolved relative to the
`.dat` file's directory, then the `FIELD_MAP_PATH` (most recent
wins).

### Tracking through a FieldMap

The 1-D / 2-D `FieldMap` element integrates with a single
**first-order midpoint kick-drift** scheme: at each slice, all
channels are sampled at the slice midpoint, the longitudinal energy
kick and the transverse Lorentz kick are applied, then the particles
drift to the slice end.  There is **no integrator selector** on this
element — the KD / DKD choice exists only on
[FieldMap3D](08_fieldmap3d.md).  The step density is set by
`n_steps` or by the lattice's `PARTRAN_STEP` global (whichever is
finer).

The reference particle's W and φ_s are updated at every substep,
so the FieldMap correctly accelerates the design beam.

**Off-axis fields of a 1-D map.**  A map tabulated on the axis only
(geometry 1) gives the near-axis fields from Maxwell's equations: the
radial electric field E_r = −(r/2)·∂E_z/∂z and, for an RF electric map,
the magnetic field B_θ = (r/2c²)·∂E_z/∂t, at the frequency the particle
phases run at (the reference's; a map read with frequency 0 runs on the
beam's clock and takes that).  B_θ was missing before 2026-12-20.  For a
particle riding a travelling wave (β → 1) the two radial forces cancel
to 1/γ², so without B_θ a travelling-wave structure over-focused
electrons (in a 3 GHz electron structure the envelope grew from 0.9 to
143 mm); at β = 0.5 B_θ's push is a quarter of the electric one.

**The B_z turn of static magnetic maps.**  In a map with a static
magnetic channel (a solenoid map), the Lorentz kick turns (x′, y′)
through the slice's B_z angle θ = q·Δs·c·B_z/(γβmc²) as an exact
rotation — the Cayley (Boris) form x″ = c·x′ + s·y′, y″ = −s·x′ + c·y′
with t = θ/2, c = (1 − t²)/(1 + t²), s = 2t/(1 + t²) — and then adds
the E and B_⊥ kicks.  The explicit kick it replaces
(x′ += θ·y′, y′ −= θ·x′) stretched (x′, y′) by √(1 + θ²) every slice,
a first-order error that added up through a solenoid (in an H⁻
LEBT, ε_n,y at the RFQ entrance moved 2.3 % between the 0.2 mm step
and zero step).  Maps with electric and RF channels only keep the
explicit kick, bit for bit.

**The exact equation of motion in static magnetic maps.**  With each
particle's own momentum (the default) the turn and the B_⊥ kick act on
u = p_x/p = x′/w and v = p_y/p = y′/w, w = √(1 + x′² + y′²): the slice turns
(u, v) by θ·w, since the path is w times the slice, adds
−q·Δs·c·B_y/(γβmc²) and q·Δs·c·B_x/(γβmc²), and goes back to
x′ = u/√(1 − u² − v²).  This is the exact equation of motion in a magnetic
field ([Tracking modes](../02_concepts/03_tracking_modes.md#large-angles-in-static-magnetic-maps));
for small slopes it is the turn and the kick above.  Against an
independent integration of the vector equation of motion
(`tests/elements/test_static_map_exact_slopes.py`: a short 0.47 T
solenoid, 30 keV H⁻, up to 150 mrad inside) the 0.2 mm step is off by
0.04 µm and 0.2 µrad rms; without the squares of the slopes it was off by
30 µm and 180 µrad at any step.

An electric field in the same map, static or RF, acts in the same slice by
the whole force: first the longitudinal one, q·Δs·E_z of energy at constant
p_x and p_y (p_z takes the whole change of p), then the magnetic field with
the momentum this leaves, then the transverse one at constant p_z, with its
work q·E_⊥·Δr_⊥ on the particle.  A uniform field, longitudinal or transverse,
gives the exact slopes and energy with any number of slices (the transverse one
to 10⁻⁵ of the kick where a single slice kicks by p_z, and far closer below).

A 1-D electric map (geometry 1) is then expanded one order further off the axis:

  E_z(r, z) = E(z) − (r²/4)·[E″(z) + (ω/c)²·E(z)]

with ω = 0 for a static map.  This part belongs to the radial field
E_r = −(r/2)·E′(z), whose work is counted here: without it the field has no
potential, and 30 keV particles would leave a 20 kV lens with energies wrong by
some 100 eV.  With it the lens gives the energy back (to 0.4 eV at 0.2 mm slices),
and a particle off the axis of an RF gap gains by the field at its own radius.
TraceWin calls this expansion the second order (a negative geometry number); its
default is the first order, E_z(r, z) = E(z).  Without a static magnetic field in
the same map HELIX uses the first order too, and leaves out the work of E_r.

The probe particles of a transfer matrix keep the small-angle form, so
the matrices are the same as before.  In a map that does not bend the
beam (a solenoid, a quadrupole) both forms have the same derivative on
the axis.  In a dipole or a corrector given as a map the beam leaves the
axis direction, and the matrix lacks the squares of that angle: up to
0.06 % of its elements at 20 mrad and 1.5 % at 100 mrad.

A particle that the field turns to 90° or back is lost (a slope of 1000
is the limit).  Give a map an aperture: without one, particles that leave
the beam pipe are tracked on at any angle and distance and dominate the
rms sizes.

#### Compiled step for 1-D maps

When every channel of the map is 1-D on axis (geometry 1) and none is
an RF electric channel (solenoid maps, static electric and RF magnetic
maps), the particle part of each slice -- the paraxial fields,
the energy kick, the adiabatic damping, the phase slip, the Lorentz kick
and the drift -- runs in one compiled pass over the particles
(`fm1d_step` in `linac_gen._fieldmap_kernels`) on the
[CPU threads](../06_running/15_threads.md) setting, instead of a long
sequence of numpy array operations.  It gives the numpy code's results
**bit for bit** for every value that is not NaN, at any thread count: the
same expressions in the same order, with the cos/sin phasors, the radius
and the on-axis field samples still computed by numpy
(`tests/elements/test_fieldmap1d_step.py`).  A particle that already holds
a NaN keeps NaN, but its sign bit may differ on some platforms, and for
non-finite values (NaN, ±inf) numpy's floating-point warnings are not
raised, nor errors under `numpy.errstate(all="raise")`.  Maps with a 2-D
or quadrupole-gradient channel keep the numpy code, and so do 1-D maps
with an RF electric channel: the kernel has no B_θ yet (above), and such
a map takes about 9× longer per slice at 50,000 particles.

Time per slice of a 1-D solenoid map on a 14-core Mac (2026-12-26, each
particle's own momentum; the kernel takes about √(n / 1 500) of the
threads, so the envelope's twelve probes stay on one):

| Particles | numpy | Compiled |
|---|---|---|
| 12 (the envelope's probes) | 112 µs | 67 µs |
| 5,000 | 567 µs | 251 µs |
| 50,000 | 4.79 ms | 1.59 ms |

`LINAC_GEN_FIELDMAP1D_KERNEL=0` keeps the numpy code, as does a compiled
module built before the step existed.

### Transfer matrix and per-step Lorentz integration

Unlike Drift, Quadrupole, and Solenoid, a FieldMap has **no closed-
form 6×6 transfer matrix** — its dynamics are nonlinear in
(x, y, z) because the field varies in space and (for RF) time.

The element instead **integrates** the equations of motion at each
substep i ∈ [1, n_steps]:

$$
\begin{aligned}
\frac{d\mathbf{p}}{dt} &= q\,(\mathbf{E}(\mathbf{r}, t) + \mathbf{v} \times \mathbf{B}(\mathbf{r}, t)) \\
\frac{d\mathbf{r}}{dt} &= \frac{\mathbf{p}}{\gamma m}
\end{aligned}
$$

For envelope-mode tracking and matching, HELIX builds a **local
6×6 Jacobian** at each substep by finite-differencing the
integrator (the auto-diff variant is reserved for v2):

$$
M^{(i)} = \frac{\partial \, \mathbf{X}_{i+1}}{\partial \, \mathbf{X}_i}
\quad\text{(6×6, evaluated at the synchronous particle)}
$$

The substep matrices are chained — `M_total = ∏ M^{(i)}` — to give
the element-level transfer matrix exposed via
`FieldMap.transfer_matrix(ref)`.  This is what the
[matching](../07_matching/01_overview.md) and
[envelope](../02_concepts/03_tracking_modes.md) workflows consume.

| Block | Effect |
|---|---|
| (x, x', y, y') 4×4 | depends on field shape: Bz solenoid → coupled focus; on-axis Ez → adiabatic damping + RF defocus |
| (Δφ, ΔW) 2×2 | acceleration + longitudinal RF focusing |
| Cross blocks | non-zero whenever the field has off-axis structure (3-D maps, tilted solenoid, etc.) |

### Example: a PIP-II HWR cavity

The parser builds `FieldMap` objects from FIELD_MAP cards
automatically; to construct one programmatically, use the
`FieldMap.from_file` classmethod, which loads the field data for
you:

```{.python .skip}
from linac_gen.elements.field_map import FieldMap

cav = FieldMap.from_file(
    name="HWR1",
    filepath="Fields/my_cavity.edz",    # 1-D E_z(z) RF electric — point
    length=300.0,                       #   this at YOUR field-map file
    phase=-30.0,                        # synchronous phase φ_s, with p_flag=1
    frequency=162.5,                    # MHz
    aperture=20.0,                      # mm
    p_flag=1,
)
```

## API reference

```{.python .skip}
linac_gen.elements.field_map.FieldMap(
    name: str,
    length: float,                # mm
    field_data: FieldMapData,     # pre-loaded field table(s)
    scale: float = 1.0,           # global amplitude multiplier
    kb: float = 1.0,              # B-channel amplitude factor
    ke: float = 1.0,              # E-channel amplitude factor
    ki: float = 0.0,              # SC compensation intensity
    ka: int = 1,                  # aperture flag
    phase: float = 0.0,           # deg
    frequency: float = 0.0,       # MHz
    aperture: float = 0.0,        # mm
    n_steps: int = 100,
    p_flag: int = 0,              # 0 = line's clock, 1 = synchronous, 2 = entrance phase
    dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
    tilt_deg: float = 0.0,
    pitch_deg: float = 0.0, yaw_deg: float = 0.0,
    voltage_rel: float = 0.0,
    phase_offset: float = 0.0,
    frequency_offset: float = 0.0,
    field_file: str | None = None,  # provenance (writer round-trip)
    geom: int | None = None,        # provenance (writer round-trip)
)
```

| Parameter | Default | Units | Notes |
|---|---|---|---|
| `name` | (required) | — | identifier |
| `length` | (required) | mm | physical length of the field-map region |
| `field_data` | (required) | — | `FieldMapData`; channel geometry 1, 4, 5, or 9 |
| `scale` | 1.0 | — | global field amplitude multiplier |
| `kb` | 1.0 | — | additional magnetic-channel amplitude factor |
| `ke` | 1.0 | — | additional electric-channel amplitude factor |
| `ki` | 0.0 | — | SC compensation intensity (needs `.scc` + active SC solver) |
| `ka` | 1 | int | aperture flag (1 = use `.ouv` profile if present) |
| `phase` | 0.0 | deg | RF phase, read as `p_flag` says |
| `frequency` | 0.0 | MHz | RF frequency |
| `aperture` | 0.0 | mm | round-aperture radius; 0 = no check |
| `n_steps` | 100 | — | integration sub-steps |
| `p_flag` | 0 | int | [what `phase` means](#what-the-phase-means): 0 on the line's clock, 1 synchronous, 2 at the map's entrance |
| `dx..yaw_deg` | 0.0 | mm/deg | misalignment (Misalignment mixin) |
| `voltage_rel` | 0.0 | — | LLRF amplitude jitter (multiplies ke/kb) |
| `phase_offset` | 0.0 | deg | LLRF phase jitter (adds to `phase`) |
| `frequency_offset` | 0.0 | MHz | LLRF frequency jitter (adds to `frequency`) |
| `field_file` | None | — | resolved field-file prefix (set by the parser) |
| `geom` | None | int | raw geom code (set by the parser) |

The `FieldMap.from_file(name, filepath, length=None, scale=1.0,
kb=1.0, ke=1.0, ki=0.0, ka=1, phase=0.0, frequency=0.0,
aperture=0.0, n_steps=100, fm_type=1, p_flag=0)` classmethod loads
a single field-map file (`fm_type`: 1 = 1-D, 2 = 2-D electric,
7 = 2-D E+B) and infers `length` from the z table when omitted.

### Source

`linac_gen/elements/field_map.py:141` (constructor), `:210`
(`from_file`),
`linac_gen/io/tracewin_geom.py` (geom decoder),
`linac_gen/io/field_map_reader.py` (file loaders).

For the complete spec see
[`docs/fieldmap_guide.md`](https://github.com/Abhishek-Pathak-90/HELIX/blob/master/docs/fieldmap_guide.md)
in the HELIX repo, which has the full TraceWin-compatibility detail.

## See also

* [FieldMap3D](08_fieldmap3d.md) — full 3-D Cartesian variant.
* [RFGap](06_rfgap.md) — thin-kick alternative.
* PIP-II MEBT worked example —
  uses 4 QWR cavity field maps.

← [RFGap](06_rfgap.md) ·
[Continue to FieldMap3D →](08_fieldmap3d.md)
