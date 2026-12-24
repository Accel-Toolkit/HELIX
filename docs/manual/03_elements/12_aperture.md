# Aperture

A thin loss-collection element: any particle outside the aperture
(or, for a finger, on its plate) is marked dead and removed from
further tracking.  Used to model
collimators, beam-pipe restrictions, beam dumps, and to count
losses for radiation protection / activation studies.

## TL;DR

| | TraceWin | HELIX |
|---|---|---|
| Keyword | `APERTURE dx dy n` | `Aperture(name, dx, dy, aperture_type)` |
| `dx`, `dy` | half-aperture in x, y (mm); for a finger (`n` = 4, 5) the plate's centre and full width | same |
| `n` | 0 = rectangular, 1 = circular, 2-6 = variants | same |

Aperture types (TraceWin `n` flag):

| `aperture_type` | Shape | Behaviour |
|:---:|---|---|
| 0 | rectangular: `\|x\| ≤ dx and \|y\| ≤ dy` | enforced |
| 1 | **circular**: `x² + y² ≤ dx²` — `dy` is ignored | enforced |
| 2 | pepperpot | **warn + pass-through** (not simulated) |
| 3 | rectangular + beam-fraction adjustment | treated as rectangular |
| 4 | horizontal finger: a plate from `dx − dy/2` to `dx + dy/2` in x | lost if `dx − dy/2 ≤ x ≤ dx + dy/2`; y is not tested |
| 5 | vertical finger: a plate from `dx − dy/2` to `dx + dy/2` in y | lost if `dx − dy/2 ≤ y ≤ dx + dy/2`; x is not tested |
| 6 | ring (annular) | **warn + pass-through** (not simulated) |

There is no elliptical shape — TraceWin's APERTURE card has none,
and the legacy `ELLIPTICAL` constant was removed (type 1 is a
circle of radius `dx`).

### Finger apertures (types 4 and 5)

A finger is a plate that enters the pipe from one side.  `dx` is the
position of the plate's centre and `dy` its full width, both in the
finger's own coordinate: x for type 4, y for type 5.  A particle whose
coordinate lies on the plate is lost; the other coordinate is not
tested.  `APERTURE 7.5 3 5` removes every particle with
6 mm ≤ y ≤ 9 mm, at any x, and nothing at negative y.

* Both edges belong to the plate (`≤` on both sides).
* In the GUI the element inspector labels the two numbers of a finger
  *Centre (dx)* and *Full width (dy)*.
* A zero width removes only a particle exactly on its line; a negative
  width removes nothing.
* This is the rule TraceWin 2.28 applies.  It was checked there with
  test particles on single-card decks: both types with a positive and
  a negative centre and an edge on the axis, and the vertical finger
  also with a plate that contains the axis, a zero width and a
  negative width.  Up to version 1.25.1 HELIX treated a finger as the
  rectangle `|x| ≤ dx`, `|y| ≤ dy`, which cuts a different set of
  particles.

Where a finger is **not** simulated:

* envelope tracking (no aperture card is: see below), the
  differentiable tracker and backward tracking;
* ring mode: the card becomes a marker, and the compile notes say how
  many finger cards were skipped;
* the MAD-X export: no MAD-X collimator has this shape, so the card is
  written as a `MARKER` with a warning (`export --strict` refuses);
* the edge-over-aperture figure of the reliability and failure
  studies: a finger has no half-aperture and is left out.  In an
  envelope-mode study nothing else reads apertures, so such a study
  does not see a finger: check the line with a multiparticle run.

Two things to know when comparing with TraceWin.  A horizontal finger
is one-sided in x, so it depends on the sign of the horizontal orbit:
HELIX and the TraceWin manual write the magnetic x′ kick of a
[steerer](14_steerer.md) with opposite signs.  And an error study
whose alignment errors (`dx`, `dy`) match every element also adds its
draws to an aperture card's own `dx` and `dy`; for a finger that moves
the plate or changes its width.  Restrict the pattern or the element
kinds if that is not wanted.

## Tutorial

A round 20 mm radius aperture:

```python
from linac_gen.elements.aperture import Aperture

ap = Aperture(name="A1", dx=20.0, aperture_type=1)  # circular, radius dx
```

Inside a tracking run, the `Aperture.apply(beam)` step:

1. For each live particle, evaluates the shape predicate.
2. Records the failures as lost (`beam.record_loss(...)` sets
   `beam.lost[i] = True`, so they drop out of `beam.alive_mask`).
3. Updates the recorder's `transmission` array at the next diagnostic
   point.

### Transfer matrix

An `Aperture` is a **passive** zero-length element — its transfer
matrix is the 6×6 identity:

$$
M_{\text{aperture}} = I_{6\times 6}
$$

Surviving particles pass through unchanged; lost particles are
masked from later integration steps.  Envelope tracking ignores
the loss mechanism (it propagates the second moment of the
distribution; an ideal Gaussian has no boundary), so for accurate
transmission you need
[multi-particle tracking](../02_concepts/03_tracking_modes.md).

To see **where** particles were lost, use the per-particle loss
bookkeeping on the beam plus the pipe-radius overlay:

```python
from linac_gen.analysis.aperture_profile import aperture_profile
from linac_gen.core.config import BeamConfig
from linac_gen.core.lattice import Lattice
from linac_gen.core.simulation import Simulation
from linac_gen.distributions.factory import create_beam
from linac_gen.elements.aperture import Aperture
from linac_gen.elements.drift import Drift

lattice = Lattice()
lattice.add(Drift(name="D1", length=300.0, aperture=15.0))
lattice.add(Aperture(name="COLL", dx=2.0, dy=2.0, aperture_type=1))
lattice.add(Drift(name="D2", length=300.0, aperture=15.0))
beam = create_beam(BeamConfig(n_particles=1000, beta_x=8.0, beta_y=8.0),
                   seed=4)
Simulation(lattice, beam).run()

s_mm, rx_mm, ry_mm = aperture_profile(lattice)   # pipe radius vs s
losses = beam.loss_table       # per-particle (s, element) records (property)
```

See [Aperture profile](../09_diagnostics/04_aperture.md) for details.

## API reference

```{.python .skip}
linac_gen.elements.aperture.Aperture(
    name: str,
    dx: float = 0.0,              # half-aperture x (mm); radius for type 1; a finger's centre
    dy: float = 0.0,              # half-aperture y (mm); ≤0 → defaults to dx; a finger's full width, kept as given
    aperture_type: int = 0,       # TraceWin n flag: 0=rect, 1=circular, 2-6=variants
    a: float | None = None,       # legacy alias for dx
    b: float | None = None,       # legacy alias for dy
)
```

| Parameter | Default | Units | Notes |
|---|---|---|---|
| `name` | (required) | — | identifier |
| `dx` | 0.0 | mm | half-aperture in x (radius for type 1; centre of the plate for types 4 and 5) |
| `dy` | 0.0 | mm | half-aperture in y; when ≤ 0, defaults to `dx`; ignored by type 1.  For types 4 and 5: the plate's full width, kept as given (zero and negative included) |
| `aperture_type` | 0 | int | shape code (see TL;DR table) |
| `a`, `b` | None | mm | legacy kwargs, mapped onto `dx` / `dy` |

The check runs in `apply(beam)` (Aperture is a zero-length
`PassiveElement`; it has no `track` method).

### Source

`linac_gen/elements/aperture.py:1`

## See also

* [Drift](01_drift.md) — element `aperture` fields are **enforced**
  by the tracker after every element and inside drifts (exactly, on
  each particle's straight line, with `drift_single_push` on; at
  sub-step bundle ends with it off); use a dedicated `Aperture`
  element for shaped (rectangular/finger) collimators at a point.
  A finger is a one-sided plate, not a narrow rectangle.
* [Aperture profile analysis](../09_diagnostics/04_aperture.md).

← [Multipole](11_multipole.md) ·
[Continue to Marker →](13_marker.md)
