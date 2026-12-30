# Networks for groups of superposed field maps

A short proton line whose magnets and buncher overlap, given as field maps: the
smallest complete example for training networks and tracking with them.

| file | what it is |
|---|---|
| `line.lgproj` | the project: beam, steps, space charge; open this in the GUI |
| `line.dat` | the lattice: three groups of `SUPERPOSE_MAP` cards |
| `quad.*`, `steerer.*` | static magnetic maps (three components) of a quadrupole and of a corrector |
| `gap.edz` | electric field on the axis of a buncher |
| `make_maps.py` | writes the maps |

It is not a real machine.  The maps are simple formulas (`make_maps.py`), and
the line was matched by hand: 5 MeV protons, 350 MHz, 20 mA, 1.5 m.

* Triplet 1: three quadrupoles, and a corrector (at zero) inside the middle one.
* Triplet 2: a buncher overlapping the first of three quadrupoles.
* Triplet 3: three quadrupoles.

## Command line

```bash
cd examples/superposed_groups
# the groups, and which of them have a network
python -m linac_gen.surrogates.cli groups line.lgproj
# train the three networks (about a minute)
python -m linac_gen.surrogates.cli train-groups line.lgproj
# the same beam through the field maps and with the networks
python -m linac_gen.surrogates.cli compare-groups line.lgproj --n-particles 20000 --out compare.png
# a run with the networks
python -m linac_gen run line.lgproj --mode mp --surrogates auto
# a scan of a quadrupole of the first triplet with them: map 1 of the line's element 3
python -m linac_gen scan line.lgproj --mode mp --vary @3.1.kb=15:19:0.5 --surrogates auto --out scan.csv
```

The networks are saved in `linac_gen/surrogates/weights/groups/` under the
folder you work in.

## GUI

Open `line.lgproj`, then **Surrogates → Groups of superposed field maps →
Train all…**, tick **Use**, and run.

The manual: *ML Surrogates → Groups of superposed field maps*.
