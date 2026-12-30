# Networks for groups of superposed field maps

A group of superposed maps ([`SUPERPOSE_MAP`](../03_elements/19_superposedfieldmap.md))
is the slowest element of a multiparticle run: every particle goes through
the sum of the group's maps in steps of about a millimetre, and of 0.1 mm
where the group holds magnets only.  A network trained for the group moves
the beam through it in a few slices instead, with space charge, and gives
the same beam.

## In short

* **For which elements**: every group of `SUPERPOSE_MAP` cards on a straight
  axis: quadrupoles, solenoids, correctors, electrostatic lenses and RF
  cavities in any mixture, several cavities included.
* **In which runs**: multiparticle runs.  Envelope runs and matches keep the
  field maps.
* **Training**: one button in the Surrogates tab, or one command.  It takes
  the lattice and the beam of your project; no other input is needed.
* **After a change of the settings** no new training is needed as long as
  they stay inside the trained ranges.  Outside them the group goes through
  its field maps, and the run says so.
* **Nothing changes** for a run that uses no networks.

The example `examples/superposed_groups` (three triplets of overlapping
quadrupoles with a corrector and a buncher, made-up maps, 5 MeV protons,
20 mA), on a 14-core Mac:

| | Field maps | Networks |
|---|---|---|
| Training, three processes | | 53 s, once |
| Run with 20,000 particles | 17.7 s | 0.3 s |
| Largest difference of σ<sub>x</sub>, σ<sub>y</sub>, bunch length and energy spread along the line | | 0.011 % |

## Try it

```bash
cd examples/superposed_groups
python -m linac_gen.surrogates.cli train-groups line.lgproj
python -m linac_gen.surrogates.cli compare-groups line.lgproj --n-particles 20000 --out compare.png
python -m linac_gen run line.lgproj --mode mp --surrogates auto
```

## How it works

**Slices.**  A run with space charge kicks the beam at fixed places in the
group.  The group is cut there, and halfway between: two slices per kick.
The kicks, the pipe, the scrapers and the diagnostics inside the group stay
HELIX's own.  With `record_substeps` the results have one row inside the group
for every kick; through the field maps they have one for every integration
step.

**What the network gives.**  For every slice, how a particle moves through
it: the motion on the axis, the linear map around it, and the kicks and the
energy change away from the axis up to the third order in x and y.  The
inputs are the settings of the group's maps, a particle's energy and its RF
phase.  Every particle moves with the numbers of its own energy and phase.

**What it learns from.**  From HELIX itself: particles sent through the
group's field maps at random settings.  The network is therefore as right
as the field maps and the steps of your run are, and not better.

**The reference particle** goes through the field maps in the steps of the
run.  The energy and the RF phase behind the group are the same as without
networks, to the last digit.

**What a slice leaves out.**  Inside a slice the phase of a particle has no
term of second order in x and y, and in a group with RF its energy has none in
x·x′ + y·y′.  Close to the axis this is nothing: 0.001° and 0.006 keV within
0.5 mm; 2 to 3 mm from the axis it reaches about 0.04° and 0.2 keV per group.
(Measured with the example's buncher at ten times its field and −40°, where it
accelerates the beam by 0.3 MeV, and a network without errors of its own.)

## What is varied in the training

| What | Range | Command-line option |
|---|---|---|
| Quadrupoles, solenoids, electrostatic lenses | ±20 % of the lattice's value | `--magnets` |
| Amplitude of a cavity | ±20 % of the lattice's value | `--cavities` |
| RF phase of a particle against the lattice's reference | ±80° | `--phase` |
| Phase between two cavities of a group | ±40° of the lattice's | `--between` |
| Corrector | from −4 to +4 mrad, or to twice its setting where that is more | `--corrector-mrad`, `--corrector-factor` |
| Energy of a particle against the reference | ±7 %, or 0.3 of what the group's electric fields can change it by, at any phase, where that is more | `--energy-range` |
| Distance from the axis | two thirds of the pipe's radius, but not more than five sixths of the maps' half width | `--radius` |
| One map only | in parts of the lattice's value (a corrector: its factor) | `--limit FMAP_001=0.5:1.5` |
| Maps on one power supply | changed together | `--tie FMAP_001,FMAP_004` |

* A magnetic map is a corrector when its field on the axis is transverse.  It
  is trained from minus to plus, also when it stands at zero in the lattice.
  A corrector's map that is cut into pieces is one setting, in all the
  groups it reaches into.
* Another map that stands at zero is held at zero.  That includes an electric
  deflector: to train it, give it a value in the lattice and a range that spans
  zero (`--limit NAME=-1:1`).
* A cavity that accelerates moves the beam's energy with its amplitude and
  phase.  Settings that lead out of the trained energies go through the field
  maps; a larger `--energy-range` covers more of them.
* Wider ranges need more samples for the same accuracy (`--samples`;
  1000, and 1500 more per cavity, by default).
* One map with RF and static fields together, and a curved group
  (`SUPERPOSE_MAP_OUT`), cannot have a network.

## How good a network is

Every network is tested after its training, on settings it has not seen: 500
random settings through its slices, and 32 beams of the size the lattice has
there, through the network and through the field maps.  It is used when, behind
the group,

* no beam size (σ<sub>x</sub>, σ<sub>y</sub>) is more than **1 %** off, and
  behind a cavity neither the bunch length nor the energy spread;
* the beam's centre is off by no more than **5 %** of the beam's rms width, in
  x and y, and behind a cavity also in phase and energy.  (A beam narrower than
  1 % of the trained range counts as that wide.)

A network that fails is kept but not used, and the reason is shown.  The
commands list these errors; the table of the window shows the largest one, and
all of them when the pointer rests on it.

The settings of the test are random.  Where every setting stands at the end of
its range at once, the error is larger than the test's: about three times in
the example trained with `--magnets 30` (0.65 % where the test gave 0.19 %).
Train with wider ranges when you work there.

Then compare the whole line, with your own beam and space charge:
**Compare with the field maps** in the Surrogates tab, or `compare-groups`.
It runs the same particles once through the maps and once with the networks
and shows the beam sizes, bunch length, energy spread and emittances along
the line, and their differences.

Emittances differ more than beam sizes, because a few particles far from the
axis weigh more in them.  Look at both.

## When the field maps are used instead

The whole group goes through its field maps, with a warning that names the
reason, when

* a setting is outside its trained range, or a map that was held in the
  training is set to something else;
* the reference's energy or RF phase is outside the trained range;
* the maps themselves, their places in the group or their RF frequency are
  not those of the training.  The contents of the map files count, not their
  names: a moved or renamed file keeps its network, an edited one does not;
* the run has other steps than the training: integration steps per metre and
  space-charge kicks per metre of the Numerics tab (`--step1`, `--step2`);
* the beam is of another species, or the run uses `--one-matrix`;
* the network failed its test, or another version of HELIX trained it and it
  fails a short check against the field maps at its first use.

The beam current, the space-charge mesh, the number of particles, the
distribution and the input Twiss parameters may be anything.

**Single particles** outside the trained range (too far from the axis, or off
in energy or phase) go through the field maps for that slice: in the run's own
steps where the group has an electric field, and in steps of about 1 mm in a
group of magnets only, where the run's own are 0.1 mm.  For particles 10 to
14 mm from the axis of the example's triplets that changes the place by 0.001 mm
and the slope by 0.004 mrad (rms, per group; at most 0.005 mm and 0.02 mrad).
The log of the run says how often.  With `--outside-range network` the network
answers for them too: that saves the time of these passages, and is less
accurate for the halo.

The results file keeps, for every group, which network was used, how many
particles went through the maps, or why the group did
(`provenance/group_networks`).

## In the window

**Surrogates tab → Groups of superposed field maps**:

* The table lists every group of the lattice, its maps, its network with the
  largest error of its test, and **Use**.  A group without a usable network
  says why.
* **Train selected…** and **Train all…** open the ranges of every setting for
  changes, then train in processes of their own; the window stays usable, and
  **Cancel** stops the training.
* **Compare with the field maps** opens the curves of both runs and their
  difference.
* **Particles outside the trained range**: through the field maps (default) or
  by the network.

The networks ticked under **Use** serve the multiparticle runs of the window
from then on, including the parameter scan and the failure and error studies.
The tune footprint, the orbit correction and the Numerics tab's scan of steps
and mesh go through the field maps.  A run, a study and a comparison keep the
networks they started with, whatever is ticked meanwhile.  The ticks are gone
when another lattice or project is opened, when the lattice file is reloaded,
and when HELIX is closed; the networks themselves stay.

## On the command line

```bash
# what is in a lattice, and which groups have a network
python -m linac_gen.surrogates.cli groups line.lgproj
# train: all groups without a network, or some of them
python -m linac_gen.surrogates.cli train-groups line.lgproj
python -m linac_gen.surrogates.cli train-groups line.lgproj --groups SUPERP_002 --cavities 30 --again
# compare with the field maps
python -m linac_gen.surrogates.cli compare-groups line.lgproj --n-particles 20000 --out compare.png
# use them: run, scan, batch, failures, reliability run
python -m linac_gen run line.lgproj --mode mp --surrogates auto
python -m linac_gen scan line.lgproj --mode mp --vary @3.1.kb=16:18:0.5 --surrogates auto --out scan.csv
```

`@3.1.kb` is the factor of the first map in the lattice's third element.
`--surrogates` also takes folders of networks, separated by commas.  Where it
finds no network, the run goes through the field maps and says so.

`--again` trains a group anew; where the ranges are the same, the new network
takes the place of the old one if it passes its test.

`train-groups` ends with 1 when a training fails and its group has no usable
network from before, `compare-groups` when no group used a network.  Input that
cannot be ends both with 2, before anything is trained or tracked.

## In studies

A scan, a batch, a failure study, an error study and a reliability campaign in
multiparticle mode first run the design lattice once with the networks and
once through the field maps, with 10,000 particles.  They use the networks when
the beam sizes, bunch length, energy spread and emittances at the end agree
within 1 %; otherwise the study goes through the field maps and says so.  A
group whose setting leaves its trained range at one point goes through its maps
at that point only.  A group that is outside its range on the design lattice
itself is not used at any point.

The check costs about one run through the field maps, so a study gains from
its second point on.  A batch checks jobs with the same input, steps and
reference particle once.

A network is for the steps it was trained with.  The window's failure study
runs with the default steps (100 integration steps and 50 kicks per metre), its
error study with the steps of the last run (the default steps before the first
one), and its parameter scan with those of the Numerics tab: train with the
steps of the study you want to run.  The Reliability Study window and the
Param Study tab run through the field maps, and so do their engines when a
script calls them (`StudyManager`, `ReliabilityCampaign`); use the command
`reliability run --surrogates auto` for a campaign with networks.  A campaign
makes all its forward runs one way: once some are finished with networks, it
goes on only with that command and the same `--surrogates`.

## From Python

```{.python .skip}
from linac_gen.cli import common
from linac_gen.surrogates import registry
from linac_gen.surrogates.compare import compare_groups
from linac_gen.surrogates.group_training import Ranges, add_beam, places_of, train_groups

lattice, beam, project = common.load_input("line.lgproj")
lattice.step_config = common.make_step_config(project, {})
places = places_of(lattice, common.build_ref(beam))      # the groups, as this run meets them
add_beam(places, lattice, beam)                          # the beam sizes for the networks' test

if __name__ == "__main__":                               # (the training starts processes)
    for place, network, why in train_groups(places, Ranges(magnets=0.3)):
        if network is None:
            print(place.group.name, "has no network:", why)
        else:
            registry.register_group(network, place.group.name)   # from now on in every multiparticle run
    space_charge = common.make_sc_config(beam, project, {})     # the project's mesh
    print(compare_groups(lattice, beam, sc_config=space_charge).summary_text())
```

## Where the networks are

In `linac_gen/surrogates/weights/groups/` under the working directory, one
folder per network (`network.npz`, `metadata.json`).  The metadata hold the
settings and their ranges, the results of the test, the seed and the version of
HELIX.  A network is found by the maps of its group, not by the lattice's file:
an edited lattice, or another one with the same group, finds it too.  Of
several networks for the same maps a group takes the one trained around its own
settings and nearest to the beam's energy, else the newest one that stands for
it.

← [Training guide](05_training_guide.md) ·
[Continue to Appendix A →](../appendices/A_physics_references.md)
