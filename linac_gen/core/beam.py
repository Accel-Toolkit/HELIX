"""Beam class: particle ensemble with reference state."""
import numpy as np
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.particle import Particle

X, XP, Y, YP, DPHI, DW = 0, 1, 2, 3, 4, 5

LOSS_DTYPE = np.dtype([
    ("particle_id", np.int32),
    ("s", np.float64),
    ("x", np.float64),
    ("y", np.float64),
    ("energy", np.float64),
    ("element_name", "U32"),
])

#: Per-particle record of ions a stripper foil did NOT convert (state
#: ``"H-"`` / ``"H0"``) or that missed the foil (``"missed"``).  A separate
#: table from the loss record on purpose: these particles are not lost in
#: the line, so transmission and the loss-power accounting stay honest.
UNSTRIPPED_DTYPE = np.dtype([
    ("particle_id", np.int32),
    ("x", np.float64),
    ("y", np.float64),
    ("energy", np.float64),
    ("state", "U8"),
    ("element_name", "U32"),
])

class Beam:
    #: True for the probe particles a field map's linear matrix is built from: a static magnetic map pushes them with
    #: the small-angle step, its derivative on the axis (elements/field_map.py, ``exact_static_b``).
    linear_probe = False

    def __init__(self, ref: ReferenceParticle, n_particles: int, current: float,
                 duty_cycle: float = 100.0):
        """Particle ensemble with a reference state.

        Parameters
        ----------
        ref : ReferenceParticle
            Synchronous reference.
        n_particles : int
            Number of macroparticles to allocate.
        current : float
            **Peak** bunch current (mA).  This is the quantity the space-charge
            solver uses.  For CW operation (``duty_cycle == 100``) it is also
            the time-averaged current.
        duty_cycle : float, optional
            Pulse duty cycle in percent (default 100, i.e. CW).  Drives
            :attr:`average_current` but does **not** affect tracking.
        """
        self.ref = ref
        self.current = current                # mA, peak
        self.duty_cycle = duty_cycle          # %
        self.particles = np.zeros((n_particles, 6), dtype=np.float64)
        self.lost = np.zeros(n_particles, dtype=bool)
        # Seed the distribution was generated with (create_beam), or None;
        # an unseeded foil draws its kicks from it (elements/foil.py).
        self.seed = None
        self._loss_list: list = []
        self._unstripped_list: list = []
        # DC / continuous-beam flag.  ``False`` means a normal bunched
        # beam — all existing code paths assume this.  ``True`` means
        # pre-RFQ ion-source / LEBT: uniform phase, 4-D tracking, 2-D
        # analytic SC kick.  Flipped automatically by the tracker when
        # the beam encounters its first RF bunching element.
        self.continuous: bool = False
        # Bunch repetition frequency [MHz] — fixed by the upstream RFQ /
        # buncher and constant downstream of it.  Captured at beam
        # creation from ref.frequency so SC kicks at FREQ-jump boundaries
        # (e.g. MEBT 162.5 → SSR1 325 MHz) keep using the bunch's actual
        # repetition rate for Q = I / f_bunch, independent of cavity freq.
        self.bunch_frequency: float = float(ref.frequency)
        # Set by the tracker at the DC → bunched transition, and only
        # when the element doing the bunching is a TIME-VARYING RF one:
        # this beam was injected DC and has been bunched, i.e. it is one
        # period of a bunch TRAIN.  A beam born bunched never gets this
        # marker, and neither does one that merely passed a static
        # electrostatic column (einzel lens, extraction gap), which
        # cannot bunch anything.
        self.bunch_train: bool = False
        # The rate at which those bunches are produced [MHz] — the RF
        # clock of the element that did the bunching, captured at the
        # same moment.  This is the fold period for periodic phase
        # coordinates, and it is NOT ``bunch_frequency``: that one comes
        # from the beam config (or a .dst header) and only coincides
        # when the config frequency happens to equal the buncher's.
        self.bunch_train_frequency: float = 0.0
        # Opt-in periodic phase coordinates (see BeamConfig.periodic_
        # phase).  Honoured by the tracker only together with
        # ``bunch_train``; declared here — not added dynamically —
        # because cli/backtrack.py rebuilds a Beam by hand and must
        # copy it explicitly.
        self.periodic_phase: bool = False

    @property
    def average_current(self) -> float:
        """Time-averaged current (mA) = peak * duty_cycle / 100."""
        return self.current * self.duty_cycle / 100.0

    @property
    def alive_current(self) -> float:
        """Peak current (mA) of the particles still in the beam.  A lost particle
        takes its charge with it (``pic/macrocharge.py``), so a file holding only the
        alive ones needs this current to keep each particle's charge."""
        if self.n_particles == 0:
            return 0.0
        if self.n_alive == self.n_particles:
            return self.current
        return self.current * self.n_alive / self.n_particles

    @property
    def n_particles(self) -> int:
        return self.particles.shape[0]

    @property
    def n_alive(self) -> int:
        return int(np.count_nonzero(~self.lost))

    @property
    def alive_mask(self) -> np.ndarray:
        return ~self.lost

    @property
    def alive_particles(self) -> np.ndarray:
        return self.particles[self.alive_mask]

    @property
    def species(self) -> Particle:
        return self.ref.species

    @property
    def frequency(self) -> float:
        return self.ref.frequency

    def record_loss(self, particle_id: int, s: float, element_name: str, w_ref: float | None = None) -> None:
        """Mark a particle lost at ``s`` (mm) and note its place and kinetic energy.  ``w_ref``: the reference energy
        (MeV) its offset counts from, when that is not ``self.ref``'s (backwards the reference stands at the exit of
        the element until the element is undone)."""
        if self.lost[particle_id]:
            return  # already lost, don't duplicate
        self.lost[particle_id] = True
        p = self.particles[particle_id]
        self._loss_list.append((
            particle_id, s, p[X], p[Y],
            (self.ref.w_kin if w_ref is None else w_ref) + p[DW], element_name,
        ))

    @property
    def loss_table(self) -> np.ndarray:
        if not self._loss_list:
            return np.array([], dtype=LOSS_DTYPE)
        return np.array(self._loss_list, dtype=LOSS_DTYPE)

    def record_unstripped(self, particle_ids, state: str,
                          element_name: str) -> None:
        """Record alive particles a foil left unconverted (``state``
        ``"H-"`` / ``"H0"``) or that missed it (``"missed"``); they stay
        alive — see :data:`UNSTRIPPED_DTYPE`."""
        ids = np.asarray(particle_ids, dtype=np.int64)
        if ids.size == 0:
            return
        w = self.ref.w_kin
        for pid in ids:
            p = self.particles[pid]
            self._unstripped_list.append(
                (int(pid), p[X], p[Y], w + p[DW], state, element_name))

    @property
    def unstripped_table(self) -> np.ndarray:
        if not self._unstripped_list:
            return np.array([], dtype=UNSTRIPPED_DTYPE)
        return np.array(self._unstripped_list, dtype=UNSTRIPPED_DTYPE)


def transport_alive(beam: "Beam", M: np.ndarray) -> None:
    """``particles[alive] = (M @ particles[alive].T).T``: the matrix M
    applied to the particles still in the beam.  With none lost and a
    C-contiguous array the product is formed on the array itself instead of
    on a masked copy -- the same BLAS call on the same layout (the copy is
    C-contiguous too), so the same bits (as Drift.track does), without
    copying the array out and back in."""
    P = beam.particles
    alive = ~beam.lost
    if (P.flags.c_contiguous and alive.dtype == np.bool_
            and alive.shape == P.shape[:1] and alive.all()):
        P[:] = (M @ P.T).T
    else:
        P[alive] = (M @ P[alive].T).T
