"""ReferenceParticle: synchronous particle state tracking."""
import math
import warnings

from linac_gen.core.particle import Particle
from linac_gen.core.constants import C_LIGHT


def whole_ratio(frequency: float, f_beam: float) -> tuple[int, float] | None:
    """``(n, off)`` for a cavity frequency that is ``n`` times the beam's (``-n``: the
    beam's is n times the cavity's) but for the relative error ``off``; None where no
    whole number comes near: the bunches of such a beam meet the cavity at other phases,
    so its frequency was mistyped or never set."""
    if frequency <= 0.0 or f_beam <= 0.0:
        return None
    up = frequency >= f_beam
    ratio = frequency / f_beam if up else f_beam / frequency
    n = round(ratio)
    off = ratio / n - 1.0
    if abs(off) > 1e-6 and (n > 30 or abs(ratio - n) >= 0.01):
        return None
    return (n, off) if up or n == 1 else (-n, off)


def per_beam_degree(ref, frequency: float) -> float:
    """What the phase of a GAP or NCELLS card with P = 1 is multiplied by in a cavity at
    ``frequency`` (MHz): the card counts in degrees of the input beam's RF, as in
    TraceWin 2.28 (measured 2026-12-20).  1 for a reference that does not know its beam,
    and where the beam's frequency does not fit the cavity's (:func:`whole_ratio`): a
    frequency is often HELIX's default, which nobody set.  Said once per run."""
    f_beam = float(getattr(ref, "f_beam", 0.0) or 0.0)
    if f_beam <= 0.0 or frequency <= 0.0 or frequency == f_beam:
        return 1.0
    if whole_ratio(frequency, f_beam) is None:
        _say_once(ref, ("misfit", frequency),
                  f"the beam frequency {f_beam:g} MHz does not fit the {frequency:g} MHz of a cavity with an "
                  "absolute phase (GAP or NCELLS with P = 1), so that phase is taken in the cavity's own degrees.  "
                  "Set the beam frequency: TraceWin counts the phase in its degrees.")
        return 1.0
    k = float(frequency) / f_beam
    _say_once(ref, ("degrees", frequency),
              f"absolute phases (GAP and NCELLS with P = 1) count in degrees of the beam frequency, {f_beam:g} MHz, "
              f"as in TraceWin: at {frequency:g} MHz they are multiplied by {k:.6g}.")
    return k


def _say_once(ref, key, text: str) -> None:
    """Warn once for ``ref`` and all its copies: a run asks at every gap."""
    told = getattr(ref, "_told", None)
    if told is not None:
        if key in told:
            return
        told.add(key)
    warnings.warn(text, stacklevel=4)


class ReferenceParticle:
    """Tracks the synchronous particle's absolute state through the lattice."""
    #: Of a beam's reference: which beam, the place, and what RF has done to it up to there (core/bunching.py: Note).
    bunching = None

    def __init__(self, species: Particle, w_kin: float, frequency: float,
                 phi_s: float = 0.0, s: float = 0.0):
        self.species = species
        self._frequency = frequency
        self._clock = frequency       # the machine clock phi_s is counted on
        # The frequency set for the input beam, which FREQ cards leave alone: the degrees
        # the absolute phase (P = 1) of a GAP or NCELLS card counts in.
        self.f_beam = frequency
        self._told: set = set()       # what a run has said about it; shared by the copies
        self.phi_s = phi_s
        self.s = s
        # SET_BEAM_PHASE_ERROR's RF shift (deg of the clock): added to the phase every
        # following cavity's beam sees; and its correction at a Dp = 0 card (an error
        # study's: the error-free arrival minus the seed's), added to the clock the
        # cavities that see the arrival read (relative-phase cavities read clock
        # differences, in which it cancels).  The beam's own phase, phi_s, is not touched.
        self.rf_shift = 0.0
        self.rf_rephase = 0.0
        self._w_kin = w_kin
        self._update_derived()

    @property
    def w_kin(self) -> float:
        return self._w_kin

    @w_kin.setter
    def w_kin(self, value: float) -> None:
        self._w_kin = value
        self._update_derived()

    @property
    def frequency(self) -> float:
        """RF frequency (MHz)."""
        return self._frequency

    @frequency.setter
    def frequency(self, value: float) -> None:
        self._frequency = value
        self._clock = value
        self._update_derived()

    def switch_clock(self, f_new: float, f_effective: float | None = None, quiet: bool = False) -> float:
        """Change the machine clock to ``f_new`` at this instant, as a FREQ card does.

        ``phi_s`` is ω·t in degrees of the machine clock, so the same instant reads
        ``phi_s · f_new / f_old`` on the new one.  An element whose oscillator runs
        at ``f_effective`` instead (an LLRF frequency offset) beats against that
        clock from its own entrance: the reference then runs at ``f_effective``
        while ``phi_s`` stays counted on the clock.  Returns the ratio of the
        reference's frequencies, by which the particles' Δφ scale; 1 when nothing
        moves.  A clock that was not set is simply set, and a frequency that is not
        positive changes nothing.  A frequency that nearly fits the beam's, but not
        quite, is said once per run, unless ``quiet``."""
        f_new = float(f_new)
        f_eff = f_new if f_effective is None else float(f_effective)
        old = float(self._frequency or 0.0)
        if f_eff <= 0.0 or (f_eff == old and f_new == self._clock):
            return 1.0
        if old <= 0.0:
            self.frequency = f_eff
            self._clock = f_new if f_new > 0.0 else f_eff
            return 1.0
        clock = float(self._clock or 0.0)
        if f_new > 0.0 and clock > 0.0 and f_new != clock:
            n, off = (None if quiet else whole_ratio(f_new, float(self.f_beam or 0.0))) or (1, 0.0)
            if abs(off) > 1e-4:
                fits = ("the beam frequency" if n == 1 else f"{n} times the beam frequency" if n > 1
                        else f"the beam frequency divided by {-n}")
                _say_once(self, ("near", f_new),
                          f"the RF frequency {f_new:g} MHz is not quite {fits}, {self.f_beam:g} MHz: "
                          f"{100.0 * abs(off):.3f} % off.  Usually one of the two is mistyped.")
            self.phi_s = self.phi_s * (f_new / clock)
            # the RF shifts are times too, counted on the clock
            self.rf_shift = self.rf_shift * (f_new / clock)
            self.rf_rephase = self.rf_rephase * (f_new / clock)
        ratio = f_eff / old
        self._frequency = f_eff
        self._clock = f_new if f_new > 0.0 else f_eff
        self._update_derived()
        return ratio

    def clock_scale(self, f_new: float, f_effective: float | None = None) -> float:
        """The factor :meth:`switch_clock` ``(f_new, f_effective)`` would scale
        ``phi_s`` and the RF shifts by, changing nothing: for an element that
        reads a phase before it makes its own clock jump."""
        f_new = float(f_new)
        f_eff = f_new if f_effective is None else float(f_effective)
        old = float(self._frequency or 0.0)
        clock = float(self._clock or 0.0)
        if f_eff <= 0.0 or old <= 0.0 or (f_eff == old and f_new == self._clock):
            return 1.0
        if f_new > 0.0 and clock > 0.0 and f_new != clock:
            return f_new / clock
        return 1.0

    def _update_derived(self) -> None:
        mass = self.species.mass
        # Compute gamma-1 directly to avoid catastrophic cancellation when
        # gamma is very close to 1 (sub-MeV ion injection). The identity
        # beta*gamma = sqrt((gamma-1)*(gamma+1)) then gives beta = bg/gamma
        # without ever subtracting 1 - 1/gamma^2.
        gamma_minus_one = self._w_kin / mass
        self.gamma = 1.0 + gamma_minus_one
        self.bg = math.sqrt(gamma_minus_one * (self.gamma + 1.0))
        self.beta = self.bg / self.gamma
        p_ev = mass * self.bg * 1e6
        # brho uses abs(charge) — always positive magnetic rigidity.
        # Charge sign effects are handled by elements (e.g., quadrupole
        # uses species.charge to determine focusing/defocusing direction).
        self.brho = p_ev / (C_LIGHT * abs(self.species.charge))
        self.wavelength = C_LIGHT / (self._frequency * 1e6) * 1000.0

    def copy(self) -> "ReferenceParticle":
        new = ReferenceParticle(
            species=self.species, w_kin=self._w_kin,
            frequency=self._frequency, phi_s=self.phi_s, s=self.s,
        )
        new._clock = self._clock
        new.f_beam = self.f_beam
        new._told = self._told
        new.rf_shift = self.rf_shift
        new.rf_rephase = self.rf_rephase
        new.bunching = self.bunching
        return new
