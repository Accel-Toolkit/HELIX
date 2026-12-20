# linac_gen/elements/rf_gap.py
"""RF gap element: thin kick that accelerates particles and provides transverse RF defocusing."""
import numpy as np
from linac_gen.core.reference import per_beam_degree
from linac_gen.elements.base import ThinKickElement
from linac_gen.elements.mixins import Misalignment, FieldError


class RFFrequencyError(ZeroDivisionError):
    """An RF gap with a voltage would set the reference clock to a frequency
    that is not positive.  A ZeroDivisionError — what the reference particle
    has always raised for a zero frequency — so code that handled that, and
    code that handled only ValueError, sees exactly what it saw before; the
    message now names the gap."""


class RFGap(ThinKickElement, Misalignment, FieldError):
    """Thin RF gap with energy kick, adiabatic damping, and RF defocusing.

    Parameters
    ----------
    name : str
        Element name.
    voltage : float
        Peak voltage V0 (MV).
    phase : float
        Synchronous phase phi_s (deg).
    frequency : float
        RF frequency (MHz).
    ttf : float
        Transit time factor T (dimensionless), default 1.0.
    aperture : float
        Aperture radius (mm), default 0.0 (no aperture check).
    voltage_rel, phase_offset, frequency_offset : float
        Per-seed cavity errors:
          * ``voltage_rel`` — relative amplitude error (V → V·(1+δ))
          * ``phase_offset`` — additive phase error in degrees
          * ``frequency_offset`` — additive frequency error in MHz
    abs_charge : bool
        The charge in the energy gain ``q·V·T·cos(phase)`` and in the RF
        defocusing.  False (default): the signed charge, so a negative beam
        gains at ``phase`` 180°.  True: |q|, as TraceWin does for a GAP card
        and :class:`~linac_gen.elements.ncells.NCells` does — ``phase`` is then
        the synchronous phase of either charge.  The TraceWin reader sets it.
    """

    # Matrix-affecting params for the opt-in `get_element_matrix(cache=)`
    # path.  kick_matrix uses effective_voltage (= voltage × (1+voltage_rel)),
    # effective_phase (= phase + phase_offset), effective_frequency
    # (= frequency + frequency_offset), and ttf.  p_flag governs which
    # phase branch is in effect.
    _cache_keys: tuple[str, ...] = (
        "voltage", "voltage_rel", "phase", "phase_offset",
        "frequency", "frequency_offset", "ttf", "p_flag", "sync_phase_pin",
        "abs_charge",
    )

    # Frozen-phase mode (reliability campaigns; linac_gen/reliability/pins.py).
    # ``sync_phase_pin`` = the reference RF-clock phase (``ref.phi_s``, deg
    # at the reference frequency) at this gap's ENTRANCE on a design pass.
    # While it is set, the gap fires at the design RF phase instead of at
    # the deck's synchronous phase: a reference that arrives off-design
    # (an upstream cavity down) sees the clock slip as a phase error,
    # exactly as a field-map cavity does through its clock pin.  None (the
    # class default) = today's arithmetic, untouched; ``_entry_phi_s`` is
    # the clock the last pass saw (the correction of a SET_BEAM_PHASE_ERROR
    # card included), which the harvester reads.  Unlike
    # TraceWin's ``p_flag``, this is not a deck setting.
    sync_phase_pin: float | None = None
    _entry_phi_s: float | None = None

    # The signed charge, for a gap pickled before the attribute existed too.
    abs_charge: bool = False

    # Multibunch hybrid-replay channel (linac_gen/train/replay.py):
    # static transverse HOM kick [mrad] consumed once at element ENTRY
    # by the Tracker, applied to every alive particle.  Class-level
    # default 0.0 = inert (normal runs bit-identical); set only by the
    # M6 replay override transport and cleared by its teardown.
    hom_kick_x: float = 0.0
    hom_kick_y: float = 0.0

    def __init__(self, name: str, voltage: float, phase: float, frequency: float,
                 ttf: float = 1.0, aperture: float = 0.0,
                 p_flag: int = 0,
                 dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                 tilt_deg: float = 0.0,
                 pitch_deg: float = 0.0, yaw_deg: float = 0.0,
                 voltage_rel: float = 0.0,
                 phase_offset: float = 0.0,
                 frequency_offset: float = 0.0,
                 abs_charge: bool = False):
        super().__init__(name=name, aperture=aperture)
        self.voltage = voltage      # design peak voltage V0 (MV)
        self.phase = phase          # design synchronous phase phi_s (deg)
        self.frequency = frequency  # design RF frequency (MHz)
        self.ttf = ttf              # transit time factor T (dimensionless)
        self.p_flag = p_flag        # TraceWin phase-mode flag (0 rel / 1 abs / ...)
        self.abs_charge = bool(abs_charge)      # the gain takes |q| (a TraceWin GAP card)
        self._init_misalignment(dx=dx, dy=dy, dz=dz, tilt_deg=tilt_deg,
                                pitch_deg=pitch_deg, yaw_deg=yaw_deg)
        self._init_field_error(voltage_rel=voltage_rel,
                               phase_offset=phase_offset,
                               frequency_offset=frequency_offset)

    @property
    def effective_voltage(self) -> float:
        return self.voltage * (1.0 + self.voltage_rel)

    @property
    def effective_phase(self) -> float:
        return self.phase + self.phase_offset

    @property
    def effective_frequency(self) -> float:
        return self.frequency + self.frequency_offset

    def force_charge(self, species) -> int:
        """The charge state the gain and the RF defocusing take: ``species``'
        own, or its absolute value (``abs_charge``)."""
        return abs(species.charge) if self.abs_charge else species.charge

    def _operating_phase(self, ref) -> float:
        """The phase the gap fires at (deg): the effective synchronous
        phase, plus — only while ``sync_phase_pin`` is set — the reference
        clock's slip against the design pass, wrapped to ±180°; with
        ``p_flag`` 1 (a GAP card's P = 1, an absolute phase) the RF clock
        minus the effective phase, as TraceWin fires it and as an NCELLS with
        P = 1.  The pin is in degrees at the reference frequency before a jump
        of the gap's own, and the slip is put on the gap's clock.  The two
        engines make such a jump at different points, so the reliability pin
        harvest (``linac_gen.reliability.pins``) refuses it."""
        # SET_BEAM_PHASE_ERROR: its RF shift moves the phase every gap's beam
        # sees; its correction moves the clock, which only a pinned or an
        # absolute gap reads
        shift = self.rf_shift_deg(ref)
        pin = self.sync_phase_pin
        if self.p_flag == 1:
            return self._clock_scale(ref) * self._clock(ref) - self._absolute_phase(ref) + shift
        if pin is None:
            return self.effective_phase + shift
        slip = self._clock_scale(ref) * (self._clock(ref) - float(pin))
        return self.effective_phase + shift + ((slip + 180.0) % 360.0 - 180.0)

    def _absolute_phase(self, ref) -> float:
        """The phase of a ``p_flag`` 1 gap in degrees of its own frequency.  The
        card's counts in degrees of the input beam's, as in TraceWin 2.28: behind
        a ``FREQ`` change it is multiplied by the ratio of the two.  A phase
        error is in the gap's degrees."""
        f = self.frequency if self.frequency > 0 else ref.frequency
        return self.phase * per_beam_degree(ref, f) + self.phase_offset

    @staticmethod
    def _clock(ref) -> float:
        """The RF clock ω·t at ``ref`` (deg), the correction of a
        SET_BEAM_PHASE_ERROR included."""
        return float(ref.phi_s) + float(getattr(ref, "rf_rephase", 0.0))

    def _clock_scale(self, ref) -> float:
        """Degrees of the clock the gap runs on per degree of ``ref``'s: not 1
        where the gap still has to make a jump of its own."""
        f_eff = self.effective_frequency
        if f_eff > 0 and f_eff != ref.frequency and hasattr(ref, "clock_scale"):
            return ref.clock_scale(self.frequency if self.frequency > 0 else f_eff, f_eff)
        return 1.0

    def rf_shift_deg(self, ref) -> float:
        """SET_BEAM_PHASE_ERROR's RF shift in force at this gap, in degrees of
        the clock the gap runs on.  The shift is a time: a gap with a clock of
        its own reads it before its jump in the tracker and the matrix walks
        and after it in the envelope, so it is put on the gap's clock here."""
        shift = float(getattr(ref, "rf_shift", 0.0))
        return shift * self._clock_scale(ref) if shift else shift

    def apply_kick(self, beam) -> None:
        """Apply energy kick, adiabatic damping, and RF defocusing to beam."""
        ref = beam.ref
        charge = self.force_charge(ref.species)    # integer charge state (e.g. +1 or -1)
        mass = ref.species.mass        # MeV/c^2
        # Effective values include per-seed cavity errors (voltage_rel,
        # phase_offset, frequency_offset).  All physics below uses them.
        self._entry_phi_s = self._clock(ref)
        eff_V = self.effective_voltage
        eff_phase = self._operating_phase(ref)
        eff_freq = self.effective_frequency

        phi_s_rad = eff_phase * np.pi / 180.0

        # Save old momentum for adiabatic damping
        bg_old = ref.bg

        # Synchronous energy gain
        dW_sync = charge * eff_V * self.ttf * np.cos(phi_s_rad)  # MeV

        # Update reference particle energy and frequency
        ref.w_kin += dW_sync
        # A clock change of its own, as a FREQ card makes it: beam.particles[:,4]
        # and ref.phi_s are in degrees of the clock, so both scale by f_new/f_old.
        if eff_freq > 0 and eff_freq != ref.frequency:
            beam.particles[beam.alive_mask, 4] *= ref.switch_clock(
                self.frequency if self.frequency > 0 else eff_freq, eff_freq)
        bg_new = ref.bg

        # --- Particle kicks (alive particles only) ---
        alive = beam.alive_mask
        dphi = beam.particles[alive, 4]  # phase deviation (deg)
        phi_i_rad = phi_s_rad + dphi * np.pi / 180.0

        # Energy deviation kick: difference from synchronous gain
        dW_i = (charge * eff_V * self.ttf * np.cos(phi_i_rad)
                - charge * eff_V * self.ttf * np.cos(phi_s_rad))
        beam.particles[alive, 5] += dW_i

        # Adiabatic damping of transverse slopes
        damping = bg_old / bg_new
        beam.particles[alive, 1] *= damping  # x' (mrad)
        beam.particles[alive, 3] *= damping  # y' (mrad)

        # RF defocusing (applied after damping)
        #   k_rf = -pi * q * V0 * T * sin(phi_s) / (m * bg^3 * lambda)
        #
        # Convention note: we evaluate bg at the POST-acceleration reference
        # state (bg_new) and use the post-acceleration RF wavelength.  This
        # choice ("kick after acceleration") matches several linac codes but
        # differs from conventions that use pre-gap bg or the geometric mean
        # sqrt(bg_old * bg_new).  The difference is ~(Delta bg / bg)^3 per
        # gap; for typical proton linacs (bg changes <1% per gap) it is well
        # below tracking tolerances.  Do not change without updating
        # test_rf_defocusing_magnitude -- it locks in this formula.
        wl = ref.wavelength  # mm (now consistent with the effective frequency)
        k_rf = (-np.pi * charge * eff_V * self.ttf * np.sin(phi_s_rad)
                / (mass * bg_new**3 * wl))
        beam.particles[alive, 1] += k_rf * beam.particles[alive, 0] * 1e3  # mrad
        beam.particles[alive, 3] += k_rf * beam.particles[alive, 2] * 1e3  # mrad

    def inverse_kick(self, beam, ref_entry) -> None:
        """Exactly undo :meth:`apply_kick` (backward tracking).

        Called with ``beam.ref`` still holding the gap's EXIT reference
        state (post-acceleration bg, effective frequency) and
        ``ref_entry`` the recorded ENTRANCE state from the forward
        replay table.  Operations run in the exact reverse of the
        forward order:

            forward:  ① ref dW_sync  ② dphi ×= f_new/f_old, ref.freq=f_new
                      ③ per-particle dW at post-rescale dphi
                      ④ damping ×(bg_old/bg_new)  ⑤ defocus (bg_new, λ_new)
            inverse:  ⑤⁻¹ subtract defocus (same k_rf: bg_new, λ_new)
                      ④⁻¹ divide damping
                      ③⁻¹ subtract dW at CURRENT dphi (still post-rescale —
                          the forward kick read exactly these values, and
                          steps ③④⑤ never modify dphi)
                      ②⁻¹ dphi ×= f_entry/eff_freq
            (the caller then restores beam.ref from the replay table,
             which is ①⁻¹.)
        """
        ref = beam.ref                       # EXIT state
        charge = self.force_charge(ref.species)
        mass = ref.species.mass
        eff_V = self.effective_voltage
        eff_phase = self._operating_phase(ref_entry)   # the entrance clock
        eff_freq = self.effective_frequency

        phi_s_rad = eff_phase * np.pi / 180.0
        bg_new = ref.bg                      # post-acceleration
        bg_old = ref_entry.bg                # pre-acceleration (table)

        alive = beam.alive_mask

        # ⑤⁻¹ RF defocus — identical k_rf formula (bg_new + the exit
        # wavelength, which ref still carries).
        wl = ref.wavelength
        k_rf = (-np.pi * charge * eff_V * self.ttf * np.sin(phi_s_rad)
                / (mass * bg_new**3 * wl))
        beam.particles[alive, 1] -= k_rf * beam.particles[alive, 0] * 1e3
        beam.particles[alive, 3] -= k_rf * beam.particles[alive, 2] * 1e3

        # ④⁻¹ adiabatic damping
        damping = bg_old / bg_new
        beam.particles[alive, 1] /= damping
        beam.particles[alive, 3] /= damping

        # ③⁻¹ per-particle energy kick at the CURRENT (post-rescale) dphi
        dphi = beam.particles[alive, 4]
        phi_i_rad = phi_s_rad + dphi * np.pi / 180.0
        dW_i = (charge * eff_V * self.ttf * np.cos(phi_i_rad)
                - charge * eff_V * self.ttf * np.cos(phi_s_rad))
        beam.particles[alive, 5] -= dW_i

        # ②⁻¹ FREQ-jump rescale back to the entrance frequency
        f_entry = ref_entry.frequency
        if eff_freq > 0 and eff_freq != f_entry:
            beam.particles[alive, 4] *= f_entry / eff_freq

    def _keeps_clock(self, ref) -> bool:
        """True when the gap has no frequency of its own (not positive) and no
        voltage — a cavity whose RF settings live elsewhere, e.g. a MAD-X
        RFCAVITY with no VOLT, FREQ or HARMON: it does nothing and the
        reference clock stays as it is (multiparticle runs always did so).
        With a voltage, raise :class:`RFFrequencyError` before anything is
        changed (the reference particle used to fail deep inside, half
        updated, on ``wavelength = c / f``)."""
        f = self.effective_frequency
        if f > 0 or f == ref.frequency:
            return False
        if self.effective_voltage == 0.0:
            return True
        raise RFFrequencyError(
            f"RF gap {self.name!r} has no frequency ({f} MHz): give the cavity a "
            "frequency (FREQ), or a harmonic number in a ring deck")

    def advance_ref(self, ref) -> None:
        """Update reference energy and frequency for envelope/matrix tracking."""
        keep_clock = self._keeps_clock(ref)
        charge = self.force_charge(ref.species)
        self._entry_phi_s = self._clock(ref)
        phi_s_rad = self._operating_phase(ref) * np.pi / 180.0
        dW_sync = charge * self.effective_voltage * self.ttf * np.cos(phi_s_rad)
        ref.w_kin += dW_sync
        if self.effective_frequency != ref.frequency and not keep_clock:
            ref.switch_clock(self.frequency if self.frequency > 0 else self.effective_frequency,
                             self.effective_frequency)

    def kick_matrix(self, ref) -> np.ndarray:
        """Linearized 6x6 matrix for envelope mode.

        Does NOT modify the reference particle (uses a copy for computing
        post-acceleration quantities).
        """
        keep_clock = self._keeps_clock(ref)
        M = np.eye(6)
        charge = self.force_charge(ref.species)
        mass = ref.species.mass
        eff_V = self.effective_voltage
        eff_phase = self._operating_phase(ref)
        eff_freq = self.effective_frequency
        phi_s_rad = eff_phase * np.pi / 180.0

        # Compute post-acceleration bg using a copy (don't modify ref)
        bg_old = ref.bg
        dW_sync = charge * eff_V * self.ttf * np.cos(phi_s_rad)
        ref_copy = ref.copy()
        ref_copy.w_kin += dW_sync
        if eff_freq != ref_copy.frequency and not keep_clock:
            ref_copy.frequency = eff_freq
        bg_new = ref_copy.bg
        wl = ref_copy.wavelength  # mm

        damping = bg_old / bg_new

        # RF defocusing strength
        k_rf = (-np.pi * charge * eff_V * self.ttf * np.sin(phi_s_rad)
                / (mass * bg_new**3 * wl))

        # Transverse: damping + RF defocusing
        M[1, 1] = damping                          # x' adiabatic damping
        M[3, 3] = damping                          # y' adiabatic damping
        M[1, 0] = k_rf * 1e3                          # RF defocusing in x (mrad/mm)
        M[3, 2] = k_rf * 1e3                          # RF defocusing in y

        # Longitudinal: the full gap map is K·D, mirroring apply_kick's
        # operation order — the FREQ-jump phase rescale D (dphi is stored
        # in degrees-at-ref.frequency, so a jump re-expresses it by
        # r = f_new/f_old) happens BEFORE the energy shear K reads dphi:
        #     D = diag(…, r, 1),   K = [[1, 0], [k_phi_W, 1]]  (dphi, dW)
        #     K·D → M[4,4] = r,  M[5,4] = k_phi_W · r
        # r = 1 whenever the caller's ref is already at the gap frequency
        # (the envelope pre-rescales σ and updates ref.frequency before
        # requesting this matrix, so it composes its own D exactly once;
        # matrix tracking calls at the entry frequency and needs K·D).
        # dW = q*V0*T*cos(phi_s + dphi) - q*V0*T*cos(phi_s)
        #    ~ -q*V0*T*sin(phi_s) * dphi_rad
        #    = -q*V0*T*sin(phi_s) * dphi_deg * pi/180
        r = 1.0
        if eff_freq > 0 and ref.frequency > 0 and eff_freq != ref.frequency:
            r = eff_freq / ref.frequency
        M[4, 4] = r
        M[5, 4] = (-charge * eff_V * self.ttf * np.sin(phi_s_rad)
                   * np.pi / 180.0) * r

        return M
