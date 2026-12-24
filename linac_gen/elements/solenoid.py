# linac_gen/elements/solenoid.py
"""Solenoid magnet element: couples x-y motion through Larmor rotation."""
import numpy as np
import math
from linac_gen.elements.base import TransferMapElement
from linac_gen.elements.mixins import Misalignment, FieldError
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.beam import Beam, transport_alive
from linac_gen.core import momentum
from linac_gen.units import FIELD_ZERO_TOL


class Solenoid(TransferMapElement, Misalignment, FieldError):
    """Hard-edge solenoid with coupled x-y transfer matrix.

    Parameters
    ----------
    name : str
        Element name.
    length : float
        Physical length (mm).
    field : float
        On-axis magnetic field B0 (T).
    aperture : float
        Aperture radius (mm), default 0.0 (no aperture check).
    n_steps : int
        Number of integration steps for tracking, default 5.
    """

    # Matrix-affecting params for the opt-in `get_element_matrix(cache=)`
    # path.  Solenoid matrix uses length and effective_field
    # (= field × (1 + field_rel)).
    _cache_keys: tuple[str, ...] = ("length", "field", "field_rel")

    def __init__(self, name: str, length: float, field: float,
                 aperture: float = 0.0,
                 dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                 tilt_deg: float = 0.0,
                 pitch_deg: float = 0.0, yaw_deg: float = 0.0,
                 field_rel: float = 0.0,
                 n_steps: int = 5):
        super().__init__(name=name, length=length, aperture=aperture, n_steps=n_steps)
        self.field = field  # B0 on-axis design field (T)
        self._init_misalignment(dx=dx, dy=dy, dz=dz, tilt_deg=tilt_deg,
                                pitch_deg=pitch_deg, yaw_deg=yaw_deg)
        self._init_field_error(field_rel=field_rel)

    @property
    def effective_field(self) -> float:
        """Design field with the per-seed relative error folded in."""
        return self.field * (1.0 + self.field_rel)

    def transfer_matrix(self, ref: ReferenceParticle, ds: float = None) -> np.ndarray:
        """6x6 transfer matrix for a solenoid section.

        The 4x4 transverse block uses the standard hard-edge solenoid model
        with Larmor rotation. The longitudinal part is drift-like (phase slip).

        Parameters
        ----------
        ref : ReferenceParticle
            Reference particle state.
        ds : float, optional
            Step length (mm). If None, uses self.length.
        """
        L_mm = ds if ds is not None else self.length
        L_m = L_mm * 1e-3
        M = np.eye(6)

        # Longitudinal: same as drift (always present)
        beta = ref.beta
        gamma = ref.gamma
        mass = ref.species.mass
        wl = ref.wavelength
        # Longitudinal phase slip; see drift.py for the β³ derivation.
        M[4, 5] = -360.0 * L_mm / (beta**3 * gamma**3 * mass * wl)

        eff_B = self.effective_field
        if L_m == 0.0 or abs(eff_B) < FIELD_ZERO_TOL:
            # Zero field or zero length: drift-like in transverse
            M[0, 1] = L_m
            M[2, 3] = L_m
            return M

        # Solenoid focusing parameter: k_s = charge * B0 / (2 * brho)
        # brho is always positive (|p/q|); charge_sign handles the direction.
        charge_sign = 1 if ref.species.charge > 0 else -1
        k_s = charge_sign * eff_B / (2 * ref.brho)  # 1/m (signed)

        phi = k_s * L_m  # Larmor angle (rad, signed)
        C = math.cos(phi)
        S = math.sin(phi)

        # 4x4 coupled transverse matrix in lab frame
        # Units: positions in mm, angles in mrad
        # k_s is in 1/m; CS/k_s is in m (mm/mrad); kSC is in 1/m (mrad/mm)
        M[0, 0] = C * C
        M[0, 1] = C * S / k_s      # m  (mm per mrad)
        M[0, 2] = S * C
        M[0, 3] = S * S / k_s      # m

        M[1, 0] = -k_s * S * C     # 1/m (mrad per mm)
        M[1, 1] = C * C
        M[1, 2] = -k_s * S * S     # 1/m
        M[1, 3] = S * C

        M[2, 0] = -S * C
        M[2, 1] = -S * S / k_s     # m
        M[2, 2] = C * C
        M[2, 3] = C * S / k_s      # m

        M[3, 0] = k_s * S * S      # 1/m
        M[3, 1] = -S * C
        M[3, 2] = -k_s * S * C     # 1/m
        M[3, 3] = C * C

        return M

    def track(self, beam: Beam, ds: float = None) -> None:
        """Track beam through solenoid, updating reference and particle coordinates."""
        L = ds if ds is not None else self.length
        beam.ref.s += L
        beam.ref.phi_s += 360.0 * L / (beam.ref.beta * beam.ref.wavelength)
        M = self.transfer_matrix(beam.ref, ds=L)
        if momentum.enabled():
            self._transport_each_momentum(beam, M, L)
        else:
            transport_alive(beam, M)

    def untrack_each_momentum(self, beam: Beam, ref: ReferenceParticle, L_mm: float) -> bool:
        """Exact inverse of the per-particle body over ``L_mm`` (the backtracker's undo of a slice): each
        particle's own 4x4 inverted.  False, doing nothing, when the per-particle push is off or the slice has no
        field (the caller then inverts the matrix)."""
        if not momentum.enabled() or L_mm * 1e-3 == 0.0:
            return False
        saved = beam.ref
        beam.ref = ref
        try:
            if abs(self.effective_field) < FIELD_ZERO_TOL:
                momentum.push_drift(beam, -L_mm)            # no field: the drift's exact undo
            else:
                self._transport_each_momentum(beam, None, L_mm, inverse=True)
        finally:
            beam.ref = saved
        return True

    def _transport_each_momentum(self, beam: Beam, M: np.ndarray, L_mm: float, inverse: bool = False) -> None:
        """The hard-edge solenoid of :meth:`transfer_matrix` with each particle's own momentum
        (``linac_gen.core.momentum``): k_s = q B / (2 Brho) scaled by p_ref / p for each particle -- the push
        TraceWin gives (its particles through a solenoid equal this matrix built at each particle's own energy to
        0.001 urad).  The phase and energy rows are the matrix's ``M``.  ``inverse``: each particle's 4x4 is
        inverted (the backtracker's undo).  (``M`` is not used.)"""
        ref = beam.ref
        L_m = L_mm * 1e-3
        if L_m == 0.0:
            return
        if abs(self.effective_field) < FIELD_ZERO_TOL:
            momentum.push_drift(beam, L_mm)              # no field: a drift with each particle's own time of flight
            return
        alive = ~beam.lost
        P = beam.particles[alive]
        if P.shape[0] == 0:
            return
        charge_sign = 1 if ref.species.charge > 0 else -1
        k = charge_sign * self.effective_field / (2 * ref.brho) * momentum.ref_over_own(ref, P[:, 5])
        phi = k * L_m
        C, S = np.cos(phi), np.sin(phi)
        T = np.empty((len(P), 4, 4))
        T[:, 0, 0], T[:, 0, 1], T[:, 0, 2], T[:, 0, 3] = C * C, C * S / k, S * C, S * S / k
        T[:, 1, 0], T[:, 1, 1], T[:, 1, 2], T[:, 1, 3] = -k * S * C, C * C, -k * S * S, S * C
        T[:, 2, 0], T[:, 2, 1], T[:, 2, 2], T[:, 2, 3] = -S * C, -S * S / k, C * C, C * S / k
        T[:, 3, 0], T[:, 3, 1], T[:, 3, 2], T[:, 3, 3] = k * S * S, -S * C, -k * S * C, C * C
        if inverse:
            T = np.linalg.inv(T)
        out = np.empty_like(P)
        out[:, :4] = np.einsum("nij,nj->ni", T, P[:, :4])
        # the phase: each particle's own speed along the axis, without the longer path of its helix -- as TraceWin
        # (its particles through a solenoid: 2e-4 deg rms from this, 0.03 deg with the helix's path,
        # TraceWin's one-element runs); it depends on the energy alone, so the undo is exact
        out[:, 4] = P[:, 4] + momentum.phase_slip_deg(ref, P[:, 5], -L_mm if inverse else L_mm)
        out[:, 5] = P[:, 5]
        beam.particles[alive] = out
