"""Step-by-step differentiable (PyTorch autograd) particle tracker.

The existing differentiable path
(:func:`linac_gen.tracking.torch_tracking.compute_transfer_matrix_torch`)
pre-composes every element matrix into one 6x6 and applies it once. That is
incompatible with space charge: the SC kick depends on the *evolving*
distribution, so the beam must be advanced element by element with the kicks
interleaved.

:func:`track_beam_torch_stepwise` walks the lattice, applies each element's
torch transfer matrix to the beam tensor and — when a ``SpaceChargeConfig``
is supplied — interleaves the differentiable PIC space-charge kick with a
2nd-order Strang split. The whole forward pass is one autograd graph, so a
scalar formed from the tracked beam is differentiable with respect to
tunable element parameters.

Scope: the five element types of :mod:`linac_gen.tracking.torch_tracking`
(drift / quad / solenoid / dipole / edge).  Accelerating elements (RF gaps,
field maps) are out of scope and, with ``on_nonlinear="error"``, raise.

The push follows ``linac_gen.core.momentum``, as the multiparticle Tracker
does.  With the per-particle push on (the default) a drift, a quadrupole, a
solenoid and the body of a dipole with no field index push each particle with
its own momentum and time of flight, by the Tracker's own formulas and with
its placement of the space-charge kicks, so the two agree to rounding on a
line without losses; the momentum is taken again after every kick; a tunable
gradient, field or bend angle stays in the graph through the per-particle
factors.  A pole-face element stays linear and a dipole with a field index
keeps its one matrix, as in the Tracker.  With the push off (``--one-matrix``)
every particle gets the reference particle's matrix, as this tracker always
did: its particles are then those of release 1.26.0 to the last bit, and its
derivatives to rounding (since release 1.26.2 the Green function of the
space-charge kick sums its terms in another order under a gradient).  (The
pre-composed matrices of ``torch_tracking`` do not depend on the setting.)

What it does not have: misalignments, thin multipoles and steerers, the offset
of a matrix element, the higher multipoles of a quadrupole (G3..G6),
space-charge compensation, and a change of the space-charge grid along the
line (HELIX_SC_GRID): the gradient matcher refuses these.  Nor does it have
apertures and losses, and its space-charge kick re-fits its grid to the beam
at every kick: a fixed grid, the reuse of a solve, bunch-train images and CSR
of a space-charge configuration are not in it (the matcher warns of a fixed
grid).  A surrogate field map is one matrix with a kick at each end.  An
element may have a negative length (a deck that steps back): it is pushed
like any other, without a space-charge kick, as in the Tracker.

A strength of exactly zero.  The Tracker pushes a quadrupole without gradient
and a solenoid without field as a drift, and so does this tracker, in value
and in the dependence on everything upstream, also when that strength is
handed in as a variable (reverse or forward mode).  The dependence on the
strength itself is then the magnet's, taken at the particles as they are.
For a quadrupole that is the derivative of the tracked transverse beam; the
Tracker's phase at exactly zero gradient lies off its curve by the order of
the slopes squared of the path (the lens's path is second order in the
slopes, the drift's exact), and the derivative of the phase is off by as
much.  A solenoid leaves the path of the slopes out as soon as it has a
field, so its phase jumps at zero field and has no derivative with respect to
the field there; through space charge that jump also reaches the transverse
beam (of the order of 1e-5 of its derivative for the test bunch; it depends on
the beam).  Rounding: the two trackers agree within 5e-12 (mm, mrad, degrees)
on the test lines; for a bend the rounding of its circle grows with the radius.
"""
from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from linac_gen.core import momentum as _momentum
from linac_gen.elements.dipole import Dipole
from linac_gen.elements.drift import Drift
from linac_gen.elements.lattice_commands import Freq, REFERENCE_COMMANDS
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.elements.solenoid import Solenoid
from linac_gen.pic.torch.sc_kick import torch_pic_sc_kick
from linac_gen.tracking.autograd_api import TunableParam
from linac_gen.tracking.torch_matrices import (
    F64, RefKinematics, _cosc, _sincs, _t, dipole_matrix, drift_matrix, quad_matrix, solenoid_matrix,
)
from linac_gen.tracking.torch_tracking import (
    advance_clock_past, apply_reference_card, element_matrix_torch,
)
from linac_gen.parallel.threads import sync_torch as _sync_torch
from linac_gen.units import FIELD_ZERO_TOL

# a run that loads torch here keeps its CPU work on one thread
_sync_torch()

__all__ = ["track_beam_torch_stepwise", "DifferentiableStepTracker"]

# Each tunable element type's single differentiable design parameter.
_TUNABLE_ATTR = {Quadrupole: "gradient", Solenoid: "field", Dipole: "angle"}


def _submatrix(element, kin, length_mm, overrides):
    """Transfer matrix of a length-composing element at a sub-length.

    Mirrors ``element_matrix_torch`` for Drift / Quadrupole / Solenoid but
    with a caller-chosen length — their matrices satisfy ``M(L) = M(L/n)^n``
    exactly, so the SC kick can be interleaved by splitting the *map*.
    Returns ``None`` for any other element type.
    """
    overrides = overrides or {}
    ov = overrides.get(id(element))
    if isinstance(element, Drift):
        return drift_matrix(length_mm, kin)
    if isinstance(element, Quadrupole):
        eff_g = (ov * (1.0 + element.gradient_rel) if ov is not None
                 else element.effective_gradient)
        return quad_matrix(length_mm, eff_g, element.skew_angle, kin)
    if isinstance(element, Solenoid):
        eff_b = (ov * (1.0 + element.field_rel) if ov is not None
                 else element.effective_field)
        return solenoid_matrix(length_mm, eff_b, kin)
    return None


def _apply(matrix: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Apply a 6x6 transfer matrix to an (N, 6) beam tensor."""
    return (matrix @ X.T).T


def _sc(X, sc_cfg, ds_mm, kin, macro_charge, dtype, device):
    return torch_pic_sc_kick(
        X, sc_cfg, ds_mm=ds_mm,
        gamma=kin.gamma, beta=kin.beta, mass_mev=kin.mass,
        wavelength_mm=kin.wavelength, macro_charge=macro_charge,
        charge_state=kin.charge,
        dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# each particle's own momentum (linac_gen.core.momentum), in torch
# ---------------------------------------------------------------------------
class _Own(NamedTuple):
    """What the per-particle pushes read of the reference at this point of the line: the numbers
    ``linac_gen.core.momentum`` and the elements read of the Tracker's ReferenceParticle, so that the same
    arithmetic gives the same push."""

    w_kin: float        # MeV
    mass: float         # MeV
    bg: float           # beta * gamma
    beta: float
    gamma: float
    brho: float         # T m
    sign: float         # of the charge
    wavelength: float   # mm


def _own_of(clock) -> _Own:
    return _Own(float(clock.w_kin), float(clock.species.mass), float(clock.bg), float(clock.beta),
                float(clock.gamma), float(clock.brho), 1.0 if clock.species.charge > 0 else -1.0,
                float(clock.wavelength))


def _value(x) -> float:
    """The number a scalar holds, whether it is one or a tensor in the graph."""
    return float(x.detach()) if torch.is_tensor(x) else float(x)


def _bg_each(own: _Own, dW: torch.Tensor) -> torch.Tensor:
    """beta * gamma of each particle (``momentum.beta_gamma``); a particle with no kinetic energy left gets the
    reference's."""
    g1 = (own.w_kin + dW) / own.mass
    moving = g1 > 0.0
    g1 = torch.where(moving, g1, torch.ones_like(g1))        # (the square root below must not see a zero)
    bg = torch.sqrt(g1 * ((1.0 + g1) + 1.0))
    return torch.where(moving, bg, torch.full_like(bg, own.bg))


def _beta_each(own: _Own, dW: torch.Tensor) -> torch.Tensor:
    """The speed of each particle (``momentum.beta_gamma_each``)."""
    g1 = (own.w_kin + dW) / own.mass
    g1 = torch.where(g1 > 0.0, g1, torch.full_like(g1, own.w_kin / own.mass))
    gamma = 1.0 + g1
    return torch.sqrt(g1 * (gamma + 1.0)) / gamma


def _slip_each(own: _Own, dW: torch.Tensor, L_mm, a=None, extra_path_mm=None) -> torch.Tensor:
    """The phase each particle moves by against the reference over ``L_mm``, in degrees of the clock
    (``momentum.phase_slip_deg``, term by term): its own speed, and its own path -- ``a`` the square of its slope
    (rad^2) on a straight path, or ``extra_path_mm`` the path beyond ``L_mm`` itself."""
    m, w0 = own.mass, own.w_kin
    W = w0 + dW
    pc0_2 = w0 * (w0 + 2.0 * m)
    pc_2 = torch.clamp(W * (W + 2.0 * m), min=1e-300)
    inv_b0 = (w0 + m) / math.sqrt(pc0_2)
    inv_b = (W + m) / torch.sqrt(pc_2)
    d_inv_b = -(m * m) * dW * (W + w0 + 2.0 * m) / (pc_2 * pc0_2 * (inv_b + inv_b0))
    slip = L_mm * d_inv_b
    if a is not None:
        slip = slip + L_mm * (a / (torch.sqrt(1.0 + a) + 1.0)) * inv_b
    if extra_path_mm is not None:
        slip = slip + extra_path_mm * inv_b
    deg = 360.0 / own.wavelength * slip
    # no kinetic energy left: the linear slip of the matrices, as the Tracker takes it
    lin = -360.0 * L_mm / (own.beta ** 3 * own.gamma ** 3 * m * own.wavelength) * dW
    return torch.where(W <= 0.0, lin, deg)


def _push_drift(X: torch.Tensor, L_mm, own: _Own) -> torch.Tensor:
    """A field-free length (``momentum.push_drift``): along the straight path, the phase by the particle's own time
    of flight along it."""
    x, xp, y, yp, ph, dW = X.unbind(dim=1)
    L_m = L_mm * 1e-3
    a = (xp * xp + yp * yp) * 1e-6
    return torch.stack((x + L_m * xp, xp, y + L_m * yp, yp, ph + _slip_each(own, dW, L_mm, a=a), dW), dim=1)


def _lens_path(x, xp, y, yp, dW, L_mm, k, own: _Own) -> torch.Tensor:
    """The phase a particle moves by in a thick lens of strength ``k`` (1/m^2, its own), in the lens's frame: its
    own speed, and the mean of x'^2 + y'^2 along the lens in closed form (``momentum.thick_lens_mean_slope2``)."""
    L_m = L_mm * 1e-3
    u = k * (L_m * L_m)
    sx, sy = _sincs(u), _sincs(-u)
    s4x, s4y = _sincs(4.0 * u), _sincs(-4.0 * u)
    mean_x = 0.5 * k * x * x * (1.0 - s4x) - (k * L_m) * x * xp * sx * sx + 0.5 * xp * xp * (1.0 + s4x)
    mean_y = -0.5 * k * y * y * (1.0 - s4y) + (k * L_m) * y * yp * sy * sy + 0.5 * yp * yp * (1.0 + s4y)
    return _slip_each(own, dW, L_mm, extra_path_mm=0.5 * (1e-6 * (mean_x + mean_y)) * L_mm)


def _push_quadrupole(X: torch.Tensor, L_mm, eff_gradient, skew_angle_deg: float, own: _Own) -> torch.Tensor:
    """The body of a quadrupole (``Quadrupole._transport_each_momentum``): the thick lens with k1 p_ref / p, in
    the magnet's frame, and the phase by the particle's own time of flight along its own path.  The lens is
    written with the entire functions of the matrices, so it and its derivative pass through zero gradient."""
    g = _value(eff_gradient)
    knob = torch.is_tensor(eff_gradient)                 # handed in as a variable (reverse or forward mode)
    if g == 0.0 and not knob:
        return _push_drift(X, L_mm, own)                 # no gradient: a drift, as the Tracker takes it
    x, xp, y, yp, ph, dW = X.unbind(dim=1)
    L_m = L_mm * 1e-3
    k = (own.sign * eff_gradient / own.brho) * (own.bg / _bg_each(own, dW))
    if skew_angle_deg != 0.0:
        c, sn = math.cos(math.radians(skew_angle_deg)), math.sin(math.radians(skew_angle_deg))
        x, y = c * x + sn * y, -sn * x + c * y
        xp, yp = c * xp + sn * yp, -sn * xp + c * yp
    u = k * (L_m * L_m)
    cx, sx, cy, sy = _cosc(u), _sincs(u), _cosc(-u), _sincs(-u)
    if g == 0.0:
        # the gradient is a variable that stands at zero.  The Tracker pushes a quadrupole without gradient as a
        # drift: that is the value, and the dependence on the particles; the dependence on the gradient itself is
        # the lens's, taken at these particles (in both, the particles are counted once).  The Tracker's phase
        # at exactly zero gradient lies off its curve by the order of the slopes squared of the path (the lens's
        # path is second order in the slopes, the drift's exact), so a difference quotient across zero gradient
        # differs from this derivative by as much
        xd, xpd, yd, ypd, dWd = x.detach(), xp.detach(), y.detach(), yp.detach(), dW.detach()
        kd = (own.sign * eff_gradient / own.brho) * (own.bg / _bg_each(own, dWd))
        of_the_gradient = _lens_path(xd, xpd, yd, ypd, dWd, L_mm, kd, own)
        path = _slip_each(own, dW, L_mm, a=(xp * xp + yp * yp) * 1e-6) + (of_the_gradient - of_the_gradient.detach())
    else:
        path = _lens_path(x, xp, y, yp, dW, L_mm, k, own)
    x1, xp1 = cx * x + (L_m * sx) * xp, -(k * L_m * sx) * x + cx * xp
    y1, yp1 = cy * y + (L_m * sy) * yp, (k * L_m * sy) * y + cy * yp
    if skew_angle_deg != 0.0:
        x1, y1 = c * x1 - sn * y1, sn * x1 + c * y1
        xp1, yp1 = c * xp1 - sn * yp1, sn * xp1 + c * yp1
    return torch.stack((x1, xp1, y1, yp1, ph + path, dW), dim=1)


def _push_solenoid(X: torch.Tensor, L_mm, eff_field, own: _Own) -> torch.Tensor:
    """The hard-edge solenoid with each particle's own k (``Solenoid._transport_each_momentum``); the phase by its
    own speed along the axis, without the longer path of its helix, as the Tracker."""
    no_field = abs(_value(eff_field)) < FIELD_ZERO_TOL
    knob = torch.is_tensor(eff_field)                    # handed in as a variable (reverse or forward mode)
    if no_field and not knob:
        return _push_drift(X, L_mm, own)                 # no field: a drift, as the Tracker takes it
    x, xp, y, yp, ph, dW = X.unbind(dim=1)
    L_m = L_mm * 1e-3
    k = own.sign * eff_field / (2.0 * own.brho) * (own.bg / _bg_each(own, dW))
    phi = k * L_m
    C, S = torch.cos(phi), torch.sin(phi)
    sk = L_m * torch.sinc(phi / math.pi)                 # sin(phi) / k, finite at k = 0
    x1 = C * C * x + C * sk * xp + S * C * y + S * sk * yp
    xp1 = -k * S * C * x + C * C * xp - k * S * S * y + S * C * yp
    y1 = -S * C * x - S * sk * xp + C * C * y + C * sk * yp
    yp1 = k * S * S * x - S * C * xp - k * S * C * y + C * C * yp
    if no_field:
        # the field is a variable that stands at zero (below the Tracker's threshold).  The Tracker pushes a
        # solenoid without field as a drift, with the path of the particle's slope: that is the phase here, and
        # its dependence on the particles.  (With a field the Tracker leaves that path out, so the phase jumps at
        # zero field by it; the field itself does not enter the phase on either side.)  The transverse values
        # are the drift's too, exactly, with the solenoid's derivatives.
        path = _slip_each(own, dW, L_mm, a=(xp * xp + yp * yp) * 1e-6)
        x1 = (x + L_m * xp).detach() + (x1 - x1.detach())
        y1 = (y + L_m * yp).detach() + (y1 - y1.detach())
        xp1 = xp.detach() + (xp1 - xp1.detach())
        yp1 = yp.detach() + (yp1 - yp1.detach())
    else:
        path = _slip_each(own, dW, L_mm)
    return torch.stack((x1, xp1, y1, yp1, ph + path, dW), dim=1)


def _sector_each(x, xp, y, yp, rho_m: float, theta, radius):
    """Each particle through a sector body bending toward -x (``theta`` > 0, rad) between radial faces of the
    design arc, on its own circle of ``radius`` (m, one per particle; None with the field off: straight to the
    rotated exit face).  The torch form of ``linac_gen.elements.dipole._sector_each``: x, y in m, xp, yp slopes;
    returns x, xp, y, yp on the exit face and the path length (m)."""
    theta = _t(theta)
    a0 = torch.atan(xp)
    ux, uz = torch.cos(theta), torch.sin(theta)
    ypy = yp / torch.sqrt(1.0 + xp * xp)
    if radius is None:
        t = (x + rho_m) * uz / torch.cos(a0 + theta)
        out_x = (x + rho_m + t * torch.sin(a0)) * ux + t * torch.cos(a0) * uz - rho_m
        out_a = a0 + theta
        arc = t
    else:
        R = radius * torch.sqrt(1.0 + xp ** 2) / torch.sqrt(1.0 + xp ** 2 + yp ** 2)
        px_c, pz_c = x - R * torch.cos(a0), R * torch.sin(a0)
        bq = (-rho_m - px_c) * ux + (0.0 - pz_c) * uz
        cq = (-rho_m - px_c) ** 2 + pz_c ** 2 - R * R
        r = -bq + torch.sqrt(bq * bq - cq)
        fx, fz = -rho_m + r * ux, r * uz
        psi_f = torch.atan2(fz - pz_c, fx - px_c)
        out_x = r - rho_m
        out_a = theta - psi_f
        arc = R * (psi_f + a0)
    return out_x, torch.tan(out_a), y + ypy * arc, ypy / torch.cos(out_a), arc * torch.sqrt(1.0 + ypy * ypy)


def _push_dipole_body(X: torch.Tensor, element, L_mm, angle_deg, length_mm, own: _Own) -> torch.Tensor:
    """A slice of a dipole body without field index (``Dipole._track_each_momentum``): every particle on its own
    circle, of radius rho (p / p_ref) / (1 + field_rel), from the slice's entrance face to its exit face on the
    design arc; the phase by its own path at its own speed.  ``angle_deg`` and ``length_mm`` are the element's (a
    tensor each when the angle is the knob); the element's own e1 / e2 are not applied, as in the Tracker."""
    theta = (angle_deg * (math.pi / 180.0)) * (L_mm / length_mm)        # the design slice, signed
    down = _value(theta) < 0.0
    rho_m = abs(element.rho) * 1e-3
    f = float(element.field_rel or 0.0)
    x, xp, y, yp, ph, dW = X.unbind(dim=1)
    radius = None if f == -1.0 else rho_m * (_bg_each(own, dW) / own.bg) / (1.0 + f)
    beta_i = _beta_each(own, dW)
    if element.hv == 1:
        x, xp, y, yp = y, yp, x, xp
    if down:
        x, xp = -1.0 * x, -1.0 * xp
    theta_abs = torch.abs(_t(theta))
    x1, xp1, y1, yp1, S = _sector_each(x * 1e-3, xp * 1e-3, y * 1e-3, yp * 1e-3, rho_m, theta_abs, radius)
    x1, xp1, y1, yp1 = x1 * 1e3, xp1 * 1e3, y1 * 1e3, yp1 * 1e3
    lam_m = own.wavelength * 1e-3
    ph1 = ph + 360.0 / lam_m * (S / beta_i - rho_m * theta_abs / own.beta)
    if down:
        x1, xp1 = -1.0 * x1, -1.0 * xp1
    if element.hv == 1:
        x1, xp1, y1, yp1 = y1, yp1, x1, xp1
    return torch.stack((x1, xp1, y1, yp1, ph1, dW), dim=1)


def _orbit_offset(element, angle_deg, length_mm, L_mm, M: torch.Tensor, kin):
    """The constant deflection a field error gives the design orbit over a slice whose matrix is ``M``
    (``Dipole.orbit_offset``), or None: what the Tracker adds behind the one matrix of a dipole with a field
    index."""
    delta = float(element.field_rel or 0.0)
    if delta == 0.0 or _value(angle_deg) == 0.0 or _value(length_mm) == 0.0:
        return None
    zero = torch.zeros((), dtype=F64)
    if delta == -1.0:
        theta = (angle_deg * (math.pi / 180.0)) * (L_mm / length_mm)
        o = [zero] * 6
        ip, ia = (2, 3) if element.hv == 1 else (0, 1)
        o[ip] = _t(0.5 * theta * L_mm)
        o[ia] = _t(1e3 * theta)
        return torch.stack(o)
    scale = -delta / (1.0 + delta)
    b2gm = kin.beta ** 2 * kin.gamma * kin.mass
    slip = -360.0 * L_mm / (kin.beta ** 3 * kin.gamma ** 3 * kin.mass * kin.wavelength)
    col = (scale * b2gm) * M[:, 5]
    return torch.stack((col[0], col[1], col[2], col[3], scale * b2gm * (M[4, 5] - slip), zero))


def _advance_each_momentum(X, element, kin, own: _Own, ov, ds, length, sc_cfg, macro_charge, step_config,
                           dtype, device):
    """One drift, quadrupole, solenoid or dipole with each particle's own momentum, the space-charge kicks where the
    Tracker places them: a drift on the step1 / step2 grid (``Tracker._track_drift``), a magnet in two sub-steps
    with the kick at the middle of each (``Tracker._track_transfer_map``).  Each push takes the particles' momenta
    as they are then, so after every kick."""
    sc_on = sc_cfg is not None

    def kick(X, over):
        # the Tracker's kick does nothing over a length that is not positive (a drift of negative length);
        # ``over`` itself goes to the kick, so a bend-angle knob's arc stays in the graph
        return _sc(X, sc_cfg, over, kin, macro_charge, dtype, device) if (sc_on and _value(over) > 0) else X

    if isinstance(element, Drift):
        if not sc_on:
            return _push_drift(X, length, own)
        if step_config is not None:
            n_int = step_config.integration_steps_for_length_mm(length)
            n_sc = step_config.sc_steps_for_length_mm(length)
        else:
            n_int = n_sc = 2
        sub = length / n_int
        sc_every = max(1, n_int // n_sc)
        n_bundles = n_int // sc_every
        bundle_len = sc_every * sub
        for _ in range(n_bundles):
            X = _push_drift(X, bundle_len / 2, own)
            X = kick(X, bundle_len)
            X = _push_drift(X, bundle_len / 2, own)
        remainder = length - n_bundles * bundle_len
        if remainder > 0:
            if n_int > n_bundles * sc_every:
                X = _push_drift(X, remainder / 2, own)
                X = kick(X, remainder)
                X = _push_drift(X, remainder / 2, own)
            else:
                X = _push_drift(X, remainder, own)
        return X

    if isinstance(element, Quadrupole):
        eff = ov * (1.0 + element.gradient_rel) if ov is not None else element.effective_gradient

        def push(X, L):
            return _push_quadrupole(X, L, eff, element.skew_angle, own)
    elif isinstance(element, Solenoid):
        eff = ov * (1.0 + element.field_rel) if ov is not None else element.effective_field

        def push(X, L):
            return _push_solenoid(X, L, eff, own)
    else:
        angle = ov if ov is not None else element.angle
        if _value(angle) == 0.0 or element.rho == 0.0:               # no bend over a length: a pipe

            def push(X, L):
                return _push_drift(X, L, own)
        elif element.field_index:                                    # one matrix for every particle

            def push(X, L):
                M = dipole_matrix(angle * (1.0 + element.field_rel), element.rho, ds, element.e1, element.e2,
                                  element.field_index, element.hv, kin, ds_mm=L, design_angle_deg=angle)
                o = _orbit_offset(element, angle, ds, L, M, kin)
                X = _apply(M, X)
                return X if o is None else X + o
        else:

            def push(X, L):
                return _push_dipole_body(X, element, L, angle, ds, own)

    half = ds / 2
    for _ in range(2):
        X = push(X, half / 2)
        X = kick(X, half)
        X = push(X, half / 2)
    return X


def _advance_one_element(X, element, kin, overrides, sc_cfg, macro_charge,
                         step_config, on_nonlinear, dtype, device, kin_exit=None,
                         own: _Own | None = None):
    """Advance the ``(N, 6)`` beam tensor ``X`` through one lattice element.

    With ``sc_cfg`` given and a length>0 element the SC kicks are
    interleaved with the numpy ``Tracker``'s cadence (drift -> step1/step2
    Strang bundles; quad/solenoid -> two sub-steps; dipole -> kick-drift-
    kick with one matrix for every particle, two sub-steps with each
    particle's own momentum).  This is the unit a gradient-checkpoint
    segment wraps.
    ``kin_exit``: the kinematics past an element that switches the clock (a
    surrogated cavity at another frequency), for its exit half-kick.
    ``own``: the reference as the per-particle pushes read it; None pushes
    every particle with the reference particle's matrix.
    """
    length = float(getattr(element, "length", 0.0) or 0.0)
    ds = length
    ov = (overrides or {}).get(id(element))
    if ov is not None and isinstance(element, Dipole):
        ds = element.length_at(ov)          # the angle knob's own arc, in the graph
        length = float(ds.detach()) if torch.is_tensor(ds) else float(ds)

    # an element of negative length (a deck that steps back) is pushed like any other, as in the Tracker
    if own is not None and length != 0.0 and isinstance(element, (Drift, Quadrupole, Solenoid, Dipole)):
        return _advance_each_momentum(X, element, kin, own, ov, ds, length, sc_cfg, macro_charge,
                                      step_config, dtype, device)

    if (sc_cfg is None) or length <= 0.0:
        M = element_matrix_torch(element, kin, overrides=overrides,
                                 on_nonlinear=on_nonlinear)
        return _apply(M, X)

    if isinstance(element, Drift):
        # _track_drift: the step1/step2 grid -> Strang bundles.
        if step_config is not None:
            n_int = step_config.integration_steps_for_length_mm(length)
            n_sc = step_config.sc_steps_for_length_mm(length)
        else:
            n_int = n_sc = 2
        ds = length / n_int
        sc_every = max(1, n_int // n_sc)
        n_bundles = n_int // sc_every
        bundle_len = sc_every * ds
        half = drift_matrix(0.5 * bundle_len, kin)
        for _ in range(n_bundles):
            X = _apply(half, X)
            X = _sc(X, sc_cfg, bundle_len, kin, macro_charge, dtype, device)
            X = _apply(half, X)
        remainder = length - n_bundles * bundle_len
        if remainder > 1e-12 and n_int > n_bundles * sc_every:
            # leftover sub-steps: a short last bundle with its own kick
            rem_half = drift_matrix(0.5 * remainder, kin)
            X = _apply(rem_half, X)
            X = _sc(X, sc_cfg, remainder, kin, macro_charge, dtype, device)
            X = _apply(rem_half, X)
        elif remainder > 1e-12:
            X = _apply(drift_matrix(remainder, kin), X)
        return X

    if isinstance(element, (Quadrupole, Solenoid)):
        # _track_transfer_map: two sub-steps, kick at each midpoint.
        m_quarter = _submatrix(element, kin, 0.25 * length, overrides)
        for _ in range(2):
            X = _apply(m_quarter, X)
            X = _sc(X, sc_cfg, 0.5 * length, kin, macro_charge, dtype, device)
            X = _apply(m_quarter, X)
        return X

    # Dipole / other length>0 element: kick-drift-kick Strang split —
    # the same total SC as the numpy 2-sub-step cadence.
    M = element_matrix_torch(element, kin, overrides=overrides,
                             on_nonlinear=on_nonlinear)
    X = _sc(X, sc_cfg, 0.5 * ds, kin, macro_charge, dtype, device)
    X = _apply(M, X)
    # past the map the beam's Δφ is on the clock it switched to, if it did
    X = _sc(X, sc_cfg, 0.5 * ds, kin if kin_exit is None else kin_exit, macro_charge,
            dtype, device)
    return X


def track_beam_torch_stepwise(lattice, ref, particles, *,
                              overrides=None, sc_cfg=None, macro_charge=None,
                              on_nonlinear: str = "identity",
                              checkpoint: bool = False,
                              dtype: torch.dtype = F64,
                              device=None,
                              per_particle: bool | None = None) -> torch.Tensor:
    """Track an ``(N, 6)`` beam element-by-element — autograd-differentiable.

    With a ``SpaceChargeConfig`` it interleaves the differentiable PIC
    space-charge kick; ``macro_charge`` (charge per macro-particle, C) is
    then required.

    The push — ``per_particle``: None (the default) follows
    ``linac_gen.core.momentum``, as the Tracker does; True or False choose
    it for this call.  With it on, drifts, quadrupoles, solenoids and the
    bodies of dipoles without field index push each particle with its own
    momentum and time of flight, as the Tracker's default push does (the
    two then agree to rounding on a line without losses).  With it off
    every particle gets the reference particle's matrix: without space
    charge that is ``track_beam_torch`` up to round-off.  The choice is
    made once, here, and holds for the whole pass and for the replay of
    its checkpointed segments.

    SC cadence — replicates the numpy ``Tracker``: a drift follows the
    step1/step2 grid (``lattice.step_config``) as Strang bundles of
    [drift, SC, drift], the sub-steps left after the last full bundle as a
    short bundle with its own kick; a quad / solenoid is two
    sub-steps with a kick at each midpoint, and so is a dipole with each
    particle's own momentum; with one matrix a dipole uses a
    kick-drift-kick split (also 2nd-order Strang), so its edge focusing
    need not be factored out of the matrix.

    ``checkpoint`` — when True, each element is wrapped in
    :func:`torch.utils.checkpoint.checkpoint`: the forward pass stores only
    the small ``(N, 6)`` per-element input and recomputes the space-charge
    grids in the backward pass.  Peak autograd memory drops from
    ``O(n_kicks * grid^3)`` to ``O(grid^3)`` at ~2x forward cost — needed
    to backprop through a long lattice (the ~960-element BTL) without
    running out of memory.  The SC kick has no internal RNG (the bunch is
    sampled once, before tracking), so the recomputation is exact.
    """
    clock = ref.copy()
    kin = RefKinematics.from_reference(clock)
    each = _momentum.enabled() if per_particle is None else bool(per_particle)
    own = _own_of(clock) if each else None
    X = (particles if isinstance(particles, torch.Tensor)
         else torch.as_tensor(particles, dtype=dtype))
    X = X.to(dtype=dtype)

    sc_on = sc_cfg is not None
    if sc_on and macro_charge is None:
        raise ValueError("macro_charge is required when sc_cfg is given")

    step_config = getattr(lattice, "step_config", None)
    # Checkpoint only when a backward will actually happen — i.e. the beam
    # or some tunable override carries a gradient.
    needs_grad = X.requires_grad or any(
        t.requires_grad for t in (overrides or {}).values())
    use_ckpt = checkpoint and needs_grad

    for element in lattice.elements:
        # a surrogated cavity at another frequency switches the clock on entry: the
        # kinematics past it, for its exit half-kick and the elements after it
        kin_exit, moved = None, None
        if getattr(element, "stands_for_wrapped", False):
            moved = clock.copy()
            if advance_clock_past(element, moved):
                kin_exit = RefKinematics.from_reference(moved)
        if isinstance(element, REFERENCE_COMMANDS):
            # A new tensor, never in place: X can be the caller's own, such as a
            # matching residual's fixed bunch.
            if isinstance(element, Freq):
                X = _apply(torch.as_tensor(element.transfer_matrix(clock),
                                           dtype=X.dtype, device=X.device), X)
            apply_reference_card(element, clock)
            kin = RefKinematics.from_reference(clock)
            own = _own_of(clock) if each else None
            continue
        if use_ckpt:
            segment = partial(
                _advance_one_element, element=element, kin=kin,
                overrides=overrides, sc_cfg=sc_cfg, macro_charge=macro_charge,
                step_config=step_config, on_nonlinear=on_nonlinear,
                dtype=dtype, device=device, kin_exit=kin_exit, own=own)
            X = _torch_checkpoint(segment, X, use_reentrant=False)
        else:
            X = _advance_one_element(
                X, element, kin, overrides, sc_cfg, macro_charge,
                step_config, on_nonlinear, dtype, device, kin_exit, own)
        if kin_exit is not None:
            clock, kin = moved, kin_exit
            own = _own_of(clock) if each else None
    return X


class DifferentiableStepTracker:
    """Differentiable step-by-step tracker with optional space charge.

    The lattice and its elements are never mutated — tunable parameters are
    injected through an ``overrides`` dict keyed on ``id(element)``, exactly
    as :class:`linac_gen.tracking.autograd_api.DifferentiableLattice`.
    """

    def __init__(self, lattice, ref, *, on_nonlinear: str = "identity"):
        self.lattice = lattice
        self.ref = ref
        self._on_nonlinear = on_nonlinear
        self._tunables: list[TunableParam] = []
        self._overrides: dict[int, torch.Tensor] = {}

    def _resolve(self, elem_or_name):
        if isinstance(elem_or_name, str):
            for e in self.lattice.elements:
                if getattr(e, "name", None) == elem_or_name:
                    return e
            raise KeyError(f"no element named '{elem_or_name}' in lattice")
        return elem_or_name

    def set_tunables(self, specs) -> list[TunableParam]:
        """Declare differentiable parameters — ``(element_or_name, attr)``
        pairs. Valid attrs: ``gradient`` (Quadrupole), ``field`` (Solenoid),
        ``angle`` (Dipole). Returns the :class:`TunableParam` list."""
        self._tunables = []
        self._overrides = {}
        for elem_or_name, attr in specs:
            elem = self._resolve(elem_or_name)
            expected = _TUNABLE_ATTR.get(type(elem))
            if expected is None:
                raise TypeError(
                    f"{type(elem).__name__} has no differentiable parameter "
                    f"(tunable types: Quadrupole, Solenoid, Dipole)")
            if attr != expected:
                raise ValueError(
                    f"{type(elem).__name__} tunable attr must be "
                    f"'{expected}', got '{attr}'")
            t = torch.tensor(float(getattr(elem, attr)), dtype=F64,
                             requires_grad=True)
            self._overrides[id(elem)] = t
            self._tunables.append(TunableParam(element=elem, attr=attr,
                                               tensor=t))
        return list(self._tunables)

    @property
    def tunables(self) -> list[TunableParam]:
        return list(self._tunables)

    def track(self, particles, *, sc_cfg=None, macro_charge=None,
              checkpoint: bool = False, per_particle: bool | None = None) -> torch.Tensor:
        """Track an ``(N, 6)`` beam; returns a differentiable ``(N, 6)``
        tensor. Pass ``sc_cfg`` (+ ``macro_charge``) for space charge, and
        ``checkpoint=True`` to gradient-checkpoint a long lattice.
        ``per_particle``: the push, as in :func:`track_beam_torch_stepwise`
        (None follows ``linac_gen.core.momentum``)."""
        return track_beam_torch_stepwise(
            self.lattice, self.ref, particles,
            overrides=self._overrides, sc_cfg=sc_cfg,
            macro_charge=macro_charge, on_nonlinear=self._on_nonlinear,
            checkpoint=checkpoint, per_particle=per_particle)
