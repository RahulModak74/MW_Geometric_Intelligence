"""Parametric wind-turbine blade: ONE definition used by the CAD model, the open solver (CCBlade) and the MW* priors.

Design parameters (SI units):
  R        tip radius [m]
  lam_d    design tip-speed ratio the twist and chord are laid out for [-]
  c_scale  maximum chord / the optimum-rotor chord at r/R = 0.25 for lam_d [-]  (real blades ~0.6-0.9: slimmer)
  p_exp    planform exponent: outboard chord = c_max (0.25 / x)^p_exp  (1 = optimum hyperbolic planform)

Optimum-rotor chord (Manwell, McGowan & Rogers, Wind Energy Explained, eq. 3.106, large-lam form):
  c_opt / R = 16 pi / (9 B Cl_d lam_d^2 x)

Station layout and airfoil family follow the NREL 5 MW reference blade (Jonkman et al. 2009, NREL/TP-500-38060),
scaled with R. Twist outboard of max chord is the classic optimum-rotor layout theta = atan(2 / (3 lam_d x)) - alpha_d
(Manwell, McGowan & Rogers, Wind Energy Explained, ch. 3.10); inboard it is held at its max-chord value.
Works on numpy arrays and on torch tensors (the MW* priors use chord_moment on tensors).
"""
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "airfoils_nrel5mw"

B = 3                      # blades
HUB_FRAC = 1.5 / 63.0      # hub radius / R (NREL 5 MW)
X_MAX = 0.25               # r/R of the maximum chord
ROOT_C = 3.542 / 63.0      # root (cylinder) chord / R
X_ROOT_END = 8.3333 / 63.0 # r/R where the round root ends
ALPHA_D = 6.0              # design angle of attack [deg]: reproduces the NREL 5 MW outboard twist within ~1 deg
CL_D = 1.10                # NACA 64-618 (AeroDyn table) lift coefficient at ALPHA_D

# NREL 5 MW stations (r in m on R = 63 m) and their airfoils
_R5 = np.array([2.8667, 5.6000, 8.3333, 11.7500, 15.8500, 19.9500, 24.0500, 28.1500, 32.2500, 36.3500, 40.4500,
                44.5500, 48.6500, 52.7500, 56.1667, 58.9000, 61.6333])
X_ST = _R5 / 63.0
AF_FILES = ["Cylinder1", "Cylinder2", "DU40_A17", "DU35_A17", "DU30_A17", "DU25_A17", "DU21_A17", "NACA64_A17"]
AF_IDX = [0, 0, 1, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7, 7, 7, 7, 7]
AF_SHAPE = {"Cylinder1": "Cylinder", "Cylinder2": "Cylinder"}          # profile file per polar file
THICK = {"Cylinder1": 1.0, "Cylinder2": 1.0, "DU40_A17": 0.405, "DU35_A17": 0.35, "DU30_A17": 0.30,
         "DU25_A17": 0.25, "DU21_A17": 0.21, "NACA64_A17": 0.18}


def c_max_over_R(lam_d, c_scale):
    return c_scale * 16 * math.pi / (9 * B * CL_D * lam_d ** 2 * X_MAX)


def chord_over_R(x, lam_d, c_scale, p_exp):
    """chord / R at r/R = x: round root, linear rise to c_max at X_MAX, then c_max (X_MAX / x)^p_exp to the tip."""
    cm = c_max_over_R(lam_d, c_scale)
    if _is_torch(x, lam_d, c_scale, p_exp):
        import torch
        x = torch.as_tensor(x)
        rise = ROOT_C + (cm - ROOT_C) * (x - X_ROOT_END) / (X_MAX - X_ROOT_END)
        out = cm * (X_MAX / x) ** p_exp
        return torch.where(x <= X_ROOT_END, ROOT_C + 0 * out, torch.where(x <= X_MAX, rise, out))
    x = np.asarray(x, float)
    rise = ROOT_C + (cm - ROOT_C) * (x - X_ROOT_END) / (X_MAX - X_ROOT_END)
    return np.where(x <= X_ROOT_END, ROOT_C, np.where(x <= X_MAX, rise, cm * (X_MAX / x) ** p_exp))


def twist_deg(x, lam_d):
    x = np.maximum(np.asarray(x, float), X_MAX)
    return np.degrees(np.arctan(2.0 / (3.0 * lam_d * x))) - ALPHA_D


def stations(p):
    """Blade stations for design p = {R, lam_d, c_scale, p_exp}: r [m], chord [m], twist [deg], airfoil per station."""
    R = float(p["R"])
    r = X_ST * R
    c = chord_over_R(X_ST, p["lam_d"], p["c_scale"], p["p_exp"]) * R
    th = twist_deg(X_ST, p["lam_d"])
    af = [AF_FILES[i] for i in AF_IDX]
    return {"R": R, "Rhub": HUB_FRAC * R, "r": r, "chord": c, "twist": th, "airfoil": af,
            "thickness": np.array([THICK[a] for a in af]) * c}


_XQ = np.linspace(HUB_FRAC, 1.0, 400)


def chord_moment(R, lam_d, c_scale, p_exp, n=3):
    """integral over the blade of chord(r) r^n dr [m^(n+2)]. numpy or torch (tensors broadcast per row)."""
    if _is_torch(R, lam_d, c_scale, p_exp):
        import torch
        xq = torch.as_tensor(_XQ, dtype=torch.float32)
        c = chord_over_R(xq[None, :], lam_d[..., None], c_scale[..., None], p_exp[..., None])
        return R ** (n + 2) * torch.trapz(c * xq ** n, xq, dim=-1)
    c = chord_over_R(_XQ, lam_d, c_scale, p_exp)
    return R ** (n + 2) * np.trapz(c * _XQ ** n, _XQ)


def solidity(p):
    s = stations(p)
    return B * np.trapz(s["chord"], s["r"]) / (math.pi * s["R"] ** 2)


def _is_torch(*a):
    return any(type(v).__module__.startswith("torch") for v in a)


def drag_weight(alpha_d=ALPHA_D):
    """KAPPA for the power-thrust law: thrust-weighted (dT ~ x dx) mean of (Cd/Cl) x over the lifting stations,
    Cd/Cl from the AeroDyn airfoil tables at the design angle of attack."""
    from ccblade.ccblade import CCAirfoil
    e, lift = [], []
    for i in AF_IDX:
        af = CCAirfoil.initFromAerodynFile(str(DATA / f"{AF_FILES[i]}.dat"))
        cl, cd = (float(v) for v in af.evaluate(np.radians(alpha_d), 1e6))
        lift.append(cl > 0.3)
        e.append(cd / cl if cl > 0.3 else 0.0)
    e, w = np.array(e), X_ST * np.array(lift)
    return float(np.trapz(e * X_ST * w, X_ST) / np.trapz(w, X_ST))
