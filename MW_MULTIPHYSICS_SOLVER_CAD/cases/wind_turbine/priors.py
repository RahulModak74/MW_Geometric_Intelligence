# Each law returns how much a state breaks it (>= 0), in units of its scale_var (here Cp, dimensionless).
# x: dict of torch tensors (lam_d, c_scale, p_exp, tsr_ratio, Cp, CT); p: learnable law parameters (eta, cd_mult).
import torch

BETZ = 16.0 / 27.0
# Thrust-weighted blade-element drag weight: integral of (Cd/Cl)(x) x . x dx / integral of x dx over the lifting
# stations, Cd/Cl from the NREL 5 MW AeroDyn tables at the design angle of attack (6 deg). Recomputed from the
# airfoil files by mwcad.blade.drag_weight() (tests/test_case_wind_turbine.py checks it).
KAPPA = 0.00553


def induction(CT):
    """Axial induction from the thrust coefficient: momentum theory CT = 4a(1-a) up to CT = 0.96, then Buhl's
    high-induction relation CT = 8/9 - 4/9 a + 14/9 a^2 (Buhl 2005, NREL/TP-500-36834, F = 1)."""
    am = 0.5 * (1 - torch.sqrt(torch.clamp(1 - CT, min=1e-6)))
    ab = (4 / 9 + torch.sqrt(torch.clamp(16 / 81 - 4 * (14 / 9) * (8 / 9 - CT), min=1e-6))) / (2 * 14 / 9)
    return torch.where(CT <= 0.96, am, ab)


def prior_power_thrust(x, p):
    """Blade element + momentum: each element turns thrust into power at dP = dT [v(1-a) - (Cd/Cl) Omega r], so
    Cp = CT [eta (1 - a) - KAPPA cd_mult lam]; eta carries wake rotation and tip loss, cd_mult the blade surface."""
    lam = x["lam_d"] * x["tsr_ratio"]
    a = induction(x["CT"])
    return torch.abs(x["Cp"] - x["CT"] * (p["eta"] * (1 - a) - KAPPA * p["cd_mult"] * lam))


def prior_betz(x, p):
    """No rotor extracts more than 16/27 of the wind's power (Betz 1920)."""
    return torch.clamp(x["Cp"] - BETZ, min=0)
