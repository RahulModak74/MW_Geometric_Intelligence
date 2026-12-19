# Each law returns how much a state breaks it (>= 0), in units of its scale_var (Tesla).
# x: dict of torch tensors (tau, g, h_m in mm; alpha, wt; B1, B_tooth in T); p: Br, kap_g, kap_t.
# Source of truth: cases/pm_generator/priors.py
import math
import torch

MU_PM = 1.05          # recoil permeability of sintered NdFeB
SLOTS_PER_POLE = 3


def carter(x):
    """Carter coefficient for open slots: k_C = t_s / (t_s - gam g)."""
    ts = x["tau"] / SLOTS_PER_POLE
    u = (1 - x["wt"]) * ts / (2 * x["g"])
    gam = 4 / math.pi * (u * torch.atan(u) - torch.log(torch.sqrt(1 + u * u)))
    return ts / (ts - gam * x["g"])


def gap_flux(x, Br, kap):
    """Magnetic-circuit air-gap flux density over the magnet, with inter-magnet leakage scaling as (g + h_m)/tau."""
    return (1 - kap * (x["g"] + x["h_m"]) / x["tau"]) * Br * x["h_m"] / (x["h_m"] + MU_PM * carter(x) * x["g"])


def prior_airgap_fundamental(x, p):
    pred = 4 / math.pi * torch.sin(x["alpha"] * math.pi / 2) * gap_flux(x, p["Br"], p["kap_g"])
    return torch.abs(x["B1"] - pred)


def prior_tooth_flux(x, p):
    return torch.abs(x["B_tooth"] - gap_flux(x, p["Br"], p["kap_t"]) / x["wt"])
