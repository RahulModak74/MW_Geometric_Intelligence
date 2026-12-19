"""
mw_framework.domains.battery
============================
LFP battery fleet: electrochemistry written as Bayesian physics.

Laws (on DECODED features, physical units):
    C1  SOH = 1 - fade(T, C-rate, DoD, SOC, cycles, days; Ea, A, B)
            calendar fade  A * sqrt(days) * Arrhenius(T; Ea) * SOC stress
            cycle fade     B * cycles     * Arrhenius(T; Ea) * C-rate & DoD stress
    C2  IR  = IR0 * (1 + 2.5 * (1 - SOH))     resistance grows as capacity fades
    C3  0 <= SOH <= 1,  IR > 0                ranges

Unknown constants are GLOBAL LATENT VARIABLES with physics priors:
    Ea   activation energy (eV)   prior LogNormal around 0.5 eV (LFP literature 0.3-0.7)
    A    calendar coefficient     broad LogNormal
    B    cycle coefficient        broad LogNormal

WHY learn Ea instead of fixing it?
    Literature values differ by chemistry, vendor and batch. Treating Ea as
    a prior lets fleet data UPDATE it. You get a posterior (mean +- sd) you can
    check against the lab - a direct test of whether the physics is right.
"""

from __future__ import annotations

from typing import Dict

import math
import torch
import pyro
import pyro.distributions as dist
from pyro.distributions import constraints as pc

from ..core import MWVAE, TIER_SIGMA, constraint, bound

KB_EV = 8.617333e-5
T_REF_K = 298.15

FEATURES = ["temperature_c", "c_rate", "dod", "soc_avg", "cycle_count",
            "calendar_days", "internal_resistance_mohm", "soh"]
BASELINES = {"temperature_c": 30.0, "c_rate": 0.6, "dod": 0.72, "soc_avg": 0.6,
             "cycle_count": 700.0, "calendar_days": 760.0,
             "internal_resistance_mohm": 1.2, "soh": 0.92}
SIGMAS = {"temperature_c": 9.0, "c_rate": 0.25, "dod": 0.13, "soc_avg": 0.12,
          "cycle_count": 500.0, "calendar_days": 430.0,
          "internal_resistance_mohm": 0.12, "soh": 0.05}
# measured inputs are tier 1; SOH and IR are the quantities physics must explain
TIERS = {"temperature_c": 1, "c_rate": 1, "dod": 1, "soc_avg": 1, "cycle_count": 1,
         "calendar_days": 1, "internal_resistance_mohm": 2, "soh": 2}

PRIORS = {  # name: (log-space mean, log-space sd)
    "activation_energy_ev": (math.log(0.5), 0.25),
    "cal_coeff": (math.log(1e-3), 1.0),
    "cyc_coeff": (math.log(3e-5), 1.0),
}


class BatteryVAE(MWVAE):

    def __init__(self, latent_dim: int = 6, hidden_dim: int = 96, dropout: float = 0.05,
                 law_tolerance: float = 0.006, **kwargs):
        kwargs.setdefault("n_features", len(FEATURES))
        kwargs.setdefault("feature_names", FEATURES)
        kwargs.setdefault("obs_sigma", [TIER_SIGMA[TIERS[f]] for f in FEATURES])
        kwargs.setdefault("norm_mean", [BASELINES[f] for f in FEATURES])
        kwargs.setdefault("norm_std", [SIGMAS[f] for f in FEATURES])
        super().__init__(latent_dim=latent_dim, hidden_dim=hidden_dim, dropout=dropout, **kwargs)
        self.law_tolerance = law_tolerance
        self._g: Dict[str, torch.Tensor] = {}

    def get_config(self):
        cfg = super().get_config()
        cfg["law_tolerance"] = self.law_tolerance
        return cfg

    # ── global physics constants ─────────────────────────────────────────────
    def physics_globals(self):
        dev = self.obs_sigma.device
        self._g = {n: pyro.sample(n, dist.LogNormal(torch.tensor(m, device=dev),
                                                    torch.tensor(s, device=dev)))
                   for n, (m, s) in PRIORS.items()}

    def physics_globals_guide(self):
        dev = self.obs_sigma.device
        for n, (m, s) in PRIORS.items():
            loc = pyro.param(f"{self._pyro_name}_{n}_loc", torch.tensor(m, device=dev))
            scale = pyro.param(f"{self._pyro_name}_{n}_scale", torch.tensor(0.1, device=dev),
                               constraint=pc.positive)
            pyro.sample(n, dist.LogNormal(loc, scale))

    def posterior(self) -> Dict[str, Dict[str, float]]:
        """Posterior mean and sd of the global constants (after training)."""
        out = {}
        store = pyro.get_param_store()
        for n in PRIORS:
            loc = float(store[f"{self._pyro_name}_{n}_loc"].detach())
            sc = float(store[f"{self._pyro_name}_{n}_scale"].detach())
            mean = math.exp(loc + sc ** 2 / 2)
            sd = math.sqrt((math.exp(sc ** 2) - 1) * math.exp(2 * loc + sc ** 2))
            out[n] = {"mean": mean, "sd": sd}
        return out

    # ── the laws ─────────────────────────────────────────────────────────────
    @staticmethod
    def fade(x: Dict[str, torch.Tensor], ea, a, b) -> torch.Tensor:
        T = torch.clamp(x["temperature_c"], -20, 80) + 273.15
        arr = torch.exp(torch.clamp(-ea / KB_EV * (1 / T - 1 / T_REF_K), -10, 10))
        days = torch.clamp(x["calendar_days"], min=0.0)
        cyc = torch.clamp(x["cycle_count"], min=0.0)
        cal = a * torch.sqrt(days + 1e-6) * arr * (1 + 0.5 * (x["soc_avg"] - 0.5))
        cy = b * cyc * arr * (1 + 0.6 * (x["c_rate"] - 0.5)) * (1 + 0.8 * (x["dod"] - 0.8))
        return cal + cy

    def physics(self, x: Dict[str, torch.Tensor]) -> None:
        g = self._g
        soh_phys = 1 - self.fade(x, g["activation_energy_ev"], g["cal_coeff"], g["cyc_coeff"])
        constraint("c1_capacity_fade", x["soh"] - soh_phys, self.law_tolerance)
        ir_phys = 1.0 * (1 + 2.5 * (1 - x["soh"]))
        constraint("c2_resistance_growth", x["internal_resistance_mohm"] - ir_phys, 0.02)
        bound("c3_soh_range", x["soh"], 0.0, 1.0, 0.005)
