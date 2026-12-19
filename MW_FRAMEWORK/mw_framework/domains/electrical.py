"""
mw_framework.domains.electrical
===============================
The smallest useful physics model: a resistor that heats up.

    C1  V  = I R          Ohm's law
    C2  P  = V I          electrical power
    C3  dT = k P          steady-state Joule heating (k known from the rig)

Used by examples/01_why_physics_priors.py to compare a VAE that knows
these three lines against one that does not.
"""

from __future__ import annotations

from typing import Dict

import torch

from ..core import MWVAE, constraint

FEATURES = ["current_a", "resistance_ohm", "voltage_v", "power_w", "temp_rise_c"]


class OhmJouleVAE(MWVAE):

    def __init__(self, k_thermal: float = 0.1, **kwargs):
        kwargs.setdefault("n_features", len(FEATURES))
        kwargs.setdefault("feature_names", FEATURES)
        super().__init__(**kwargs)
        self.k_thermal = k_thermal

    def get_config(self):
        cfg = super().get_config()
        cfg["k_thermal"] = self.k_thermal
        return cfg

    # TOLERANCE RULE OF THUMB
    #   Set each law's tolerance close to the reconstruction noise of the
    #   features it involves (obs_sigma * feature scale), not to the sensor
    #   noise. Too tight and the decoder sacrifices fit to satisfy the law;
    #   normal data then reconstructs badly and detection gets WORSE.
    #   Here obs_sigma=0.1 and V spans ~4 V, so ~0.2 V.  P spans ~18 W -> 1 W.
    def physics(self, x: Dict[str, torch.Tensor]) -> None:
        constraint("c1_ohm", x["voltage_v"] - x["current_a"] * x["resistance_ohm"], 0.2)
        constraint("c2_power", x["power_w"] - x["voltage_v"] * x["current_a"], 1.0)
        constraint("c3_joule", x["temp_rise_c"] - self.k_thermal * x["power_w"], 0.2)
