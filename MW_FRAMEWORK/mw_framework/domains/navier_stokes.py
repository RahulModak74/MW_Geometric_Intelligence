"""
mw_framework.domains.navier_stokes
==================================
2-D incompressible flow. The laws are kinematic identities every
incompressible field must satisfy - no solver required.

    C1  du/dx + dv/dy = 0                 incompressibility (mass conservation)
    C2  omega = dv/dx - du/dy             vorticity definition
    C3  u^2 + v^2 <= exp(-4 nu t)         viscous energy decay (Taylor-Green bound)

C1, C2 use a StudentT tolerance: shocks and vortex cores are rare but
physical, so the law should bend for them rather than break the model.

WHY not solve Navier-Stokes?
    A PDE solver integrates the dynamics on a grid: cost grows like O(n^3)
    with resolution. MW does not integrate anything. It learns the manifold
    of states that SATISFY the laws, then answers "is this state physical?"
    with one encoder-decoder pass: O(n) in the number of features.
"""

from __future__ import annotations

from typing import Dict

import torch

from ..core import MWVAE, constraint, bound

FEATURES = ["x", "y", "t", "u", "v", "p", "omega", "du_dx", "du_dy", "dv_dx", "dv_dy"]


class NavierStokesVAE(MWVAE):

    def __init__(self, nu: float = 0.05, latent_dim: int = 4, hidden_dim: int = 128,
                 dropout: float = 0.05, law_tolerance: float = 0.02, **kwargs):
        kwargs.setdefault("n_features", len(FEATURES))
        kwargs.setdefault("feature_names", FEATURES)
        # coordinates are trusted inputs; field values must be reconstructed tightly
        kwargs.setdefault("obs_sigma", [0.05, 0.05, 0.05] + [0.05] * 8)
        super().__init__(latent_dim=latent_dim, hidden_dim=hidden_dim, dropout=dropout, **kwargs)
        self.nu = nu
        self.law_tolerance = law_tolerance

    def get_config(self):
        cfg = super().get_config()
        cfg.update(nu=self.nu, law_tolerance=self.law_tolerance)
        return cfg

    def physics(self, x: Dict[str, torch.Tensor]) -> None:
        tol = self.law_tolerance
        constraint("c1_incompressible", x["du_dx"] + x["dv_dy"], tol, kind="studentt", df=3)
        constraint("c2_vorticity", x["omega"] - (x["dv_dx"] - x["du_dy"]), tol,
                   kind="studentt", df=3)
        ceiling = torch.exp(-4 * self.nu * torch.clamp(x["t"], min=0.0))
        bound("c3_energy_decay", x["u"] ** 2 + x["v"] ** 2 - ceiling, high=0.0, tolerance=tol)

    @staticmethod
    def residuals(x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Law residuals of any field (raw data or decoded samples)."""
        return {"divergence": x["du_dx"] + x["dv_dy"],
                "vorticity": x["omega"] - (x["dv_dx"] - x["du_dy"])}
