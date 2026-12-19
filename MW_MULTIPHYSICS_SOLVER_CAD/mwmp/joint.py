"""
mwmp.joint
==========
The MW multiphysics construction, in one file.

    COMSOL / Ansys:  physics 1 PDE  +  physics 2 PDE  +  coupling operator on a shared mesh  ->  solve, case by case
    MW:              physics 1 priors + physics 2 priors + coupling priors  ->  ONE joint manifold  ->  read answers

A PhysicsInterface is a named group of features and the laws (Priors) they obey.
A Coupling is a Prior that spans features of two interfaces.
JointManifold is an MWVAE (from MW_Framework) whose physics() hook applies every enabled prior of
every interface to the decoded state. Coupling therefore becomes density estimation on one manifold:
no interface terms, no shared mesh, no time-step reconciliation. Adding a physics = adding columns and priors.

Queries read the manifold:
    forward  (dials known -> field):        one pass through a query head, optionally refined in latent space
    inverse  (field known -> hidden dials):  latent search over the same manifold, no new model
    distance (is this state physical?):      MW distance from the manifold (MW_Framework)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pyro

from mw_framework import MWVAE, MWTrainer, MWNormaliser, constraint, set_seed  # noqa: E402

Residual = Callable[[Dict[str, torch.Tensor], dict], torch.Tensor]


@dataclass
class Prior:
    """One law. residual(x, ctx) -> tensor (B, k) in physical units; ~0 when the law holds.
    For a one-sided law (inequality) return relu(violation)."""
    key: str
    label: str
    equation: str
    residual: Residual
    tolerance: float
    units: str = ""
    why: str = ""
    kind: str = "law"          # law | bound | coupling
    enabled: bool = True

    def describe(self) -> dict:
        return {"key": self.key, "label": self.label, "equation": self.equation, "tolerance": self.tolerance,
                "units": self.units, "why": self.why, "kind": self.kind, "enabled": self.enabled}


@dataclass
class PhysicsInterface:
    key: str
    label: str
    features: List[str]
    priors: List[Prior]
    description: str = ""
    source: str = ""            # the vertical solver that supplies trusted data for this physics
    icon: str = "physics"

    def describe(self) -> dict:
        return {"key": self.key, "label": self.label, "features": self.features, "description": self.description,
                "source": self.source, "icon": self.icon, "priors": [p.describe() for p in self.priors]}


class JointManifold(MWVAE):
    """MWVAE whose physics() hook = union of all interfaces' priors (+ couplings)."""

    def __init__(self, interfaces: Sequence[PhysicsInterface], couplings: Sequence[Prior], ctx: dict, **kw):
        super().__init__(**kw)
        self.interfaces = list(interfaces)
        self.couplings = list(couplings)
        self.ctx = ctx
        self.use_priors = True

    def all_priors(self) -> List[tuple]:
        out = [(i.key, p) for i in self.interfaces for p in i.priors]
        out += [("coupling", p) for p in self.couplings]
        return out

    def physics(self, x: Dict[str, torch.Tensor]) -> None:
        if not self.use_priors:
            return
        for owner, p in self.all_priors():
            if p.enabled:
                r = p.residual(x, self.ctx)
                # Gaussian tolerance on every component, summed per state (one factor per state inside the data plate)
                pyro.factor(f"{owner}.{p.key}", (-0.5 * (r / p.tolerance) ** 2).sum(-1))


# ── training ────────────────────────────────────────────────────────────────

def build_and_train(X: np.ndarray, features: List[str], interfaces, couplings, ctx: dict, *, use_priors: bool = True,
                    latent_dim: int = 4, hidden_dim: int = 128, epochs: int = 800, lr: float = 2e-3,
                    batch_size: int = 64, obs_sigma: float = 0.05, seed: int = 0, log=print) -> tuple:
    set_seed(seed)
    import pyro
    pyro.clear_param_store()
    norm = MWNormaliser.fit(X, features)
    vae = JointManifold(interfaces, couplings, ctx, n_features=len(features), latent_dim=latent_dim,
                        hidden_dim=hidden_dim, dropout=0.0, obs_sigma=[obs_sigma] * len(features),
                        feature_names=features, kl_weight=0.1)
    vae.set_normaliser(norm)
    vae.use_priors = use_priors
    t0 = time.time()
    tr = MWTrainer(vae, lr=lr, epochs=epochs, batch_size=batch_size, verbose=False, device=torch.device("cpu"))
    losses = tr.fit(norm.transform(X, clip=None))
    log(f"  joint manifold trained ({'with' if use_priors else 'WITHOUT'} priors): latent {latent_dim}D, "
        f"{epochs} epochs, {time.time() - t0:.1f} s on CPU, final loss/sample {losses[-1]:.2f}")
    vae.eval()
    return vae, norm, losses


class QueryHead(nn.Module):
    """Amortised forward reader: known dials -> latent point. Trained after the manifold, on encoder means."""

    def __init__(self, n_in: int, latent_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SELU(), nn.Linear(hidden, hidden), nn.SELU(),
                                 nn.Linear(hidden, latent_dim))

    def forward(self, c):
        return self.net(c)


def train_query_head(vae: JointManifold, norm: MWNormaliser, X: np.ndarray, known_idx: List[int],
                     epochs: int = 1500, seed: int = 0) -> QueryHead:
    torch.manual_seed(seed)
    Xn = torch.as_tensor(norm.transform(X, clip=None), dtype=torch.float32)
    with torch.no_grad():
        z_target = vae.encode(Xn)[0]
    head = QueryHead(len(known_idx), vae.latent_dim)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    c = Xn[:, known_idx]
    for _ in range(epochs):
        opt.zero_grad()
        z = head(c)
        loss = F.mse_loss(z, z_target) + F.mse_loss(vae.decode(z)[:, known_idx], c)
        loss.backward(); opt.step()
    head.eval()
    return head


def latent_search(vae: JointManifold, known_idx: List[int], known_norm: torch.Tensor, z0: Optional[torch.Tensor] = None,
                  steps: int = 200, lr: float = 0.05, prior_w: float = 1e-3, restarts: int = 4) -> torch.Tensor:
    """Find the manifold point whose decoded known features match the query. Works for ANY subset:
    forward (dials known) or inverse (field known, dials hidden)."""
    B = known_norm.shape[0]
    sig = vae.obs_sigma[known_idx]
    best_z, best_l = None, None
    for r in range(restarts):
        if z0 is not None and r == 0:
            z = z0.clone().detach()
        else:
            g = torch.Generator().manual_seed(1000 + r)
            z = torch.randn(B, vae.latent_dim, generator=g) * 0.7
        z.requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            l = (((vae.decode(z)[:, known_idx] - known_norm) / sig) ** 2).mean(-1) + prior_w * (z ** 2).sum(-1)
            l.sum().backward(); opt.step()
        with torch.no_grad():
            l = (((vae.decode(z)[:, known_idx] - known_norm) / sig) ** 2).mean(-1)
        if best_z is None:
            best_z, best_l = z.detach().clone(), l
        else:
            better = l < best_l
            best_z[better] = z.detach()[better]; best_l = torch.minimum(best_l, l)
    return best_z


def decode_physical(vae: JointManifold, norm: MWNormaliser, z: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return norm.inverse(vae.decode(z).numpy())


def prior_violations(vae: JointManifold, X_phys: np.ndarray, k_sigma: float = 3.0) -> Dict[str, float]:
    """Share of states breaking each prior by more than k_sigma tolerances (physical units)."""
    x = {n: torch.as_tensor(X_phys[:, i], dtype=torch.float32) for i, n in enumerate(vae.feature_names)}
    out = {}
    with torch.no_grad():
        for owner, p in vae.all_priors():
            r = p.residual(x, vae.ctx)
            out[f"{owner}.{p.key}"] = float(((r.abs() > k_sigma * p.tolerance).any(-1)).float().mean())
    return out


def prior_residual_scores(vae: JointManifold, X_phys: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-state RMS residual of each prior, in tolerance units: which law a state breaks, and by how much."""
    x = {n: torch.as_tensor(X_phys[:, i], dtype=torch.float32) for i, n in enumerate(vae.feature_names)}
    with torch.no_grad():
        return {f"{o}.{p.key}": ((p.residual(x, vae.ctx) / p.tolerance) ** 2).mean(-1).sqrt().numpy()
                for o, p in vae.all_priors()}
