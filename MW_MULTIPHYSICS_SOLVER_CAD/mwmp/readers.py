"""
One reader interface over every trained manifold, so the Virtual Lab, Parameter Sweep and Compiler work the same way
for native models (battery_et) and imported user models.

    r = get_reader(mid)
    r.dials, r.bounds, r.scalars            names
    r.read(D)  -> dict with physical states, scalar outputs, MW distance, alert level, per-prior residuals, failed prior
"""
from __future__ import annotations

import os
import time
from typing import Dict

import numpy as np
import torch

from . import user_models as U
from .joint import JointManifold, QueryHead, latent_search, decode_physical, prior_residual_scores

_CACHE: Dict[str, tuple] = {}


class Reader:
    def __init__(self, mid, vae, norm, head, known, features, dials, bounds, threshold, cal_sigma, version, curves=None):
        self.mid, self.vae, self.norm, self.head = mid, vae, norm, head
        self.known, self.features, self.dials, self.bounds = known, features, dials, bounds
        self.threshold, self.cal_sigma, self.version, self.curves = threshold, cal_sigma, version, curves

    # scalar outputs per state (overridden for curve models)
    def scalar_names(self):
        return [f for f in self.features if f not in self.dials]

    def scalars(self, P):
        return {n: P[:, self.features.index(n)] for n in self.scalar_names()}

    def read(self, D: np.ndarray, refine: bool = True) -> dict:
        D = np.atleast_2d(np.asarray(D, dtype=np.float64))
        x = np.zeros((len(D), len(self.features))); x[:, self.known] = D
        c = torch.as_tensor(self.norm.transform(x, clip=None)[:, self.known], dtype=torch.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            z = self.head(c)
        if refine:
            z = latent_search(self.vae, self.known, c, z0=z, steps=150, restarts=1)
        P = decode_physical(self.vae, self.norm, z)
        sec = time.perf_counter() - t0
        with torch.no_grad():
            d = self.vae.mw_distance(torch.as_tensor(self.norm.transform(P, clip=None), dtype=torch.float32), 1)[0].numpy()
        res = prior_residual_scores(self.vae, P)
        names = list(res)
        if names:
            M = np.stack([res[k] for k in names], 1)
            worst = M.argmax(1)
            failed = [names[w] if M[i, w] > 3 else "" for i, w in enumerate(worst)]
        else:
            failed = [""] * len(D)
        inside = np.all([(D[:, i] >= self.bounds[n][0]) & (D[:, i] <= self.bounds[n][1]) for i, n in enumerate(self.dials)], 0)
        alert = np.where(~inside, "EXTRAPOLATING", np.where(np.array(failed) != "", "LAW", np.where(
            d > self.threshold, "WATCH", "OK"))) if self.threshold is not None else np.where(~inside, "EXTRAPOLATING", "OK")
        return {"P": P, "scalars": self.scalars(P), "mw_distance": d, "alert_level": alert, "residuals": res,
                "failed_prior": failed, "seconds": sec}


class BatteryReader(Reader):
    """battery_et: outputs are V and T curves; the sweep reports engineering scalars derived from them."""

    def scalar_names(self):
        return ["V_end_V", "V_mean_V", "T_max_C", "dT_max_K", "energy_Wh"]

    def scalars(self, P):
        from .physics import battery_et_data as D
        V, T = P[:, 3:3 + D.N_PTS], P[:, 3 + D.N_PTS:]
        return {"V_end_V": V[:, -1], "V_mean_V": V.mean(1), "T_max_C": T.max(1), "dT_max_K": T.max(1) - P[:, 1],
                "energy_Wh": V.mean(1) * 0.7 * 5.0}


def get_reader(mid: str) -> Reader | None:
    from mw_framework import MWNormaliser
    if mid == "battery_et":
        from .physics import battery_et as B, battery_et_data as D
        p = os.path.join(B.RUN_DIR, "model_A.pt")
        if not os.path.exists(p):
            return None
        mt = os.path.getmtime(p)
        if _CACHE.get(mid, (None,))[0] == mt:
            return _CACHE[mid][1]
        vae, norm, head, ck = B.load_reader()
        r = BatteryReader(mid, vae, norm, head, ck["known_fwd"], ck["features"], D.INPUTS, {k: list(v) for k, v in D.BOUNDS.items()},
                          None, None, time.strftime("%Y%m%d-%H%M", time.localtime(mt)),
                          curves={"x": D.DOD.tolist(), "x_name": "depth_of_discharge",
                                  "groups": {"voltage_V": D.V_NAMES, "temperature_C": D.T_NAMES}})
        # calibrate a distance threshold once, on held-out solver data
        X = np.load(os.path.join(B.RUN_DIR, "data.npz"))["data"]
        dd = vae.mw_distance(torch.as_tensor(norm.transform(X[-100:], clip=None), dtype=torch.float32), 1)[0].numpy()
        r.threshold = float(np.percentile(dd, 99))
        _CACHE[mid] = (mt, r)
        return r
    if mid.startswith("u_"):
        p = U.path(mid, "model.pt")
        if not os.path.exists(p):
            return None
        mt = os.path.getmtime(p)
        if _CACHE.get(mid, (None,))[0] == mt:
            return _CACHE[mid][1]
        ck = torch.load(p, weights_only=False)
        ifs, coup = U.build_priors(ck["spec"])
        vae = JointManifold(ifs, coup, {}, **ck["config"]); vae.load_state_dict(ck["state"]); vae.eval()
        head = QueryHead(len(ck["known"]), vae.latent_dim); head.load_state_dict(ck["head"]); head.eval()
        rg = ck["spec"]["ranges"]
        r = Reader(mid, vae, MWNormaliser.from_dict(ck["norm"]), head, ck["known"], ck["features"], ck["dials"],
                   {d: rg[d] for d in ck["dials"]}, ck["threshold"], ck["cal_sigma"], time.strftime("%Y%m%d-%H%M", time.localtime(mt)))
        _CACHE[mid] = (mt, r)
        return r
    return None
