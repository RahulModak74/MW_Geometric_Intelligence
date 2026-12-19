# Add your own domain

Two routes. Start with JSON. Move to Python when a law needs it.

---

## Route 1 — JSON config (no Python)

Copy `configs/rf_spectrum.json` and edit.

### 1. List the features

```json
{"name": "pump_pressure_bar", "baseline": 6.0, "sigma": 0.4, "tier": 1}
```

- `baseline` — the nominal value.
- `sigma` — natural variability in normal operation (not sensor noise).
- `tier` — trust: 1 measured and reliable, 2 primary derived, 3 inferred. Or give `obs_sigma` directly.

Do not know baseline and sigma? Leave the config out and use `MWDetector()` — it fits scales from data. Add physics later.

### 2. Write the laws you know

All in physical units.

```json
{"name": "affinity_law", "type": "linear",
 "terms": {"pump_head_m": 1.0, "speed_sq_scaled": -1.0}, "constant": 0.0,
 "tolerance": 0.5, "why": "Head scales with speed squared."}

{"name": "temp_range", "type": "range", "feature": "bearing_temp_c",
 "min": 10, "max": 85, "tolerance": 1.0, "why": "Grease rated to 85 C."}

{"name": "efficiency", "type": "ratio", "numerator": "power_out_kw",
 "denominator": "power_in_kw", "value": 0.82, "tolerance": 0.05}
```

Add `"kind": "studentt"` for laws that real, rare events may violate hard.

Always fill `why`. It is documentation for the next engineer.

**Tolerance rule:** near the reconstruction noise of the features involved — roughly `obs_sigma × sigma` in physical units. Too tight hurts (see `docs/WHY.md`).

### 3. Train and score

```python
from mw_framework import MWDetector
det = MWDetector(config="configs/my_pump.json").fit(normal_df)
det.save("pump.pth")
```

or `python -m mw_framework.cli train --config configs/my_pump.json --data normal.csv --out pump.pth`.

---

## Route 2 — Python class (full power)

Use this when a law is nonlinear, needs intermediate quantities, or has unknown constants you want to learn.

```python
import torch, math, pyro, pyro.distributions as dist
from pyro.distributions import constraints as pc
from mw_framework import MWVAE, MWDetector, constraint, bound

FEATURES = ["flow_lpm", "head_m", "speed_rpm", "power_kw"]

class PumpVAE(MWVAE):
    def __init__(self, **kw):
        kw.setdefault("n_features", len(FEATURES))
        kw.setdefault("feature_names", FEATURES)
        super().__init__(**kw)

    # optional: an unknown constant, learned from data
    def physics_globals(self):
        self._eff = pyro.sample("efficiency", dist.Beta(8.0, 2.0))

    def physics_globals_guide(self):
        a = pyro.param(f"{self._pyro_name}_a", torch.tensor(8.0), constraint=pc.positive)
        b = pyro.param(f"{self._pyro_name}_b", torch.tensor(2.0), constraint=pc.positive)
        pyro.sample("efficiency", dist.Beta(a, b))

    # x: dict of decoded features in PHYSICAL units, each shape (batch,)
    def physics(self, x):
        hydraulic_kw = 1000 * 9.81 * x["head_m"] * x["flow_lpm"] / 60000 / 1000
        constraint("power_balance", x["power_kw"] * self._eff - hydraulic_kw, 0.3)
        bound("positive_flow", x["flow_lpm"], low=0.0, tolerance=1.0)

det = MWDetector(vae=PumpVAE(latent_dim=2)).fit(normal_df[FEATURES])
```

Templates: `mw_framework/domains/electrical.py` (smallest), `battery.py` (learned constants), `navier_stokes.py` (heavy-tailed laws).

To reload a saved model later, the class must be importable — put it in a module, not inside a script's `__main__`.

---

## Route 3 — several subsystems

Use `ManifoldAlgebra` (see `examples/04_manifold_algebra.py`) when your system has parts with their own physics, couplings you can write down, or sensor groups that go offline.

---

## Checklist before trusting it

1. Train on normal data only, ideally from more than one site or season.
2. Check the false-alarm rate on **held-out** normal data. `MWDetector` targets ~1%.
3. Inject the faults you care about (`datasets.py` shows how) and measure AUC per fault.
4. Compare with a plain `MWDetector()` and an Isolation Forest. If physics does not help, say so — and ask whether your training data is cleaner than reality.
5. Read `explain()` for a few alerts with a domain expert. If the drivers make no physical sense, the model is wrong even if the AUC is high.
6. Read `docs/LIMITATIONS.md`.
