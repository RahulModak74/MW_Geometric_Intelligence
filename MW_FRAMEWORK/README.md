# MW\* Framework: physics as Bayesian priors on a learned manifold

**The core library of the Modak–Walawalkar (MW\*) framework.** Every MW\* application in this repository (the Multiphysics
Solver + CAD, battery analytics, quantum, gravity, robotics) is built on the same few ideas, and this folder is where they
live as code you can read in an afternoon and run on a laptop CPU.

```
classical:  physics -> PDEs -> mesh -> numerical solve (grid, time steps, GPU/HPC)  -> one answer
MW*:        physics -> Bayesian priors -> learned manifold (laptop CPU)  -> one pass -> every answer, with its MW distance
```

## The idea in four lines

1. Physics confines a real system to a thin surface, a **manifold**, inside its sensor or design space.
2. A Bayesian VAE **learns** that surface from trusted data: an open solver's runs, a rig, or normal field data.
3. Known laws enter as **priors and likelihood terms** with tolerances, so the learned surface must obey them; unknown
   constants (activation energy, drag, cooling) become **latent variables** the data recovers.
4. Any new state is scored by its **MW distance** from the surface: one forward pass, O(n) in the number of features.
   Small distance = physical and trusted; large distance = a fault, a forgery, or a design outside what was learned.

**No GPU needed, ever:** training and reading run on a laptop CPU (`MW_DEVICE=cpu`); the same core powers full-fidelity
design in the [Multiphysics Solver](../MW_MULTIPHYSICS_SOLVER_CAD) (2,000 rotor designs in 3 s, within 0.7 % of the solver).
Book: [*MW\*: A New Mathematical Solver*](../MW_Solver_Edition3.pdf).

Theory: *Formal Theory of the Modak–Walawalkar Framework as Geometric Intelligence*,
[DOI 10.5281/zenodo.19304813](https://doi.org/10.5281/zenodo.19304813), and the books in the [repository root](../README.md).

---

## Quick start

```bash
cd MW_FRAMEWORK
pip install -r requirements.txt          # numpy, pandas, torch, pyro-ppl, scikit-learn (+ matplotlib)
python examples/00_hello_manifold.py     # 15 seconds
./run_all_examples.sh                    # all seven, ~6 minutes on CPU
./run_all_examples.sh --quick            # smoke test, ~2 minutes
pytest -q                                # fast test suite
MW_DEVICE=cpu python examples/01_why_physics_priors.py   # force CPU (default: CUDA if present; never required)
```

Five lines on your own data:

```python
from mw_framework import MWDetector
det = MWDetector(config="configs/rf_spectrum.json").fit(normal_df)   # normal data only
det.risk_score(new_df)          # 0-100, 50 = calibrated threshold (~1 % false alarms)
det.predict(new_df)             # 1 normal, -1 anomaly (scikit-learn convention)
det.explain(new_df.iloc[[0]])   # risk, uncertainty, which sensors drove it
```

From the shell:

```bash
python -m mw_framework.cli demo-data --out data
python -m mw_framework.cli train --config configs/rf_spectrum.json --data data/rf_train.csv --out rf.pth
python -m mw_framework.cli score --model rf.pth --data data/rf_test.csv --label-col anomaly_type
```

---

## Seven examples, each answering one WHY

Each example generates its data from physics, explains itself, compares against a baseline and ends with a takeaway.
Numbers are from one CPU run.

| # | Example | The WHY it answers | Headline result |
|---|---------|--------------------|-----------------|
| 00 | `hello_manifold` | Why a manifold, not per-sensor thresholds? | Points inside a circle: z-score AUC **0.00** (ranks them as safest), MW\* **0.99** |
| 01 | `why_physics_priors` | Why add physics if a VAE learns anyway? | With 20 % dirty training data: plain VAE **0.72**, physics VAE **0.87** |
| 02 | `rf_spectrum_config` | Can a domain expert use this without Python? | 25-band RF from a JSON file. Coordinated attack: z-score **0.81**, MW\* **1.00**; GNSS spoof **0.93 → 1.00** with the L1–L2 law |
| 03 | `battery_physics_posterior` | Why make constants latent variables? | Fleet data recovers activation energy **≈ 0.43 eV** (true 0.45) and both fade coefficients within ~5 % |
| 04 | `manifold_algebra` | Why compose pieces instead of one big VAE? | Cooling failure **0.89 → 0.99**, voltage drift **0.75 → 0.92**; each fault lands in its own sub-manifold |
| 05 | `geometry_and_arrow_of_time` | Why geometry? Why a Lorentzian time axis? | Geodesic recovers true arc length (**5.02** vs 5.06); light cone catches **20/20** tampered battery histories, snapshots **2/20** |
| 06 | `navier_stokes_validator` | Can MW\* validate a solver or world model? | Distance rises **1.0× → 5×+** with coarse-solver error and names the cause (numerical viscosity) |

Plots land in `examples/outputs/`.

---

## Applications built on this framework

| Application | Where | What the framework does in it |
|---|---|---|
| **MW\* Multiphysics Solver + CAD** | [`../MW_MULTIPHYSICS_SOLVER_CAD`](../MW_MULTIPHYSICS_SOLVER_CAD) | `MWVAE` + priors become one **joint manifold** across physics; open solvers (CCBlade, PyBaMM, PySCF, Gmsh + scikit-fem) make the data; a parametric CAD is the front end. Wind rotor: 2,000 designs searched in seconds, winner within 0.7 % of the solver. Electro-thermal cell: 0.087 ms per answer vs 1.69 s per PyBaMM solve |
| Wind turbine with the Betz limit | [`../WIND_TURBINE_EXAMPLE`](../WIND_TURBINE_EXAMPLE) | the five-step recipe in one file: one law, one prior, Betz violations 0.36 % → 0.00 % |
| Battery geometry (Riemannian / Lorentzian) | [`../BATTERY_EXAMPLE_RIEMANNIAN_LORENTZIAN.py`](../BATTERY_EXAMPLE_RIEMANNIAN_LORENTZIAN.py) | `geometry.py`: geodesic ageing paths, light-cone tamper checks |
| Kohn–Sham / quantum | [`../KOHN_SHAM`](../KOHN_SHAM), 1000-qubit logs at the root | sparse-Hilbert-space manifolds (fibre bundles) |
| General relativity | [REDISCOVER_GR_REGIME2](https://github.com/RahulModak74/REDISCOVER_GR_REGIME2) | a family of Einstein-like universes as priors, one survivor |

**Regime 1** builds the manifold from laws and measured data alone. **Regime 2** (the Multiphysics Solver) stands on the
shoulders of existing open solvers: they make the trusted data, MW\* learns the design space and answers in milliseconds,
and known-truth gates decide when it may be trusted.

---

## What is in the box

```
mw_framework/
  core.py          MWNormaliser, MWVAE, constraint(), bound(), MWTrainer, calibrate(), risk_score()
  config.py        JSON domain configs -> ConfigVAE (linear / range / ratio laws)
  detector.py      MWDetector: scikit-learn API, explain(), save/load
  algebra.py       ManifoldAlgebra: product, fibre, glue, marginal_distance
  geometry.py      pullback metric, geodesics, path_support, LorentzianCone
  domains/         BatteryVAE, NavierStokesVAE, OhmJouleVAE  (templates for your own)
  datasets.py      physics-generated synthetic data for every example
  checkpoint.py    one .pth file = weights + config + normaliser + calibration
  cli.py           train / score / demo-data
configs/rf_spectrum.json    a complete domain in JSON, each law with a "why"
examples/                   00-06, run in order
docs/                       WHY.md, THEORY_TO_CODE.md, ADD_YOUR_DOMAIN.md, KOH_AND_THE_BATTERY_KNEE.md, LIMITATIONS.md
tests/                      fast pytest suite
```

### The core API in one screen

*For developers*
- *`MWVAE`: subclass it and write `physics(x)` (x = dict of decoded features); inside, call `constraint(name, residual, tolerance)`
  for a law (`residual` ≈ 0 when obeyed) and `bound(name, value, low, high)` for an inequality (Betz, positivity, energy
  ceilings). Unknown law constants go in `physics_globals()` as `pyro.sample` sites, so their posterior is learned in training.*
- *`MWTrainer(model, ...).fit(X_norm)`: SVI with the priors in the ELBO. `MWNormaliser` keeps physical units outside,
  normalised features inside.*
- *`calibrate(model, X_heldout)` + `risk_score()`: MW distance → 0-100 risk with a threshold at ~1 % false alarms.*
- *`ManifoldAlgebra`: product (independent subsystems), fibre (one subsystem conditioned on another), glue (shared
  boundary), `marginal_distance` (which piece is off).*
- *`geometry.py`: pullback metric of the decoder, geodesics between states, `path_support` (does a path stay where data
  was), `LorentzianCone` (allowed rates of change over time: the arrow of time as a light cone).*
- *A tolerance near the decoder's reconstruction noise (~0.05 of a feature's spread) is a good start; tighter makes both fit
  and law worse (see `docs/LIMITATIONS.md`).*

## Read next

- **[docs/WHY.md](docs/WHY.md)**: every design decision, one question at a time.
- **[docs/THEORY_TO_CODE.md](docs/THEORY_TO_CODE.md)**: each concept in the theory, mapped to a file and function.
- **[docs/ADD_YOUR_DOMAIN.md](docs/ADD_YOUR_DOMAIN.md)**: your own system in 15 minutes, JSON first, Python when needed.
- **[docs/KOH_AND_THE_BATTERY_KNEE.md](docs/KOH_AND_THE_BATTERY_KNEE.md)**: MW\* as an extension of Kennedy–O'Hagan, and how a geodesic walk finds the battery knee.
- **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)**: where it ties a plain VAE, where tolerances hurt, how to read posterior widths.

This folder is the teaching edition: small, readable, every result reproducible on a laptop. The applications above run on
the same core.

## Cite

See `CITATION.cff`. Modak, R. and Walawalkar, R., *Formal Theory of the Modak–Walawalkar Framework as Geometric
Intelligence*, DOI 10.5281/zenodo.19304813.

## License

Apache-2.0. © 2026 Bayesian Cybersecurity Pvt Ltd, Rahul Modak and Dr Rahul Walawalkar.

*\*MW = Modak–Walawalkar framework (Rahul Modak and Dr Rahul Walawalkar).*
