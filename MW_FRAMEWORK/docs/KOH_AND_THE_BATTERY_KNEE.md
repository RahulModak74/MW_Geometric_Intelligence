# MW as an extension of Kennedy–O'Hagan, and why a geodesic walk finds the battery knee

Two questions people ask about MW:

1. *"Isn't this just Bayesian model calibration?"* Yes, at its root. MW extends the Kennedy–O'Hagan (KOH) framework.
2. *"How can a walk on a manifold predict a battery's knee?"* Because the priors make the manifold's coordinates physical. Then the knee is a fold in the manifold, and the walk follows it.

This note explains both.

---

## Part 1 — MW extends Kennedy–O'Hagan (KOH)

### KOH in one line

Kennedy and O'Hagan (2001, *Bayesian calibration of computer models*, JRSS-B) write a measurement as:

```
y(x) = η(x, θ) + δ(x) + ε
```

| Term | Meaning |
|------|---------|
| η(x, θ) | the physics model (a simulator) at inputs x and unknown parameters θ |
| θ | calibration parameters — the physical constants you want to learn |
| δ(x) | model discrepancy — what the physics gets wrong |
| ε | measurement noise |

KOH puts **Gaussian processes** on η (an emulator of the simulator) and on δ. Then it infers θ and δ together.

### The same structure in MW

| KOH | MW | Code |
|-----|----|------|
| η(x, θ) — physics model | the laws in `physics()` | `constraint()`, `bound()` |
| θ — calibration parameters | global latent constants | `physics_globals()`, e.g. Ea, A, B in `domains/battery.py` |
| δ(x) — discrepancy | the residual of each law on the learned manifold, with its tolerance | `constraint(name, residual, tolerance)` |
| ε — noise | observation noise per feature | `obs_sigma`, tiers |
| GP input space | the learned latent manifold z | `MWVAE.encode` / `decode` |

Example 03 is KOH calibration in this sense. It learns θ = (Ea, A, B) from fleet data, and the manifold absorbs what the law misses.

### Where MW goes beyond KOH

**1. Real priors, not Gaussian approximations.**
KOH puts Gaussian processes on everything. Many battery quantities are not Gaussian:

| Quantity | Natural prior | Why a GP struggles |
|----------|---------------|--------------------|
| Activation energy, rate constants | LogNormal (positive, multiplicative) | a GP allows negative values |
| Fractions (SOH, chemistry share) | Beta | a GP is unbounded |
| Regime switches: plating on/off, particle cracking, chemistry LFP vs NMC | **Bernoulli** / Categorical | a GP is continuous; discrete events need Laplace or EP approximations that blur the switch |
| Rare violent events: thermal runaway, disruptions | StudentT, Cauchy | a GP has thin Gaussian tails |

Pyro takes these priors directly. Discrete regimes can even be summed out exactly with enumeration (`TraceEnum_ELBO`), so no approximation is needed:

```python
# sketch: lithium plating as a Bernoulli regime, enumerated exactly
@config_enumerate
def physics(self, x):
    p_plating = torch.sigmoid((self.k_plate * x["c_rate"] - x["temperature_c"]) / self.width)
    plating = pyro.sample("plating", dist.Bernoulli(p_plating))
    fade_rate = self.base_rate * (1 + plating * self.plating_boost)
    constraint("fade", x["soh_rate"] + fade_rate, tol)
```

**2. Scale.**
An exact GP costs O(N³) in the number of data points N. MW amortises inference in an encoder. Scoring one state is one encoder and one decoder pass: O(n) in the number of features, independent of N.

**3. Discrepancy you can read.**
KOH gives one δ(x). MW gives a residual per law and a contribution per sensor (`explain()`). You see *which* law the data disagrees with, and *which* sensor drives it.

**4. Geometry.**
KOH does not give a manifold. MW does. That is what Part 2 uses.

---

## Part 2 — Why a geodesic walk gives the battery knee

### Step 1: any VAE with Pyro priors is already a Riemannian manifold

A trained decoder maps latent coordinates z to sensor space. It induces the pullback metric:

```
G(z) = J(z)ᵀ W J(z),     J = ∂decoder/∂z,   W = diag(1/obs_sigma²)
```

This holds for any VAE. It is standard differential geometry, not an MW invention.
→ `geometry.pullback_metric`

### Step 2: MW makes the coordinates physical

In a plain VAE, latent directions mean nothing. They are whatever the optimiser found.

In MW, we deliberately tie the priors to a system of physics: Arrhenius, √t SEI growth, cycle stress, plating thresholds. The decoder must produce states that obey those laws. So directions on the manifold acquire physical meaning:

- one direction is **aging** (time, throughput)
- one is **thermal stress**
- one is **charge rate**

The time-like direction carries the Lorentzian sign. It is the arrow of time: health can only fall, and only so fast (`geometry.LorentzianCone`).

### Step 3: the knee is a fold in the manifold

Capacity fade has two regimes:

- **Before the knee:** SEI growth dominates. Fade is slow and goes as √t. Moving along the aging direction barely changes SOH.
- **After the knee:** lithium plating or particle cracking switches on (the Bernoulli regime from Part 1). Fade accelerates. The same step along aging now moves SOH a lot.

On the manifold, this shows up as **curvature**. The decoder's Jacobian along the aging direction is small before the switch and large after it. The metric G stretches there. In the picture, the manifold folds.

### Step 4: the geodesic walk follows the fold

A geodesic walk steps forward along the time-like direction, and always takes the shortest physical path on the manifold. It does not need a knee model. It only needs the manifold.

- Before the fold, each step is spent mostly on time. SOH drifts down slowly.
- At the fold, the manifold bends. The same steps are now spent mostly on SOH.
- Project the walk onto the (cycles, SOH) plane. The bend appears as a **knee**.

**The knee is the shadow of the manifold's curvature on the SOH-vs-cycles plane.**

That is why people find it surprising. There is no separate knee detector. The knee comes from geometry the physics priors put there. Where the cell sits relative to the fold — its distance along the geodesic to the high-curvature region — is the remaining life before the knee. Because the walk is Bayesian, that distance comes with a credible interval.

### Why this beats curve-fitting the knee

| Curve fitting (e.g. piecewise or double-exponential on SOH vs cycles) | MW geodesic walk |
|---|---|
| Needs a cell to *pass* its knee before the fit sees it | Knee position comes from fleet physics, before this cell reaches it |
| One curve per cell, no reason for differences | Each cell's knee moves with its temperature, C-rate and DoD, through the physics |
| No uncertainty, or bootstrap uncertainty | Posterior uncertainty from the Bayesian model |
| No guard against impossible trajectories | Lorentzian cone rejects impossible fade rates and health "recovering" |

---

## What is in this repository, and what is commercial

This open-source repository contains the building blocks:

- physics priors and learned constants (KOH-style calibration) — `domains/battery.py`, example 03
- the pullback metric and geodesics — `geometry.py`, example 05
- the Lorentzian arrow of time — `LorentzianCone`, example 05

The full battery pipeline is part of the **commercial version (BayesianBESS)**. It adds:

- Bernoulli and categorical regime priors (plating, cracking, chemistry branching)
- the time-like aging coordinate built into the manifold
- geodesic walks for knee prediction and remaining-life estimates with credible intervals
- calibration on real fleet and cycler data

---

## References

- Kennedy, M. C. and O'Hagan, A. (2001). Bayesian calibration of computer models. *Journal of the Royal Statistical Society, Series B*, 63(3), 425–464.
- Arvanitidis, G., Hansen, L. K. and Hauberg, S. (2018). Latent space oddity: on the curvature of deep generative models. *ICLR*.
- Modak, R. and Walawalkar, R. *Formal Theory of the Modak-Walawalkar Framework as Geometric Intelligence*. DOI 10.5281/zenodo.19304813.
- Modak, R. and Walawalkar, R. *Geometric World Models with a Lorentzian Arrow of Time*.
