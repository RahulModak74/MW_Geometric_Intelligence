# Na-ion high-entropy cathode: MW demo plan

Target project: "Smart Data-Driven Device Engineering for High-Entropy Sodium-Ion Electrodes"
(RISE, TCG CREST Kolkata / CSIR-NCL Pune; apply by 10 Dec 2026). Their stack: ML-assisted DFT screening,
local lattice distortion, MD / ML potentials, device-level engineering. This demo shows the layer MW supplies:
**calibrated-uncertainty surrogate + screening/active-learning loop on top of real DFT labels.**
It replaces the Fe-O proxy (`../he_cathode_demo`), which had no sodium and was rejected.

Written 2026-11-21. Hand-off friendly: every stage is a CLI subcommand, data is cached and resumable.

## 0. Framing (owner, 2026-11-21): VASP plays the role PyBaMM played in the battery work

Same recipe as `~/SANDIA_TEST_MW` (PART1 generator + gates, PART2 `PYBAMM_ALTERNATIVE` head-to-head):

| Battery pipeline | Na-ion HE pipeline |
|---|---|
| PyBaMM / closed-form ageing law = the physics generator | DFT = the generator (PySCF now; VASP/QE on the project's data later) |
| Understand the solver, then closed-loop data generation | Understand what DFT varies (metal, local distortion, HE environment), generate labels in a loop |
| Coverage-driven generator + selftest + gates | `loop` subcommand: coverage/diversity-driven batch picks, fixed held-out set, per-round gate |
| MW manifold trained once, forecasts in ms | MW surrogate screens 5,000-20,000 configs in seconds, no DFT |
| Head-to-head vs fitted PyBaMM SPM/SPMe/DFN | MW vs closed-form baseline (ridge on metal id + electrostatics) now; vs a DFT-fitted cheaper model later |
| Claim: MW beats PyBaMM on held-out real cells (measured) | Claim to earn the same way: held-out DFT labels first, VASP labels next. NOT yet claimed |

Product statement (as in PYBAMM_ALTERNATIVE/PLAN.md): deployment-time questions (screen thousands of candidate
sites/compositions) go to MW; design-time questions (exact electronic structure of a new compound) stay with DFT,
and DFT is also the label source that keeps MW honest. Always carry sigma and out-of-domain flags.

Closed loop command: `python3 demo.py loop --rounds 3 --batch 22` (needs >=100 base labels from `label`).
Each round: train -> calibrate -> screen pool -> diversity-weighted (k-center among most uncertain) batch -> real DFT
-> retrain. Output `loop_results.json`. Max-sigma alone lost to random on the Fe proxy, hence the diversity weighting;
whether it helps is measured in `study` (learning curve) and not assumed.

## 1. What is physically modelled (and what is not)

| Piece | Choice | Why |
|---|---|---|
| Chemistry | neutral tetrahedral d0 oxo-hydroxo units: Ti(OH)4, Zr(OH)4, VO(OH)3, NbO(OH)3, MoO2(OH)2 + one Na+ | closed shell, converge in ~15-30 SCF cycles. Open-shell TM clusters did not converge in PySCF (2026-11-20 finding); highly charged anionic MO3 clusters also cycled for 200 iterations (tested 2026-11-21) |
| High-entropy aspect | the central metal is drawn from 5 elements; 6 embedding point charges around the cluster are drawn from a random composition over the same 5 metals (charge ~ 0.15 x formal valence). Configurational entropy of that composition is a feature | local chemical disorder of an HE lattice acts on a site through its electrostatic environment |
| Local lattice distortion | Gaussian atom displacement (sigma 0.05 A), random OH azimuth, Na site jitter | HE hallmark |
| Label 1: Na+ affinity | E_bind = E(cluster+Na+) - E(cluster) - E(Na+), all in the same embedding, PBE/def2-SVP, density fitting, eV | Na-site energy: sets the insertion/extraction energetics |
| Label 2: LUMO of Na-loaded cluster (eV) | KS eigenvalue | electron-acceptor level, **qualitative** redox indicator |

NOT claimed: a true Na insertion voltage (needs the reduced open-shell state + a periodic host), real HE lattice
thermodynamics (mixing enthalpy, phase stability), MD / ML-potential layer, BSSE correction, any experimental match.
A cluster with point-charge embedding is a stand-in for the periodic DFT (VASP/QE) the project will own.

## 2. MW approach (what MW adds, in order of evidence)

1. **Surrogate with ensemble sigma** (`mwqc.surrogate.MWSurrogate`) predicts both labels from cheap features.
2. **Calibrated uncertainty**: held-out +/-2 sigma coverage before and after calibration (target 95%).
3. **Transfer test**: leave-one-metal-out. Expected to be hard; the honest result is reported, not hidden.
4. **Screening loop**: score ~20,000 virtual configurations in seconds, rank by (E_bind, LUMO) window, queue
   the most uncertain for the next DFT batch.
5. **Active learning**: max-sigma vs random is *tested*, not assumed (it lost to random on the Fe proxy;
   report whatever happens, with repeats).

Pitch line: calibrated-uncertainty surrogate + screening loop on the project's own DFT data. Do not claim
DFT-call savings unless stage 5 shows them.

## 3. Files

- `demo.py` : CLI `label | study | loop | all`. Config generator, PySCF label worker pool, features, surrogate study.
- `data/labels.jsonl` : one JSON line per finished DFT config (resumable; index i regenerates the geometry).
- `results.json`, `screen_result.npz` : outputs of `study`.
- `STATUS.md` : live status and next steps (update it at each stop).

## 4. Execution

```
python3 demo.py label --n 150 --workers 11      # ~30-60 min, resumable, background it
python3 demo.py study                           # ~2 min
python3 demo.py label --n 40 --basis sto-3g --quick   # smoke test (minutes)
```

## 5. Milestones and hand-off checklist

- [x] M0 feasibility timing (def2-SVP, neutral clusters: 16-30 s/solve at 12 threads, 4/5 converged first try)
- [ ] M1 label generation: >=120 converged configs across all 5 metals (check `study` prints per-metal counts)
- [ ] M2 study run: learning curve, calibration, leave-one-metal-out, screening
- [ ] M3 upgrade candidates (any agent can pick one):
  a. add open-shell reduced state (UKS/ROKS, Ti3+ d1 doublet) for a real redox energy -> voltage proxy
  b. true multi-metal cluster (two MO4 units sharing a corner) instead of embedding charges
  c. more elements (Mn, Fe, Co, Ni need spin states; Cu, Zn closed shell variants) and Na-vacancy sites
  d. replace PBE/def2-SVP/DF with a bigger basis on a subset to quantify label error
  e. MD layer: ML potential (MACE / foundation models) on the project's structures, outside PySCF
- [ ] M4 write-up for the application (only verified numbers from `results.json`)

## 6. Known risks

- Per-solve convergence failures (Nb once) are dropped (label NaN), counted, and reported.
- Gas-phase cluster + point charges: embedding charges are not self-consistently neutral; the ML target is
  relative within this model, not transferable to a real lattice.
- 5 metals x ~25 labels is a small data set; MAE numbers are for this synthetic family only.
