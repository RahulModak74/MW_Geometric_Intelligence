# MW for high-entropy sodium-ion electrodes: a one-command demo

Project this answers: *Smart Data-Driven Device Engineering for High-Entropy Sodium-Ion Electrodes* (ML-assisted DFT screening,
local lattice distortion, electrochemical properties, MD / ML potentials). This folder shows the layer MW supplies today, on real DFT
labels, and states exactly what it needs from the project to go further.

## Run it (about 4-5 minutes on a laptop CPU)

```
git clone https://github.com/RahulModak74/Quantum_Compute_MW ~/Quantum_Compute_MW     # the public MW toolkit (or set MWQC_ROOT)
pip install pyscf torch numpy scipy scikit-learn matplotlib
python3 run_demo.py            # live DFT on 3 new configs + trained surrogate + 20,000-config screen + figure
python3 run_demo.py --live 0   # skip live DFT, use cached labels only
python3 run_demo.py --quick    # smaller ensemble, faster
```
Output: printed report, `demo_output.png`, `live_results.json`. A recorded run is in `SAMPLE_OUTPUT_run_demo.txt`.

## What it does, step by step
1. **Live DFT.** Real PySCF DFT (PBE / def2-SVP) starts on 3 configurations the model has never seen.
2. **Train.** The MW surrogate (ensemble with calibrated error bars) trains on 195 real DFT labels of Na+ next to small oxo-hydroxo clusters of
   Ti, Zr, V, Nb, Mo with a random point-charge environment (a stand-in for high-entropy disorder).
3. **Blind test.** It predicts the live configs before the DFT answers arrive, then they are compared.
4. **Accuracy** on 37 held-out real labels, against simple baselines; are the error bars honest?
5. **Screening.** 20,000 new configurations scored without DFT; the ones outside the training domain are flagged; the most uncertain are queued for the next DFT batch.
6. **Scope table**: what this covers from the project description and what it does not.

## Measured results (from `SAMPLE_OUTPUT_run_demo.txt`)
| | Result |
|---|---|
| Na+ affinity error on 37 held-out real DFT labels | **0.243 eV** (median 0.185) vs 0.854 for predicting the average and 0.741 for a closed-form baseline |
| Redox-level indicator (LUMO) | 0.393 eV with a closed-form law vs 3.379 for the average |
| Honesty of the error bars | the +/-2 sigma band contains the DFT answer 97% of the time (target 95%) |
| Blind test on 3 live DFT configs | errors 0.50-0.53 eV; 2 of 3 inside their 2-sigma bar (3 points is a tiny sample) |
| Speed | 20,000 configs in 0.13 s vs about 427 CPU-hours of DFT at the measured 77 s per config |
| Data behind it | 310 real PySCF labels in `data/labels.jsonl` (all converged; positive outliers re-checked with a second SCF start) |

**Plainly:** chemical accuracy is about 0.04 eV; we are at 0.24 eV on this cluster family. The surrogate is a screening and prioritisation layer, not a replacement for the DFT that
supplies its labels. On fresh configurations errors were about 0.5 eV in the three-config blind test.

## What this covers from the project description, and what is missing
| Project item | Status |
|---|---|
| ML-assisted screening of cathode candidates | done here: screen in seconds, flags what it cannot trust |
| DFT calculations | partial: real DFT on clusters. Periodic VASP / Quantum ESPRESSO needs the project's structures |
| Local distortion / high-entropy disorder | partial: random distortion + mixed-metal point-charge environment. A true multi-metal lattice needs periodic data |
| Electrochemical properties (voltage) | missing: Na+ affinity and a redox-level indicator only. Voltage needs the reduced state in a periodic host |
| Molecular dynamics, ML potentials | missing: not built; would sit on the project's MD / potential data |
| Calibrated uncertainty, what to run next | done here |
| COMSOL / device-level modelling | missing |
| Comparison with experiment | missing: needs experimental Na-ion data from the project |

## What we need from the project to close the gap
- Periodic DFT results (VASP or Quantum ESPRESSO) for a few hundred Na-ion structures: composition, distorted structure, Na content, energies. The surrogate is trained once on these.
- The target properties you care about (Na insertion energy, average voltage, volume change, migration barrier).
- Any experimental Na-ion voltage / capacity data for the same compositions, so accuracy can be judged against experiment and not only against DFT.
- MD trajectories or an ML potential if you already have one, so the surrogate can be linked to dynamics.

## The closed loop (how a pilot would run)
1. You share a first DFT dataset once. 2. We train and calibrate the surrogate and report held-out error against simple baselines (written down before we look at results).
3. The surrogate screens thousands of compositions and orderings in seconds. 4. It returns a ranked list of the most uncertain / most promising candidates for your next DFT batch.
5. You run those; the labels come back; we retrain and report the change in held-out error. Repeat.
Success criteria for a pilot would be set at the start: held-out error vs baselines, honesty of error bars, and, when experimental data is supplied, error against experiment.

## Method background (same recipe as our battery work)
Generator (here: DFT) -> coverage-driven data -> manifold/surrogate with calibrated uncertainty -> held-out test -> head-to-head against a baseline. On battery
state-of-health forecasting the same approach lowered median error by 20-39% against fitted PyBaMM models on held-out cells (HUST 40 cells, Sandia 10 cells; 2.3 ms per
forecast on CPU). That result is a different system; it is cited as the method's track record, not as a claim about sodium-ion materials.

## Glossary
- **DFT (density functional theory):** a quantum-mechanical method that computes a material's electron density and energy from its atomic positions. It is the standard way to predict properties like Na binding energy; each calculation is expensive.
- **VASP / Quantum ESPRESSO (QE):** the two most used DFT programs for *periodic* crystals (a repeating unit cell). VASP is commercial and licensed; QE is open source. PySCF (used here) is an open DFT code best suited to molecules and clusters.
- **MD (molecular dynamics):** simulating how atoms move over time under forces, to get diffusion, structural change and temperature effects.
- **LAMMPS / GROMACS (also NAMD, CHARMM):** MD programs. LAMMPS is common for materials (batteries, alloys); GROMACS is common for biomolecules and liquids.
- **ML potentials:** machine-learned models of the energy and forces between atoms, trained on DFT data, so MD can run near DFT accuracy at far lower cost (examples: MACE, CHGNet, universal pre-trained potentials).
- **COMSOL Multiphysics:** commercial software for continuum, device-level simulation (electrodes, transport, heat, electrochemistry) with finite elements; it operates above the atomic scale.
- **High-entropy material:** a crystal with many different metals mixed on the same sites, which creates local distortion and a very large number of possible arrangements.

## Files
`run_demo.py` (the demo), `demo.py` (generators v1-v3, label worker, surrogate wrapper), `law_manifold.py` (closed-form law), `data/labels.jsonl` (310 real DFT labels),
`PLAN.md`, `STATUS.md` (iteration log: what worked and what did not), `gen_selftest.py`, `discover.py`, `iterate*.py` (the test/fix/retest iterations), `SAMPLE_OUTPUT_run_demo.txt`, `demo_output.png`.
