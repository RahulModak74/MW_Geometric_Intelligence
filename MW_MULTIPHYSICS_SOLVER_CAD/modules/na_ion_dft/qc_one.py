import sys, numpy as np, json
sys.path.insert(0, "."); import demo
from pyscf import gto
i = int(sys.argv[1]); c = demo.make_config(i)
atoms = [(s, tuple(x)) for s, x in zip(c["sym"], c["xyz"])]
kw = dict(basis="def2-svp", ecp={k: "def2-svp" for k in ("Zr", "Nb", "Mo")}, verbose=0)
mA = gto.M(atom=atoms + [("Na", tuple(c["na"]))], charge=1, **kw); mB = gto.M(atom=atoms, charge=0, **kw); mC = gto.M(atom=[("Na", tuple(c["na"]))], charge=1, **kw)
lab = [json.loads(l) for l in open("data/labels.jsonl")]; r = [x for x in lab if x["i"] == i][0]
print(f"cfg {i} {c['metal']}: stored E_bind {r['e_bind_eV']:.2f} eV, gap {r['gap_eV']:.2f}, {r['sec']:.0f}s; nearest Na-O {min(np.linalg.norm(c['xyz'][k]-c['na']) for k,s in enumerate(c['sym']) if s=='O'):.2f} A", flush=True)
eB, fB = demo._solve(mB, c["pos"], c["q"]); eC, fC = demo._solve(mC, c["pos"], c["q"])
for g in ("minao", "huckel", "atom"):
    eA, fA = demo._solve(mA, c["pos"], c["q"], guess=None if g == "minao" else g)
    ne = mA.nelectron // 2; eps = np.asarray(fA.mo_energy)
    print(f"  guess {g:6s}: E_bind {(eA-eB-eC)*demo.HA_EV:.2f} eV  converged {fA.converged}  gap {(eps[ne]-eps[ne-1])*demo.HA_EV:.2f} eV  E_A {eA:.5f}", flush=True)
