"""Wind-turbine rotor, MW* steps after training: search on the manifold, check the winners on CCBlade, build the winner in
CAD (STEP, drawing) and write its 3-D viewer. Run by run_wind_turbine.sh after the CCBlade data and the MW* build.

  python3 -m mwcad.wind_pipeline [--designs 2000] [--cd 1.5] [--ct-cap 0.80] [--power-mw 5.0] [--rated-wind 11.4]

Every number on the viewer page comes from CCBlade at the winner (the solver), the MW* read is shown beside it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cases" / "wind_turbine"))
OUT = ROOT / "runs" / "cad" / "wind_turbine"
MID = "u_wind_rotor_ccblade_data"
BOX = {"lam_d": (6.0, 10.0), "c_scale": (0.5, 1.1), "p_exp": (0.6, 1.0), "tsr_ratio": (0.85, 1.15)}
RHO = 1.225


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", type=int, default=2000)
    ap.add_argument("--cd", type=float, default=1.5, help="blade condition to design for (drag multiplier)")
    ap.add_argument("--ct-cap", type=float, default=0.80, help="thrust coefficient cap (tower / foundation load)")
    ap.add_argument("--power-mw", type=float, default=5.0)
    ap.add_argument("--rated-wind", type=float, default=11.4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from mwmp.readers import get_reader
    import solver
    r = get_reader(MID)
    if r is None:
        sys.exit(f"no trained MW* model {MID}: run the CCBlade data and build steps first")

    # 1. MW* search: thousands of designs, no solver calls
    rng = np.random.default_rng(1)
    keys = list(BOX)
    D = np.c_[np.column_stack([rng.uniform(*BOX[k], a.designs) for k in keys]), np.full(a.designs, a.cd)]
    order = r.dials
    D = D[:, [keys.index(d) if d in keys else len(keys) for d in order]]
    t = time.perf_counter()
    res = r.read(D)
    sec = time.perf_counter() - t
    Cp, CT = res["scalars"]["Cp"], res["scalars"]["CT"]
    ok = (CT <= a.ct_cap) & (res["alert_level"] == "OK")
    print(f"MW* read {a.designs} designs in {sec:.2f} s ({1e3 * sec / a.designs:.2f} ms each, CPU), "
          f"{ok.sum()} inside the box, no law broken, CT <= {a.ct_cap}", flush=True)
    idx = np.argsort(np.where(ok, Cp, -1))[::-1][:5]

    # 2. walk back to the solver only for the top 5
    print("Checking the top 5 on CCBlade (the solver):", flush=True)
    rows, ts = [], time.perf_counter()
    for i in idx:
        d = {n: float(D[i, j]) for j, n in enumerate(order) if n != "cd_mult"}
        s = solver.simulate(d, {"cd_mult": a.cd})
        rows.append({"design": d, "mw_Cp": float(Cp[i]), "mw_CT": float(CT[i]), "ccblade": s})
        print(f"  lam_d {d['lam_d']:.2f} c_scale {d['c_scale']:.2f} p_exp {d['p_exp']:.2f} tsr_ratio {d['tsr_ratio']:.2f}"
              f" | MW* Cp {Cp[i]:.4f} CT {CT[i]:.3f} | CCBlade Cp {s['Cp']:.4f} CT {s['CT']:.3f}", flush=True)
    solve_s = (time.perf_counter() - ts) / len(rows)
    good = [x for x in rows if x["ccblade"] and x["ccblade"]["CT"] <= a.ct_cap] or rows
    win = max(good, key=lambda x: x["ccblade"]["Cp"])
    d = win["design"]
    err = abs(win["mw_Cp"] - win["ccblade"]["Cp"]) / win["ccblade"]["Cp"]

    # 3. size the rotor from rated power, check the blade conditions on the solver
    cond = {lab: solver.simulate(d, {"cd_mult": c}) for lab, c in (("Clean", 1.0), ("Worn (x1.5 drag)", 1.5), ("Eroded (x2 drag)", 2.0))}
    Cp_design = win["ccblade"]["Cp"]
    R = float(np.sqrt(a.power_mw * 1e6 / (0.5 * RHO * np.pi * a.rated_wind ** 3 * Cp_design)))
    design = {"R": round(R, 2), "lam_d": round(d["lam_d"], 4), "c_scale": round(d["c_scale"], 4), "p_exp": round(d["p_exp"], 4)}
    tsr = d["lam_d"] * d["tsr_ratio"]
    print(f"Winner: Cp {Cp_design:.4f} (CCBlade) at drag x{a.cd}; MW* said {win['mw_Cp']:.4f} ({100 * err:.1f} % off); "
          f"rotor R {R:.1f} m for {a.power_mw} MW at {a.rated_wind} m/s", flush=True)

    # 4. CAD + drawing of the winner, same function the solver ran on
    from . import cad, drawing, blade, viewer
    t = time.time()
    derived = cad.build(design, OUT, name="winner_rotor")
    print(" ", drawing.draw(design, OUT, name="winner_blade_GA",
                            perf={k: f"Cp {v['Cp']:.4f}" for k, v in cond.items()}), flush=True)
    print(f"CAD of the winner: D {derived['D_m']:.1f} m, STEP + drawing in {time.time() - t:.0f} s", flush=True)

    # 5. viewer
    built = json.loads((ROOT / "models" / "user" / MID / "results.json").read_text())
    st = blade.stations(design)
    spec = {
        "title": f"The MW* winner: a {2 * R:.0f} m rotor, drawn in CAD and spun at its design speed",
        "lede": f"MW* read {a.designs:,} rotor designs in {sec:.1f} s on a CPU, CCBlade checked the best five, and this blade is the "
                "winner, lofted in CAD from the same stations the solver ran on. Drag to orbit, change the wind and the blade condition.",
        "tsr": round(tsr, 3),
        "design": {"Rotor diameter": f"{2 * R:.1f} m", "Blades": "3, NREL 5 MW airfoil family",
                   "Design tip-speed ratio": f"{tsr:.2f}", "Chord vs optimum rotor": f"{d['c_scale']:.2f} x",
                   "Planform exponent": f"{d['p_exp']:.2f}", "Max chord": f"{max(st['chord']):.2f} m",
                   f"Aero power at {a.rated_wind} m/s (x{a.cd} drag)": f"{a.power_mw:.2f} MW",
                   "Thrust coefficient CT": f"{win['ccblade']['CT']:.3f} (cap {a.ct_cap})"},
        "trust": {"rows": {"MW* trained on": f"{built['n_train']} CCBlade rotors ({built['n_test']} held out)",
                           "Held-out Cp error": f"{built['A_mw_priors']['rmse_pct_of_range']['Cp']:.1f} % of range",
                           "Held-out CT error": f"{built['A_mw_priors']['rmse_pct_of_range']['CT']:.1f} % of range",
                           "Winner: MW* Cp vs CCBlade": f"{win['mw_Cp']:.4f} vs {Cp_design:.4f} ({100 * err:.1f} %)",
                           "Speed": f"{1e3 * sec / a.designs:.2f} ms per MW* read vs {solve_s:.2f} s per CCBlade solve"},
                  "trusted": bool(err < 0.02),
                  "verdict": ("The solver agrees with MW* at the winner to within 2 %. Numbers on this page are CCBlade's."
                              if err < 0.02 else "MW* and CCBlade differ by more than 2 % at the winner: numbers on this page are CCBlade's.")},
        "verify": {"Solver": "CCBlade (NREL), passes NREL 5 MW reference test",
                   "Cp clean / worn / eroded": " / ".join(f"{v['Cp']:.4f}" for v in cond.values()),
                   "Energy lost to erosion (x2 drag)": f"{100 * (1 - cond['Eroded (x2 drag)']['Cp'] / cond['Clean']['Cp']):.1f} %",
                   "Designs MW* searched": f"{a.designs:,} (solver calls: 5)"},
        "stations": [[f"{r_:.1f}", f"{1000 * c:.0f}", f"{tw:.2f}", af.split("_")[0]]
                     for r_, c, tw, af in zip(st["r"], st["chord"], st["twist"], st["airfoil"])],
        "footer": "MW* Multiphysics Solver + CAD. Geometry: build123d. Aerodynamics: CCBlade (NREL, Apache-2.0). Power is "
                  "aerodynamic, region 2 (below rated). *MW = Modak\u2013Walawalkar",
        "conditions": [{"label": k, "Cp": v["Cp"], "note": f"CT {v['CT']:.3f} (CCBlade)"} for k, v in cond.items()],
    }
    (OUT / "winner_spec.json").write_text(json.dumps(spec, indent=1))
    (OUT / "winner_design.json").write_text(json.dumps(design, indent=1))
    print(json.dumps(viewer.build(design, spec, OUT / "winner_viewer.html"), indent=1))
    (OUT / "search.json").write_text(json.dumps({"designs": a.designs, "seconds": sec, "ms_per_read": 1e3 * sec / a.designs,
                                                 "ccblade_s_per_solve": solve_s, "cd_mult": a.cd, "ct_cap": a.ct_cap,
                                                 "top5": rows, "winner": design, "winner_err_pct": 100 * err,
                                                 "conditions": cond}, indent=1))


if __name__ == "__main__":
    main()
