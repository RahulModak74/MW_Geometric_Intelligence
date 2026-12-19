"""CAD studies run from the solver UI (each is one subprocess; outputs land in runs/cad/<case>/ and show under Results).

  python3 -m mwcad.studies turbine-cad      rotor STEP/STL + A3 drawing (DXF/PDF/PNG) + CAD gate over the design box
  python3 -m mwcad.studies turbine-data N   N CCBlade solves on the SAME blades the CAD builds -> CSV, and a ready
                                            solver model "Wind rotor (CCBlade data)" with the Betz law as a prior
  python3 -m mwcad.studies turbine-viewer   rotating 3-D rotor page (three.js, CAD meshes embedded)
  python3 -m mwcad.studies pack-cad         EV pack STEP + A3 drawing + CAD gate (20 layouts)
  python3 -m mwcad.studies pack-viewer      EV pack 3-D page (explode, lid, current path, series order, year-2 log)

Regime 2: an existing open solver (CCBlade, PyBaMM, scikit-fem, ...) makes the trusted data; the CAD model is the
front end; MW* learns the manifold in between. The shape drawn is the shape the solver ran on.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "cad"
DOCS = ROOT / "docs" / "cad"
TURBINE = DOCS / "sample_nrel5mw_like"
PACK = DOCS / "ev_pack_E5"


def _out(case):
    p = RUNS / case
    p.mkdir(parents=True, exist_ok=True)
    return p


def turbine_cad():
    from . import cad, drawing, gate
    out = _out("wind_turbine")
    design = json.load(open(TURBINE / "design.json"))
    spec = json.load(open(TURBINE / "viewer_spec.json"))
    t = time.time()
    print(f"CAD: lofting the rotor for {design} ...", flush=True)
    derived = cad.build(design, out)
    print(f"  rotor D = {derived['D_m']:.1f} m, blade volume {derived['blade_volume_m3']:.2f} m3 "
          f"({time.time() - t:.0f} s); STEP + STL written", flush=True)
    perf = {c["label"]: f"Cp {c['Cp']:.4f}" for c in spec.get("conditions", [])}
    print("Drawing: A3 general arrangement ...", flush=True)
    print(" ", drawing.draw(design, out, perf=perf), flush=True)
    box = json.load(open(ROOT / "cases" / "wind_turbine" / "cad_box.json"))
    print(f"CAD gate over the design box {box} ...", flush=True)
    g = gate.run(box, n_random=8)
    print(f"  {g['n'] - g['failed']}/{g['n']} designs build as valid solids ({g['seconds']} s)", flush=True)
    summary = {"design": design, "cad": derived, "gate": {k: g[k] for k in ("n", "failed", "pass", "seconds")},
               "files": sorted(p.name for p in out.iterdir())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("done:", out)


def turbine_data(n=400, seed=0):
    sys.path.insert(0, str(ROOT / "cases" / "wind_turbine"))
    import solver  # CCBlade on mwcad.blade stations
    out = _out("wind_turbine")
    rng = np.random.default_rng(seed)
    box = {"lam_d": (6.0, 10.0), "c_scale": (0.5, 1.1), "p_exp": (0.6, 1.0), "tsr_ratio": (0.85, 1.15)}
    rows, failed, t = [], 0, time.time()
    print(f"CCBlade: {n} rotors, design box {box}, hidden blade drag cd_mult ~ U(1, 2)", flush=True)
    for i in range(n):
        d = {k: float(rng.uniform(*v)) for k, v in box.items()}
        cd = float(rng.uniform(1.0, 2.0))
        r = solver.simulate(d, {"cd_mult": cd})
        if r is None:
            failed += 1
            continue
        rows.append({**{k: round(v, 5) for k, v in d.items()}, "cd_mult": round(cd, 4),
                     "Cp": round(r["Cp"], 6), "CT": round(r["CT"], 6)})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n} solves ({time.time() - t:.0f} s)", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    csv = out / "ccblade_data.csv"
    df.to_csv(csv, index=False)
    print(f"wrote {csv} ({len(df)} rows, {failed} non-power operating points dropped, {time.time() - t:.0f} s)")
    print(f"  Cp {df.Cp.min():.3f}-{df.Cp.max():.3f}, CT {df.CT.min():.3f}-{df.CT.max():.3f}; "
          f"Betz 16/27 = {16 / 27:.4f}, max Cp / Betz = {df.Cp.max() / (16 / 27):.3f}")
    # hand the data to the solver as a ready model: Import -> Add Physics -> Betz prior (then run its Build study)
    from mwmp import user_models as U
    mid = "u_wind_rotor_ccblade_data"
    if mid in U.list_ids():
        U.delete(mid)
    s = U.create("Wind rotor (CCBlade data)", csv.read_text(),
                 ["lam_d", "c_scale", "p_exp", "tsr_ratio", "cd_mult"], ["Cp", "CT"])
    assert s["id"] == mid, s["id"]
    U.add_interface(mid, "Rotor aerodynamics", ["lam_d", "tsr_ratio", "cd_mult", "Cp", "CT"], "CCBlade (NREL, Apache-2.0)")
    U.add_prior(mid, "rotor_aerodynamics", "Betz limit", "Cp <= 0.5926", None,
                "No rotor extracts more than 16/27 of the wind's power (Betz 1920).")
    U.add_prior(mid, "rotor_aerodynamics", "Power below thrust", "Cp <= CT", None,
                "Power coefficient = CT (1 - a) - losses, so Cp never exceeds CT (actuator disc).")
    U.set_manifold(mid, 6, 300, 64)
    print(f"solver model ready: '{s['title']}' ({mid}) - open it in the Application Library and run its Build study")


def turbine_viewer():
    from . import viewer
    out = _out("wind_turbine")
    design = json.load(open(TURBINE / "design.json"))
    spec = json.load(open(TURBINE / "viewer_spec.json"))
    r = viewer.build(design, spec, out / "turbine_viewer.html")
    print(json.dumps(r, indent=1))


def pack_cad():
    from . import pack, pack_drawing
    out = _out("ev_pack")
    design = json.load(open(PACK / "design.json"))
    spec = json.load(open(PACK / "spec.json"))
    print(f"CAD: pack layout {design} ...", flush=True)
    print(json.dumps(pack.build(design, out), indent=1), flush=True)
    print(" ", pack_drawing.draw(design, out, spec), flush=True)
    box = [dict(S=S, P=P, cooling=c) for S, P, c in itertools.product((84, 96, 104, 108, 120), (1, 2), ("liquid", "air"))]
    fails = [(d, r["why"]) for d in box if not (r := pack.check(d))["ok"]]
    print(f"CAD gate: {len(box) - len(fails)}/{len(box)} layouts valid (no overlaps, tray fit, lid clearance, series path)")
    (out / "summary.json").write_text(json.dumps({"design": design, "numbers": pack.numbers(pack.layout(design)),
                                                  "gate": {"n": len(box), "failed": len(fails)}}, indent=1))


def pack_viewer():
    from . import pack_viewer
    out = _out("ev_pack")
    r = pack_viewer.build(json.load(open(PACK / "spec.json")), out / "ev_pack_viewer.html")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"turbine-cad": turbine_cad, "turbine-viewer": turbine_viewer, "pack-cad": pack_cad,
          "pack-viewer": pack_viewer}.get(cmd)
    if cmd == "turbine-data":
        turbine_data(int(sys.argv[2]) if len(sys.argv) > 2 else 400)
    elif fn:
        fn()
    else:
        print(__doc__)
        sys.exit(2)
