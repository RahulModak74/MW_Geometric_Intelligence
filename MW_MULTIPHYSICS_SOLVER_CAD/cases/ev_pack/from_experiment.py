"""Turn one MW* pack-design experiment run into the CAD case inputs: design.json (the winner) and spec.json (every
number the viewer and drawing show). Numbers are copied from the run's files, never recomputed here; the only thing
computed is a per-cell reading of the winner's year-2 BMS log (cell voltage vs pack mean at the pack's empty end).

Run: python3 -m cases.ev_pack.from_experiment <experiment run dir> out_dir
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mwcad import pack


def _j(p):
    return json.load(open(p))["data"]


def cell_log(csv, S):
    d = pd.read_csv(csv)
    cv = d[[f"CV{i}" for i in range(1, S + 1)]].to_numpy(float)
    low = d["Battery Voltage"] <= d["Battery Voltage"].quantile(0.02)          # the pack's empty end (lowest 2 % of rows)
    dev = (cv[low.to_numpy()] - cv[low.to_numpy()].mean(1, keepdims=True)).mean(0) * 1000
    temps = {t: round(float(d[t].mean()), 1) for t in ("T1", "T2", "T3", "T4", "T5") if t in d}
    return {"dev_mV": np.round(dev, 2).tolist(), "rows": int(low.sum()), "temps_C": temps,
            "lowest": [int(i) + 1 for i in np.argsort(dev)[:5]]}


def build(run, out_dir):
    run, out = Path(run), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s2, s3, s4, s5 = (_j(run / f"step{i}.json") for i in (2, 3, 4, 5))
    dec = json.load(open(run / "decision.json"))
    win = dec["ranked"][0]
    res = {r["id"]: r for r in s3["results"]}
    for r in s4.get("candidates", []):
        res.setdefault(r["id"], r)
    eff = {e["id"]: e for e in s4["effects"]}
    reads = {r["id"]: r for r in s5["reads"]}
    designs = []
    for rid, r in res.items():
        if "p50" not in r:
            continue
        sp = r["spec"]
        geo = {"S": sp["S"], "P": sp["P"], "cooling": sp["cooling"]}
        rank = next((x["rank"] for x in dec["ranked"] if x["id"] == rid), None)
        e = eff.get(rid, {})
        designs.append({"id": rid, "title": r["title"], "label": r["label"], "geo": geo, "rank": rank,
                        "claim_rate_pct": round(r["claim_rate"], 1), "p10": r["p10"], "p50": r["p50"],
                        "range_km": r["range_km"], "pack_kwh": r["pack_kwh"], "warranty_years": r.get("warranty_years"),
                        "by_year": r.get("by_year", []), "cad": pack.check(geo),
                        "effect": ({"phrase": e["phrase"], "verdict": e["verdict"], "p50_pp": e["p50_pp"], "p10_pp": e["p10_pp"],
                                    "claim_pp": e["claim_pp"], "law_agrees": e["law_agrees"]} if e else None)})
    designs.sort(key=lambda d: (d["rank"] is None, d["rank"] or 0, d["id"]))
    rd = reads[win["id"]]
    log = cell_log(run / rd["file"], win["cells"])
    import re
    empty_end = int(re.search(r"Cell (\d+)", win["action"]).group(1)) if re.search(r"Cell (\d+)", win["action"]) else None
    marks = [{"group": rd["weakest_cell"], "why": "the app's weakest cell (year-2 log read)"},
             {"group": rd["truth_from_pt"]["weakest_group"], "why": "the .pt's own weakest group in this sampled pack (truth)"}]
    if empty_end:
        marks.insert(0, {"group": empty_end, "why": "the app's action: sets the empty end of the pack"})
    winner_geo = next(d["geo"] for d in designs if d["id"] == win["id"])
    design = {"name": win["id"], **winner_geo}
    spec = {
        "title": f"EV battery pack {win['id']}: {win['label']}",
        "lede": "The pack you see is the CAD layout the drawing and STEP file come from. Cell numbers are BMS series "
                "groups, so the year-2 log the battery analytics app read lands on the right cell.",
        "run": run.name, "model": rd["model"], "engine": rd["engine"], "winner": win["id"],
        "why": win["why"], "designs": designs,
        "read": {"soh_pct": rd["soh_pct"], "cycle_count": rd["cycle_count"], "weakest_cell": rd["weakest_cell"],
                 "rest_spread_mV": rd["rest_spread_mV"], "temp_mean_C": rd["temp_mean_C"], "dcir_median_mohm": rd["dcir_median_mohm"],
                 "physics": f"{rd['physics']['fired']} of {rd['physics']['evaluable']} fired",
                 "forecast_at_warranty": rd["forecast_at_warranty"], "actions": [a["title"] for a in rd["actions"]],
                 "truth_pack_soh": rd["truth_from_pt"]["pack_soh"], "truth_weakest_group": rd["truth_from_pt"]["weakest_group"]},
        "log": log, "marks": marks, "mark_groups": [m["group"] for m in marks],
        "drawing_rows_title": f"DESIGN RESULT (MW* pack experiment run {run.name})",
        "drawing_rows": [("Ranked", f"#1 of {len(designs)} designs scored"),
                         ("Warranty claims (SoH < 70 %)", f"{win['claim_rate']:.1f} % of 1,000 packs"),
                         ("SoH at warranty P50 / P10", f"{win['p50']} % / {win['p10']} %"),
                         ("Range, new", f"{win['range_km']} km"),
                         ("Year-2 log read (app)", f"{rd['soh_pct']} % SoH, weakest cell {rd['weakest_cell']}"),
                         ("Cell model", rd["model"])],
        "footer": "Life numbers: MW* pack experiment (1,000 paired packs per design, cell model "
                  f"{rd['model']}). Year-2 read: MW* battery analytics ({rd['engine']}) "
                  "on a BMS log sampled from that model. Geometry: generic 100 Ah prismatic cell, ASSUMED "
                  "130 x 36 x 200 mm. *MW = Modak–Walawalkar",
    }
    (out / "design.json").write_text(json.dumps(design, indent=1))
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    return design, {k: spec[k] for k in ("title", "winner", "mark_groups")} | {"designs": [d["id"] for d in designs]}


if __name__ == "__main__":
    print(build(sys.argv[1], sys.argv[2]))
