"""CAD for an EV battery pack (build123d, Apache-2.0), driven by the SAME design numbers the MW* pack experiment ranked
(S, P, cooling) and the SAME cell order the BMS log uses (series group n = CV n). One function, layout(), places every
cell, busbar, module frame, cold plate and sensor; STEP, drawing and viewer are all built from it.

Run: python3 -m mwcad.pack design.json out_dir
design.json: {"S": 96, "P": 1, "cooling": "liquid", "cell": {...mm, optional}, "name": "E5"}
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

# Generic 100 Ah LFP prismatic cell, ASSUMED (typical public datasheet class: ~130 x 36 x 200 mm, ~2 kg).
CELL = {"t": 36.0, "w": 130.0, "h": 200.0, "ah": 100.0, "v": 3.2, "kg": 2.0, "term_d": 14.0, "term_h": 6.0,
        "term_off": 0.28}            # terminal centre at +/- term_off * w from the cell centre (along y)
PAD = 1.0              # compression pad between cells in a module
PAD_AIR = 4.0          # air cooling: spacer channel between cells
END_PLATE = 12.0       # module end plates (x)
SIDE_PLATE = 2.0       # module side straps (y)
MOD_GAP_X, MOD_GAP_Y = 30.0, 20.0
COLD_PLATE = 10.0      # liquid cold plate under the modules
AIR_FLOOR = 12.0       # air: module rails, same floor as a cold plate would sit on
WALL, FLOOR, LID = 3.0, 4.0, 2.0
TOP_SPACE = 45.0       # busbars, harness, sense wires above the terminals
FRONT_BAY = 120.0      # BMS, contactors, HV connector, coolant ports at the front (-x)
BUSBAR_W, BUSBAR_T = 22.0, 3.0


def _ms(S, P=1):
    """series groups per module: the largest divisor of S with at most 14 cells along the module (12S1P for 96S,
    13S1P for 104S, 7S2P for 84S2P) and at least 6 cells."""
    for m in range(14 // P, 0, -1):
        if S % m == 0 and m * P >= 6:
            return m
    raise ValueError(f"S={S}, P={P} has no module of 6-14 cells")


def layout(design):
    S, P = int(design["S"]), int(design.get("P", 1))
    cooling = design.get("cooling", "liquid")
    c = {**CELL, **design.get("cell", {})}
    pad = PAD_AIR if cooling == "air" else PAD
    ms = _ms(S, P)
    n_mod = S // ms
    cols = 2
    rows = math.ceil(n_mod / cols)
    n_x = ms * P                                            # cells along x in one module (parallel cells side by side)
    L_mod = n_x * c["t"] + (n_x - 1) * pad + 2 * END_PLATE
    W_mod = c["w"] + 2 * SIDE_PLATE
    floor_z = FLOOR + (COLD_PLATE if cooling == "liquid" else AIR_FLOOR)
    x0 = WALL + FRONT_BAY
    y0 = WALL + 10.0
    mods, cells, busbars = [], [], []
    g = 0                                                   # series group counter, 0-based
    for m in range(n_mod):
        r, k = divmod(m, cols)
        col = k if r % 2 == 0 else cols - 1 - k             # snake: row 0 left->right, row 1 right->left, ...
        mx = x0 + col * (L_mod + MOD_GAP_X)
        my = y0 + r * (W_mod + MOD_GAP_Y)
        forward = (r % 2 == 0)                              # even rows run +x, odd rows -x: every module joint is short
        mods.append({"i": m + 1, "x": mx, "y": my, "z": floor_z, "L": L_mod, "W": W_mod, "H": c["h"], "row": r, "col": col,
                     "first_group": g + 1, "last_group": g + ms})
        for j in range(ms):
            for p in range(P):
                slot = j * P + p
                if not forward:
                    slot = n_x - 1 - slot
                cx = mx + END_PLATE + slot * (c["t"] + pad) + c["t"] / 2
                cy = my + W_mod / 2
                cells.append({"group": g + 1, "p": p + 1, "module": m + 1, "x": cx, "y": cy, "z": floor_z,
                              "flip": (g % 2 == 1)})
            g += 1
    # busbars: group n -> n+1 inside a module, on the side where n's + and (n+1)'s - both sit
    pos = {}
    for cl in cells:
        pos.setdefault(cl["group"], []).append(cl)
    top = floor_z + c["h"] + c["term_h"]
    for n in range(1, S):
        a, b = pos[n], pos[n + 1]
        side = 1 if not a[0]["flip"] else -1                 # + terminal side of group n
        ya = a[0]["y"] + side * c["term_off"] * c["w"]
        same_mod = a[0]["module"] == b[0]["module"]
        xs = [q["x"] for q in a + b]
        busbars.append({"from": n, "to": n + 1, "inter_module": not same_mod,
                        "x1": min(xs) - c["t"] / 2 + 3, "x2": max(xs) + c["t"] / 2 - 3, "y": ya, "z": top,
                        "pts": [[a[-1]["x"], ya, top], [b[0]["x"], b[0]["y"] + side * c["term_off"] * c["w"], top]]})
    # pack envelope
    L_pack = x0 + cols * L_mod + (cols - 1) * MOD_GAP_X + 15 + WALL
    W_pack = y0 + rows * W_mod + (rows - 1) * MOD_GAP_Y + 10 + WALL
    H_pack = floor_z + c["h"] + c["term_h"] + TOP_SPACE + LID
    # 5 temperature sensors (T1..T5 in the BMS log): spread over the modules, on the cell tops
    pick = np.linspace(0, n_mod - 1, 5).round().astype(int)
    sensors = []
    for s, mi in enumerate(pick):
        mm = mods[mi]
        sensors.append({"name": f"T{s + 1}", "module": int(mi) + 1, "x": mm["x"] + mm["L"] / 2, "y": mm["y"] + mm["W"] / 2,
                        "z": floor_z + c["h"]})
    first, last = pos[1][0], pos[S][0]
    return {"S": S, "P": P, "cooling": cooling, "cell": c, "pad": pad, "ms": ms, "n_mod": n_mod, "rows": rows, "cols": cols,
            "L_mod": L_mod, "W_mod": W_mod, "floor_z": floor_z, "modules": mods, "cells": cells, "busbars": busbars,
            "sensors": sensors, "pack": {"L": L_pack, "W": W_pack, "H": H_pack},
            "hv": {"plus_group": S, "minus_group": 1, "minus_xyz": [first["x"], first["y"], top], "plus_xyz": [last["x"], last["y"], top]},
            "front_bay": {"x": WALL, "y": WALL, "L": FRONT_BAY - 10, "W": W_pack - 2 * WALL, "z": FLOOR}}


def numbers(lay):
    c, S, P = lay["cell"], lay["S"], lay["P"]
    kwh = S * P * c["ah"] * c["v"] / 1000
    pk = lay["pack"]
    vol_l = pk["L"] * pk["W"] * pk["H"] / 1e6
    return {"cells": S * P, "modules": lay["n_mod"], "module": f"{lay['ms']}S{P}P", "nominal_V": round(S * c["v"], 1),
            "capacity_Ah": c["ah"] * P, "energy_kWh": round(kwh, 2), "envelope_mm": [round(pk["L"]), round(pk["W"]), round(pk["H"])],
            "envelope_L": round(vol_l, 1), "cell_mass_kg_assumed": round(S * P * c["kg"], 1),
            "cell_Wh_per_L_of_envelope": round(kwh * 1000 / vol_l)}


# ---------------------------------------------------------------- build123d solids
def solids(design):
    from build123d import Box, Cylinder, Pos, Align
    lay = layout(design)
    c = lay["cell"]
    A = (Align.CENTER, Align.CENTER, Align.MIN)
    out = {"cells": [], "terminals": [], "busbars": [], "frames": [], "plate": [], "tray": [], "lid": [], "bay": [], "sensors": []}
    for cl in lay["cells"]:
        out["cells"].append(Pos(cl["x"], cl["y"], cl["z"]) * Box(c["t"], c["w"], c["h"], align=A))
        for s in (1, -1):
            out["terminals"].append(Pos(cl["x"], cl["y"] + s * c["term_off"] * c["w"], cl["z"] + c["h"]) *
                                    Cylinder(c["term_d"] / 2, c["term_h"], align=A))
    for b in lay["busbars"]:
        if not b["inter_module"]:
            out["busbars"].append(Pos((b["x1"] + b["x2"]) / 2, b["y"], b["z"]) * Box(b["x2"] - b["x1"], BUSBAR_W, BUSBAR_T, align=A))
    for m in lay["modules"]:
        for xe in (m["x"] + END_PLATE / 2, m["x"] + m["L"] - END_PLATE / 2):
            out["frames"].append(Pos(xe, m["y"] + m["W"] / 2, m["z"]) * Box(END_PLATE, m["W"], c["h"] * 0.92, align=A))
        for ye in (m["y"] + SIDE_PLATE / 2, m["y"] + m["W"] - SIDE_PLATE / 2):
            out["frames"].append(Pos(m["x"] + m["L"] / 2, ye, m["z"] + 0.25 * c["h"]) * Box(m["L"], SIDE_PLATE, 0.5 * c["h"], align=A))
    pk = lay["pack"]
    xs0 = WALL + FRONT_BAY - 10
    xs1 = pk["L"] - WALL - 5
    if lay["cooling"] == "liquid":
        out["plate"].append(Pos((xs0 + xs1) / 2, pk["W"] / 2, FLOOR) * Box(xs1 - xs0, pk["W"] - 2 * WALL - 10, COLD_PLATE, align=A))
    else:
        for m in lay["modules"]:
            for ye in (m["y"] + 20, m["y"] + m["W"] - 20):
                out["plate"].append(Pos(m["x"] + m["L"] / 2, ye, FLOOR) * Box(m["L"], 15, AIR_FLOOR, align=A))
    # tray: floor + 4 walls (open top), lid separate
    L, W, H = pk["L"], pk["W"], pk["H"] - LID
    out["tray"] += [Pos(L / 2, W / 2, 0) * Box(L, W, FLOOR, align=A),
                    Pos(WALL / 2, W / 2, 0) * Box(WALL, W, H, align=A), Pos(L - WALL / 2, W / 2, 0) * Box(WALL, W, H, align=A),
                    Pos(L / 2, WALL / 2, 0) * Box(L - 2 * WALL, WALL, H, align=A), Pos(L / 2, W - WALL / 2, 0) * Box(L - 2 * WALL, WALL, H, align=A)]
    out["lid"].append(Pos(L / 2, W / 2, H) * Box(L, W, LID, align=A))
    fb = lay["front_bay"]
    out["bay"] += [Pos(WALL + 55, W * 0.30, FLOOR) * Box(90, 160, 70, align=A),          # BMS master
                   Pos(WALL + 55, W * 0.58, FLOOR) * Box(80, 120, 110, align=A),          # contactors + fuse (PDU)
                   Pos(WALL + 1, W * 0.80, FLOOR + 60) * Box(30, 90, 60, align=A)]        # HV connector on the front wall
    if lay["cooling"] == "liquid":
        from build123d import Rot
        for yy in (W * 0.12, W * 0.20):
            out["bay"].append(Pos(-25, yy, FLOOR + 5) * Rot(0, 90, 0) * Cylinder(9, 60, align=(Align.CENTER, Align.CENTER, Align.CENTER)))
    for s in lay["sensors"]:
        out["sensors"].append(Pos(s["x"], s["y"], s["z"]) * Cylinder(6, 4, align=A))
    return out, lay


def check(design):
    """CAD validity gate for one pack: right cell count, no cell overlaps, everything inside the tray and under the lid,
    a continuous series path 1..S with every busbar spanning neighbouring groups only."""
    try:
        sol, lay = solids(design)
    except Exception as e:                     # noqa: BLE001 - any build failure means 'not buildable'
        return {"ok": False, "why": f"build failed: {type(e).__name__}: {e}"[:200]}
    why, c, pk = [], lay["cell"], lay["pack"]
    if len(lay["cells"]) != lay["S"] * lay["P"]:
        why.append(f"cells {len(lay['cells'])} != S*P")
    if not all(s.is_valid for g in sol.values() for s in g):
        why.append("invalid solid")
    X = np.array([[q["x"], q["y"]] for q in lay["cells"]])
    for i in range(len(X)):                    # axis-aligned footprint overlap test (cells all upright)
        dx = np.abs(X[i + 1:, 0] - X[i, 0]); dy = np.abs(X[i + 1:, 1] - X[i, 1])
        if np.any((dx < c["t"] - 1e-6) & (dy < c["w"] - 1e-6)):
            why.append(f"cell overlap at group {lay['cells'][i]['group']}"); break
    lo = np.array([q["x"] - c["t"] / 2 for q in lay["cells"]]).min(), np.array([q["y"] - c["w"] / 2 for q in lay["cells"]]).min()
    hi = np.array([q["x"] + c["t"] / 2 for q in lay["cells"]]).max(), np.array([q["y"] + c["w"] / 2 for q in lay["cells"]]).max()
    if lo[0] < WALL + FRONT_BAY - 10 or lo[1] < WALL or hi[0] > pk["L"] - WALL or hi[1] > pk["W"] - WALL:
        why.append("cells outside the tray")
    if lay["floor_z"] + c["h"] + c["term_h"] + BUSBAR_T > pk["H"] - LID:
        why.append("busbars above the lid")
    groups = sorted({q["group"] for q in lay["cells"]})
    if groups != list(range(1, lay["S"] + 1)):
        why.append("series groups not 1..S")
    for b in lay["busbars"]:
        if b["to"] != b["from"] + 1:
            why.append("busbar skips a group"); break
        if not b["inter_module"] and (b["x2"] - b["x1"]) > 2 * (c["t"] + lay["pad"]) * lay["P"] + 1:
            why.append(f"busbar {b['from']}->{b['to']} too long"); break
    return {"ok": not why, "why": "; ".join(why), **numbers(lay)}


def build(design, out_dir, name="pack"):
    from build123d import Compound, export_step, export_stl
    from .cad import render_png
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sol, lay = solids(design)
    parts = [s for k in ("cells", "terminals", "busbars", "frames", "plate", "tray", "bay", "sensors") for s in sol[k]]
    asm = Compound(children=parts + sol["lid"])
    export_step(asm, str(out / f"{name}.step"))
    export_step(Compound(children=parts), str(out / f"{name}_open.step"))
    export_stl(Compound(children=parts), str(out / f"{name}_open.stl"))
    render_png(Compound(children=parts), out / f"{name}_iso.png", f"{name}: {lay['S']}S{lay['P']}P, {lay['cooling']} cooling, lid off",
               elev=32, azim=-55)
    res = {**check(design), "files": [f"{name}.step", f"{name}_open.step", f"{name}_open.stl", f"{name}_iso.png"]}
    (out / f"{name}_cad.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(json.dumps(build(json.load(open(sys.argv[1])), sys.argv[2]), indent=1))
