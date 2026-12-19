"""A3 general-arrangement drawing of the EV pack (ezdxf, MIT): plan view with every cell numbered in BMS series order
(n = CV n in the log), busbar path, modules, sensors; front and side elevations; pack table, notes, title block.
Same layout() as the STEP file and the viewer. Run: python3 -m mwcad.pack_drawing design.json out_dir [spec.json]
"""
import datetime
import json
import sys
from pathlib import Path

import ezdxf
from ezdxf.enums import TextEntityAlignment

from . import pack
from .drawing import W, H, _frame, _txt, _dim


def _scale(length_m, space_mm):
    need = length_m * 1000 / space_mm
    return next(s for s in (2, 2.5, 4, 5, 8, 10, 15, 20, 25, 50) if s >= need)

C = TextEntityAlignment.MIDDLE_CENTER


def _rect(msp, x, y, w, h, layer="OUTLINE", **kw):
    msp.add_lwpolyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], close=True, dxfattribs={"layer": layer, **kw})


def plan(msp, lay, x0, y0, sc, mark=()):
    """View A: top view, lid removed. Pack x -> sheet x, pack y -> sheet y."""
    f = 1 / sc
    pk, c = lay["pack"], lay["cell"]
    _rect(msp, x0, y0, pk["L"] * f, pk["W"] * f)
    _rect(msp, x0 + pack.WALL * f, y0 + pack.WALL * f, (pk["L"] - 2 * pack.WALL) * f, (pk["W"] - 2 * pack.WALL) * f, "HIDDEN")
    for m in lay["modules"]:
        _rect(msp, x0 + m["x"] * f, y0 + m["y"] * f, m["L"] * f, m["W"] * f, "OUTLINE")
        _txt(msp, f"M{m['i']}", x0 + (m["x"] + m["L"] / 2) * f, y0 + (m["y"] - 6) * f, 1.8, C, "CENTER")
    for cl in lay["cells"]:
        x, y = x0 + (cl["x"] - c["t"] / 2) * f, y0 + (cl["y"] - c["w"] / 2) * f
        hot = cl["group"] in mark
        _rect(msp, x, y, c["t"] * f, c["w"] * f, "MARK" if hot else "OUTLINE")
        _txt(msp, str(cl["group"]), x0 + cl["x"] * f, y0 + cl["y"] * f, 1.6, C, "MARK" if hot else "TEXT")
        for s in (1, -1):
            pol = "+" if (s == 1) != cl["flip"] else "-"
            _txt(msp, pol, x0 + cl["x"] * f, y0 + (cl["y"] + s * c["term_off"] * c["w"]) * f, 1.4, C, "DIM")
    for b in lay["busbars"]:
        if b["inter_module"]:
            (xa, ya, _), (xb, yb, _) = b["pts"]
            msp.add_line((x0 + xa * f, y0 + ya * f), (x0 + xb * f, y0 + yb * f), dxfattribs={"layer": "LINK", "linetype": "DASHED"})
        else:
            _rect(msp, x0 + b["x1"] * f, y0 + (b["y"] - pack.BUSBAR_W / 2) * f, (b["x2"] - b["x1"]) * f, pack.BUSBAR_W * f, "BUS")
    for s in lay["sensors"]:
        msp.add_circle((x0 + s["x"] * f, y0 + (s["y"] + 0.08 * c["w"]) * f), 1.2, dxfattribs={"layer": "MARK"})
        _txt(msp, s["name"], x0 + s["x"] * f + 1.6, y0 + (s["y"] + 0.08 * c["w"]) * f, 1.6, layer="MARK")
    hv = lay["hv"]
    for k, lab in (("minus_xyz", "HV-  (group 1)"), ("plus_xyz", f"HV+  (group {lay['S']})")):
        X, Y, _ = hv[k]
        msp.add_line((x0 + X * f, y0 + Y * f), (x0 + 40 * f, y0 + pk["W"] * 0.8 * f), dxfattribs={"layer": "LINK"})
    fb = lay["front_bay"]
    _rect(msp, x0 + (pack.WALL + 10) * f, y0 + (pk["W"] * 0.30 - 80) * f, 90 * f, 160 * f, "HIDDEN")
    _txt(msp, "BMS", x0 + (pack.WALL + 55) * f, y0 + pk["W"] * 0.30 * f, 1.8, C)
    _rect(msp, x0 + (pack.WALL + 15) * f, y0 + (pk["W"] * 0.58 - 60) * f, 80 * f, 120 * f, "HIDDEN")
    _txt(msp, "PDU", x0 + (pack.WALL + 55) * f, y0 + pk["W"] * 0.58 * f, 1.8, C)
    _txt(msp, "HV", x0 + (pack.WALL + 12) * f, y0 + pk["W"] * 0.80 * f, 1.8, C)
    if lay["cooling"] == "liquid":
        for yy, lab in ((0.12, "IN"), (0.20, "OUT")):
            msp.add_line((x0 - 8, y0 + pk["W"] * yy * f), (x0, y0 + pk["W"] * yy * f), dxfattribs={"layer": "COOL"})
            _txt(msp, f"coolant {lab}", x0 - 22, y0 + pk["W"] * yy * f, 1.6, layer="COOL")
    _dim(msp, (x0, y0), (x0 + pk["L"] * f, y0), (x0, y0 - 8), text=f"{pk['L']:.0f}")
    _dim(msp, (x0 + pk["L"] * f, y0), (x0 + pk["L"] * f, y0 + pk["W"] * f), (x0 + pk["L"] * f + 8, y0), angle=90, text=f"{pk['W']:.0f}")
    m = max(lay["modules"], key=lambda q: (q["row"], -q["col"]))
    _dim(msp, (x0 + m["x"] * f, y0 + (m["y"] + m["W"]) * f), (x0 + (m["x"] + m["L"]) * f, y0 + (m["y"] + m["W"]) * f),
         (x0, y0 + pk["W"] * f + 1.5), text=f"module {m['L']:.0f}")
    _txt(msp, f"VIEW A - PLAN, LID REMOVED  (1:{sc})   cell numbers = series group = CV column in the BMS log", x0, y0 + pk["W"] * f + 9, 3.0)


def front(msp, lay, x0, y0, sc):
    """View B: front elevation (looking along +x): tray, cold plate, cell rows, lid."""
    f = 1 / sc
    pk, c = lay["pack"], lay["cell"]
    _rect(msp, x0, y0, pk["W"] * f, pk["H"] * f)
    _rect(msp, x0, y0 + (pk["H"] - pack.LID) * f, pk["W"] * f, pack.LID * f, "HIDDEN")
    plate = pack.COLD_PLATE if lay["cooling"] == "liquid" else pack.AIR_FLOOR
    _rect(msp, x0 + pack.WALL * f, y0 + pack.FLOOR * f, (pk["W"] - 2 * pack.WALL) * f, plate * f, "COOL")
    for r in range(lay["rows"]):
        m = next(q for q in lay["modules"] if q["row"] == r)
        _rect(msp, x0 + (m["y"] + pack.SIDE_PLATE) * f, y0 + lay["floor_z"] * f, c["w"] * f, c["h"] * f)
        for s in (1, -1):
            yc = m["y"] + m["W"] / 2 + s * c["term_off"] * c["w"]
            _rect(msp, x0 + (yc - c["term_d"] / 2) * f, y0 + (lay["floor_z"] + c["h"]) * f, c["term_d"] * f, c["term_h"] * f)
    _dim(msp, (x0 + pk["W"] * f, y0), (x0 + pk["W"] * f, y0 + pk["H"] * f), (x0 + pk["W"] * f + 7, y0), angle=90, text=f"{pk['H']:.0f}")
    _dim(msp, (x0, y0 + lay["floor_z"] * f), (x0, y0 + (lay["floor_z"] + c["h"]) * f), (x0 - 6, y0), angle=90, text=f"{c['h']:.0f}")
    _txt(msp, f"VIEW B - FRONT ELEVATION (1:{sc})", x0, y0 + pk["H"] * f + 5, 3.0)


def table(msp, rows, x0, y0, title, cw=(62, 48)):
    rh = 4.2
    _txt(msp, title, x0, y0 + 3, 2.8)
    for j, (k, v) in enumerate(rows):
        yy = y0 - (j + 1) * rh
        _txt(msp, str(k), x0 + 1, yy + 1, 2.2)
        _txt(msp, str(v), x0 + cw[0] + 1, yy + 1, 2.2)
        msp.add_line((x0, yy), (x0 + sum(cw), yy), dxfattribs={"layer": "FRAME"})
    return y0 - (len(rows) + 1) * rh


def draw(design, out_dir, spec=None, name="pack_GA", dwg="MW-EVP-GA-001", rev="A"):
    lay = pack.layout(design)
    num = pack.numbers(lay)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.new("R2010", setup=True)
    for lay_, col in (("FRAME", 7), ("OUTLINE", 7), ("DIM", 1), ("TEXT", 7), ("CENTER", 3), ("HIDDEN", 8),
                      ("BUS", 30), ("LINK", 6), ("MARK", 1), ("COOL", 5)):
        doc.layers.add(lay_, color=col)
    msp = doc.modelspace()
    _frame(msp)
    mark = tuple(spec.get("mark_groups", [])) if spec else ()
    sc_a = _scale(lay["pack"]["L"] / 1000, 250)
    plan(msp, lay, 45, 98, sc_a, mark)
    sc_b = _scale(lay["pack"]["W"] / 1000, 110)
    front(msp, lay, 290, 215, sc_b)
    c = lay["cell"]
    rows = [("Configuration", f"{lay['S']}S{lay['P']}P, {num['modules']} modules of {num['module']}"),
            ("Cell (ASSUMED generic)", f"LFP prismatic {c['ah']:.0f} Ah {c['v']} V, {c['t']:.0f}x{c['w']:.0f}x{c['h']:.0f} mm"),
            ("Nominal voltage", f"{num['nominal_V']} V"), ("Energy (nominal)", f"{num['energy_kWh']} kWh"),
            ("Envelope L x W x H", "{} x {} x {} mm".format(*num["envelope_mm"])),
            ("Cooling", "liquid cold plate under modules" if lay["cooling"] == "liquid" else "natural air, rails + 4 mm channels"),
            ("Cell mass (assumed 2.0 kg/cell)", f"{num['cell_mass_kg_assumed']} kg")]
    yb = table(msp, rows, 290, 190, "PACK DATA (from mwcad.pack.layout - same as STEP and viewer)")
    if spec:
        table(msp, spec.get("drawing_rows", []), 290, yb - 4, spec.get("drawing_rows_title", "DESIGN RESULT"))
    notes = ["NOTES",
             "1. Cell numbers are BMS series groups; group n = column CVn in the log the analytics app reads.",
             "2. Busbars alternate sides (+/- shown at terminals); dashed = inter-module link. Red = cells named by the app.",
             "3. Concept GA: module frames, PDU, BMS are envelope blocks; cell dimensions are a generic 100 Ah class, ASSUMED."]
    for j, s in enumerate(notes):
        _txt(msp, s, 22, 45 - j * 4.5, 2.4 if j else 2.8)
    x0, y0, w, h = W - 10 - 170, 10, 170, 42
    msp.add_lwpolyline([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)], close=True, dxfattribs={"layer": "FRAME"})
    for yy in (y0 + 10, y0 + 20, y0 + 30):
        msp.add_line((x0, yy), (x0 + w, yy), dxfattribs={"layer": "FRAME"})
    _txt(msp, f"EV BATTERY PACK {design.get('name', '')} - GENERAL ARRANGEMENT", x0 + 3, y0 + 33, 3.6)
    _txt(msp, f"Drawing no. {dwg}   Rev {rev}     Scale A 1:{sc_a}, B 1:{sc_b}   A3", x0 + 3, y0 + 23, 2.6)
    _txt(msp, f"Date {datetime.date.today().isoformat()}     Units mm", x0 + 3, y0 + 13, 2.6)
    _txt(msp, "MW* Multiphysics Solver + CAD - parametric pack (MW* design study)     *MW = Modak-Walawalkar", x0 + 3, y0 + 3, 2.4)
    dxf = out / f"{name}.dxf"
    doc.saveas(dxf)
    from ezdxf.addons.drawing import matplotlib as ezm
    ezm.qsave(msp, str(out / f"{name}.pdf"), bg="#FFFFFF", size_inches=(16.54, 11.69))
    ezm.qsave(msp, str(out / f"{name}.png"), bg="#FFFFFF", size_inches=(16.54, 11.69), dpi=130)
    return {"dxf": str(dxf), "pdf": str(out / f"{name}.pdf"), "scales": [sc_a, sc_b]}


if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    sp = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
    print(draw(d, sys.argv[2], sp))
