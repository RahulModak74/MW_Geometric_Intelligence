"""A3 general-arrangement drawing of the rotor blade (ezdxf, MIT): planform with dimensions, twisted section stack,
rotor front view, station table, notes and title block. Same stations as the CAD model and the solver.
Writes DXF and PDF. Run: python3 -m mwcad.drawing design.json out_dir [performance.json]
"""
import datetime
import json
import math
import sys
from pathlib import Path

import ezdxf
import numpy as np
from ezdxf.enums import TextEntityAlignment

from . import blade
from .cad import pitch_axis, profile

W, H = 420.0, 297.0            # A3 landscape [mm]
STD_SCALES = [10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000]


def _scale(length_m, space_mm):
    need = length_m * 1000 / space_mm
    return next(s for s in STD_SCALES if s >= need)


def _txt(msp, s, x, y, h=2.5, align=TextEntityAlignment.LEFT, layer="TEXT"):
    msp.add_text(s, height=h, dxfattribs={"layer": layer}).set_placement((x, y), align=align)


def _frame(msp):
    msp.add_lwpolyline([(0, 0), (W, 0), (W, H), (0, H)], close=True, dxfattribs={"layer": "FRAME"})
    msp.add_lwpolyline([(10, 10), (W - 10, 10), (W - 10, H - 10), (10, H - 10)], close=True,
                       dxfattribs={"layer": "FRAME", "const_width": 0.5})


def _title_block(msp, info):
    x0, y0, w, h = W - 10 - 170, 10, 170, 42
    msp.add_lwpolyline([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)], close=True, dxfattribs={"layer": "FRAME"})
    for yy in (y0 + 10, y0 + 20, y0 + 30):
        msp.add_line((x0, yy), (x0 + w, yy), dxfattribs={"layer": "FRAME"})
    msp.add_line((x0 + 95, y0), (x0 + 95, y0 + 30), dxfattribs={"layer": "FRAME"})
    _txt(msp, info["title"], x0 + 3, y0 + 33, 4.0)
    _txt(msp, f"Drawing no. {info['dwg']}   Rev {info['rev']}", x0 + 3, y0 + 23, 2.8)
    _txt(msp, f"Scale {info['scale']}  A3", x0 + 98, y0 + 23, 2.6)
    _txt(msp, f"Date {info['date']}", x0 + 3, y0 + 13, 2.8)
    _txt(msp, "Units mm unless stated; angles deg", x0 + 98, y0 + 13, 2.5)
    _txt(msp, "MW* Multiphysics Solver + CAD - parametric rotor (MW* design study)", x0 + 3, y0 + 3, 2.5)
    _txt(msp, "*MW = Modak-Walawalkar", x0 + 98, y0 + 3, 2.5)


def _dim(msp, p1, p2, base, angle=0, text=None):
    d = msp.add_linear_dim(base=base, p1=p1, p2=p2, angle=angle, text=text or "<>",
                           dxfattribs={"layer": "DIM"}, override={"dimtxt": 2.5, "dimasz": 2.0, "dimexe": 1.0,
                                                                   "dimexo": 1.0, "dimdec": 0})
    d.render()


def planform(msp, st, x0, y0, sc):
    """View A: blade planform, span horizontal, leading edge up. Real mm on the sheet = metres * 1000 / sc."""
    k = 1000.0 / sc
    xr = blade.X_ST
    pa = pitch_axis(xr)
    rr = st["r"] * k
    le = pa * st["chord"] * k
    te = -(1 - pa) * st["chord"] * k
    rr_f = np.r_[rr[0], rr, rr[-1] + (st["R"] - st["r"][-1]) * k]
    le_f, te_f = np.r_[le[0], le, le[-1]], np.r_[te[0], te, te[-1]]
    msp.add_spline([(x0 + a, y0 + b) for a, b in zip(rr_f[1:], le_f[1:])], dxfattribs={"layer": "OUTLINE"})
    msp.add_spline([(x0 + a, y0 + b) for a, b in zip(rr_f[1:], te_f[1:])], dxfattribs={"layer": "OUTLINE"})
    msp.add_line((x0 + rr_f[1], y0 + le_f[1]), (x0 + rr_f[1], y0 + te_f[1]), dxfattribs={"layer": "OUTLINE"})
    msp.add_line((x0 + rr_f[-1], y0 + le_f[-1]), (x0 + rr_f[-1], y0 + te_f[-1]), dxfattribs={"layer": "OUTLINE"})
    msp.add_line((x0 - 4, y0), (x0 + st["R"] * k + 4, y0), dxfattribs={"layer": "CENTER", "linetype": "CENTER"})
    for i in (4, 9, 13, 16):     # section marks
        msp.add_line((x0 + rr[i], y0 + le[i] + 3), (x0 + rr[i], y0 + te[i] - 3), dxfattribs={"layer": "HIDDEN", "linetype": "DASHED"})
    i_max = int(np.argmax(st["chord"]))
    _dim(msp, (x0 + rr[0], y0 + te[0]), (x0 + st["R"] * k, y0 + te[-1]), base=(0, y0 + min(te) - 10),
         text=f"{(st['R'] - st['r'][0]) * 1000:.0f}")
    _dim(msp, (x0, y0), (x0 + st["R"] * k, y0), base=(0, y0 + min(te) - 18), text=f"R {st['R'] * 1000:.0f} (from rotor axis)")
    _dim(msp, (x0 + rr[i_max], y0 + te[i_max]), (x0 + rr[i_max], y0 + le[i_max]), base=(x0 + rr[i_max] - 6, 0),
         angle=90, text=f"{st['chord'][i_max] * 1000:.0f}")
    _dim(msp, (x0 + rr[-1], y0 + te[-1]), (x0 + rr[-1], y0 + le[-1]), base=(x0 + rr[-1] + 6, 0), angle=90,
         text=f"{st['chord'][-1] * 1000:.0f}")
    _txt(msp, f"VIEW A - BLADE PLANFORM (scale 1:{sc}); pitch axis chain-dotted, LE up", x0, y0 + max(le) + 8, 3.0)


def sections(msp, st, x0, y0, sc):
    """View B: sections at four stations, seen from the tip, at true twist, stacked on the pitch axis."""
    k = 1000.0 / sc
    _txt(msp, f"VIEW B - SECTIONS, FROM TIP (1:{sc})", x0 - 22, y0 + 32, 3.0)
    for j, i in enumerate((4, 9, 13, 16)):
        c, th = st["chord"][i], math.radians(st["twist"][i])
        p = profile(st["airfoil"][i]).copy()
        p[:, 0] -= pitch_axis(blade.X_ST[i])
        p *= c * k
        ca, sa = math.cos(th), math.sin(th)
        xs, ys = p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca
        yc = y0 - j * 20
        msp.add_lwpolyline([(x0 + a, yc + b) for a, b in zip(xs, ys)], close=True, dxfattribs={"layer": "OUTLINE"})
        msp.add_circle((x0, yc), 0.6, dxfattribs={"layer": "CENTER"})
        _txt(msp, f"{chr(67 + j)}-{chr(67 + j)} r {st['r'][i]:.2f} m", x0 + 26, yc + 1, 2.4)
        _txt(msp, f"{st['airfoil'][i].replace('_A17', '')} c {c * 1000:.0f} tw {st['twist'][i]:.2f}", x0 + 26, yc - 2.5, 2.4)


def front_view(msp, st, cx, cy, sc):
    k = 1000.0 / sc
    R = st["R"] * k
    msp.add_circle((cx, cy), R, dxfattribs={"layer": "HIDDEN", "linetype": "DASHED"})
    msp.add_circle((cx, cy), 1.15 * st["r"][0] * k, dxfattribs={"layer": "OUTLINE"})
    pa = pitch_axis(blade.X_ST)
    for b in range(blade.B):
        a = math.radians(90 + 120 * b)
        ca, sa = math.cos(a), math.sin(a)
        pts = [(r * k, pa_ * c * k) for r, c, pa_ in zip(st["r"], st["chord"], pa)] + \
              [(r * k, -(1 - pa_) * c * k) for r, c, pa_ in zip(st["r"][::-1], st["chord"][::-1], pa[::-1])]
        msp.add_lwpolyline([(cx + u * ca - v * sa, cy + u * sa + v * ca) for u, v in pts], close=True,
                           dxfattribs={"layer": "OUTLINE"})
    _dim(msp, (cx - R, cy), (cx + R, cy), base=(0, cy - R - 6), text=f"%%c{2 * st['R'] * 1000:.0f} rotor")
    _txt(msp, f"VIEW C - ROTOR, FRONT (scale 1:{sc})", cx - R, cy + R + 4, 3.0)


def table(msp, st, x0, y0):
    cols = ["Stn", "r [m]", "chord [mm]", "twist [deg]", "t [mm]", "airfoil"]
    cw = [10, 18, 20, 20, 16, 26]
    rh = 4.2
    _txt(msp, "STATION TABLE (same stations drive CAD loft and CCBlade)", x0, y0 + 3, 2.8)
    rows = [[str(i + 1), f"{st['r'][i]:.3f}", f"{st['chord'][i] * 1000:.0f}", f"{st['twist'][i]:.2f}",
             f"{st['thickness'][i] * 1000:.0f}", st["airfoil"][i].replace("_A17", "")] for i in range(len(st["r"]))]
    for j, row in enumerate([cols] + rows):
        x = x0
        yy = y0 - (j + 1) * rh
        for c, w_ in zip(row, cw):
            _txt(msp, c, x + 1, yy + 1, 2.2)
            x += w_
        msp.add_line((x0, yy), (x0 + sum(cw), yy), dxfattribs={"layer": "FRAME"})
    return y0 - (len(rows) + 1) * rh


def notes(msp, x0, y0, perf):
    lines = ["NOTES",
             "1. Outer mould line. Airfoils: NREL 5 MW reference set (DU 40/35/30/25/21, NACA 64-618, cylinder).",
             "2. Chord = c_scale x optimum-rotor chord for the design TSR; twist = atan(2/(3 lam_d x)) - 6 deg.",
             "3. Aerodynamics: CCBlade BEM (NREL, Apache-2.0) on these stations; region 2, fine pitch 0 deg."]
    if perf:
        lines.append("4. Performance (MW* model, TRUSTED; verified on CCBlade): " +
                     ", ".join(f"{k} {v}" for k, v in perf.items()))
    for j, s in enumerate(lines):
        _txt(msp, s, x0, y0 - j * 4.5, 2.6 if j else 3.0)


def draw(design, out_dir, name="blade_GA", perf=None, dwg="MW-WT-GA-001", rev="A"):
    st = blade.stations(design)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.new("R2010", setup=True)
    for lay, col in (("FRAME", 7), ("OUTLINE", 7), ("DIM", 1), ("TEXT", 7), ("CENTER", 3), ("HIDDEN", 8)):
        doc.layers.add(lay, color=col)
    msp = doc.modelspace()
    _frame(msp)
    sc_a = _scale(st["R"], 270)
    planform(msp, st, 22, 245, sc_a)
    sc_b = _scale(float(st["chord"].max()), 55)
    sections(msp, st, 318, 238, sc_b)
    sc_c = _scale(2 * st["R"], 75)
    front_view(msp, st, 335, 112, sc_c)
    yb = table(msp, st, 20, 185)
    notes(msp, 140, 185, perf)
    _title_block(msp, {"title": f"ROTOR BLADE - GENERAL ARRANGEMENT (D {2 * st['R']:.1f} m)", "dwg": dwg, "rev": rev,
                       "scale": f"A 1:{sc_a}, B 1:{sc_b}, C 1:{sc_c}", "date": datetime.date.today().isoformat()})
    dxf = out / f"{name}.dxf"
    doc.saveas(dxf)
    from ezdxf.addons.drawing import matplotlib as ezm
    ezm.qsave(msp, str(out / f"{name}.pdf"), bg="#FFFFFF", size_inches=(16.54, 11.69))
    ezm.qsave(msp, str(out / f"{name}.png"), bg="#FFFFFF", size_inches=(16.54, 11.69), dpi=110)
    return {"dxf": str(dxf), "pdf": str(out / f"{name}.pdf"), "scales": [sc_a, sc_b, sc_c]}


if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    perf = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
    print(draw(d, sys.argv[2], perf=perf))
