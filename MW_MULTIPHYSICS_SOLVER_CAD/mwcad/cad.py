"""CAD for the wind-turbine rotor (build123d, Apache-2.0): the blade lofted through the SAME stations, chords, twists and
airfoil files the solver uses (mwcad.blade.stations), a hub, three blades. Exports STEP, STL and an isometric PNG.

Run: python3 -m mwcad.cad design.json out_dir
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from build123d import (Axis, Compound, Location, Pos, Rot, Sphere, Spline, Line, Wire, Face, Solid, Vector,
                       export_step, export_stl, loft)

from . import blade

N_SURF = 40          # points per surface after resampling (same topology at every station -> clean loft)
TE_GAP = 0.004       # minimum trailing-edge thickness / chord


def _raw_profile(name):
    shape = blade.AF_SHAPE.get(name, name)
    pts = []
    for line in open(blade.DATA / f"{shape}.pfl"):
        t = line.split()
        try:
            pts.append((float(t[0]), float(t[1])))
        except (ValueError, IndexError):
            continue
    p = np.array(pts)
    keep = np.r_[True, np.any(np.abs(np.diff(p, axis=0)) > 1e-9, axis=1)]
    return p[keep]


def profile(name, n=N_SURF):
    """Unit-chord profile resampled to n points per surface on cosine spacing: TE upper -> LE -> TE lower."""
    p = _raw_profile(name)
    i_le = int(np.argmin(p[:, 0]))
    up, lo = p[: i_le + 1][::-1], p[i_le:]          # both now LE -> TE, x increasing
    up = up[np.argsort(up[:, 0], kind="stable")]
    lo = lo[np.argsort(lo[:, 0], kind="stable")]
    xs = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
    xs = np.clip(xs, 0, 0.999)
    yu, yl = np.interp(xs, up[:, 0], up[:, 1]), np.interp(xs, lo[:, 0], lo[:, 1])
    gap = yu[-1] - yl[-1]
    if gap < TE_GAP:                                   # open a sharp TE slightly so every section has a TE line
        d = (TE_GAP - gap) / 2 * xs
        yu, yl = yu + d, yl - d
    upper = np.c_[xs[::-1], yu[::-1]]
    lower = np.c_[xs[1:], yl[1:]]
    return np.vstack([upper, lower])


def pitch_axis(x):
    """chordwise pitch-axis position / chord: 0.5 on the round root, easing to 0.3 at max chord and outboard."""
    t = np.clip((x - blade.X_ROOT_END) / (blade.X_MAX - blade.X_ROOT_END), 0, 1)
    return 0.5 - 0.2 * t


def section_points(st, i):
    """3-D points of station i: chord in the rotor plane (local x), thickness along the wind (local y), r along z."""
    c, th, r = st["chord"][i], math.radians(st["twist"][i]), st["r"][i]
    xr = blade.X_ST[i]
    p = profile(st["airfoil"][i]).copy()
    p[:, 0] -= pitch_axis(xr)
    p *= c
    ca, sa = math.cos(th), math.sin(th)
    x = p[:, 0] * ca - p[:, 1] * sa
    y = p[:, 0] * sa + p[:, 1] * ca
    return np.c_[x, y, np.full(len(x), r)]


def _wire(pts):
    v = [Vector(*map(float, q)) for q in pts]
    return Wire([Spline(*v), Line(v[-1], v[0])])


def blade_solid(design, sections=None):
    st = blade.stations(design)
    idx = sections if sections is not None else range(len(st["r"]))
    wires = [_wire(section_points(st, i)) for i in idx]
    return loft([Face(w) for w in wires], ruled=False), st


def rotor_assembly(design):
    b, st = blade_solid(design)
    hub = Sphere(1.15 * st["r"][0])                                        # spinner; blade roots sit inside it
    blades = [Rot(0, 120 * k, 0) * b for k in range(blade.B)]            # rotor axis = y (wind), blades in x-z
    return Compound(children=[hub, *blades]), b, st


def check(design):
    """CAD validity gate for one design: the blade must build as a single valid closed solid of sensible size."""
    try:
        b, st = blade_solid(design)
    except Exception as e:                    # noqa: BLE001 - any kernel failure means 'not buildable'
        return {"ok": False, "why": f"loft failed: {type(e).__name__}: {e}"[:200]}
    bb = b.bounding_box()
    span = bb.max.Z - bb.min.Z
    exp_span = st["r"][-1] - st["r"][0]
    why = []
    if not b.is_valid:
        why.append("solid not valid")
    if b.volume <= 0:
        why.append("volume <= 0")
    if abs(span - exp_span) > 0.01 * exp_span:
        why.append(f"span {span:.2f} m vs {exp_span:.2f} m")
    if np.any(np.diff(st["chord"][4:]) > 1e-9):
        why.append("chord grows outboard of max chord")
    return {"ok": not why, "why": "; ".join(why), "volume_m3": float(b.volume), "span_m": float(span)}


def render_png(shape, path, title="", elev=18, azim=-62):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    verts, tris = shape.tessellate(0.05 * max(1.0, shape.bounding_box().diagonal / 50), 0.3)
    V = np.array([[v.X, v.Y, v.Z] for v in verts])
    T = np.array(tris)
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    fig = plt.figure(figsize=(8, 8), dpi=130)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=np.c_[0.75 * shade, 0.80 * shade, 0.86 * shade, np.ones_like(shade)],
                                         edgecolor="none"))
    lo, hi = V.min(0), V.max(0); c = (lo + hi) / 2; h = (hi - lo).max() / 2
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h); ax.set_zlim(c[2] - h, c[2] + h)
    ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
    ax.set_title(title, fontsize=10)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def build(design, out_dir, name="rotor"):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rotor, b, st = rotor_assembly(design)
    export_step(rotor, str(out / f"{name}.step"))
    export_step(b, str(out / f"{name}_blade.step"))
    export_stl(rotor, str(out / f"{name}.stl"))
    render_png(rotor, out / f"{name}_iso.png", f"{name}: D = {2 * st['R']:.1f} m", elev=12, azim=-70)
    render_png(b, out / f"{name}_blade_iso.png", "blade", elev=35, azim=-20)
    derived = {"R_m": st["R"], "D_m": 2 * st["R"], "blade_volume_m3": float(b.volume),
               "blade_shell_area_m2": float(b.area), "stations": {k: np.round(np.asarray(v), 4).tolist()
                                                                     for k, v in st.items() if k in ("r", "chord", "twist", "thickness")},
               "airfoils": st["airfoil"]}
    (out / f"{name}_cad.json").write_text(json.dumps(derived, indent=1))
    return derived


if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    print(json.dumps(build(d, sys.argv[2]), indent=1)[:1500])
