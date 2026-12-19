"""Turbine viewer: the CAD rotor (same loft as the STEP file) on a tower and nacelle, tessellated and embedded in ONE
self-contained HTML page (three.js from cdnjs). The rotor spins at its design rpm for the chosen wind speed.

Run: python3 -m mwcad.viewer design.json spec.json out.html
design.json: blade geometry {R, lam_d, c_scale, p_exp}; spec.json: numbers shown on the page (from MW* / solver tools).
"""
import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
from build123d import Cylinder, Location, Rot, Sphere, Solid, loft, Circle, Plane, Pos, Box, fillet, Axis

from .cad import blade_solid
from . import blade

TEMPLATE = Path(__file__).resolve().parent / "viewer_template.html"


def _mesh(shape, tol):
    v, t = shape.tessellate(tol, 0.4)
    V = np.array([[p.X, p.Y, p.Z] for p in v], dtype=np.float32)
    # CAD frame: rotor axis +y (downwind), blades in x-z, z up  ->  three.js frame: y up, rotor axis along z
    V = np.c_[V[:, 0], V[:, 2], -V[:, 1]].astype(np.float32)
    T = np.array(t, dtype=np.uint32).ravel()
    return {"pos": base64.b64encode(V.tobytes()).decode(), "idx": base64.b64encode(T.tobytes()).decode(),
            "nv": int(len(V)), "nt": int(len(T) // 3)}


def parts(design):
    b, st = blade_solid(design)
    R = st["R"]
    hub_h = max(0.71 * 2 * R, R + 15)                                # hub height (NREL 5 MW: 90 m for D 126 m)
    rotor = [Sphere(1.15 * st["r"][0])] + [Rot(0, 120 * k, 0) * b for k in range(blade.B)]
    # nacelle downwind of the rotor (CAD +y), tower below it (CAD -z)
    nl, nr = 0.22 * R, 0.055 * R
    nacelle = Pos(0, 0.55 * nl + st["r"][0], 0) * Rot(90, 0, 0) * Cylinder(nr, nl)
    tb, tt = 0.05 * R, 0.031 * R
    tower = loft([Pos(0, 0.5 * nl + st["r"][0], -hub_h) * Circle(tb), Pos(0, 0.5 * nl + st["r"][0], -nr) * Circle(tt)])
    tol = max(0.02, R / 600)
    return {"rotor": [_mesh(s, tol) for s in rotor], "nacelle": [_mesh(nacelle, tol * 2)],
            "tower": [_mesh(tower, tol * 3)]}, {"R": R, "hub_h": hub_h}


def build(design, spec, out_html):
    meshes, geo = parts(design)
    data = {"meshes": meshes, "geo": geo, "spec": spec}
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data))
    Path(out_html).write_text(html)
    return {"html": str(out_html), "bytes": len(html), "tris": sum(m["nt"] for g in meshes.values() for m in g)}


if __name__ == "__main__":
    print(build(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]))
