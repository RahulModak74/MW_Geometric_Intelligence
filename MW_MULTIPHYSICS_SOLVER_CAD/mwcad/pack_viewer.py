"""EV pack viewer: the CAD pack (same layout() as the STEP file and the drawing), tessellated and embedded in ONE
self-contained HTML page (three.js from cdnjs). Every design the experiment scored is embedded; designs with a different
geometry (air cooling, 104S) get their own CAD. One cell and one terminal are tessellated from build123d and placed at
the layout's positions, so cell n on screen = series group n = CVn in the BMS log.

Run: python3 -m mwcad.pack_viewer spec.json out.html
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

from . import pack

TEMPLATE = Path(__file__).resolve().parent / "pack_viewer_template.html"


def _mesh(shapes, tol=0.6):
    """Tessellate one or more solids into one mesh. CAD mm, z up -> three.js metres, y up: (x, y, z) -> (x, z, -y)."""
    if not isinstance(shapes, list):
        shapes = [shapes]
    Vs, Ts, off = [], [], 0
    for s in shapes:
        v, t = s.tessellate(tol, 0.5)
        V = np.array([[p.X, p.Y, p.Z] for p in v], dtype=np.float64) / 1000.0
        Vs.append(np.c_[V[:, 0], V[:, 2], -V[:, 1]])
        Ts.append(np.array(t, dtype=np.int64) + off)
        off += len(V)
    if not Vs:
        return None
    V = np.vstack(Vs).astype(np.float32)
    T = np.vstack(Ts).astype(np.uint32).ravel()
    return {"pos": base64.b64encode(V.tobytes()).decode(), "idx": base64.b64encode(T.tobytes()).decode(),
            "nv": int(len(V)), "nt": int(len(T) // 3)}


def geometry(geo):
    from build123d import Box, Cylinder, Align
    sol, lay = pack.solids(geo)
    c = lay["cell"]
    A = (Align.CENTER, Align.CENTER, Align.MIN)
    meshes = {k: _mesh(sol[k]) for k in ("busbars", "frames", "plate", "tray", "lid", "bay", "sensors")}
    meshes["cell"] = _mesh(Box(c["t"], c["w"], c["h"], align=A))
    meshes["terminal"] = _mesh(Cylinder(c["term_d"] / 2, c["term_h"], align=A), 0.3)
    m = lambda x, y, z: [round(x / 1000, 5), round(z / 1000, 5), round(-y / 1000, 5)]
    cells = [{"g": q["group"], "p": q["p"], "m": q["module"], "pos": m(q["x"], q["y"], q["z"]), "flip": q["flip"]} for q in lay["cells"]]
    links = [{"from": b["from"], "a": m(*b["pts"][0]), "b": m(*b["pts"][1])} for b in lay["busbars"] if b["inter_module"]]
    pk = lay["pack"]
    return {"meshes": meshes, "cells": cells, "links": links,
            "term": {"dy": round(c["term_off"] * c["w"] / 1000, 5), "h": c["h"] / 1000},
            "sensors": [{"name": s["name"], "pos": m(s["x"], s["y"], s["z"] + 6)} for s in lay["sensors"]],
            "modules": [{"i": q["i"], "c": m(q["x"] + q["L"] / 2, q["y"] + q["W"] / 2, q["z"] + c["h"] + 30)} for q in lay["modules"]],
            "hv": {"minus": m(*lay["hv"]["minus_xyz"]), "plus": m(*lay["hv"]["plus_xyz"])},
            "size": [pk["L"] / 1000, pk["H"] / 1000, pk["W"] / 1000], "numbers": pack.numbers(lay)}


def build(spec, out_html):
    geos, key_of = {}, {}
    for d in spec["designs"]:
        k = f"{d['geo']['S']}S{d['geo']['P']}P-{d['geo']['cooling']}"
        key_of[d["id"]] = k
        if k not in geos:
            geos[k] = geometry(d["geo"])
    data = {"geos": geos, "key_of": key_of, "spec": spec}
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    Path(out_html).write_text(html)
    return {"html": str(out_html), "bytes": len(html), "geometries": list(geos),
            "tris": sum(m["nt"] for g in geos.values() for m in g["meshes"].values() if m)}


if __name__ == "__main__":
    print(build(json.load(open(sys.argv[1])), sys.argv[2]))
