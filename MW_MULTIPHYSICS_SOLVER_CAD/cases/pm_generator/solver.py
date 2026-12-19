"""PM generator section: 2-D magnetostatics with scikit-fem (BSD-3) on a Gmsh (GPL, separate library calls) mesh of
the build123d section (mwcad.pm_generator: the same rectangles the CAD ring is built from).

Formulation: A_z, B = (dA/dy, -dA/dx), H = nu (B - Br e_m); weak form  int nu grad A . grad v = - int nu Br_y dv/dx.
A_z = 0 on both d-axes (sector edges) and on the outer faces of the two back-irons. Linear iron (mu_r 1000), magnets
mu_r 1.05 (sintered NdFeB). Outputs:
  B1      fundamental of the radial air-gap flux density at mid-gap [T]   (B1 = (2 pi / tau^2) |int A sin(pi x / tau) dx|)
  B_tooth peak mean flux density in a stator tooth [T]                   (tooth flux / tooth width, max over teeth)
Hidden truth per machine: Br, magnet remanence [T] (grade and operating temperature).
Source of truth: cases/pm_generator/solver.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import gmsh
import skfem
from skfem import MeshTri, Basis, ElementTriP2, ElementTriP0, BilinearForm, LinearForm, condense, solve
from skfem.helpers import dot, grad

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, holds mwcad/
from mwcad import pm_generator as pg  # noqa: E402

SOLVER = {"name": "scikit-fem", "package": "skfem", "license": "BSD-3-Clause"}
MU0 = 4e-7 * np.pi
MU_IRON, MU_PM = 1000.0, 1.05


def mesh_section(d, fine=1.0):
    """build123d section -> STEP -> Gmsh fragments -> MeshTri (metres) + per-element material and polarity."""
    from build123d import export_step
    comp, sec = pg.section_cad(d)
    regs = pg.regions(sec)
    with tempfile.TemporaryDirectory() as td:
        step = str(Path(td) / "section.step")
        export_step(comp, step)
        gmsh.initialize(["-noenv"])
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            gmsh.model.add("pm")
            ents = gmsh.model.occ.importShapes(step)
            gmsh.model.occ.fragment(ents, [])
            gmsh.model.occ.synchronize()
            h_glob = sec.tau / 30 / fine
            h_gap = min(sec.g / 3, sec.h_m / 4) / fine
            f = gmsh.model.mesh.field
            b = f.add("Box")
            f.setNumber(b, "VIn", h_gap); f.setNumber(b, "VOut", h_glob)
            f.setNumber(b, "XMin", -1); f.setNumber(b, "XMax", sec.tau + 1)
            f.setNumber(b, "YMin", sec.y_m0 - 1); f.setNumber(b, "YMax", sec.y_s0 + 0.3 * pg.H_S)
            f.setNumber(b, "Thickness", sec.h_m)
            f.setAsBackgroundMesh(b)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.model.mesh.generate(2)
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            idx = {int(t): i for i, t in enumerate(tags)}
            P = xyz.reshape(-1, 3)[:, :2]
            tris, mats, pols = [], [], []
            for dim, s in gmsh.model.getEntities(2):
                cx, cy, _ = gmsh.model.occ.getCenterOfMass(dim, s)
                hit = [r for r in regs if r[0] - 1e-6 <= cx <= r[2] + 1e-6 and r[1] - 1e-6 <= cy <= r[3] + 1e-6]
                if not hit:
                    raise RuntimeError(f"surface {s} at ({cx:.2f},{cy:.2f}) matches no region")
                r = hit[0]
                et, _, en = gmsh.model.mesh.getElements(dim, s)
                for t, nodes in zip(et, en):
                    if t != 2:
                        continue
                    tri = np.array([idx[int(n)] for n in nodes]).reshape(-1, 3)
                    tris.append(tri); mats += [r[4]] * len(tri); pols += [r[5]] * len(tri)
        finally:
            gmsh.finalize()
    T = np.vstack(tris)
    used = np.unique(T)
    remap = -np.ones(len(P), int); remap[used] = np.arange(len(used))
    m = MeshTri(np.ascontiguousarray(P[used].T * 1e-3), np.ascontiguousarray(remap[T].T))
    return m, np.array(mats), np.array(pols, float), sec


def solve_section(d, Br, fine=1.0):
    m, mats, pols, sec = mesh_section(d, fine)
    mu_r = np.where(mats == "iron", MU_IRON, np.where(mats == "pm", MU_PM, 1.0))
    nu_e = 1.0 / (MU0 * mu_r)
    bry_e = np.where(mats == "pm", Br * pols, 0.0)
    ib = Basis(m, ElementTriP2())
    b0 = ib.with_element(ElementTriP0())
    nu, bry = b0.interpolate(nu_e), b0.interpolate(bry_e)

    @BilinearForm
    def a(u, v, w):
        return w["nu"] * dot(grad(u), grad(v))

    @LinearForm
    def L(v, w):
        return -w["nu"] * w["bry"] * grad(v)[0]

    A = a.assemble(ib, nu=nu)
    f = L.assemble(ib, nu=nu, bry=bry)
    tau, top = sec.tau * 1e-3, sec.y_top * 1e-3
    D = ib.get_dofs(lambda x: (np.isclose(x[0], 0) | np.isclose(x[0], tau) | np.isclose(x[1], 0) | np.isclose(x[1], top)))
    Az = solve(*condense(A, f, D=D))

    def A_at(xs, y):
        xs = np.clip(xs, 1e-9 * tau, tau * (1 - 1e-9))      # probes exactly on the sector edge can miss the mesh
        pts = np.vstack([xs, np.full_like(xs, y)])
        return ib.probes(pts) @ Az

    xs = np.linspace(0, tau, 801)
    ag = A_at(xs, sec.y_gap * 1e-3)
    B1 = abs(2 * np.pi / tau ** 2 * np.trapz(ag * np.sin(np.pi * xs / tau), xs))
    y_t = (sec.y_s0 + 0.5 * pg.H_S) * 1e-3
    Bt = []
    for x0, x1 in sec.teeth():
        x0m, x1m = x0 * 1e-3, x1 * 1e-3
        w = x1m - x0m
        a0, a1 = A_at(np.array([x0m, x1m]), y_t)
        Bt.append(abs(a1 - a0) / w)
    # radial flux density profile for plots / the viewer
    By = -np.gradient(ag, xs)
    return {"B1": float(B1), "B_tooth": float(max(Bt)), "profile": (xs, By), "n_el": int(m.t.shape[1])}


def simulate(design, truth):
    r = solve_section(design, float(truth["Br"]))
    if not (np.isfinite(r["B1"]) and np.isfinite(r["B_tooth"])):
        return None
    return {"B1": r["B1"], "B_tooth": r["B_tooth"]}
