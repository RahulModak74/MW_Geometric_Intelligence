"""Wind-turbine rotor: blade-element momentum with NREL's CCBlade (Apache-2.0), on the SAME blade the CAD model builds.

Geometry comes from mwcad.blade.stations (the CAD loft uses the same stations, chords, twists and airfoil files).
Airfoil polars: NREL 5 MW AeroDyn tables (DU 40/35/30/25/21, NACA 64-618, cylinders). Uniform inflow, no tilt,
cone, yaw or shear; Prandtl tip and hub loss on (CCBlade defaults). CCBlade passes NREL's own 5 MW reference test
(tests/ccblade_upstream_test.py: power, torque and thrust vs the FAST reference outputs).

Region 2 (below rated wind): fine pitch 0 deg, rotor speed set by the operating tip-speed ratio.
Hidden truth per rotor: cd_mult, the blade surface condition (soiling / leading-edge erosion) as a multiplier on the
airfoil drag coefficient: 1.0 = clean, ~1.5-2 = eroded. The client cannot see it; the polars are rebuilt per truth.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from ccblade.ccblade import CCAirfoil, CCBlade
from ccblade.airfoilprep import Airfoil

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, holds mwcad/
from mwcad import blade  # noqa: E402

SOLVER = {"name": "CCBlade", "package": "ccblade", "license": "Apache-2.0"}
RHO, MU = 1.225, 1.81206e-5


@lru_cache(maxsize=64)
def _airfoils(cd_mult: float):
    return {name: _scaled(name, cd_mult) for name in blade.AF_FILES}


def _scaled(name, cd_mult):
    """CCBlade's own AeroDyn reader, drag grid scaled by the surface-condition multiplier."""
    af = Airfoil.initFromAerodynFile(str(blade.DATA / f"{name}.dat"))
    alpha, Re, cl, cd, cm = af.createDataGrid()
    return CCAirfoil(alpha, Re, cl, cd * cd_mult, cm=cm)


def rotor(design, cd_mult=1.0):
    s = blade.stations(design)
    afs = _airfoils(round(float(cd_mult), 4))
    return CCBlade(s["r"], s["chord"], s["twist"], [afs[a] for a in s["airfoil"]], s["Rhub"], s["R"], blade.B,
                   RHO, MU, 0.0, 0.0, 0.0, 0.0, 100.0, 1)


R_REF, V_REF = 50.0, 8.0   # any size and wind give the same Cp, CT here: single-Reynolds polars, uniform inflow


def simulate(design, truth):
    """design = {lam_d, c_scale, p_exp, tsr_ratio}; truth = {cd_mult}. Returns power and thrust coefficients."""
    d = {"R": R_REF, **design}
    rot = rotor(d, truth["cd_mult"])
    tsr = float(design["lam_d"]) * float(design["tsr_ratio"])
    omega_rpm = tsr * V_REF / R_REF * 30.0 / np.pi
    out, _ = rot.evaluate([V_REF], [omega_rpm], [0.0])
    q = 0.5 * RHO * np.pi * R_REF ** 2 * V_REF ** 2
    Cp, CT = float(out["P"][0]) / (q * V_REF), float(out["T"][0]) / q
    if not (np.isfinite(Cp) and np.isfinite(CT)) or Cp <= 0:
        return None          # not extracting power: not a physical operating point
    return {"Cp": Cp, "CT": CT}
