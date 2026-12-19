"""Direct-drive surface-PM generator: ONE parametric section used by the CAD, the mesh and the field solve.

Solver domain = one pole pitch between two d-axes (A_z = 0 on both by symmetry), unrolled: at the ~6 m bore of a
multi-MW direct-drive machine the curvature over one pole (~0.1 m) is negligible. Layers bottom -> top:
rotor back-iron | magnets (half N at x=0, half S at x=tau) | air gap | stator teeth + slots (3 slots / pole) | stator yoke.

Design parameters (mm unless stated):
  tau     pole pitch                g     air gap
  h_m     magnet thickness          alpha magnet arc / pole pitch [-]
  wt      tooth width / slot pitch [-]
Fixed: slot depth 60, stator yoke 40, rotor yoke 40 (mm); 3 slots per pole.
"""
from dataclasses import dataclass

H_S, H_SY, H_RY = 60.0, 40.0, 40.0
SLOTS_PER_POLE = 3


@dataclass
class Section:
    tau: float
    g: float
    h_m: float
    alpha: float
    wt: float

    @classmethod
    def of(cls, d):
        return cls(*(float(d[k]) for k in ("tau", "g", "h_m", "alpha", "wt")))

    # y levels
    @property
    def y_m0(self): return H_RY
    @property
    def y_m1(self): return H_RY + self.h_m
    @property
    def y_s0(self): return self.y_m1 + self.g
    @property
    def y_s1(self): return self.y_s0 + H_S
    @property
    def y_top(self): return self.y_s1 + H_SY
    @property
    def y_gap(self): return self.y_m1 + 0.5 * self.g

    def magnets(self):
        """(x0, x1, polarity) rectangles: half magnet N at the left d-axis, half S at the right one."""
        hw = 0.5 * self.alpha * self.tau
        return [(0.0, hw, +1), (self.tau - hw, self.tau, -1)]

    def slots(self):
        """(x0, x1) of the slot openings (full-width open slots); teeth centred on x = 0, tau/3, 2tau/3, tau."""
        sp = self.tau / SLOTS_PER_POLE
        ws = (1 - self.wt) * sp
        return [((k + 0.5) * sp - ws / 2, (k + 0.5) * sp + ws / 2) for k in range(SLOTS_PER_POLE)]

    def teeth(self):
        sp = self.tau / SLOTS_PER_POLE
        hw = 0.5 * self.wt * sp
        return [(max(0.0, k * sp - hw), min(self.tau, k * sp + hw)) for k in range(SLOTS_PER_POLE + 1)]


def regions(sec: Section):
    """Named rectangles (x0, y0, x1, y1, material, polarity) tiling the domain. material: iron | pm | air | slot."""
    R = [(0, 0, sec.tau, sec.y_m0, "iron", 0)]
    xs = [0.0]
    for x0, x1, pol in sec.magnets():
        R.append((x0, sec.y_m0, x1, sec.y_m1, "pm", pol))
    m = sec.magnets()
    R.append((m[0][1], sec.y_m0, m[1][0], sec.y_m1, "air", 0))          # inter-magnet gap
    R.append((0, sec.y_m1, sec.tau, sec.y_s0, "air", 0))                 # air gap
    for x0, x1 in sec.teeth():
        R.append((x0, sec.y_s0, x1, sec.y_s1, "iron", 0))
    for x0, x1 in sec.slots():
        R.append((x0, sec.y_s0, x1, sec.y_s1, "slot", 0))
    R.append((0, sec.y_s1, sec.tau, sec.y_top, "iron", 0))
    return [r for r in R if r[2] - r[0] > 1e-6 and r[3] - r[1] > 1e-6]


def section_cad(d):
    """build123d faces of the section (one per region), labelled; exported to STEP for the mesher."""
    from build123d import Rectangle, Pos, Compound
    sec = Section.of(d)
    faces = []
    for x0, y0, x1, y1, mat, pol in regions(sec):
        f = Pos((x0 + x1) / 2, (y0 + y1) / 2) * Rectangle(x1 - x0, y1 - y0)
        f.label = f"{mat}{'+' if pol > 0 else '-' if pol < 0 else ''}"
        faces.append(f)
    return Compound(children=faces), sec
