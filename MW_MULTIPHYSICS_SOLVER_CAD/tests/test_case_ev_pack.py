"""EV pack CAD: every layout in the design box builds and passes check(); the series path and BMS numbering hold.
Run: python3 tests/test_case_ev_pack.py"""
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mwcad import pack  # noqa: E402

box = [dict(S=S, P=P, cooling=c) for S, P, c in itertools.product((84, 96, 104, 108, 120), (1, 2), ("liquid", "air"))]
fails = [(d, r["why"]) for d in box if not (r := pack.check(d))["ok"]]
print(f"CAD gate: {len(box) - len(fails)}/{len(box)} layouts valid")
assert not fails, fails

lay = pack.layout(dict(S=96, P=1, cooling="liquid"))
groups = [c["group"] for c in lay["cells"]]
assert groups == list(range(1, 97)), "cell n must be series group n (= CVn in the log)"
links = [math.dist(b["pts"][0][:2], b["pts"][1][:2]) for b in lay["busbars"] if b["inter_module"]]
assert len(links) == lay["n_mod"] - 1 and max(links) < 200, links
hv = lay["hv"]
assert hv["minus_xyz"][0] < 200 and hv["plus_xyz"][0] < 200, "both HV ends at the front bay"
n = pack.numbers(lay)
assert n["energy_kWh"] == 30.72 and n["nominal_V"] == 307.2
print("E5 96S1P: series order, short module joints, HV ends at the front: OK")
