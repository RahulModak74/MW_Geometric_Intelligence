"""CAD validity gate over a design box: every corner plus random interior designs must build as a valid solid.
A design the CAD kernel cannot build is not offered by the manifold. Run: python3 -m mwcad.gate box.json [n_random]
box.json = {"R": [lo, hi], "lam_d": [lo, hi], ...} (geometry parameters only)."""
import itertools
import json
import sys
import time

import numpy as np

from . import cad


def run(box, n_random=24, seed=0):
    keys = list(box)
    designs = [dict(zip(keys, c)) for c in itertools.product(*[box[k] for k in keys])]
    rng = np.random.default_rng(seed)
    designs += [{k: float(rng.uniform(*box[k])) for k in keys} for _ in range(n_random)]
    t, fails = time.time(), []
    for d in designs:
        r = cad.check(d)
        if not r["ok"]:
            fails.append({"design": d, "why": r["why"]})
    return {"box": box, "n": len(designs), "n_corners": 2 ** len(keys), "failed": len(fails), "fails": fails[:10],
            "seconds": round(time.time() - t, 1), "pass": not fails}


if __name__ == "__main__":
    print(json.dumps(run(json.load(open(sys.argv[1])), int(sys.argv[2]) if len(sys.argv) > 2 else 24), indent=1))
