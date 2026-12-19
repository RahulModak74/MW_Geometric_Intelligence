"""MW Multiphysics Solver server: model library, study runner (subprocess jobs with streamed logs), live manifold reader.

    uvicorn server.app:app --port 8795      (from the repo root)   then open http://localhost:8795
"""
from __future__ import annotations

import json, os, subprocess, sys, threading, time, uuid
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from mwmp import library  # noqa: E402

app = FastAPI(title="MW Multiphysics Solver")
JOBS: Dict[str, dict] = {}
LOCK = threading.Lock()


@app.get("/api/models")
def models():
    out = []
    for m in library.all_models():
        out.append({k: m.get(k) for k in ("id", "kind", "module", "title", "summary", "thumb", "headline", "file")}
                   | {"n_studies": len(m.get("studies", []))})
    return out


@app.get("/api/models/{mid}")
def model(mid: str):
    m = library.get(mid)
    if not m:
        raise HTTPException(404, "no such model")
    for r in m.get("results", []):
        if r["exists"] and r["type"] == "json":
            try:
                r["data"] = json.load(open(r["path"]))
            except Exception as e:
                r["data"] = {"error": str(e)}
        if r["exists"] and r["type"] == "text":
            r["data"] = open(r["path"], errors="replace").read()[-60000:]
    return m


@app.get("/api/file")
def file(path: str):
    # only files a model lists under Results; never anything else in those folders (some hold credentials)
    p = os.path.realpath(path)
    listed = {os.path.realpath(r["path"]) for m in library.all_models() for r in m.get("results", [])}
    if p not in listed or not os.path.isfile(p):
        raise HTTPException(403, "not a listed result file")
    return FileResponse(p)


def _pump(jid: str, proc: subprocess.Popen):
    job = JOBS[jid]
    for line in iter(proc.stdout.readline, ""):
        low = line.lower()
        if "warning" in low and ("cryptography" in low or "jax" in low or "tripledes" in low):
            continue
        if "algorithms.TripleDES" in line:
            continue
        with LOCK:
            job["log"].append(line.rstrip("\n"))
    proc.wait()
    with LOCK:
        job["status"] = "done" if proc.returncode == 0 else ("stopped" if job.get("stopping") else "failed")
        job["returncode"] = proc.returncode
        job["ended"] = time.time()


@app.post("/api/models/{mid}/studies/{sid}/run")
def run_study(mid: str, sid: str):
    m = library.get(mid)
    st = next((s for s in (m or {}).get("studies", []) if s["id"] == sid), None)
    if not st:
        raise HTTPException(404, "no such study")
    if not st["available"]:
        raise HTTPException(400, f"folder not found: {st['cwd']}")
    for j in JOBS.values():
        if j["status"] == "running" and j["model"] == mid and (j["study"] == sid or not (st.get("service") or j.get("service"))):
            raise HTTPException(409, "this study (or a non-server study of this model) is already running")
    env = os.environ.copy() | st.get("env", {}) | {"PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(st["cmd"], cwd=st["cwd"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"id": jid, "model": mid, "study": sid, "label": st["label"], "status": "running", "log": [
        f"$ (cd {st['cwd']} && {' '.join(st['cmd'])})"], "started": time.time(), "pid": proc.pid, "proc": proc,
                    "service": bool(st.get("service"))}
    threading.Thread(target=_pump, args=(jid, proc), daemon=True).start()
    return {"job": jid}


@app.get("/api/jobs")
def jobs():
    return [{k: v for k, v in j.items() if k not in ("log", "proc")} for j in JOBS.values()]


@app.get("/api/jobs/{jid}")
def job(jid: str, since: int = 0):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "no such job")
    with LOCK:
        return {k: v for k, v in j.items() if k not in ("log", "proc")} | {"log": j["log"][since:], "n": len(j["log"])}


@app.post("/api/jobs/{jid}/stop")
def stop(jid: str):
    j = JOBS.get(jid)
    if j and j["status"] == "running":
        j["stopping"] = True
        j["proc"].terminate()
    return {"ok": True}


@app.get("/api/probe")
def probe(url: str):
    """Is a model's embedded app up? Only URLs a model declares under 'apps' may be probed."""
    import urllib.request
    allowed = {x["url"] for m in library.MODELS for x in m.get("apps", [])}
    if url not in allowed:
        raise HTTPException(403, "not a declared app url")
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:
            return {"up": r.status < 500}
    except Exception:
        return {"up": False}


class Dials(BaseModel):
    C_rate: float
    T_amb: float
    h: float


@app.post("/api/battery_et/query")
def bq(d: Dials):
    from mwmp.physics import battery_et
    try:
        return battery_et.query(d.C_rate, d.T_amb, d.h)
    except RuntimeError as e:
        raise HTTPException(400, str(e))


@app.post("/api/battery_et/verify")
def bv(d: Dials):
    from mwmp.physics import battery_et
    return battery_et.verify(d.C_rate, d.T_amb, d.h)


# ── user models: import, physics, priors ────────────────────────────────────
from mwmp import user_models as U  # noqa: E402


def _u(fn, *a, **k):
    try:
        return fn(*a, **k)
    except (ValueError, KeyError, StopIteration) as e:
        raise HTTPException(400, str(e) or "bad request")
    except Exception as e:  # equation errors and the like
        raise HTTPException(400, f"{type(e).__name__}: {e}")


class NewModel(BaseModel):
    title: str
    csv: str
    dials: list
    outputs: list


@app.post("/api/user/create")
def u_create(b: NewModel):
    if len(b.csv) > 30_000_000:
        raise HTTPException(413, "file too large (30 MB max)")
    return _u(U.create, b.title, b.csv, b.dials, b.outputs)


@app.post("/api/user/{mid}/interface")
def u_iface(mid: str, b: dict):
    return _u(U.add_interface, mid, b.get("label", ""), b.get("features", []), b.get("source", ""))


@app.post("/api/user/{mid}/interface/{key}/delete")
def u_iface_del(mid: str, key: str):
    return _u(U.delete_interface, mid, key)


@app.post("/api/user/{mid}/check")
def u_check(mid: str, b: dict):
    return _u(U.check_equation, mid, b.get("equation", ""))


@app.post("/api/user/{mid}/prior")
def u_prior(mid: str, b: dict):
    return _u(U.add_prior, mid, b.get("target", ""), b.get("label", ""), b.get("equation", ""), b.get("tolerance"), b.get("why", ""))


@app.post("/api/user/{mid}/prior/edit")
def u_prior_edit(mid: str, b: dict):
    return _u(U.edit_prior, mid, b.get("target", ""), b.get("key", ""), b.get("enabled"), bool(b.get("delete")))


@app.post("/api/user/{mid}/manifold")
def u_manifold(mid: str, b: dict):
    return _u(U.set_manifold, mid, int(b.get("latent_dim", 3)), int(b.get("epochs", 150)), int(b.get("hidden", 64)))


@app.post("/api/user/{mid}/delete")
def u_delete(mid: str):
    return _u(U.delete, mid) or {"ok": True}


@app.get("/api/samples/{name}")
def sample(name: str):
    p = os.path.join(ROOT, "samples", os.path.basename(name))
    if not p.endswith(".csv") or not os.path.isfile(p):
        raise HTTPException(404, "no such sample")
    return FileResponse(p, media_type="text/csv")


@app.get("/api/samples")
def samples():
    d = os.path.join(ROOT, "samples")
    return sorted(f for f in os.listdir(d) if f.endswith(".csv")) if os.path.isdir(d) else []


# ── read, sweep, export, compile (any trained model) ────────────────────────
@app.post("/api/read/{mid}")
def read_any(mid: str, b: dict):
    import numpy as np
    from mwmp.readers import get_reader
    r = get_reader(mid)
    if r is None:
        raise HTTPException(400, "no trained manifold yet: run the build study")
    D = np.array([[float(b.get("dials", {}).get(d, sum(r.bounds[d]) / 2)) for d in r.dials]])
    o = r.read(D, refine=bool(b.get("refine", True)))
    return {"dials": dict(zip(r.dials, D[0].tolist())), "outputs": {k: float(v[0]) for k, v in o["scalars"].items()},
            "mw_distance": float(o["mw_distance"][0]), "threshold": r.threshold, "alert_level": str(o["alert_level"][0]),
            "failed_prior": o["failed_prior"][0], "residuals": {k: float(v[0]) for k, v in o["residuals"].items()},
            "ms": 1e3 * o["seconds"], "bounds": r.bounds}


@app.post("/api/sweep/{mid}")
def sweep_any(mid: str, b: dict):
    from mwmp import sweep
    try:
        return sweep.run(mid, b.get("params", []), b.get("fixed", {}), bool(b.get("refine", True)), int(b.get("verify", 0)))
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/models/{mid}/export.csv")
def export_csv(mid: str):
    from mwmp import sweep
    p = sweep.latest(mid) if library.get(mid) else None
    if not p:
        raise HTTPException(404, "no sweep yet: run a Parameter Sweep")
    return FileResponse(p, media_type="text/csv", filename=f"{mid}_export.csv")


@app.get("/api/models/{mid}/curves.csv")
def curves_csv(mid: str):
    from mwmp import sweep
    p = sweep.latest(mid, "curves") if library.get(mid) else None
    if not p:
        raise HTTPException(404, "no curves for this model")
    return FileResponse(p, media_type="text/csv", filename=f"{mid}_curves.csv")


@app.post("/api/compile/{mid}")
def compile_any(mid: str):
    from mwmp import compiler
    try:
        c = compiler.compile_model(mid)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    return {k: v for k, v in c.items() if k != "path"} | {"download": f"/api/compiled/{c['file']}"}


@app.get("/api/compiled/{name}")
def compiled(name: str):
    from mwmp import compiler
    p = os.path.join(compiler.OUT, os.path.basename(name))
    if not name.endswith(".mwapp.zip") or not os.path.isfile(p):
        raise HTTPException(404, "no such bundle")
    return FileResponse(p, media_type="application/zip", filename=name)


@app.get("/api/compare")
def compare():
    return json.load(open(os.path.join(ROOT, "docs", "comparison.json")))


DIST = os.path.join(ROOT, "web", "dist")
if os.path.isdir(DIST):
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
