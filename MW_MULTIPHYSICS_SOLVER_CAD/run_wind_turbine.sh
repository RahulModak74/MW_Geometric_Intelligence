#!/usr/bin/env bash
# Wind-turbine rotor, end to end, MW* Regime 2 on a laptop CPU (no GPU, no mesh):
#   1. known-truth tests   CCBlade vs NREL's 5 MW reference, CAD gate over the design box
#   2. data                N CCBlade solves on the SAME blades the CAD builds -> CSV -> solver model with Betz prior
#   3. train               MW* manifold (with and without priors, held-out test)
#   4. MW* search          2,000 designs read off the manifold, top 5 checked on CCBlade, winner sized to rated power
#   5. CAD                 winner STEP + A3 drawing; reference rotor STEP + drawing; 3-D viewers
#   6. show                opens the winner's 3-D viewer and the solver UI (http://localhost:8795)
#
# Usage: ./run_wind_turbine.sh [--no-show] [--rows N] [--designs N] [--cd 1.5] [--ct-cap 0.80]
set -euo pipefail
cd "$(dirname "$0")"
ROWS=400; DESIGNS=2000; CD=1.5; CTCAP=0.80; SHOW=1; PORT=${MW_PORT:-8795}
while [ $# -gt 0 ]; do case "$1" in
  --no-show) SHOW=0 ;; --rows) ROWS=$2; shift ;; --designs) DESIGNS=$2; shift ;;
  --cd) CD=$2; shift ;; --ct-cap) CTCAP=$2; shift ;; *) echo "unknown option $1"; exit 2 ;; esac; shift; done
PY=${MW_PYTHON:-python3}
export MW_DEVICE=cpu PYTHONWARNINGS=ignore
OUT=runs/cad/wind_turbine; mkdir -p "$OUT"; LOG=$OUT/run.log; : > "$LOG"
quiet() { grep -v -E "jax|TripleDES|cipher|paramiko|Warning|warn\(" || true; }
step() { echo; echo "== $1"; echo "== $1" >> "$LOG"; }
T0=$(date +%s)

step "0. check tools"
$PY - <<'EOF' 2>&1 | quiet
import importlib, sys
miss = [m for m in ("torch", "pyro", "build123d", "ezdxf", "pandas", "ccblade") if importlib.util.find_spec(m) is None]
try:
    import mwmp, mw_framework  # noqa  (mw_framework: in this folder, or MW_FRAMEWORK_ROOT / ~/MW_Framework)
except Exception:
    miss.append("mw_framework")
if miss:
    print("missing:", ", ".join(miss)); print("see README: CCBlade builds from github.com/WISDEM/CCBlade"); sys.exit(1)
print("python tools OK (torch, pyro, build123d, ezdxf, pandas, ccblade, mw_framework)")
EOF

step "1. known-truth tests (CCBlade vs NREL 5 MW reference, CAD gate)"
$PY tests/test_case_wind_turbine.py 2>&1 | quiet | tee -a "$LOG"

step "2. data: $ROWS CCBlade solves -> solver model 'Wind rotor (CCBlade data)'"
$PY -m mwcad.studies turbine-data "$ROWS" 2>&1 | quiet | tee -a "$LOG"

step "3. train the MW* manifold (with / without priors, held-out test)"
$PY -m mwmp.user_models build u_wind_rotor_ccblade_data 2>&1 | quiet | tee -a "$LOG"

step "4-5. MW* search $DESIGNS designs -> top 5 on CCBlade -> winner CAD, drawing, 3-D viewer"
$PY -m mwcad.wind_pipeline --designs "$DESIGNS" --cd "$CD" --ct-cap "$CTCAP" 2>&1 | quiet | tee -a "$LOG"

step "5b. reference rotor (NREL-like): CAD, drawing, CAD gate, 3-D viewer"
$PY -m mwcad.studies turbine-cad 2>&1 | quiet | tee -a "$LOG"
$PY -m mwcad.studies turbine-viewer 2>&1 | quiet | tee -a "$LOG"

echo; echo "Done in $(( $(date +%s) - T0 )) s. Outputs in $OUT/:"
echo "  winner_viewer.html  (3-D, MW* winner)   winner_rotor.step  winner_blade_GA.pdf  search.json"
echo "  turbine_viewer.html (reference rotor)   rotor.step         blade_GA.pdf         ccblade_data.csv   run.log"

if [ "$SHOW" = 1 ]; then
  step "6. show"
  if ! curl -s -o /dev/null "http://localhost:$PORT/api/models"; then
    if [ -d web/dist ]; then
      nohup $PY -m uvicorn server.app:app --port "$PORT" > runs/server.log 2>&1 &
      echo "solver UI starting on http://localhost:$PORT (stop: fuser -k $PORT/tcp)"; sleep 4
    else
      echo "UI not built (cd web && npm install && npx vite build); opening the viewer page only"
    fi
  fi
  OPEN=$(command -v xdg-open || command -v open || true)
  if [ -n "$OPEN" ] && { [ -n "${DISPLAY:-}" ] || [ "$(uname)" = Darwin ]; }; then
    "$OPEN" "$OUT/winner_viewer.html" >/dev/null 2>&1 || true
    curl -s -o /dev/null "http://localhost:$PORT/api/models" && "$OPEN" "http://localhost:$PORT" >/dev/null 2>&1 || true
    echo "opened the winner's 3-D viewer and the solver UI (card: Wind-turbine rotor: CAD + CCBlade + MW*)"
  else
    echo "open $OUT/winner_viewer.html in a browser; solver UI: http://localhost:$PORT"
  fi
fi
