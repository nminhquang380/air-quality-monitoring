#!/usr/bin/env bash
# One entry point for everything in code/.
#
#   ./run_all.sh selftest        unit tests + all self-tests + a 1-minute end-to-end smoke run   (~2-3 min)
#   ./run_all.sh quick           whole pipeline at small scale (2-core laptop/sandbox)          (~10-15 min)
#   ./run_all.sh dev             mid-scale (1/5 of full) for fast iteration on the server         (~1 h)
#   ./run_all.sh full            paper-scale pipeline for the server (multi-core + GPU)          (hours)
#
# Options (environment variables):
#   VENV=1            create ./.venv and install requirements first (recommended on the server)
#   OUT=dir           output directory (default results/<mode>)
#   WORKERS=n         processes for scenario/dataset generation (default: all cores minus 2 in full mode)
#   SETS="a=b c=d"    extra config overrides, e.g. SETS="marl.episodes=500 chan.D_bits=1e6"
#   STAGES="bank dataset train marl evaluate"   run only some stages (full/quick)
#                     extra stage "report": re-score an existing attr.pt (AP vs physics prior) without training
#   ./run_all.sh summary [mode]   only rebuild results/<mode>/summary.md from existing outputs
#
# Everything is logged to $OUT/run_all.log; all results are collected in $OUT/summary.md (+ summary_all.csv),
# the per-policy evaluation table is $OUT/summary.csv. Small result files are git-tracked (see .gitignore).
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-selftest}"
if [[ "$MODE" == "summary" ]]; then
  OUT="${OUT:-results/${2:-full}}"
  python3 -m aqm.summary "$OUT"; exit 0
fi
OUT="${OUT:-results/$MODE}"
mkdir -p "$OUT"
LOG="$OUT/run_all.log"
exec > >(tee -a "$LOG") 2>&1

echo "== run_all.sh $MODE  ($(date)) =="
if [[ "${VENV:-0}" == "1" ]]; then
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
fi
python3 - <<'EOF'
import importlib.util, sys
missing = [m for m in ("numpy", "scipy", "pandas", "matplotlib", "cvxpy", "torch") if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"missing python packages: {missing}  ->  pip install -r requirements.txt  (or VENV=1 ./run_all.sh ...)")
import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| gpus", torch.cuda.device_count())
EOF

NCPU=$(python3 -c "import os; print(os.cpu_count())")
SETARGS=()
for s in ${SETS:-}; do SETARGS+=(--set "$s"); done

run_pipeline () {   # $1 = preset
  local preset="$1"; shift
  local workers="${WORKERS:-$(( NCPU > 4 ? NCPU - 2 : 1 ))}"
  local stages="${STAGES:-bank dataset train marl evaluate}"
  for st in $stages; do
    # numpy/BLAS threads per process: 1 while many processes generate data
    if [[ "$st" == "bank" || "$st" == "dataset" ]]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; else unset OMP_NUM_THREADS MKL_NUM_THREADS; fi
    python3 -m aqm.pipeline "$st" --preset "$preset" --set out_dir="$OUT" --set workers="$workers" "${SETARGS[@]}" "$@"
  done
  summarize
}

summarize () {   # collects every result file that exists into $OUT/summary.md (+ summary_all.csv)
  echo; echo "== summary ($OUT/summary.md) =="
  python3 -m aqm.summary "$OUT" || echo "(summary failed; partial results are still in $OUT)"
}

case "$MODE" in
  selftest)
    T0=$SECONDS
    echo "-- [1/7] unit tests"; python3 -m pytest -q tests
    echo "-- [2/7] low-cost sensor model fit (synthetic co-location data)"
    python3 experiments/fit_lowcost.py --synthetic --out "$OUT/lowcost_fit.json" | grep -E '"(sigma0|kappa|sigma_b_per_block|selected|raw_mean_bias_pct)"'
    echo "-- [3/7] rotor-wash averaging window (synthetic)"; python3 experiments/rotorwash_window.py --synthetic | tail -3
    echo "-- [4/7] tracer validation of the inversion operator (FV demo)"; python3 experiments/tracer_validation.py --demo
    echo "-- [5/7] CRB vs altitude demo"; python3 experiments/crb_demo.py --out "$OUT/crb"
    echo "-- [6/7] 3D vs 2D operator, 1 episode"; python3 experiments/p2_altitude_mismatch.py --episodes 1 --altitudes 30 90 --out "$OUT/p2_alt" | tail -12
    echo "-- [7/7] end-to-end pipeline smoke run (tiny sizes)"
    python3 -m aqm.pipeline all --preset quick --set out_dir="$OUT/smoke" --set n_train_scen=4 --set n_val_scen=2 \
      --set n_test_scen=2 --set traj_per_scen=2 --set model.epochs=2 --set marl.episodes=2 \
      --set marl.episodes_per_update=2 --set workers=1 | tail -9
    echo "== selftest passed in $(( SECONDS - T0 )) s; outputs in $OUT =="
    ;;
  quick) run_pipeline quick ;;
  full)  run_pipeline full ;;
  dev)   run_pipeline dev ;;
  *) echo "unknown mode $MODE (selftest | quick | dev | full | summary)"; exit 1 ;;
esac
