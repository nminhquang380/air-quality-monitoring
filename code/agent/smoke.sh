#!/usr/bin/env bash
# Fast correctness check for agent sessions (~2 min): unit tests + tiny end-to-end attribution run + scorer.
set -euo pipefail
cd "$(dirname "$0")/.."
O="${TMPDIR:-/tmp}/aqm_smoke"
rm -rf "$O"
python3 -m pytest -q tests
python3 -m aqm.pipeline all --preset quick --set out_dir="$O" --set n_train_scen=6 --set n_val_scen=2 \
  --set n_test_scen=1 --set traj_per_scen=2 --set model.epochs=2 --set marl.episodes=1 \
  --set marl.episodes_per_update=1 --set workers=4 > "$O.log" 2>&1 || { tail -40 "$O.log"; exit 1; }
python3 -m aqm.pipeline diagnose --preset quick --set out_dir="$O" --set workers=4 >> "$O.log" 2>&1 || { tail -40 "$O.log"; exit 1; }
cp agent/best.json "$O.best" 2>/dev/null || true
python3 agent/score.py "$O" > /dev/null
if [[ -f "$O.best" ]]; then cp "$O.best" agent/best.json; else rm -f agent/best.json; fi   # smoke must not touch best.json
echo "smoke OK"
