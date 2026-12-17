#!/usr/bin/env bash
# Automated improve-run-score loop for the attribution model (PROTECTED file).
#
#   cd code && tmux new -s agent 'bash agent/loop.sh 12 20 [first_iteration]'   # at most 12 iterations or 20 hours
#
# Each iteration: a headless Claude Code session (claude -p) reads agent/PROGRAM.md + history, makes one change
# and smoke-tests it; this script then runs the requested stages at dev scale, scores with agent/score.py,
# appends the score to agent/experiments.md and commits on branch agent-loop (pushes only with PUSH=1). Stops when the gate passes.
# Extra flags for claude (e.g. a model) via CLAUDE_ARGS="--model claude-opus-5-5".
set -uo pipefail
cd "$(dirname "$0")/.."
MAX_IT="${1:-12}"
MAX_H="${2:-20}"
START="${3:-1}"          # first iteration number (so logs/experiments.md numbering continues)
OUT=results/dev
BR=agent-loop
T_END=$(( $(date +%s) + MAX_H * 3600 ))
export BASH_DEFAULT_TIMEOUT_MS=900000 BASH_MAX_TIMEOUT_MS=1800000   # smoke test runs longer than the 2-min default
mkdir -p agent/logs "$OUT"
touch agent/experiments.md
command -v claude >/dev/null || { echo "claude CLI not found"; exit 1; }
python3 -c "import cvxpy, torch, scipy, pandas; assert torch.cuda.is_available() or True" 2>/dev/null || {
  echo "python3 ($(command -v python3)) lacks cvxpy/torch/scipy/pandas. Activate the project env first:"
  echo "  tmux new -s agent 'source ~/anaconda3/etc/profile.d/conda.sh && conda activate aqm && bash agent/loop.sh 8 12 18'"
  exit 1; }

if [[ "$(git rev-parse --abbrev-ref HEAD)" != "$BR" ]]; then
  git checkout -B "$BR"
fi
PROTECTED=(agent/score.py agent/PROGRAM.md agent/loop.sh agent/smoke.sh)
SNAP="$(mktemp -d)"
for f in "${PROTECTED[@]}"; do cp "$f" "$SNAP/$(basename "$f")"; done

push () {   # opt-in: PUSH=1 bash agent/loop.sh ...  (default: commit locally only; push by hand)
  [[ "${PUSH:-0}" == "1" ]] || return 0
  git push -q -u origin "$BR" 2>&1 | tail -2 || echo "(push failed; results are committed locally)"
}

commit () {   # $1 = message
  git add -A aqm agent experiments tests "$OUT" run_all.sh README.md requirements.txt
  git commit -qm "$1" || true
  push
}

run_stages () {   # $1 = stage list; returns non-zero on failure
  STAGES="$1" OUT="$OUT" ./run_all.sh dev > "agent/logs/run_$2.txt" 2>&1
}

score_and_log () {   # $1 = iteration label
  if python3 agent/score.py "$OUT" > "agent/logs/score_$1.txt" 2>&1; then
    python3 - "$OUT/score.json" >> agent/experiments.md <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
keys = ("ap_all", "ap_prior_all", "ratio_vs_prior", "ap_obs", "ap_prior_obs", "frac_observable", "f1_all", "gate_passed")
print("Result: " + ", ".join(f"{k} {s[k]:.3f}" if isinstance(s.get(k), float) else f"{k} {s.get(k)}" for k in keys) + "\n")
EOF
  else
    { echo "Result: SCORING FAILED"; echo '```'; tail -20 "agent/logs/score_$1.txt"; echo '```'; echo; } >> agent/experiments.md
  fi
}

# ---- iteration 0: baseline at dev scale (once)
if [[ ! -f "$OUT/score.json" ]]; then
  echo "$(date '+%F %T') baseline: bank dataset train diagnose at dev scale"
  echo "## Iteration 0: baseline at dev scale (code as of $(git rev-parse --short HEAD))" >> agent/experiments.md
  if run_stages "bank dataset train diagnose" 0; then score_and_log 0
  else { echo "Result: PIPELINE FAILED"; echo '```'; tail -30 agent/logs/run_0.txt; echo '```'; echo; } >> agent/experiments.md; fi
  commit "agent-loop: iteration 0 (dev baseline)"
fi

for (( it=START; it<START+MAX_IT; it++ )); do
  if (( $(date +%s) > T_END )); then echo "time budget reached"; break; fi
  if python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/score.json')).get('gate_passed') else 1)" 2>/dev/null; then
    echo "gate passed; stopping"; break
  fi
  echo "$(date '+%F %T') iteration $it: agent session"
  rm -f agent/next_stages.txt
  PROMPT="$(cat agent/PROGRAM.md)

This is iteration $it (this run: at most $MAX_IT iterations). Begin."
  # shellcheck disable=SC2086
  timeout 2h claude -p "$PROMPT" --max-turns 120 --permission-mode acceptEdits \
    --allowedTools "Read,Edit,Write,Glob,Grep,Bash(python3:*),Bash(bash agent/smoke.sh),Bash(git diff:*),Bash(git log:*),Bash(git status:*),Bash(git show:*),Bash(ls:*),Bash(cat:*),Bash(head:*),Bash(tail:*),Bash(grep:*),Bash(wc:*),Bash(nvidia-smi:*)" \
    ${CLAUDE_ARGS:-} > "agent/logs/session_$it.txt" 2>&1
  # restore protected files whatever the session did
  for f in "${PROTECTED[@]}"; do
    if ! cmp -s "$f" "$SNAP/$(basename "$f")"; then
      echo "NOTE: session $it modified $f; restored." >> agent/experiments.md
      cp "$SNAP/$(basename "$f")" "$f"
    fi
  done
  STAGES_NEXT="$(head -1 agent/next_stages.txt 2>/dev/null | tr -cd 'a-z ')"   # "NONE" -> empty -> stop
  if [[ -z "${STAGES_NEXT// /}" ]]; then
    echo "agent requested stop (or wrote no stages)"; commit "agent-loop: iteration $it (stop)"; break
  fi
  if ! bash agent/smoke.sh > "agent/logs/smoke_$it.txt" 2>&1; then
    { echo "Result: SMOKE TEST FAILED (stages not run)"; echo '```'; tail -20 "agent/logs/smoke_$it.txt"; echo '```'; echo; } >> agent/experiments.md
    commit "agent-loop: iteration $it (smoke failed)"; continue
  fi
  echo "$(date '+%F %T') iteration $it: running stages: $STAGES_NEXT"
  if run_stages "$STAGES_NEXT" "$it"; then score_and_log "$it"
  else { echo "Result: PIPELINE FAILED"; echo '```'; tail -30 "agent/logs/run_$it.txt"; echo '```'; echo; } >> agent/experiments.md; fi
  commit "agent-loop: iteration $it"
done
echo "$(date '+%F %T') loop finished; best so far:"; cat agent/best.json 2>/dev/null
