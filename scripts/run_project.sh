#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
mkdir -p runs/project
mode=${1:-all}

phase() {
    local name=$1
    shift
    printf '\n[%s] %s\n' "$(date -u '+%FT%TZ')" "$name"
    "$@" 2>&1 | tee -a "runs/project/$name.log"
}

expert() {
    phase "rl_$1" bash scripts/run_expert_experiment.sh "$1"
}

selection_checkpoint() {
    python - <<'PY'
import json
from pathlib import Path

from physical_ai.rl import sha256

result = json.loads(Path("runs/ur5e/cup_plate/rl_selection.json").read_text())
checkpoint = result["checkpoint"]
if sha256(checkpoint) != result["checkpoint_sha256"]:
    raise SystemExit("Expert checkpoint differs from the qualified checkpoint")
print(checkpoint)
PY
}

case "$mode" in
    all|rl)
        if [[ $mode == all ]]; then
            phase setup bash scripts/check_environment.sh
            phase scene_preview python scripts/robustness.py preview
        fi
        expert reference
        expert variant
        expert evaluate
        if [[ $mode == rl ]]; then
            exit 0
        fi
        ;;
    qualified|post-train|data|bc|robustness) ;;
    *)
        printf 'Usage: %s [all|rl|qualified|post-train|data|bc|robustness]\n' "$0" >&2
        exit 2
        ;;
esac

PPO_CHECKPOINT=$(selection_checkpoint)
export PPO_CHECKPOINT

if [[ $mode == all || $mode == qualified || $mode == data ]]; then
    expert train-data
    expert val-data
fi

if [[ $mode == all || $mode == qualified || $mode == bc ]]; then
    phase bc_train bash scripts/run_bc_comparison.sh train
fi

if [[ $mode == all || $mode == qualified || $mode == post-train || $mode == bc ]]; then
    for step in evaluate final videos; do
        phase "bc_$step" bash scripts/run_bc_comparison.sh "$step"
    done
fi

if [[ $mode == all || $mode == qualified || $mode == post-train || $mode == robustness ]]; then
    for step in qualify collect train; do
        phase "robustness_$step" python scripts/robustness.py "$step" \
            --expert "$PPO_CHECKPOINT" --workers "${ROBUST_WORKERS:-1}"
    done
    phase robustness_selection python scripts/robustness.py compare --split selection \
        --workers "${ROBUST_WORKERS:-1}"
    phase robustness_heldout python scripts/robustness.py compare --split heldout \
        --workers "${ROBUST_WORKERS:-1}"
    phase robustness_videos python scripts/robustness.py videos --split heldout
fi

if [[ $mode == all || $mode == qualified || $mode == post-train ]]; then
    phase summary python scripts/summarize_project.py
fi
