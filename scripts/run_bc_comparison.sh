#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin="${PHYSICAL_AI_PYTHON:-python}"
train_dir="${BC_TRAIN_DIR:-data/ur5e/cup_plate/train}"
val_dir="${BC_VAL_DIR:-data/ur5e/cup_plate/val}"
run_root="${BC_RUN_ROOT:-runs/ur5e/cup_plate}"
expert="${PPO_CHECKPOINT:-runs/ppo/experts/ur5e/cup_plate/last.zip}"
device="${BC_DEVICE:-cpu}"
epochs="${BC_EPOCHS:-30}"
episodes="${BC_ROLLOUTS:-50}"
parallel="${BC_PARALLEL:-0}"
jobs=()

enqueue() {
    if [[ $parallel == 1 ]]; then
        "$@" &
        jobs+=("$!")
    else
        "$@"
    fi
}

wait_for_jobs() {
    [[ $parallel == 1 ]] || return 0
    local job status=0
    for job in "${jobs[@]}"; do
        wait "$job" || status=1
    done
    return "$status"
}

train_model() {
    local name="$1"
    shift
    "$python_bin" -m physical_ai.bc \
        --train-dir "$train_dir" --val-dir "$val_dir" \
        --out "$run_root/$name" --epochs "$epochs" --seed 0 --device "$device" "$@"
}

matches_evaluation() {
    "$python_bin" - "$1" "$2" "$3" "$episodes" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

result, checkpoint = map(Path, sys.argv[1:3])
seed, count = map(int, sys.argv[3:])
try:
    data = json.loads(result.read_text())
    with checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    backend = 'native_macos_glfw' if data['kind'] == 'bc' and os.environ.get('PHYSICAL_AI_RENDER_PORT') else None
    valid = (
        result.with_suffix('.csv').is_file()
        and data['checkpoint_sha256'] == digest
        and (data['robot'], data['task'], data['parameters'], data['max_steps']) == ('ur5e', 'cup_plate', {}, 1000)
        and data['runtime_provenance'].get('render_backend') == backend
        and data['n'] == count
        and [row['seed'] for row in data['episodes']] == list(range(seed, seed + count))
    )
except (OSError, ValueError, KeyError):
    valid = False
raise SystemExit(0 if valid else 1)
PY
}

evaluate_models() {
    local label="$1" seed="$2"
    local name destination checkpoint
    mkdir -p "$run_root/eval/$label"
    if command -v flock >/dev/null; then
        exec 9>"$run_root/eval/$label/.evaluation.lock"
        flock 9
    fi
    for name in baseline proprio proprio_25; do
        checkpoint="$run_root/$name/best.ts"
        destination="$run_root/eval/$label/$name.json"
        if matches_evaluation "$destination" "$checkpoint" "$seed"; then
            printf 'Reusing verified evaluation %s\n' "$destination"
            continue
        fi
        enqueue "$python_bin" -m physical_ai.evaluate --robot ur5e --task cup_plate --kind bc \
            --checkpoint "$checkpoint" --episodes "$episodes" --seed "$seed" --out "$destination"
    done
    destination="$run_root/eval/$label/rl.json"
    if matches_evaluation "$destination" "$expert" "$seed"; then
        printf 'Reusing verified evaluation %s\n' "$destination"
    else
        enqueue "$python_bin" -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl \
            --checkpoint "$expert" --episodes "$episodes" --seed "$seed" --out "$destination"
    fi
    wait_for_jobs
}

record_failures() {
    local name seeds seed
    for name in baseline proprio proprio_25; do
        seeds=$("$python_bin" -c '
import json
from pathlib import Path
import sys

episodes = json.loads(Path(sys.argv[1]).read_text())["episodes"]
failures = [episode for episode in episodes if not episode["success"]]
print(*(episode["seed"] for episode in failures[:2]))
' "$run_root/eval/final/$name.json")
        for seed in $seeds; do
            "$python_bin" -m physical_ai.evaluate --robot ur5e --task cup_plate --kind bc \
                --checkpoint "$run_root/$name/best.ts" --episodes 1 --seed "$seed" \
                --out "$run_root/eval/videos/$name/$seed.json" \
                --video-dir "$run_root/eval/videos/$name"
        done
    done
}

case "${1:-train}" in
    train)
        enqueue train_model baseline
        enqueue train_model proprio --use-proprio
        enqueue train_model proprio_25 --use-proprio --train-fraction 0.25
        wait_for_jobs
        ;;
    evaluate) evaluate_models selection 50000 ;;
    final) evaluate_models final 60000 ;;
    videos) record_failures ;;
    *)
        echo "Usage: bash scripts/run_bc_comparison.sh [train|evaluate|final|videos]" >&2
        exit 2
        ;;
esac
