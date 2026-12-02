#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

robot=ur5e
task=cup_plate
target="$robot/$task"
results="runs/$target"
recipe=configs/ppo_calibrated.json
selection="$results/rl_selection.json"

evaluate_models() {
    local seed=$1
    local run
    for run in ppo ppo_variant; do
        python -m physical_ai.evaluate --robot "$robot" --task "$task" --kind rl \
            --checkpoint "runs/$run/experts/$target/last.zip" \
            --episodes 50 --seed "$seed" --out "$results/${run}_eval_${seed}.json"
    done
}

case "${1:-}" in
    reference)
        python -m physical_ai.train_curriculum --recipe "$recipe" \
            --target "$target" --out runs/ppo
        ;;
    variant)
        python - "$recipe" "$target" <<'PY'
import json
import shutil
import sys
from pathlib import Path

from physical_ai.train_curriculum import dependency_order

recipe = json.loads(Path(sys.argv[1]).read_text())
stages = dependency_order(recipe, sys.argv[2])
final = stages[-1]
if final["id"] != "stage_027" or final["train"]["learning_rate"] != 2e-4:
    raise SystemExit("Reference recipe changed. Verify the comparison before training.")
final["train"]["learning_rate"] = 1e-4

reference = Path("runs/ppo")
variant = Path("runs/ppo_variant")
files = ("recipe_node.json", "last.zip", "last.json")
for stage in stages[:-1]:
    source = reference / stage["id"]
    if not all((source / name).is_file() for name in files):
        raise SystemExit(f"Finish reference stage {source} before training the variant.")
    destination = variant / stage["id"]
    destination.mkdir(parents=True, exist_ok=True)
    for name in files:
        if not (destination / name).exists():
            temporary = destination / f"{name}.tmp"
            shutil.copy2(source / name, temporary)
            temporary.replace(destination / name)

(variant / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
PY
        python -m physical_ai.train_curriculum --recipe runs/ppo_variant/recipe.json \
            --target "$target" --out runs/ppo_variant
        ;;
    evaluate)
        evaluate_models 50000
        python - "$results" "$selection" <<'PY'
import json
import sys
from pathlib import Path

results = Path(sys.argv[1])
runs = ("ppo", "ppo_variant")
measured = {
    run: json.loads((results / f"{run}_eval_50000.json").read_text())
    for run in runs
}
winner = max(runs, key=lambda run: measured[run]["success_rate"])
result = measured[winner]
if result["success_rate"] < 0.8:
    raise SystemExit("Neither expert reaches 80% on seed 50000. Diagnose before collecting.")
summary = {
    "run": winner,
    "checkpoint": result["checkpoint"],
    "checkpoint_sha256": result["checkpoint_sha256"],
    "selection_seed": 50000,
    "success_rates": {run: measured[run]["success_rate"] for run in runs},
    "episodes": result["n"],
}
Path(sys.argv[2]).write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
        evaluate_models 60000
        ;;
    train-data|val-data)
        checkpoint=$(python - "$selection" <<'PY'
import json
import sys
from pathlib import Path

from physical_ai.rl import sha256

result = json.loads(Path(sys.argv[1]).read_text())
checkpoint = result["checkpoint"]
if sha256(checkpoint) != result["checkpoint_sha256"]:
    raise SystemExit("Selected checkpoint changed. Evaluate it again before collecting.")
print(checkpoint)
PY
        )
        if [[ $1 == train-data ]]; then
            split=train
            episodes=100
            seed=1000
            attempts=500
        else
            split=val
            episodes=20
            seed=10000
            attempts=100
        fi
        destination="data/$target/$split"
        candidate="$destination"
        if [[ ! -e "$destination" ]]; then
            mkdir -p "data/$target"
            candidate=$(mktemp -d "data/$target/.$split.partial.XXXXXX")
            printf 'Collecting into %s\n' "$candidate"
            python -m physical_ai.data --robot "$robot" --task "$task" \
                --checkpoint "$checkpoint" --out "$candidate" \
                --episodes "$episodes" --seed "$seed" --max-attempts "$attempts"
        fi
        python - "$candidate" "$destination" "$checkpoint" "$episodes" "$seed" <<'PY'
import json
import sys
from pathlib import Path

from physical_ai.data import EpisodeDataset
from physical_ai.rl import sha256

candidate, destination = map(Path, sys.argv[1:3])
checkpoint_hash = sha256(sys.argv[3])
requested, seed = map(int, sys.argv[4:])
manifest = json.loads((candidate / "manifest.json").read_text())
dataset = EpisodeDataset(candidate)
attempts = manifest["attempts"]
success_seeds = [attempt["seed"] for attempt in attempts if attempt["success"]]
if (
    manifest["accepted"] != requested
    or manifest["requested"] != requested
    or len(dataset.metadata) != requested
    or [attempt["seed"] for attempt in attempts] != list(range(seed, seed + len(attempts)))
    or [episode["seed"] for episode in dataset.metadata] != success_seeds
    or any(
        episode["expert_sha256"] != checkpoint_hash
        or not episode["success"]
        or episode["parameters"]
        for episode in dataset.metadata
    )
):
    raise SystemExit(f"Dataset {candidate} does not match the selected expert and split.")
if candidate != destination:
    candidate.rename(destination)
print(f"Verified {destination}: {requested} episodes, {len(dataset)} frames in {len(attempts)} attempts")
PY
        ;;
    *)
        printf 'Usage: %s {reference|variant|evaluate|train-data|val-data}\n' "$0" >&2
        exit 2
        ;;
esac
