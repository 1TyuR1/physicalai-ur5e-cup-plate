"""Promote a recovered PPO after the official 50-episode qualification."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


RUN = Path("runs/ur5e/cup_plate")
EXPERT = RUN / "expert/last.zip"


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()

    result = read_json(args.evaluation)
    successes = sum(row["success"] for row in result["episodes"])
    if (
        (result["robot"], result["task"], result["kind"]) != ("ur5e", "cup_plate", "rl")
        or result["parameters"] or result["max_steps"] != 1000
        or [row["seed"] for row in result["episodes"]] != list(range(50000, 50050))
        or result["n"] != 50 or result["successes"] != successes
        or result["success_rate"] != successes / 50 or successes < 40
    ):
        raise SystemExit(f"Expert qualification failed: {successes}/50, required 40/50")

    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = read_json(args.checkpoint.with_suffix(".json"))
    if metadata["algorithm"] != "PPO" or result["checkpoint_sha256"] != digest or metadata["sha256"] != digest:
        raise SystemExit("The trained PPO checkpoint does not match its evaluation")

    rates = {
        name: read_json(RUN / f"{name}_eval_50000.json")["success_rate"]
        for name in ("ppo", "ppo_variant")
    }
    rates["ppo_recovered"] = result["success_rate"]
    selection = {
        "run": "ppo_recovered", "checkpoint": EXPERT.as_posix(), "checkpoint_sha256": digest,
        "source_checkpoint": args.checkpoint.as_posix(), "qualification": args.evaluation.as_posix(),
        "selection_seed": 50000, "success_rates": rates, "episodes": 50,
    }
    if EXPERT.parent.exists():
        with EXPERT.open("rb") as stream:
            previous_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if previous_digest != digest or read_json(EXPERT.with_suffix(".json")) != metadata:
            raise SystemExit(f"A different checkpoint already exists in {EXPERT.parent}")
    else:
        with TemporaryDirectory(prefix=".expert-", dir=RUN) as temp:
            staged = Path(temp) / "expert"
            staged.mkdir()
            shutil.copy2(args.checkpoint, staged / EXPERT.name)
            shutil.copy2(args.checkpoint.with_suffix(".json"), staged / EXPERT.with_suffix(".json").name)
            staged.rename(EXPERT.parent)
    output = RUN / "rl_selection.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(selection, indent=2) + "\n")
    temporary.replace(output)
    print(f"Promoted {EXPERT}: {successes}/50 on ordinary resets")


if __name__ == "__main__":
    main()
