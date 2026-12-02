"""Replay the selected PPO lineage from the packaged training metadata."""

import argparse
from inspect import signature
import json
from pathlib import Path

from physical_ai.rl import train
from scripts.recovery_approach_reward import OpenApproachReward
from scripts.recovery_milestone_reward import PickupMilestoneReward
from scripts.recovery_reward import TransportReward


WRAPPERS = {cls.__name__: cls for cls in (TransportReward, OpenApproachReward, PickupMilestoneReward)}
SELECTION = Path("runs/ur5e/cup_plate/rl_selection.json")


def workspace_path(value):
    path = Path(value)
    return path.relative_to("/workspace") if path.is_absolute() else path


def lineage():
    selection = json.loads(SELECTION.read_text())
    source = workspace_path(selection["source_checkpoint"])
    while True:
        checkpoint = json.loads(source.with_suffix(".json").read_text())
        config = checkpoint["config"]
        yield source, config
        parent = config.get("resume") or config.get("transfer")
        if not parent:
            return
        source = workspace_path(parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/replay"))
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    accepted = set(signature(train).parameters)
    previous = None
    for original, config in reversed(list(lineage())):
        out = args.output / original.parent.relative_to("runs")
        options = {key: value for key, value in config.items() if key in accepted}
        if options.get("curriculum_bank"):
            options["curriculum_bank"] = str(workspace_path(options["curriculum_bank"]))
        options["resume"] = previous if options.get("resume") else None
        options["transfer"] = previous if options.get("transfer") else None
        wrapper = config.get("env_wrapper")
        options["env_wrapper"] = WRAPPERS[wrapper["name"]] if wrapper else None
        print(f"{original} -> {out / original.name} (phase {config['curriculum_phase']}, {config['total_steps']} requested steps)", flush=True)
        if not args.plan:
            train(out=out, **options)
        previous = out / original.name
    if not args.plan:
        print(f"Recovered PPO replay: {previous}", flush=True)


if __name__ == "__main__":
    main()
