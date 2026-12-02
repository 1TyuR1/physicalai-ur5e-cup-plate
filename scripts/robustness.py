"""Reproduce the UR5e/cup_plate scene-shift experiments."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
PAIR = ("--robot", "ur5e", "--task", "cup_plate")
SCENES = ROOT / "configs/robustness_ur5e_cup_plate.json"
SEEDS = {"selection": 50000, "heldout": 60000}
EVAL_EPISODES = 50
MIN_EXPERT_SR = 0.8


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(value, indent=2) + "\n"
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(contents)
        temporary = Path(stream.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run(module, *args):
    command = [sys.executable, "-m", f"physical_ai.{module}", *map(str, args)]
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def evaluate(checkpoint, kind, parameters, seed, out, episodes=EVAL_EPISODES, video=None):
    extra = ["--video-dir", video] if video else []
    run(
        "evaluate", *PAIR, "--checkpoint", checkpoint, "--kind", kind,
        "--parameters", parameters, "--episodes", episodes, "--seed", seed,
        "--out", out, *extra,
    )
    return read_json(out)


def scene_files(args, scenes):
    stage = f"{args.stage}_{args.split}" if args.stage in {"compare", "videos"} else args.stage
    for name, parameters in scenes.items():
        path = args.out / "render_parameters" / stage / f"{name}.json"
        write_json(path, parameters)
        yield name, path


def preview(args, groups):
    scenes = {"base": {}, **groups["train"], **groups["selection"], **groups["heldout"]}
    for name, path in scene_files(args, scenes):
        snapshot = args.out / "previews" / f"{name}.png"
        run("scene_tools", *PAIR, "--parameters", path, "--snapshot", snapshot)


def qualify(args, groups):
    scenes = {**groups["train"], **groups["selection"]}

    def check(item):
        name, path = item
        result = args.out / "qualification" / f"{name}.json"
        evaluate(args.expert, "rl", path, SEEDS["selection"], result)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(check, scene_files(args, scenes)))
    check_qualification(args, scenes)


def check_qualification(args, scenes):
    with args.expert.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    required_seeds = list(range(SEEDS["selection"], SEEDS["selection"] + EVAL_EPISODES))
    rejected = []
    for name, parameters in scenes.items():
        path = args.out / "qualification" / f"{name}.json"
        result = read_json(path) if path.is_file() else {}
        if (
            result.get("checkpoint_sha256") != digest
            or result.get("parameters") != parameters
            or result.get("max_steps") != 1000
            or [row["seed"] for row in result.get("episodes", [])] != required_seeds
            or result.get("success_rate", 0) < MIN_EXPERT_SR
        ):
            rejected.append(name)
    if rejected:
        raise SystemExit(
            "Qualification required (same expert, 50 episodes, SR ≥ 80%) for "
            + ", ".join(rejected)
        )
    return digest


def existing_collection(directory, episodes, seed, scenes, digest):
    if not directory.is_dir() or not any(directory.iterdir()):
        return False
    manifest_path = directory / "manifest.json"
    provenance_path = directory / "meta" / "provenance.jsonl"
    if all(path.is_file() for path in (manifest_path, provenance_path, directory / "meta/info.json")):
        manifest = read_json(manifest_path)
        provenance = [json.loads(line) for line in provenance_path.read_text().splitlines()]
        if (
            manifest["requested"] == manifest["accepted"] == len(provenance) == episodes
            and all(
                row["expert_sha256"] == digest
                and row["success"]
                and seed <= row["seed"] < seed + episodes * 5
                and row["parameters"] == scenes[(row["seed"] - seed) % len(scenes)]
                for row in provenance
            )
        ):
            return True
    raise SystemExit(
        f"Existing dataset is partial or incompatible: {directory}. "
        "Use a fresh --data directory."
    )


def collect(args, groups):
    args.data.mkdir(parents=True, exist_ok=True)
    with (args.data / ".augmentation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        collect_locked(args, groups)


def collect_locked(args, groups):
    digest = check_qualification(args, {**groups["train"], **groups["selection"]})
    for group, split, seed, episodes in (
        ("train", "train", 20000, args.train_episodes),
        ("selection", "val", 30000, args.val_episodes),
    ):
        destination = args.data / f"augmented_{split}"
        scenes = list(groups[group].values())
        if existing_collection(destination, episodes, seed, scenes, digest):
            print(f"Using completed dataset: {destination}")
            continue
        bank = args.out / "render_parameters" / "collect" / f"{split}_bank.json"
        write_json(bank, scenes)
        run(
            "data", *PAIR, "--checkpoint", args.expert, "--scene-bank", bank,
            "--out", destination, "--seed", seed,
            "--episodes", episodes, "--max-attempts", episodes * 5,
        )


def train(args, _groups):
    args.robust.parent.parent.mkdir(parents=True, exist_ok=True)
    with (args.robust.parent.parent / ".robust-training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train_locked(args)


def train_locked(args):
    if args.robust.name != "best.ts":
        raise SystemExit("The BC trainer exports its selected policy as best.ts")
    reference = read_json(args.proprio.parent / "config.json")
    train_dir = args.data / "augmented_train"
    if read_json(train_dir / "manifest.json")["accepted"] != reference["train_episodes"]:
        raise SystemExit("Augmented and reference BC must use the same number of demonstrations")
    history = args.robust.parent / "history.json"
    if history.is_file() and len(read_json(history)) == reference["epochs"]:
        config = read_json(args.robust.parent / "config.json")
        fields = ("train_episodes", "image_augmentation", "epochs", "batch_size", "lr", "seed", "device")
        same_settings = config["use_proprio"] and all(config[key] == reference[key] for key in fields)
        for split in ("train", "val"):
            provenance = args.data / f"augmented_{split}/meta/provenance.jsonl"
            rows = [json.loads(line) for line in provenance.read_text().splitlines()]
            keys = [{key: row[key] for key in ("robot", "task", "seed", "parameters")} for row in rows]
            same_settings &= config[f"{split}_episode_keys"] == keys
        with args.robust.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if not same_settings or digest != read_json(args.robust.with_suffix(".json"))["sha256"]:
            raise SystemExit("Existing robust model does not match the comparison settings and data")
        print(f"Using verified completed training: {args.robust}", flush=True)
        return
    augmentation = ["--image-augmentation"] if reference["image_augmentation"] else []
    run(
        "bc", "--train-dir", train_dir, "--val-dir", args.data / "augmented_val",
        "--out", args.robust.parent, "--use-proprio", "--epochs", reference["epochs"],
        "--batch-size", reference["batch_size"], "--lr", reference["lr"],
        "--seed", reference["seed"], "--device", reference["device"], *augmentation,
    )


def compare(args, groups):
    output = args.out / args.split
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".compare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        compare_locked(args, groups, output)


def completed_evaluation(path, scene, seed, digest):
    try:
        result = read_json(path)
        backend = "native_macos_glfw" if os.environ.get("PHYSICAL_AI_RENDER_PORT") else None
        if (
            not path.with_suffix(".csv").is_file()
            or result["kind"] != "bc"
            or (result["robot"], result["task"], result["parameters"], result["max_steps"]) != ("ur5e", "cup_plate", scene, 1000)
            or result["checkpoint_sha256"] != digest
            or result["runtime_provenance"].get("render_backend") != backend
            or result["n"] != EVAL_EPISODES
            or [row["seed"] for row in result["episodes"]] != list(range(seed, seed + EVAL_EPISODES))
        ):
            return None
        return result
    except (OSError, ValueError, KeyError):
        return None


def compare_locked(args, groups, output):
    models = {"proprio": args.proprio, "robust": args.robust}
    metadata = {name: read_json(path.with_suffix(".json")) for name, path in models.items()}
    if metadata["proprio"]["train_episodes"] != metadata["robust"]["train_episodes"]:
        raise SystemExit("The BC checkpoints must use equal numbers of demonstrations")
    scenarios = {"base": {}, **groups[args.split]}
    jobs = [
        (name, path, model, checkpoint)
        for name, path in scene_files(args, scenarios)
        for model, checkpoint in models.items()
    ]

    def compare_model(job):
        name, path, model, checkpoint = job
        destination = output / f"{name}_{model}.json"
        seed = SEEDS[args.split]
        digest = metadata[model]["sha256"]
        result = completed_evaluation(destination, scenarios[name], seed, digest)
        if result is None and name == "base" and model == "proprio":
            label = "final" if args.split == "heldout" else "selection"
            base = args.proprio.parent.parent / f"eval/{label}/proprio.json"
            result = completed_evaluation(base, {}, seed, digest)
            if result is not None:
                shutil.copy2(base, destination)
                shutil.copy2(base.with_suffix(".csv"), destination.with_suffix(".csv"))
        if result is None:
            result = evaluate(checkpoint, "bc", path, seed, destination)
        failures = Counter(row["failure"] for row in result["episodes"] if not row["success"])
        return {
            "scene": name,
            "model": model,
            "n": result["n"],
            "successes": result["successes"],
            "success_rate": result["success_rate"],
            "wilson_95_low": result["wilson_95"][0],
            "wilson_95_high": result["wilson_95"][1],
            "failures": json.dumps(failures, sort_keys=True),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(compare_model, jobs))
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def videos(args, groups):
    output = args.out / args.split
    scenes = {"base": {}, **groups[args.split]}
    if args.scenario:
        if args.scenario not in scenes:
            raise SystemExit(f"Unknown video scenario: {args.scenario}")
        scenes = {args.scenario: scenes[args.scenario]}
    for name, path in scene_files(args, scenes):
        results = {
            model: read_json(output / f"{name}_{model}.json")
            for model in ("proprio", "robust")
        }
        episodes = zip(results["proprio"]["episodes"], results["robust"]["episodes"], strict=True)
        matched = list(episodes)
        if any(left["seed"] != right["seed"] for left, right in matched):
            raise SystemExit(f"Cannot replay unpaired evaluations for {name}")
        episode = next(
            (left for left, right in matched if left["success"] != right["success"]), None
        )
        if episode is None:
            episode = next((left for left, _ in matched if not left["success"]), matched[0][0])
        seed = episode["seed"]
        for model, checkpoint in (("proprio", args.proprio), ("robust", args.robust)):
            dest = output / "videos" / name / model
            record = dest / f"{seed}.json"
            media = dest / f"ur5e_cup_plate_{seed}.mp4"
            if record.is_file() and media.is_file():
                existing = read_json(record)
                digest = read_json(checkpoint.with_suffix(".json"))["sha256"]
                backend = "native_macos_glfw" if os.environ.get("PHYSICAL_AI_RENDER_PORT") else None
                if (existing["checkpoint_sha256"] == digest and existing["parameters"] == scenes[name]
                        and [row["seed"] for row in existing["episodes"]] == [seed]
                        and existing["runtime_provenance"].get("render_backend") == backend):
                    continue
            evaluate(checkpoint, "bc", path, seed, record, episodes=1, video=dest)


def main():
    stages = {fn.__name__: fn for fn in (preview, qualify, collect, train, compare, videos)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--out", type=Path, default=Path("runs/ur5e/cup_plate/robustness"))
    parser.add_argument("--data", type=Path, default=Path("data/ur5e/cup_plate"))
    parser.add_argument(
        "--expert", type=Path, default=Path("runs/ppo/experts/ur5e/cup_plate/last.zip")
    )
    parser.add_argument(
        "--proprio", type=Path, default=Path("runs/ur5e/cup_plate/proprio/best.ts")
    )
    parser.add_argument("--robust", type=Path, default=Path("runs/ur5e/cup_plate/robust/best.ts"))
    parser.add_argument("--train-episodes", type=int, default=100)
    parser.add_argument("--val-episodes", type=int, default=20)
    parser.add_argument("--split", choices=SEEDS, default="heldout")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scenario", help="Replay one named scenario in the videos stage")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for key in ("out", "data", "expert", "proprio", "robust"):
        setattr(args, key, getattr(args, key).resolve())
    stages[args.stage](args, read_json(SCENES))


if __name__ == "__main__":
    main()
