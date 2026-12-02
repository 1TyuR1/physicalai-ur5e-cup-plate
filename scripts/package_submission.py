"""Validate and archive a completed UR5e/cup_plate project without intermediate weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
PAIR = ("ur5e", "cup_plate")
RUN = ROOT.joinpath("runs", *PAIR)
DATA = ROOT.joinpath("data", *PAIR)
MODELS = {
    "rl": "last.zip",
    "bc_baseline": "best.ts",
    "bc_proprio": "best.ts",
    "bc_robust": "best.ts",
}
SPLITS = {"train": (100, 1000), "val": (20, 10000), "augmented_train": (100, 20000), "augmented_val": (20, 30000)}
STORED = {".zip", ".ts", ".mp4", ".png", ".parquet"}
MIB = 1024**2


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def declared_path(name):
    path = Path(name)
    require(not path.is_absolute() and ".." not in path.parts, f"Non-relative manifest path: {name}")
    path = ROOT / path
    require(path.resolve() == path, f"Manifest path traverses a symlink: {name}")
    return path


def check_model(path, filename):
    require(path.name == filename, f"Expected {filename}: {path}")
    metadata = read_json(path.with_suffix(".json"))
    digest = sha256(path)
    require((metadata["robot"], metadata["task"], metadata["sha256"]) == (*PAIR, digest), f"Model metadata mismatch: {path}")
    return digest


def check_datasets(expert_digest):
    scenes = read_json(ROOT / "configs/robustness_ur5e_cup_plate.json")
    all_seeds = set()
    for split, (count, first_seed) in SPLITS.items():
        path = DATA / split
        info = read_json(path / "meta/info.json")
        manifest = read_json(path / "manifest.json")
        records = [json.loads(line) for line in (path / "meta/provenance.jsonl").read_text().splitlines()]
        attempts = manifest["attempts"]
        seeds = [row["seed"] for row in records]
        require(info["codebase_version"] == "v3.0" and manifest["format"] == "lerobot_v3", f"Dataset format mismatch: {split}")
        require(info["total_episodes"] == manifest["accepted"] == manifest["requested"] == len(records) == count, f"Incomplete split: {split}")
        require(info["total_frames"] == sum(row["length"] for row in records), f"Dataset frame counts mismatch: {split}")
        require([row["seed"] for row in attempts] == list(range(first_seed, first_seed + len(attempts))), f"Attempt seed range mismatch: {split}")
        require(seeds == [row["seed"] for row in attempts if row["success"]] and not all_seeds.intersection(seeds), f"Dataset seed mismatch or overlap: {split}")
        all_seeds.update(seeds)
        bank = list(scenes["train" if split == "augmented_train" else "selection"].values()) if split.startswith("augmented_") else [{}]
        for index, row in enumerate(records):
            parameters = bank[(row["seed"] - first_seed) % len(bank)]
            require(
                (row["robot"], row["task"]) == PAIR and row["success"] and row["source"] == "ppo"
                and row["expert_sha256"] == expert_digest and row["episode_index"] == index
                and row["length"] > 0 and row["parameters"] == parameters,
                f"Demonstration provenance mismatch: {split}, episode {index}",
            )
        for location, extension in (("data", ".parquet"), ("meta/episodes", ".parquet"), ("videos", ".mp4")):
            require(any((path / location).rglob(f"*{extension}")), f"Missing {location} files: {split}")


def check_rollout(path, seed, digest=None, params=None):
    result = read_json(path)
    episodes = result["episodes"]
    successes = sum(row["success"] for row in episodes)
    require((result["robot"], result["task"]) == PAIR and result["max_steps"] == 1000, f"Unexpected rollout protocol: {path}")
    require([row["seed"] for row in episodes] == list(range(seed, seed + 50)), f"Unexpected rollout seeds: {path}")
    require(result["n"] == 50 and result["successes"] == successes and result["success_rate"] == successes / 50, f"Inconsistent rollout results: {path}")
    require(digest is None or result["checkpoint_sha256"] == digest, f"Wrong checkpoint evaluated: {path}")
    require(params is None or result["parameters"] == params, f"Wrong scene evaluated: {path}")
    require(path.with_suffix(".csv").is_file(), f"Missing rollout CSV: {path}")
    return result


def validate():
    manifest = read_json(ROOT / "submission.json")
    require(manifest["schema"] == 1 and len(manifest["models"]) == 1, "Expected schema 1 and exactly one pair")
    model = manifest["models"][0]
    require((model["robot"], model["task"]) == PAIR, "Wrong robot/task pair")
    paths = {name: declared_path(model[name]) for name in MODELS}
    require(len(set(paths.values())) == len(MODELS), "Manifest must name four distinct checkpoints")
    hashes = {name: check_model(path, MODELS[name]) for name, path in paths.items()}
    report = declared_path(manifest["report"])
    report_text = report.read_text()
    require("## Измеренные результаты" in report_text and all(digest in report_text for digest in hashes.values()), "Report lacks measured results or model hashes")
    require("Раздел заполняется" not in report_text, "Finish the conclusions section in REPORT.md")
    selection = read_json(RUN / "rl_selection.json")
    require(declared_path(selection["checkpoint"]) == paths["rl"] and selection["checkpoint_sha256"] == hashes["rl"], "Selected expert and submitted RL model differ")
    for variant in ("ppo", "ppo_variant"):
        for seed in (50000, 60000):
            check_rollout(RUN / f"{variant}_eval_{seed}.json", seed)
    reduced = RUN / "proprio_25/best.ts"
    reduced_hash = check_model(reduced, "best.ts")
    bc = {"rl": hashes["rl"], "baseline": hashes["bc_baseline"], "proprio": hashes["bc_proprio"], "proprio_25": reduced_hash}
    for label, seed in (("selection", 50000), ("final", 60000)):
        for name, digest in bc.items():
            result = check_rollout(RUN / "eval" / label / f"{name}.json", seed, digest, {})
            if name == "rl" and label == "selection":
                require(result["successes"] >= 40, "Selected expert below 80% on the base scene")
    scenes = read_json(ROOT / "configs/robustness_ur5e_cup_plate.json")
    robust = RUN / "robustness"
    for name, parameters in {**scenes["train"], **scenes["selection"]}.items():
        result = check_rollout(robust / "qualification" / f"{name}.json", 50000, hashes["rl"], parameters)
        require(result["successes"] >= 40, f"Expert below scene threshold: {name}")
    for label, seed in (("selection", 50000), ("heldout", 60000)):
        evidence = {}
        for name, params in {"base": {}, **scenes[label]}.items():
            for policy in ("proprio", "robust"):
                result = check_rollout(
                    robust / label / f"{name}_{policy}.json", seed, hashes[f"bc_{policy}"], params,
                )
                evidence[name, policy] = (result["successes"], result["n"], result["success_rate"])
        with (robust / label / "summary.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        observed = {
            (row["scene"], row["model"]): (int(row["successes"]), int(row["n"]), float(row["success_rate"]))
            for row in rows
        }
        require(len(rows) == len(evidence) and observed == evidence, f"Stale {label} robustness summary")
    require(len(list((robust / "heldout/videos").rglob("*.mp4"))) >= 2, "Missing paired rollout videos")
    check_datasets(hashes["rl"])
    return report, {paths[name]: digest for name, digest in hashes.items()} | {reduced: reduced_hash}


def inventory(report, models):
    files = {report, ROOT / "submission.json"}
    for name in ("README.md", "ASSIGNMENT.md", "MUJOCO_GUIDE.md", "REPORT_TEMPLATE.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "Dockerfile", "pyproject.toml", "requirements.txt", "requirements-lock.txt", "submission.example.json", ".dockerignore", ".gitignore", ".gitattributes"):
        files.add(ROOT / name)
    for name in ("assets", "configs", "physical_ai", "scenes", "scripts", "tests"):
        files.update(path for path in (ROOT / name).rglob("*") if path.is_file())
    for split in SPLITS:
        files.update(path for path in (DATA / split).rglob("*") if path.is_file())
    for path in (ROOT / "runs").rglob("*"):
        if path.is_file() and (path.suffix in {".json", ".csv", ".png", ".mp4", ".log"} or path.name.startswith("events.out.tfevents.")):
            files.add(path)
    for path in models:
        files.update((path, path.with_suffix(".json")))
    entries = sorted(path for path in files if not {"__pycache__", ".DS_Store"}.intersection(path.parts))
    for path in entries:
        require(path.is_relative_to(ROOT) and path.is_file() and path.resolve() == path, f"Invalid archive member: {path}")
        require(not any(part.startswith((".env", ".secrets")) for part in path.relative_to(ROOT).parts), f"Sensitive archive member: {path}")
    return entries


def write_archive(destination, entries, models):
    require(not destination.exists(), f"Archive already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = sum(path.stat().st_size for path in entries)
    required = size + size // 50 + 256 * MIB
    require(shutil.disk_usage(destination.parent).free >= required, f"Need at least {required / MIB:.1f} MiB free at {destination.parent}")
    with tempfile.NamedTemporaryFile(prefix=".submission-", suffix=".zip", dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        checksums = []
        with ZipFile(temporary_path, "w", allowZip64=True) as archive:
            for path in entries:
                name = path.relative_to(ROOT).as_posix()
                entry = ZipInfo.from_file(path, name)
                entry.compress_type = ZIP_STORED if path.suffix in STORED else ZIP_DEFLATED
                digest = hashlib.sha256()
                with path.open("rb") as source, archive.open(entry, "w") as target:
                    while block := source.read(MIB):
                        target.write(block)
                        digest.update(block)
                checksum = digest.hexdigest()
                require(models.get(path, checksum) == checksum, f"Model changed while packaging: {path}")
                checksums.append(f"{checksum}  {name}\n")
            archive.writestr("SHA256SUMS", "".join(checksums), compress_type=ZIP_DEFLATED)
        with ZipFile(temporary_path) as archive:
            require(archive.testzip() is None, "Archive failed integrity check")
            smoke(archive, destination.parent)
        destination.hardlink_to(temporary_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def smoke(archive, directory):
    manifest = json.loads(archive.read("submission.json"))
    model = manifest["models"][0]
    checkpoints = {Path(model[key]) for key in MODELS}
    required = checkpoints | {path.with_suffix(".json") for path in checkpoints}
    members = [
        name for name in archive.namelist()
        if Path(name) in required or name.startswith(("assets/", "configs/", "physical_ai/", "scripts/"))
    ]
    with tempfile.TemporaryDirectory(prefix=".submission-smoke-", dir=directory) as smoke_root:
        archive.extractall(smoke_root, members)
        for name in MODELS:
            checkpoint = model[name]
            result_path = Path(smoke_root) / "smoke" / f"{name}.json"
            kind = "rl" if name == "rl" else "bc"
            subprocess.run(
                [sys.executable, "-m", "physical_ai.evaluate", "--robot", PAIR[0],
                 "--task", PAIR[1], "--kind", kind, "--checkpoint", checkpoint,
                 "--episodes", "1", "--seed", "70000", "--out", str(result_path)],
                cwd=smoke_root, check=True,
            )
            result = read_json(result_path)
            require(result["n"] == 1, f"Smoke evaluation did not complete: {name}")
            print(f"Smoke evaluation passed: {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate artifacts without writing a ZIP")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/ur5e-cup-plate-submission.zip")
    args = parser.parse_args()
    try:
        report, models = validate()
        entries = inventory(report, models)
        size = sum(path.stat().st_size for path in entries)
        print(f"Validated {len(entries)} files ({size / MIB:.1f} MiB before compression)")
        if not args.check:
            destination = args.output.resolve()
            write_archive(destination, entries, models)
            print(f"Verified archive: {destination} ({destination.stat().st_size / MIB:.1f} MiB)")
    except (KeyError, OSError, subprocess.CalledProcessError, TypeError, ValueError) as exc:
        raise SystemExit(f"Submission package unavailable: {exc}") from None


if __name__ == "__main__":
    main()
