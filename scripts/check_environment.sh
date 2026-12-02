#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
mkdir -p runs/setup
exec > >(tee runs/setup/preflight.log) 2>&1

python - <<'PY'
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

from physical_ai.rl import sha256

environment = {
    "python": sys.version.split()[0],
    "machine": platform.machine(),
    "os": platform.platform(),
    "logical_cpus": os.cpu_count(),
    "memory_kib": int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1]),
    "device": "cpu",
    "renderer": os.environ["MUJOCO_GL"],
    "lock_sha256": sha256("requirements-lock.txt"),
    "versions": {name: version(name) for name in (
        "mujoco", "torch", "torchvision", "stable-baselines3", "lerobot", "numpy"
    )},
}
payload = json.dumps(environment, indent=2) + "\n"
Path("runs/setup/environment.json").write_text(payload)
print(payload)
PY

python -m pip check
python -m pytest -q
python -m physical_ai.scene_tools --robot ur5e --task cup_plate --snapshot runs/scene.png
time python -m physical_ai.rl --robot ur5e --task cup_plate \
    --out runs/smoke_rl --total-steps 64 --n-steps 32 --n-envs 1
