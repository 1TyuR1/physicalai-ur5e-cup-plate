"""Add measured results to the report and create the submission manifest."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


PAIR = Path("ur5e/cup_plate")
RUN = Path("runs") / PAIR
DATA = Path("data") / PAIR
REPORT = Path("REPORT.md")
MARKER = "\n## Измеренные результаты\n"


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rollout(path, seed):
    result = read_json(path)
    if [row["seed"] for row in result["episodes"]] != list(range(seed, seed + 50)):
        raise ValueError(f"Invalid evaluation seeds in {path}")
    return result


def success(result):
    return f'{result["successes"]}/{result["n"]} ({result["success_rate"]:.0%})'


def interpretation(gain):
    if gain >= 5:
        return "достигнут порог практического эффекта"
    if gain <= -5:
        return "эффект в обратную сторону достиг порога"
    return "разница ниже заданного порога"


def main():
    selected = read_json(RUN / "rl_selection.json")
    models = {
        "rl": Path(selected["checkpoint"]),
        "bc_baseline": RUN / "baseline/best.ts",
        "bc_proprio": RUN / "proprio/best.ts",
        "bc_robust": RUN / "robust/best.ts",
    }
    digests = {}
    for name, path in models.items():
        metadata = read_json(path.with_suffix(".json"))
        digest = sha256(path)
        if (metadata["robot"], metadata["task"], metadata["sha256"]) != (*PAIR.parts, digest):
            raise ValueError(f"Invalid model provenance for {path}")
        digests[name] = digest
    if digests["rl"] != selected["checkpoint_sha256"]:
        raise ValueError("Selected expert does not match collected evidence")

    names = ("ppo", "ppo_variant")
    ppo_final = {name: rollout(RUN / f"{name}_eval_60000.json", 60000) for name in names}
    ppo_selection = [success(rollout(RUN / f"{name}_eval_50000.json", 50000)) for name in names]
    lines = ["", "### Два варианта PPO", "", "| Вариант | Итог на seed 60000 |", "| --- | --- |"]
    lines.extend(f"| `{name}` | {success(result)} |" for name, result in ppo_final.items())
    lines += ["", f'Для сбора выбран `{selected["run"]}`. При подборе на seed 50000 исходный вариант показал {ppo_selection[0]}, вариант с меньшим шагом — {ppo_selection[1]}.']
    if selected["run"] not in names:
        qualification = rollout(RUN / "eval/selection/rl.json", 50000)
        if qualification["checkpoint_sha256"] != digests["rl"] or qualification["successes"] < 40:
            raise ValueError("Recovered expert did not pass the required qualification")
        lines.append(f"Восстановленный PPO прошёл допуск на исходной сцене с результатом {success(qualification)}.")

    lines += ["", "### Демонстрации LeRobot", "", "| Выборка | Успешные эпизоды | Кадры | Попытки |", "| --- | ---: | ---: | ---: |"]
    for split, required in (("train", 100), ("val", 20), ("augmented_train", 100), ("augmented_val", 20)):
        directory = DATA / split
        manifest = read_json(directory / "manifest.json")
        provenance = [json.loads(line) for line in (directory / "meta/provenance.jsonl").read_text().splitlines()]
        if len(provenance) != required or manifest["accepted"] != required or any(
            row["expert_sha256"] != digests["rl"] or not row["success"] for row in provenance
        ):
            raise ValueError(f"Invalid demonstration provenance in {directory}")
        frames = sum(row["length"] for row in provenance)
        lines.append(f'| [{split}]({directory}) | {required} | {frames} | {len(manifest["attempts"])} |')

    lines += ["", "### Политики на исходной сцене", "", "| Политика | Итог на seed 60000 | MSE на val | Неудачи на seed 60000 |", "| --- | --- | ---: | --- |"]
    bc_final = {}
    for name in ("rl", "baseline", "proprio", "proprio_25"):
        final = rollout(RUN / f"eval/final/{name}.json", 60000)
        bc_final[name] = final["successes"]
        mse = "—"
        if name != "rl":
            run = RUN / name
            best = read_json(run / "best.json")["epoch"]
            mse = f'{read_json(run / "history.json")[best - 1]["val_mse"]:.6f}'
        counts = Counter(row["failure"] for row in final["episodes"] if not row["success"])
        failures = ", ".join(f"{kind} ({count})" for kind, count in counts.most_common()) or "—"
        lines.append(f"| `{name}` | {success(final)} | {mse} | {failures} |")

    heldout = RUN / "robustness/heldout"
    with (heldout / "summary.csv").open(newline="") as stream:
        results = {(row["scene"], row["model"]): row for row in csv.DictReader(stream)}
    lines += ["", "### Робастность на seed 60000", "", "| Сцена | BC с проприоцепцией | BC с аугментациями | Разница, п. п. |", "| --- | ---: | ---: | ---: |"]
    shifts = ("heldout_table", "heldout_light", "heldout_camera")
    gains = {}
    for scene in ("base", *shifts, "heldout_combined"):
        before, after = (float(results[scene, model]["success_rate"]) for model in ("proprio", "robust"))
        lines.append(f"| `{scene}` | {before:.0%} | {after:.0%} | {(after - before) * 100:+.0f} |")
        gains[scene] = round((after - before) * 50)
    strongest = min(shifts, key=lambda scene: float(results[scene, "proprio"]["success_rate"]))
    ppo_gain = ppo_final["ppo_variant"]["successes"] - ppo_final["ppo"]["successes"]
    inputs_gain = bc_final["proprio"] - bc_final["baseline"]
    volume_gain = bc_final["proprio"] - bc_final["proprio_25"]
    augmented_shifts = sum(gains[scene] >= 5 for scene in shifts)
    lines += [
        "", "### Интерпретация по критериям паспортов", "",
        f"- Меньший шаг PPO дал {ppo_gain:+d} успехов из 50, {interpretation(ppo_gain)}.",
        f"- Проприоцепция дала {inputs_gain:+d} успехов из 50, {interpretation(inputs_gain)}.",
        f"- Полный набор дал {volume_gain:+d} успехов из 50, {interpretation(volume_gain)}.",
        f"- У обычной BC самый низкий результат среди одиночных сдвигов у `{strongest}`.",
        f"- Аугментации дали от пяти дополнительных успехов на {augmented_shifts} из трёх одиночных сдвигов. Изменение на исходной сцене составило {gains['base']:+d} успехов.",
        "", f"[Парные видео]({heldout}/videos) · [Сводка CSV]({heldout}/summary.csv)",
        "", "### Контрольные суммы моделей", "",
    ]
    lines.extend(f"- `{name}` — `{digest}`" for name, digest in digests.items())

    summary = REPORT.read_text().split(MARKER, 1)[0].rstrip()
    REPORT.write_text(summary + "\n" + MARKER + "\n".join(lines) + "\n")
    submission = {"schema": 1, "report": str(REPORT), "models": [
        {"robot": PAIR.parts[0], "task": PAIR.parts[1], **{name: str(path) for name, path in models.items()}}
    ]}
    Path("submission.json").write_text(json.dumps(submission, indent=2) + "\n")


if __name__ == "__main__":
    main()
