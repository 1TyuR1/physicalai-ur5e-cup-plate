from pathlib import Path
import hashlib
import zipfile

parts = sorted(Path("full-archive").glob("part-*"))
if len(parts) != 65:
    raise SystemExit(f"Ожидалось 65 частей, найдено {len(parts)}")
archive = Path("ur5e-cup-plate-submission.zip")
if archive.exists():
    raise SystemExit(f"{archive} уже существует, переименуйте его перед запуском")
with archive.open("xb") as output:
    for part in parts:
        with part.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
digest = hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()
if digest != "dd0279ffa062a4e61c9091e906294420d2f14bbb25e2f01e4dc4772930cced9d":
    raise SystemExit(f"Контрольная сумма не совпала: {digest}")
target = Path("project-full")
if target.exists():
    raise SystemExit(f"{target} уже существует, переименуйте её перед запуском")
target.mkdir()
with zipfile.ZipFile(archive) as source:
    if source.testzip() is not None:
        raise SystemExit("Архив повреждён")
    source.extractall(target)
print(f"Готово: {target}")
