# Управление роботом UR5e в симуляторе

Итоговый проект по курсу Physical AI. Робот UR5e берёт чашку и ставит её на тарелку в симуляторе MuJoCo.

**Автор:** Сванидзе Тимур Александрович  
**Группа:** КСБО-13-24

## Что сделано

В проекте обучается экспертная политика PPO, собираются её демонстрации и сравниваются три модели behavior cloning:

- модель, которая получает изображение;
- модель с изображением и проприоцепцией — состоянием робота;
- модель с проприоцепцией, обученная с изменениями сцены.

Эксперименты и результаты приведены в [отчёте](REPORT.md). В исходном отчёте для PPO и визуальной BC указано 50 успешных эпизодов из 50 на базовой сцене, для BC с проприоцепцией — 44 из 50. Метрики относятся к сохранённым прогонам проекта.

## Как получить полный проект

В репозитории доступны код, конфигурации и отчёт. Модели, демонстрации, логи и видео сохранены в частях архива в `full-archive/`. Для восстановления скачайте репозиторий и выполните:

```bash
git clone https://github.com/1TyuR1/physicalai-ur5e-cup-plate.git
cd physicalai-ur5e-cup-plate
python3 restore_project.py
cd project-full
```

Скрипт проверит контрольную сумму и распакует исходный комплект в `project-full/`. Запускайте команды проекта из этой папки. Ссылки отчёта на файлы в `runs/` и `data/` работают внутри восстановленного комплекта.

## Запуск и проверка

Для Linux потребуется Python 3.12. На Windows можно использовать WSL2. Установка зависимостей и функциональная проверка:

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv python3.12-dev libosmesa6 libgl1 libglfw3 ffmpeg build-essential linux-libc-dev
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
export MUJOCO_GL=osmesa OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
python -m pytest -q
python -m physical_ai.scene_tools --robot ur5e --task cup_plate --snapshot runs/scene.png
```

Также предусмотрен запуск в Docker через `scripts/run_container.sh`. Команды обучения и оценки описаны в [задании](ASSIGNMENT.md), устройство среды — в [справочнике MuJoCo](MUJOCO_GUIDE.md).

## Структура

- `physical_ai/` — среда, обучение PPO и BC, сбор данных и оценка.
- `configs/` — конфигурации экспериментов.
- `scenes/` — сцены роботов и задач.
- `scripts/` — команды обучения, оценки и подготовки результатов.
- `tests/` — тесты проекта.
- `REPORT.md` — описание экспериментов и результаты.
- `full-archive/` — полный исходный комплект с весами, данными, логами и видео.
