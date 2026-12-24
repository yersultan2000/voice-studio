"""Сборка ноутбука Google Colab `voice_studio.ipynb` со встроенным резервным пакетом для приватного репозитория."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO_ROOT / "voice_studio"
NOTEBOOK_PATH = REPO_ROOT / "voice_studio.ipynb"
GITHUB_REPO_URL = "https://github.com/yersultan2000/voice-studio.git"
COLAB_BADGE_URL = "https://colab.research.google.com/github/yersultan2000/voice-studio/blob/main/voice_studio.ipynb"


def build_embedded_bundle_b64() -> str:
    """Детерминированно упаковывает пакет `voice_studio/` в tar.gz (base64) без зависимости от mtime/uid/gid."""
    import gzip

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for file_path in sorted(PACKAGE_DIR.rglob("*.py")):
            if "__pycache__" in file_path.parts:
                continue
            rel = file_path.relative_to(REPO_ROOT).as_posix()
            raw = file_path.read_bytes()
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
    gz_bytes = gzip.compress(tar_buf.getvalue(), compresslevel=9, mtime=0)
    return base64.b64encode(gz_bytes).decode("ascii")


def _to_source_lines(code: str) -> list[str]:
    lines = code.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return lines


def build_notebook_dict() -> dict:
    bundle_b64 = build_embedded_bundle_b64()

    md_intro = f"""# ДУБЛЬ — Открытая студия речевого монтажа (Этапы 1–6)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_BADGE_URL})

**Как запустить с телефона:**
1. В меню Google Colab проверьте, что выбран ускоритель **GPU T4** (`Среда выполнения -> Сменить среду выполнения -> T4 GPU`).
2. Нажмите **«Выполнить все»** (`Run all`) и разрешите подключение **Google Диска** во всплывающем окне, чтобы голоса, наборы эмоций, проекты диалогов и дубляжа, словарь ударений и история сохранялись между перезапусками.
3. Веса моделей (`Qwen3-TTS`, `Chatterbox V3 / VC`, `OpenVoice V2`, `Mel-Band-RoFormer`, `Demucs v4`, `faster-whisper`, `ECAPA-TDNN`, `Qwen3-4B-Instruct`, `MOSS-SoundEffect v2.0`, `ACE-Step 1.5`) **не скачиваются заранее** — загрузка начнётся только при первом нажатии кнопки в нужном разделе.

Все разделы, решение проблем и приёмка: [руководство для телефона](https://github.com/yersultan2000/voice-studio/blob/main/docs/PHONE_GUIDE.md).
"""

    cell1_setup = f'''# @title 1. Подключение Google Диска и установка ядра студии
import base64
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

STUDIO_DIR = Path("/content/voice-studio")
REPO_URL = "{GITHUB_REPO_URL}"
EMBEDDED_BUNDLE_B64 = "{bundle_b64}"

# 1. Подключаем Google Диск для постоянного хранения голосов, словаря и истории
try:
    from google.colab import drive  # type: ignore
    if not Path("/content/drive/MyDrive").exists():
        print("Подключение Google Диска...")
        drive.mount("/content/drive")
except ImportError:
    pass

# 2. Получаем актуальный код репозитория (или распаковываем встроенный пакет, если репозиторий приватный)
if (STUDIO_DIR / ".git").exists():
    subprocess.run(["git", "-C", str(STUDIO_DIR), "pull", "--ff-only"], check=False)
else:
    clone_res = subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(STUDIO_DIR)],
        capture_output=True,
        text=True,
    )
    if clone_res.returncode != 0 or not (STUDIO_DIR / "voice_studio").exists():
        print("Репозиторий приватный или недоступен без токена — распаковка встроенного пакета студии...")
        STUDIO_DIR.mkdir(parents=True, exist_ok=True)
        raw_bytes = base64.b64decode(EMBEDDED_BUNDLE_B64)
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
            tf.extractall(path=STUDIO_DIR)

if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))
os.chdir(STUDIO_DIR)

# Если сессия уже работала, в памяти остался прежний код: сбрасываем его, чтобы применилось обновление
for loaded_module in [m for m in sys.modules if m.split(".")[0] == "voice_studio"]:
    del sys.modules[loaded_module]

# 3. Устанавливаем только лёгкие базовые зависимости интерфейса и обработки звука
# (сами нейросети ставятся в изолированные окружения только при первом запуске раздела)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "gradio>=5.0.0", "numpy>=1.24.0", "scipy>=1.11.0", "soundfile>=0.12.1", "noisereduce>=3.0.0",
    "transformers>=4.51.0", "uv",
])

from voice_studio.config import resolve_studio_config
from voice_studio.core.model_manager import probe_gpu

cfg = resolve_studio_config(auto_mount_drive=False)
gpu = probe_gpu()
print(f"Студия готова. Хранилище: {{cfg.root_dir}} (Google Диск: {{cfg.drive_mounted}})")
print(f"Устройство: {{gpu.device_name}} | Свободно VRAM: {{gpu.free_vram_gb:.1f}} / {{gpu.total_vram_gb:.1f}} ГБ")
'''

    cell3_verify = '''# @title 3. Проверка студии (по желанию, для работы не нужна)
# Поставьте True, чтобы проверить все функции без моделей (около минуты):
RUN_LOGIC_CHECK = False
# Поставьте True, чтобы скачать веса (больше 30 ГБ) и проверить каждую модель на T4:
RUN_GPU_SYNTHESIS_CHECK = False

if RUN_LOGIC_CHECK or RUN_GPU_SYNTHESIS_CHECK:
    from voice_studio.verification import format_verification_report, run_studio_verification

    # В видеопамяти помещается одна модель, поэтому студия на время проверки свою выгружает
    studio_service.model_manager.unload_active()
    items = run_studio_verification(run_gpu_models=RUN_GPU_SYNTHESIS_CHECK)
    print(format_verification_report(items))
else:
    print("Проверка пропущена. Студия открыта в ячейке выше.")
'''

    cell2_launch = '''# @title 2. Запуск мобильного интерфейса «ДУБЛЬ» (экран 360–430 px)
from voice_studio.config import resolve_studio_config
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.ui.app import launch_studio

studio_cfg = resolve_studio_config(auto_mount_drive=False)
studio_service = StudioTTSService(config=studio_cfg)

# Открывается прямо внутри ноутбука + создаёт ссылку *.gradio.live,
# которую удобно открыть на телефоне во весь экран браузера.
# Модель озвучки в это время загружается в фоне, чтобы первая озвучка началась быстрее.
launch_studio(studio_service, share=True, inline=True)
'''

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "voice_studio.ipynb",
                "provenance": [],
                "gpuType": "T4",
                "toc_visible": True,
            },
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {"id": "dubl_intro_md"},
                "source": _to_source_lines(md_intro),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "dubl_setup_cell", "cellView": "form"},
                "outputs": [],
                "source": _to_source_lines(cell1_setup),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "dubl_launch_cell", "cellView": "form"},
                "outputs": [],
                "source": _to_source_lines(cell2_launch),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "dubl_verify_cell", "cellView": "form"},
                "outputs": [],
                "source": _to_source_lines(cell3_verify),
            },
        ],
    }


def main() -> None:
    nb = build_notebook_dict()
    NOTEBOOK_PATH.write_text(
        json.dumps(nb, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Собран ноутбук: {NOTEBOOK_PATH} ({NOTEBOOK_PATH.stat().st_size // 1024} КБ)")


if __name__ == "__main__":
    main()
