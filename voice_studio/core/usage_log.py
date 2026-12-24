"""Журнал работы моделей в хранилище студии: по нему видно, что сработало на GPU и что упало."""

from __future__ import annotations

import importlib.metadata
import platform
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

LOG_NAME = "models_log.txt"
MAX_LOG_BYTES = 200_000


def runtime_versions() -> str:
    versions = [f"Python {platform.python_version()}"]
    for name in ("torch", "torchaudio", "numpy"):
        try:
            versions.append(f"{name} {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            versions.append(f"{name} нет")
    return ", ".join(versions)


@contextmanager
def logged_step(root_dir: Path, step: str) -> Iterator[None]:
    """Записывает итог шага и его длительность; тексты и пути пользователя сюда не передаются."""
    started = time.monotonic()
    try:
        yield
    except Exception as exc:
        _append(root_dir, f"{step} | ошибка через {time.monotonic() - started:.0f} с | {runtime_versions()}\n{exc}")
        raise
    _append(root_dir, f"{step} | работает | {time.monotonic() - started:.0f} с")


def _append(root_dir: Path, message: str) -> None:
    path = root_dir / LOG_NAME
    try:
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        path.write_text((old + f"{stamp} UTC | {message}\n")[-MAX_LOG_BYTES:], encoding="utf-8")
    except OSError:
        pass  # Журнал не должен мешать работе, например при полном Диске
