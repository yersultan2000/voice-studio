"""Совместимость моделей с новыми версиями пакетов, которые Colab ставит без предупреждения."""

from __future__ import annotations

import sys
from typing import Any


def restore_removed_torch_api() -> None:
    """
    В новых PyTorch нет `torch.jit.script`, а OpenVoice и MOSS помечают им обычные функции.
    Декоратор только ускорял их, поэтому без него функции работают как есть.
    """
    try:
        import torch
    except ImportError:
        return
    if hasattr(torch.jit, "script"):
        return

    def script(obj: Any = None, *_: Any, **__: Any) -> Any:
        return obj if obj is not None else script

    torch.jit.script = script


def hide_host_kernels() -> None:
    """
    Необязательный пакет `kernels` приходит в Colab вместе со свежей transformers и ломает импорт
    более старых версий в окружениях моделей. Без него они работают на обычных слоях.
    """
    sys.modules["kernels"] = None  # type: ignore[assignment]
