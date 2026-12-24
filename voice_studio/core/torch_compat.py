"""Совместимость моделей с новыми версиями PyTorch, которые Colab ставит без предупреждения."""

from __future__ import annotations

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
