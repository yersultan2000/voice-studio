"""Базовые контракты адаптеров синтеза речи и дизайна голосов."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np


@dataclass
class SynthesisRequest:
    text: str
    language: str = "ru"
    speaker_id: str | None = None
    reference_wav: str | None = None
    reference_text: str = ""
    style_instruct: str = ""
    stability: float = 0.65        # 0.0 (свободная вариативность) .. 1.0 (максимальная стабильность)
    expressiveness: float = 0.50   # 0.0 (ровная подача) .. 1.0 (выразительная/драматичная подача)
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    engine_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VoiceDesignCandidate:
    variant_index: int
    label: str
    prompt_used: str
    preview_text: str
    wav_path: Path
    sample_rate: int
    duration_sec: float
    lufs: float


class BaseTTSAdapter(ABC):
    """Абстрактный адаптер одной TTS-модели (интеграция с ModelManager)."""

    adapter_id: str
    display_name: str
    env_name: str | None
    estimated_vram_gb: float

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def load(self, progress_cb: Callable[[str], None] | None = None) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def synthesize(self, request: SynthesisRequest) -> SynthesisResult: ...
