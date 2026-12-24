"""Тесты хранения в Google Drive, обязательного согласия на клонирование, Voice Design (3 варианта) и докачки после обрыва."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest, SynthesisResult
from voice_studio.config import StudioConfig
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.voices.library import ConsentRequiredError


class DummyTTSAdapter(BaseTTSAdapter):
    env_name = None
    estimated_vram_gb = 0.2

    def __init__(self, adapter_id: str, display_name: str, base_hz: float = 195.0) -> None:
        self.adapter_id = adapter_id
        self.display_name = display_name
        self.base_hz = base_hz
        self._loaded = False
        self.requests: list[SynthesisRequest] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        assert self._loaded, "Модель должна быть загружена перед synthesize()"
        self.requests.append(request)
        sr = 24000
        hz = self.base_hz + ((request.seed or 0) % 40)
        dur = max(0.9, len(request.text) / 14.0)  # правдоподобный темп речи
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        audio = (0.2 * np.sin(2.0 * math.pi * hz * t) + 0.1 * np.sin(4.0 * math.pi * hz * t)).astype(np.float32)
        return SynthesisResult(audio=audio, sample_rate=sr, engine_id=self.adapter_id)


def _make_studio(tmp_path: Path) -> tuple[StudioTTSService, dict[str, DummyTTSAdapter]]:
    cfg = StudioConfig(
        root_dir=tmp_path / "gdrive_dubl",
        cache_dir=tmp_path / "cache",
        envs_dir=tmp_path / "envs",
        min_free_gb=0.05,
    )
    cfg.ensure_directories()
    svc = StudioTTSService(config=cfg, register_default_adapters=False)
    adapters = {
        "qwen_custom": DummyTTSAdapter("qwen_custom", "Qwen Custom", 180.0),
        "qwen_base": DummyTTSAdapter("qwen_base", "Qwen Base", 200.0),
        "qwen_design": DummyTTSAdapter("qwen_design", "Qwen Design", 220.0),
        "chatterbox_v3": DummyTTSAdapter("chatterbox_v3", "Chatterbox V3", 240.0),
    }
    for ad in adapters.values():
        svc.model_manager.register(ad)
    return svc, adapters


def test_mandatory_cloning_consent_and_persistence(tmp_path: Path) -> None:
    svc, adapters = _make_studio(tmp_path)
    sr = 24000
    t = np.linspace(0.0, 6.5, int(sr * 6.5), endpoint=False, dtype=np.float32)
    sample_wav = tmp_path / "voice_sample.wav"
    sf.write(str(sample_wav), (0.25 * np.sin(2.0 * math.pi * 170.0 * t)).astype(np.float32), sr)

    # Без галочки «Это мой голос или есть разрешение» клонирование строго запрещено
    with pytest.raises(ConsentRequiredError):
        svc.clone_voice(
            name="Чужой голос",
            sample_audio_path=sample_wav,
            consent_confirmed=False,
        )

    profile, report = svc.clone_voice(
        name="Мой голос",
        sample_audio_path=sample_wav,
        consent_confirmed=True,
        reference_text="Тестовая фраза для клонирования.",
    )
    assert profile.consent_confirmed is True
    assert Path(profile.reference_wav or "").exists()
    assert report.cleaned_duration_sec >= 5.0

    # Проверяем, что голос переживает «перезапуск» студии на той же папке Google Drive
    svc_restarted = StudioTTSService(config=svc.config, register_default_adapters=False)
    for ad in adapters.values():
        svc_restarted.model_manager.register(ad)

    loaded_voice = svc_restarted.voices.get_voice(profile.voice_id)
    assert loaded_voice.name == "Мой голос"

    # При выборе qwen_custom для клонированного голоса сервис автоматически задействует qwen_base
    out = svc_restarted.synthesize_text(
        "Проверка озвучки клонированным голосом.",
        voice_id=loaded_voice.voice_id,
        engine="qwen_custom",
        language="ru",
    )
    assert out.engine_used == "qwen_base"
    assert out.wav_path.exists()


def test_voice_design_generates_three_variants_and_saves_best(tmp_path: Path) -> None:
    svc, adapters = _make_studio(tmp_path)
    candidates = svc.design_voice_variants(
        "Спокойный низкий мужской баритон, 40 лет, документальный рассказчик",
        language="ru",
    )
    assert len(candidates) == 3
    assert len({c.wav_path for c in candidates}) == 3
    assert all(c.wav_path.exists() for c in candidates)
    assert len({req.seed for req in adapters["qwen_design"].requests}) == 3

    saved = svc.save_designed_voice(
        name="Диктор Документалист",
        candidate=candidates[1],
        language="ru",
    )
    assert saved.source == "designed"
    assert saved.has_reference_audio

    # Сохранённый голос сразу работает и в Chatterbox Multilingual V3
    out_cb = svc.synthesize_text(
        "Теперь этот созданный голос читает текст через Chatterbox.",
        voice_id=saved.voice_id,
        engine="chatterbox_v3",
        language="ru",
    )
    assert out_cb.engine_used == "chatterbox_v3"
    assert out_cb.wav_path.exists()


def test_crash_safe_resume_after_colab_disconnect(tmp_path: Path) -> None:
    svc, adapters = _make_studio(tmp_path)
    qwen = adapters["qwen_custom"]

    script = (
        "Первая часть большого текста. [пауза 0.4с] "
        "Вторая часть большого текста. [пауза 0.4с] "
        "Третья финальная часть текста."
    )
    first_out = svc.synthesize_text(
        script,
        voice_id="builtin_ryan",
        engine="qwen_custom",
        language="ru",
    )
    assert first_out.total_chunks == 3
    assert len(qwen.requests) == 3

    # Симулируем обрыв Colab на 3-й реплике (первые две уже сохранены на Google Диске)
    ckpt = svc.checkpoints.get_checkpoint(first_out.job_id)
    assert ckpt is not None
    third_file = Path(ckpt.completed_chunks.pop("2"))
    third_file.unlink()
    ckpt.status = "in_progress"
    svc.checkpoints.save(ckpt)

    qwen.requests.clear()
    resumed = svc.resume_latest_incomplete()
    assert resumed.total_chunks == 3
    assert resumed.resumed_chunks == 2
    assert len(qwen.requests) == 1  # Досчиталась ровно одна недостающая реплика!
    assert len(svc.history.list_entries()) >= 2


def test_disk_space_guard_raises_clear_error(tmp_path: Path) -> None:
    cfg = StudioConfig(
        root_dir=tmp_path / "root",
        cache_dir=tmp_path / "cache",
        envs_dir=tmp_path / "envs",
        min_free_gb=999999.0,
    )
    cfg.ensure_directories()
    with pytest.raises(OSError, match="Мало свободного места"):
        cfg.require_disk_space()
