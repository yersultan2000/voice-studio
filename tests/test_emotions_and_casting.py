"""Эмоции по смыслу, русские голоса студии, подбор голоса и быстрый запуск."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import voice_studio.core.env_manager as env_module
from voice_studio.adapters.base import SynthesisRequest, SynthesisResult
from voice_studio.audio.pitch import voice_gender
from voice_studio.config import StudioConfig
from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import ModelManager
from voice_studio.dialogue.parser import parse_dialogue_script
from voice_studio.services.tts_service import StudioTTSService, synthesize_plausible
from voice_studio.text.chunker import split_text_to_chunks
from voice_studio.text.emotion import EmotionDetector, detect_by_rules
from voice_studio.text.normalizer import TextNormalizer
from voice_studio.voices.casting import character_gender, speaker_gender, text_style
from voice_studio.voices.library import (
    AUTO_VOICE_ID,
    BUILTIN_VOICES,
    SUPPORTED_EMOTION_SLOTS,
    resolve_emotion_prosody,
)

STUDIO_VOICES = [v for v in BUILTIN_VOICES if v.source == "builtin_studio"]


class SpeechStub:
    """Записывает запросы и отдаёт «речь» с правдоподобным темпом."""

    display_name = "Заглушка"
    env_name = None
    estimated_vram_gb = 0.0

    def __init__(self, adapter_id: str) -> None:
        self.adapter_id = adapter_id
        self.requests: list[SynthesisRequest] = []
        self.is_loaded = False

    def load(self, progress_cb=None) -> None:
        self.is_loaded = True

    def unload(self) -> None:
        self.is_loaded = False

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.requests.append(request)
        t = np.arange(int(24000 * max(0.8, len(request.text) / 14))) / 24000
        return SynthesisResult((0.2 * np.sin(880 * t)).astype(np.float32), 24000, self.adapter_id)


@pytest.fixture()
def studio(tmp_path: Path) -> tuple[StudioTTSService, SpeechStub]:
    cfg = StudioConfig(root_dir=tmp_path / "home", cache_dir=tmp_path / "cache", envs_dir=tmp_path / "envs")
    cfg.ensure_directories()
    manager = ModelManager(cfg)
    stub = SpeechStub("chatterbox_v3")
    manager.register(stub)
    return StudioTTSService(cfg, model_manager=manager, register_default_adapters=False), stub


def _chunks(text: str, **kwargs):
    prepared = TextNormalizer().prepare(text, engine="chatterbox_v3")
    return split_text_to_chunks(prepared.normalized_canonical, engine="chatterbox_v3", **kwargs)


def test_each_tag_changes_emotion_until_the_next_one() -> None:
    chunks = _chunks("[злой] Немедленно остановись здесь! [грустный] Я так долго тебя ждал.\nИ не дождался никого.")
    assert [c.emotion for c in chunks] == ["angry", "sad", "sad"]
    assert not any("EMO" in c.engine_text or "[" in c.engine_text for c in chunks)
    assert chunks[1].pause_after_ms == 580


def test_untagged_sentences_get_emotion_by_meaning_and_auto_tag_returns_to_it(tmp_path: Path) -> None:
    detect = EmotionDetector(tmp_path, use_model=False).detect
    chunks = _chunks(
        "Он сел за стол и открыл книгу. Ура, мы наконец победили! [злой] Дверь закрыта на замок. "
        "[авто] Помогите, оно уже близко!",
        emotion_fn=detect,
    )
    assert [c.emotion for c in chunks] == [None, "happy", "angry", "fear"]


def test_tiny_sentences_are_not_voiced_alone() -> None:
    assert [c.engine_text for c in _chunks("Да. Ого! Потом мы пошли домой обедать. Всё.")] == [
        "Да. Ого! Потом мы пошли домой обедать. Всё."
    ]


@pytest.mark.parametrize(
    ("sentence", "emotion"),
    [
        ("Убирайся, я тебя ненавижу!", "angry"),
        ("Я не боюсь темноты.", None),
        ("Ничего себе, вот это да!", "surprise"),
        ("Только никому не говори.", "whisper"),
        ("I'm so happy, we did it!", "happy"),
        ("Река впадает в море.", None),
    ],
)
def test_emotion_rules(sentence: str, emotion: str | None) -> None:
    assert detect_by_rules(sentence) == emotion


def test_expressiveness_slider_scales_every_emotion() -> None:
    quiet, normal, loud = (resolve_emotion_prosody("angry", "ru", "", x)[1] for x in (0.2, 0.5, 0.9))
    assert quiet < normal == 0.78 < loud <= 1.0


def test_studio_voices_have_a_recording_for_every_emotion() -> None:
    assert len(STUDIO_VOICES) >= 6
    assert {v.gender for v in STUDIO_VOICES} == {"m", "f"}
    for voice in STUDIO_VOICES:
        assert set(voice.emotion_samples) == set(SUPPORTED_EMOTION_SLOTS), voice.name
        for emotion, path in voice.emotion_samples.items():
            audio, sr = sf.read(path, dtype="float32")
            assert 4.0 <= audio.size / sr <= 16.0, (voice.name, emotion)
            assert np.abs(audio).max() <= 1.0 and voice.emotion_texts[emotion]
        calm, sr = sf.read(voice.emotion_samples["calm"], dtype="float32")
        assert voice_gender(calm, sr) == voice.gender, voice.name


def test_synthesis_uses_emotional_sample_of_the_automatically_chosen_voice(studio) -> None:
    svc, stub = studio
    out = svc.synthesize_text(
        "Я пошла домой одна по пустой улице. Помогите, там кто-то есть за дверью!",
        voice_id=AUTO_VOICE_ID,
        engine="chatterbox_v3",
    )
    assert out.voice_used.gender == "f"
    assert [Path(r.reference_wav).name for r in stub.requests] == ["calm.flac", "fear.flac"]
    assert stub.requests[1].expressiveness > stub.requests[0].expressiveness


def test_implausibly_long_take_is_redone_once() -> None:
    class Rambling(SpeechStub):
        def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
            good = super().synthesize(request)
            return good if len(self.requests) > 1 else replace_audio(good, np.zeros(24000 * 30, np.float32))

    def replace_audio(result: SynthesisResult, audio: np.ndarray) -> SynthesisResult:
        return SynthesisResult(audio, result.sample_rate, result.engine_id)

    adapter = Rambling("chatterbox_v3")
    result = synthesize_plausible(adapter, SynthesisRequest(text="Обычная короткая фраза для проверки."))
    assert len(adapter.requests) == 2
    assert result.audio.size < 24000 * 5
    assert adapter.requests[0].seed != adapter.requests[1].seed


def test_casting_by_text_and_names(studio) -> None:
    svc, _ = studio
    assert speaker_gender("Я вчера купила цветы, и я рада.") == "f"
    assert speaker_gender("Я вчера пошёл в лес.") == "m"
    assert speaker_gender("Река впадает в море.") is None
    assert text_style("Монстр вышел из тени, начинается битва.") == "trailer"
    assert text_style("Жила-была царевна.") == "story"
    assert [character_gender(n) for n in ("Анна", "Виктор", "Илья", "Спикер 1")] == ["f", "m", "m", None]

    cast = svc.voices.cast_characters(["Анна", "Виктор", "Мария"], STUDIO_VOICES)
    genders = {v.voice_id: v.gender for v in STUDIO_VOICES}
    assert [genders[cast[n]] for n in ("Анна", "Виктор", "Мария")] == ["f", "m", "f"]
    assert len(set(cast.values())) == 3


def test_dialogue_marks_which_emotions_were_set_by_hand() -> None:
    lines = parse_dialogue_script("Анна: [злой] Уходи отсюда!\nВиктор: Хорошо, ухожу.\nАнна: [авто] Ура, свобода!")
    assert [(ln.emotion, ln.emotion_is_tagged) for ln in lines] == [("angry", True), ("calm", False), ("calm", False)]


def test_voice_gender_by_pitch() -> None:
    def voice(f0: float) -> np.ndarray:
        t = np.arange(48000) / 24000
        return sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 9)).astype(np.float32) * 0.2

    assert voice_gender(voice(110.0), 24000) == "m"
    assert voice_gender(voice(220.0), 24000) == "f"
    assert voice_gender(np.zeros(48000, np.float32), 24000) is None


def test_uv_resolves_versions_and_drops_cuda_stack(monkeypatch, tmp_path: Path) -> None:
    def fake_run(cmd, **_):
        assert cmd[1:3] == ["pip", "compile"]
        return subprocess.CompletedProcess(cmd, 0, "numpy==2.5.0\ntorch==2.16.0\nnvidia-cublas==13.4\ntorch-stoi==0.2.3\n", "")

    monkeypatch.setattr(env_module.shutil, "which", lambda name: "/usr/bin/uv")
    monkeypatch.setattr(env_module.subprocess, "run", fake_run)
    assert IsolatedEnvManager._resolve_with_uv(["numpy"], tmp_path / "c.txt") == ["numpy==2.5.0", "torch-stoi==0.2.3"]


def test_background_warm_up_and_synthesis_do_not_install_twice(monkeypatch, tmp_path: Path) -> None:
    cfg = StudioConfig(root_dir=tmp_path / "home", cache_dir=tmp_path / "cache", envs_dir=tmp_path / "envs")
    cfg.ensure_directories()
    installs: list[str] = []

    def slow_install(self, target_dir, packages) -> None:
        installs.append(target_dir.parent.name)
        time.sleep(0.2)

    monkeypatch.setattr(IsolatedEnvManager, "_install_with_dependencies", slow_install)
    monkeypatch.setattr(IsolatedEnvManager, "_pip_install_target", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(IsolatedEnvManager, "_probe_error", lambda self, name: None)
    monkeypatch.setattr(StudioConfig, "require_disk_space", lambda self, *a, **k: None)
    threads = [
        threading.Thread(target=IsolatedEnvManager(cfg).ensure_installed, args=("chatterbox",)) for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert installs == ["chatterbox"]


def test_user_sees_that_the_model_is_still_loading(tmp_path: Path) -> None:
    class SlowLoad(SpeechStub):
        def load(self, progress_cb=None) -> None:
            started.set()
            time.sleep(0.3)
            self.is_loaded = True

    started = threading.Event()
    cfg = StudioConfig(root_dir=tmp_path / "home", cache_dir=tmp_path / "cache", envs_dir=tmp_path / "envs")
    cfg.ensure_directories()
    manager = ModelManager(cfg)
    manager.register(SlowLoad("chatterbox_v3"))
    warm_up = threading.Thread(target=manager.acquire, args=("chatterbox_v3",))
    warm_up.start()
    started.wait(5)
    messages: list[str] = []
    assert manager.acquire("chatterbox_v3", messages.append).is_loaded
    warm_up.join()
    assert messages == ["Модель ещё загружается, озвучка начнётся сразу после этого..."]


def test_new_user_starts_with_the_fast_engine(studio) -> None:
    from voice_studio.ui.app import _default_engine

    svc, _ = studio
    assert _default_engine(svc) == "chatterbox_v3"


def test_worker_ignores_kernels_package_from_colab(tmp_path: Path) -> None:
    """Свежий kernels из общей среды роняет импорт старой transformers внутри окружения модели."""
    (tmp_path / "kernels.py").write_text("raise ValueError('несовместимая версия')", encoding="utf-8")
    (tmp_path / "model.py").write_text(
        "try:\n    import kernels\nexcept ImportError:\n    pass\n"
        "class Backend:\n    def load(self): pass\n",
        encoding="utf-8",
    )
    root = Path(env_module.__file__).resolve().parents[2]
    res = subprocess.run(
        [sys.executable, "-m", "voice_studio.core.worker"],
        input='{"action": "init", "adapter_module": "model", "backend_class": "Backend"}\n{"action": "shutdown"}\n',
        env={**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{root}"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert '"result": "loaded"' in res.stdout, res.stdout
