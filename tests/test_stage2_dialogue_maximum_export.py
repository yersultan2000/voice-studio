"""Тесты этапа 2: диалоги «Имя: [эмоция] реплика», наборы эмоций, режим «Максимум» (4 дубля) и экспорт WAV/MP3/SRT/ZIP."""

from __future__ import annotations

import json
import math
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest, SynthesisResult
from voice_studio.adapters.speaker_sim import compute_acoustic_voice_embedding, cosine_similarity
from voice_studio.adapters.whisper_asr import TranscriptionResult
from voice_studio.config import StudioConfig
from voice_studio.dialogue.parser import extract_characters, parse_dialogue_script
from voice_studio.export.exporter import SubtitleCue, build_srt_content, format_srt_timestamp
from voice_studio.quality.take_selector import (
    TakeCandidate,
    evaluate_transcript_accuracy,
    select_best_take,
)
from voice_studio.services.dialogue_service import DialogueService
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.voices.library import ConsentRequiredError


def _make_wave(duration_sec: float, freq_hz: float, sr: int = 24000) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    return (
        0.22 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.10 * np.sin(2.0 * math.pi * (freq_hz * 2.0) * t)
    ).astype(np.float32)


class _TrackingTTSAdapter(BaseTTSAdapter):
    env_name = None
    estimated_vram_gb = 0.2

    def __init__(self, adapter_id: str, manager_ref, freq_hz: float = 185.0) -> None:
        self.adapter_id = adapter_id
        self.display_name = f"Track {adapter_id}"
        self._mgr = manager_ref
        self.freq_hz = freq_hz
        self._loaded = False
        self.requests: list[SynthesisRequest] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        # Проверяем, что перед загрузкой нового адаптера все остальные уже выгружены
        for other_id in self._mgr.list_registered():
            if other_id != self.adapter_id:
                other = self._mgr._adapters[other_id]
                assert not other.is_loaded, f"В памяти одновременно {self.adapter_id} и {other_id}!"
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        assert self._loaded
        self.requests.append(request)
        dur = 0.7 + 0.1 * ((request.seed or 0) % 4)
        hz = self.freq_hz + ((request.seed or 0) % 50)
        return SynthesisResult(audio=_make_wave(dur, hz), sample_rate=24000, engine_id=self.adapter_id)


class _TrackingWhisperAdapter:
    adapter_id = "faster_whisper"
    display_name = "Track Whisper"
    env_name = None
    estimated_vram_gb = 0.2

    def __init__(self, manager_ref, take_transcripts: dict[int, str]) -> None:
        self._mgr = manager_ref
        self.take_transcripts = take_transcripts
        self._loaded = False
        self.calls = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        for other_id in self._mgr.list_registered():
            if other_id != self.adapter_id:
                other = self._mgr._adapters[other_id]
                assert not other.is_loaded, f"TTS не выгружен перед загрузкой Whisper ({other_id})!"
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def transcribe(self, audio_path: str | Path, **kwargs) -> TranscriptionResult:
        assert self._loaded
        self.calls += 1
        name = Path(audio_path).stem  # e.g. line_0000_take_2 or chunk_0000_take_2
        take_num = int(name.split("_take_")[-1])
        return TranscriptionResult(text=self.take_transcripts[take_num], language="ru")


class _TrackingSimAdapter:
    adapter_id = "speaker_sim"
    display_name = "Track ECAPA"
    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self, manager_ref, scores: list[float]) -> None:
        self._mgr = manager_ref
        self.scores = scores
        self._loaded = False
        self.last_reference_wavs: list[str | None] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        for other_id in self._mgr.list_registered():
            if other_id != self.adapter_id:
                other = self._mgr._adapters[other_id]
                assert not other.is_loaded, f"Whisper не выгружен перед загрузкой ECAPA ({other_id})!"
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def score_takes(self, candidate_wavs: list[str | Path], *, reference_wav=None) -> list[float]:
        assert self._loaded
        self.last_reference_wavs.append(str(reference_wav) if reference_wav else None)
        return self.scores[: len(candidate_wavs)]


def test_dialogue_parser_emotions_multiline_and_clean_subtitles() -> None:
    script = """
    # Сцена у ворот
    Анна: [радостный] Привет! Я принесла з+амок и ключи. [пауза 0.7с]
    Виктор: [злой] Ты опоздала на 15 минут!
    Мы чуть не закрыли студию.
    [шёпот] Анна: Только не кричи, идёт запись.
    Ведущий: Спокойная реплика без тега.
    """
    lines = parse_dialogue_script(script)
    assert len(lines) == 4
    assert extract_characters(lines) == ["Анна", "Виктор", "Ведущий"]

    assert lines[0].speaker == "Анна"
    assert lines[0].emotion == "happy"
    assert lines[0].pause_after_ms == 700
    assert "радостный" not in lines[0].subtitle_text.lower()
    assert "+" not in lines[0].subtitle_text
    assert "замок и ключи" in lines[0].subtitle_text

    assert lines[1].speaker == "Виктор"
    assert lines[1].emotion == "angry"
    assert "Мы чуть не закрыли студию." in lines[1].subtitle_text
    assert "злой" not in lines[1].subtitle_text.lower()

    assert lines[2].emotion == "whisper"
    assert "шёпот" not in lines[2].subtitle_text.lower()

    assert lines[3].emotion == "calm"


def test_whisper_word_alignment_handles_yo_numbers_and_rejects_missing_extra() -> None:
    # 1. Whisper часто пишет цифры "15%" и "е" вместо "ё" — это точное совпадение (0 ошибок)
    exact = evaluate_transcript_accuracy(
        "Ещё пятнадцать процентов готово",
        "Еще 15% готово!",
        language="ru",
    )
    assert exact.passed is True
    assert exact.missing_words == 0 and exact.extra_words == 0 and exact.substituted_words == 0

    # 2. Пропущенное слово -> отбраковка
    dropped = evaluate_transcript_accuracy(
        "Проверяем чёткость дикции и глубину тембра",
        "Проверяем четкость и глубину тембра",
        language="ru",
    )
    assert dropped.passed is False
    assert dropped.missing_words == 1

    # 3. Лишнее слово (галлюцинация) -> отбраковка
    extra = evaluate_transcript_accuracy(
        "Короткая точная фраза",
        "Короткая точная фраза подпишись",
        language="ru",
    )
    assert extra.passed is False
    assert extra.extra_words == 1


def test_select_best_take_filters_bad_words_and_ranks_by_similarity() -> None:
    takes = [
        TakeCandidate(1, "t1.wav", 1.2, -14.0, 1, missing_words=1, passed_word_check=False, voice_similarity=0.99),
        TakeCandidate(2, "t2.wav", 1.3, -14.0, 2, extra_words=1, passed_word_check=False, voice_similarity=0.98),
        TakeCandidate(3, "t3.wav", 1.2, -14.0, 3, passed_word_check=True, voice_similarity=0.81),
        TakeCandidate(4, "t4.wav", 1.2, -14.0, 4, passed_word_check=True, voice_similarity=0.92),
    ]
    winner = select_best_take(takes)
    assert winner == 3  # индекс 3 -> Дубль 4
    assert takes[3].is_selected is True
    assert not takes[0].is_selected and not takes[1].is_selected


def test_acoustic_voice_embedding_similarity() -> None:
    low_a = _make_wave(1.5, 130.0)
    low_b = _make_wave(1.5, 132.0)
    high_c = _make_wave(1.5, 340.0)

    emb_a = compute_acoustic_voice_embedding(low_a, 24000)
    emb_b = compute_acoustic_voice_embedding(low_b, 24000)
    emb_c = compute_acoustic_voice_embedding(high_c, 24000)

    assert cosine_similarity(emb_a, emb_b) > cosine_similarity(emb_a, emb_c)


def test_character_emotions_maximum_mode_single_vram_regen_and_exports(tmp_path: Path) -> None:
    cfg = StudioConfig(
        root_dir=tmp_path / "drive",
        cache_dir=tmp_path / "cache",
        envs_dir=tmp_path / "envs",
        min_free_gb=0.02,
    )
    cfg.ensure_directories()
    svc = StudioTTSService(config=cfg, register_default_adapters=False)

    tts_custom = _TrackingTTSAdapter("qwen_custom", svc.model_manager, freq_hz=180.0)
    tts_base = _TrackingTTSAdapter("qwen_base", svc.model_manager, freq_hz=210.0)
    whisper_ad = _TrackingWhisperAdapter(
        svc.model_manager,
        {
            1: "Стоп сигнал",               # пропущено слово "тревоги"
            2: "Стоп сигнал тревоги лишнее", # лишнее слово
            3: "Стоп сигнал тревоги",        # 100% слов
            4: "Стоп сигнал тревоги",        # 100% слов + максимальное сходство
        },
    )
    sim_ad = _TrackingSimAdapter(svc.model_manager, [0.97, 0.95, 0.79, 0.94])

    for ad in (tts_custom, tts_base, whisper_ad, sim_ad):
        svc.model_manager.register(ad)

    # Создаём клонированного персонажа с 3 эмоциями: спокойный, злой, шёпот
    calm_src = tmp_path / "calm.wav"
    angry_src = tmp_path / "angry.wav"
    whisper_src = tmp_path / "whisper.wav"
    sf.write(str(calm_src), _make_wave(6.0, 150.0), 24000)
    sf.write(str(angry_src), _make_wave(4.5, 195.0), 24000)
    sf.write(str(whisper_src), _make_wave(4.5, 140.0), 24000)

    char_profile, _ = svc.clone_voice(
        name="Командир",
        sample_audio_path=calm_src,
        consent_confirmed=True,
    )
    with pytest.raises(ConsentRequiredError):
        svc.voices.set_emotion_sample(char_profile.voice_id, "angry", angry_src, consent_confirmed=False)

    svc.voices.set_emotion_sample(char_profile.voice_id, "angry", angry_src, consent_confirmed=True)
    svc.voices.set_emotion_sample(char_profile.voice_id, "whisper", whisper_src, consent_confirmed=True)

    dlg = DialogueService(svc)
    script = (
        "Оператор: [спокойный] Стоп, сигнал тревоги!\n"
        "Командир: [злой] Стоп, сигнал тревоги!\n"
        "Командир: [шёпот] Стоп, сигнал тревоги!\n"
    )
    proj = dlg.prepare_project(
        script_text=script,
        title="Боевая тревога",
        character_voices={"Оператор": "builtin_serena", "Командир": char_profile.voice_id},
        engine="qwen_custom",
        language="ru",
        quality_mode="maximum",
    )
    has_ffmpeg = shutil.which("ffmpeg") is not None
    proj = dlg.synthesize_project(proj.project_id, export_mp3=has_ffmpeg)

    # 1. Проверяем 4 дубля и выбор дубля №4 на каждой реплике
    assert len(proj.lines) == 3
    for ln in proj.lines:
        assert len(ln.takes) == 4
        assert ln.selected_take_number == 4
        assert not ln.takes[0].passed_word_check
        assert not ln.takes[1].passed_word_check
        assert ln.takes[2].passed_word_check and ln.takes[3].passed_word_check

    # 2. Проверяем, что [злой] включил emotion_angry.wav, а [шёпот] — emotion_whisper.wav, и теги не озвучены
    base_refs = [Path(r.reference_wav).name for r in tts_base.requests if r.reference_wav]
    assert "emotion_angry.wav" in base_refs
    assert "emotion_whisper.wav" in base_refs
    assert all("злой" not in r.text.lower() and "шёпот" not in r.text.lower() for r in tts_base.requests)

    # 3. Ручное переключение на резервный дубль №3 для второй реплики
    proj = dlg.select_line_take(proj.project_id, 1, 3)
    assert proj.lines[1].selected_take_number == 3

    # 4. Перегенерация только одной реплики (№0) без пересчёта реплик №1 и №2
    tts_custom.requests.clear()
    tts_base.requests.clear()
    proj = dlg.regenerate_line(proj.project_id, 0, quality_mode="fast")
    assert len(tts_custom.requests) == 1
    assert len(tts_base.requests) == 0

    # 5. Проверяем экспорт WAV, SRT, ZIP (и MP3 при наличии ffmpeg)
    assert Path(proj.master_wav_path).exists()
    assert abs(proj.master_lufs - (-14.0)) <= 0.8
    if has_ffmpeg:
        assert Path(proj.master_mp3_path).exists()

    srt_content = Path(proj.srt_path).read_text(encoding="utf-8")
    assert "00:00:00,000 -->" in srt_content
    assert "Оператор: Стоп, сигнал тревоги!" in srt_content
    assert "[злой]" not in srt_content and "[шёпот]" not in srt_content

    with zipfile.ZipFile(proj.zip_path) as zf:
        names = set(zf.namelist())
        assert "master.wav" in names
        assert "subtitles.srt" in names
        assert "manifest.json" in names
        assert any(n.startswith("lines/001_") for n in names)
        assert any(n.startswith("takes/line_002_") for n in names)
        manifest_data = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest_data["project_id"] == proj.project_id


def test_single_tts_maximum_mode_and_srt_formatting(tmp_path: Path) -> None:
    assert format_srt_timestamp(3723.45) == "01:02:03,450"
    srt = build_srt_content([SubtitleCue(1, 0.0, 1.85, "Привет, мир!", speaker="Диктор")])
    assert "00:00:00,000 --> 00:00:01,850\nДиктор: Привет, мир!" in srt

    cfg = StudioConfig(
        root_dir=tmp_path / "drive_tts",
        cache_dir=tmp_path / "cache_tts",
        envs_dir=tmp_path / "envs_tts",
        min_free_gb=0.02,
    )
    cfg.ensure_directories()
    svc = StudioTTSService(config=cfg, register_default_adapters=False)
    svc.model_manager.register(_TrackingTTSAdapter("qwen_custom", svc.model_manager))
    svc.model_manager.register(
        _TrackingWhisperAdapter(
            svc.model_manager,
            {1: "Чистая проверка", 2: "Чистая", 3: "Чистая проверка", 4: "Чистая проверка"},
        )
    )
    svc.model_manager.register(_TrackingSimAdapter(svc.model_manager, [0.80, 0.99, 0.91, 0.85]))

    out = svc.synthesize_text(
        "Чистая проверка.",
        voice_id="builtin_ryan",
        engine="qwen_custom",
        language="ru",
        quality_mode="maximum",
    )
    assert out.takes is not None and len(out.takes) == 4
    # Дубль 2 имел сходство 0.99, но пропустил слово "проверка" -> должен победить Дубль 3 (0.91)
    assert out.takes[2].is_selected is True
