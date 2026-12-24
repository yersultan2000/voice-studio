"""Автотесты этапа 4: полный конвейер дубляжа видео (распознавание -> редактируемый перевод -> укладка -> MP4)."""

from __future__ import annotations

import math
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_studio.adapters.translator import (
    BaseTranslatorAdapter,
    TranslationSegmentInput,
    _clean_llm_json_lines,
    estimate_target_char_budget,
)
from voice_studio.adapters.voice_isolator import (
    BaseVoiceIsolatorAdapter,
    IsolationRequest,
    IsolationResult,
)
from voice_studio.adapters.whisper_asr import (
    TranscriptionResult,
    TranscriptSegment,
    TranscriptWord,
)
from voice_studio.audio.media import probe_media_info
from voice_studio.config import StudioConfig
from voice_studio.core.env_manager import ENV_SPECS
from voice_studio.dubbing.time_align import (
    build_dubbed_voice_timeline,
    fit_speech_to_timeslot,
    mix_voice_with_background,
)
from voice_studio.services.dubbing_service import DubbingService
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.ui.app import build_gradio_app
from voice_studio.verification import _SyntheticTestAdapter


def _make_cfg(tmp_path: Path) -> StudioConfig:
    cfg = StudioConfig(
        root_dir=tmp_path / "drive_root",
        cache_dir=tmp_path / "cache",
        envs_dir=tmp_path / "envs",
        min_free_gb=0.01,
    )
    cfg.ensure_directories()
    return cfg


def _make_two_speaker_video_or_wav(tmp_path: Path) -> Path:
    """Создаёт реальный тестовый MP4 с 2 говорящими и фоновой музыкой (или WAV, если нет ffmpeg)."""
    sr = 24000
    t1 = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    t2 = np.linspace(0.0, 2.7, int(sr * 2.7), endpoint=False, dtype=np.float32)
    # Спикер 1 (баритон 118 Гц) и Спикер 2 (женский 270 Гц) + тихая фоновая гармоническая подложка
    s1 = (0.28 * np.sin(2.0 * math.pi * 118.0 * t1) + 0.18 * np.sin(2.0 * math.pi * 472.0 * t1)).astype(np.float32)
    s2 = (0.28 * np.sin(2.0 * math.pi * 270.0 * t2) + 0.18 * np.sin(2.0 * math.pi * 2300.0 * t2)).astype(np.float32)
    full_voice = np.concatenate([s1, np.zeros(int(sr * 0.4), dtype=np.float32), s2])

    t_all = np.linspace(0.0, full_voice.size / sr, full_voice.size, endpoint=False, dtype=np.float32)
    bg_music = (0.05 * np.sin(2.0 * math.pi * 220.0 * t_all)).astype(np.float32)
    mix = np.clip(full_voice + bg_music, -0.95, 0.95)

    wav_path = tmp_path / "source_en.wav"
    sf.write(str(wav_path), mix, sr, subtype="PCM_16")

    if shutil.which("ffmpeg") is None:
        return wav_path

    mp4_path = tmp_path / "source_en_video.mp4"
    dur = round(full_voice.size / float(sr), 2)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x180:rate=24:duration={dur}",
            "-i",
            str(wav_path),
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(mp4_path),
        ],
        check=True,
        timeout=90,
    )
    return mp4_path


class _MockIsolator(BaseVoiceIsolatorAdapter):
    adapter_id = "mel_band_roformer"
    display_name = "Mock RoFormer"
    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def isolate(self, request: IsolationRequest) -> IsolationResult:
        assert self._loaded
        raw, sr = sf.read(request.source_wav_path, dtype="float32", always_2d=True)
        sf.write(request.vocals_output_path, raw * 0.85, int(sr), subtype="PCM_16")
        sf.write(request.background_output_path, raw * 0.15, int(sr), subtype="PCM_16")
        return IsolationResult(
            vocals_wav_path=Path(request.vocals_output_path),
            background_wav_path=Path(request.background_output_path),
            sample_rate=int(sr),
            duration_sec=round(raw.shape[0] / float(sr), 3),
            engine_id=self.adapter_id,
        )


class _MockEnglishWhisper:
    adapter_id = "faster_whisper"
    display_name = "Mock Whisper EN"
    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def transcribe(self, audio_path: str | Path, **kwargs) -> TranscriptionResult:
        assert self._loaded
        del audio_path, kwargs
        return TranscriptionResult(
            text="Welcome to our studio. Today we test automatic video dubbing.",
            language="en",
            duration_sec=5.6,
            segments=[
                TranscriptSegment(
                    start=0.10,
                    end=2.20,
                    text="Welcome to our studio.",
                    words=[
                        TranscriptWord("Welcome", 0.10, 0.70, 0.99),
                        TranscriptWord("to", 0.72, 0.95, 0.99),
                        TranscriptWord("our", 0.98, 1.35, 0.99),
                        TranscriptWord("studio.", 1.38, 2.20, 0.99),
                    ],
                ),
                TranscriptSegment(
                    start=2.95,
                    end=5.40,
                    text="Today we test automatic video dubbing.",
                    words=[
                        TranscriptWord("Today", 2.95, 3.40, 0.99),
                        TranscriptWord("we", 3.42, 3.65, 0.99),
                        TranscriptWord("test", 3.68, 4.10, 0.99),
                        TranscriptWord("automatic", 4.12, 4.70, 0.99),
                        TranscriptWord("video", 4.72, 5.05, 0.99),
                        TranscriptWord("dubbing.", 5.08, 5.40, 0.99),
                    ],
                ),
            ],
        )


class _MockQwenTranslator(BaseTranslatorAdapter):
    adapter_id = "qwen_translate"
    display_name = "Mock Qwen3-4B Translator"
    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self) -> None:
        self._loaded = False
        self.calls = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def translate_segments(
        self,
        segments: list[TranslationSegmentInput],
        *,
        source_lang: str,
        target_lang: str,
    ) -> list[str]:
        assert self._loaded
        assert source_lang == "en" and target_lang == "ru"
        self.calls += 1
        table = {
            "Welcome to our studio.": "Добро пожаловать в нашу студию.",
            "Today we test automatic video dubbing.": "Сегодня проверяем автоматический дубляж видео.",
        }
        return [table.get(s.text, f"Перевод: {s.text}") for s in segments]


def test_translator_llm_parser_and_char_budget() -> None:
    assert "llm_translate" in ENV_SPECS
    assert estimate_target_char_budget(2.0, "ru") >= 24

    raw_json = '<think>думаем</think>\n```json\n[{"id": 0, "translation": "Привет!"}, {"id": 1, "translation": "Поехали."}]\n```'
    parsed = _clean_llm_json_lines(raw_json, expected_count=2)
    assert parsed == {0: "Привет!", 1: "Поехали."}

    raw_numbered = "[0] Первая фраза\n[1] Вторая фраза"
    assert _clean_llm_json_lines(raw_numbered, expected_count=2) == {
        0: "Первая фраза",
        1: "Вторая фраза",
    }


def test_wsola_time_fitting_prevents_collision_with_next_segment() -> None:
    sr = 24000
    # Генерируем 3.6-секундную речь, которую нужно уложить в слот [1.00, 3.00], а следующая реплика стартует в 3.20!
    t = np.linspace(0.0, 3.6, int(sr * 3.6), endpoint=False, dtype=np.float32)
    long_speech = (0.25 * np.sin(2.0 * math.pi * 185.0 * t)).astype(np.float32)

    fit = fit_speech_to_timeslot(
        long_speech,
        sr,
        slot_start_sec=1.00,
        slot_end_sec=3.00,
        next_slot_start_sec=3.20,
        target_sr=sr,
    )
    assert fit.placed_start_sec == 1.00
    assert fit.placed_end_sec <= 3.18  # Строго до начала следующей реплики (3.20 - 0.03)
    assert fit.speed_ratio > 1.10

    # Проверяем sidechain-приглушение фона во время речи
    timeline = build_dubbed_voice_timeline([(fit.placed_start_sec, fit.audio)], total_duration_sec=4.5, sample_rate=sr)
    bg_stereo = np.full((int(sr * 4.5), 2), 0.12, dtype=np.float32)
    mixed, mix_sr = mix_voice_with_background(
        timeline,
        sr,
        bg_stereo,
        sr,
        background_gain_db=0.0,
        ducking_db=-8.0,
    )
    assert mix_sr == sr and mixed.shape[1] == 2
    assert float(np.max(np.abs(mixed))) <= 0.90  # <= -1.0 dBTP


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required for full MP4 dubbing test")
def test_full_video_dubbing_pipeline_editable_translation_resume_and_mp4(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = StudioTTSService(config=cfg, register_default_adapters=False)

    iso_mock = _MockIsolator()
    whisper_mock = _MockEnglishWhisper()
    tr_mock = _MockQwenTranslator()
    tts_mock = _SyntheticTestAdapter("qwen_custom", "Mock Qwen TTS", freq_hz=195.0)

    svc.model_manager.register(iso_mock)
    svc.model_manager.register(whisper_mock)
    svc.model_manager.register(tr_mock)
    svc.model_manager.register(tts_mock)

    dub = DubbingService(svc)
    src_mp4 = _make_two_speaker_video_or_wav(tmp_path)

    # ФАЗА 1: Видео -> изоляция фона -> распознавание + 2 спикера -> перевод Qwen3-4B (строго 1 модель в VRAM!)
    proj = dub.analyze_and_translate_video(
        src_mp4,
        title="Тест дубляжа EN->RU",
        source_lang="en",
        target_lang="ru",
        separate_background=True,
    )
    assert len(proj.segments) == 2
    assert len(proj.speaker_voices) == 2
    assert not iso_mock.is_loaded and not whisper_mock.is_loaded and tr_mock.is_loaded
    assert "Добро пожаловать в нашу студию." in proj.to_editable_script()

    # ФАЗА 2: Пользователь вручную правит перевод второй реплики и ставит эмоцию [радостный]
    edited_lines = proj.to_editable_script().splitlines()
    edited_lines[1] = "[00:02.95 - 00:05.40] Спикер 2: [радостный] Сегодня мы тестируем дубляж с телефона!"
    proj, pending_cnt = dub.save_user_edits(
        proj.project_id,
        edited_script="\n".join(edited_lines),
    )
    assert pending_cnt == 2
    assert proj.segments[1].emotion == "happy"
    assert proj.segments[1].translated_text == "Сегодня мы тестируем дубляж с телефона!"

    # ФАЗА 3: Озвучка с подгонкой по времени + микс с оригинальным фоном + сборка MP4
    proj = dub.synthesize_and_mux(proj.project_id, only_pending=True, export_mp3=True)
    assert not tr_mock.is_loaded and tts_mock.is_loaded
    assert tts_mock.calls == 2

    mp4_out = Path(proj.dubbed_video_mp4_path)
    assert mp4_out.exists() and mp4_out.stat().st_size > 1000
    probed = probe_media_info(mp4_out)
    assert probed.has_video and probed.has_audio
    assert abs(probed.duration_sec - proj.video_duration_sec) < 0.6

    # Проверяем, что тег эмоции [радостный] не попал в озвучку и не попал в субтитры SRT
    assert all("радостный" not in req.text.lower() for req in tts_mock.seen_requests)
    srt_txt = Path(proj.dubbed_srt_path).read_text(encoding="utf-8")
    assert "Сегодня мы тестируем дубляж с телефона!" in srt_txt
    assert "радостный" not in srt_txt.lower()

    with zipfile.ZipFile(proj.zip_bundle_path) as zf:
        z_names = set(zf.namelist())
    assert {"dubbed_video.mp4", "dubbed_mix.wav", "background_stem.wav", "dubbed.srt", "original.srt"}.issubset(z_names)

    # ФАЗА 4: Имитируем обрыв Google Colab после 1-го сегмента — проверяем докачку только 2-го сегмента!
    reloaded = dub.store.load(proj.project_id)
    Path(reloaded.segments[1].fitted_wav_path).unlink(missing_ok=True)
    reloaded.segments[1].status = "pending"
    dub.store.save(reloaded)

    tts_mock.calls = 0
    resumed = dub.synthesize_and_mux(proj.project_id, only_pending=True, export_mp3=False)
    assert tts_mock.calls == 1  # Первый сегмент взят с Google Drive без повторного синтеза!
    assert Path(resumed.dubbed_video_mp4_path).exists()


def test_dubbing_maximum_mode_take_selection_and_resume_without_ffmpeg(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = StudioTTSService(config=cfg, register_default_adapters=False)

    iso_mock = _MockIsolator()
    whisper_mock = _MockEnglishWhisper()
    tr_mock = _MockQwenTranslator()
    tts_mock = _SyntheticTestAdapter("qwen_custom", "Mock Qwen TTS", freq_hz=195.0)

    class _MockSim:
        adapter_id = "speaker_sim"
        display_name = "Mock ECAPA"
        env_name = None
        estimated_vram_gb = 0.1

        def __init__(self) -> None:
            self._loaded = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def load(self, progress_cb=None) -> None:
            self._loaded = True

        def unload(self) -> None:
            self._loaded = False

        def score_takes(self, paths: list[str], reference_wav: str | None = None) -> list[float]:
            assert self._loaded
            del reference_wav
            return [0.71, 0.89, 0.94, 0.80][: len(paths)]

    sim_mock = _MockSim()
    svc.model_manager.register(iso_mock)
    svc.model_manager.register(whisper_mock)
    svc.model_manager.register(tr_mock)
    svc.model_manager.register(tts_mock)
    svc.model_manager.register(sim_mock)

    dub = DubbingService(svc)
    src_wav = _make_two_speaker_video_or_wav(tmp_path)

    proj = dub.analyze_and_translate_video(
        src_wav,
        title="Тест Максимум без ffmpeg",
        source_lang="en",
        target_lang="ru",
        quality_mode="maximum",
        separate_background=True,
    )
    assert len(proj.segments) == 2

    edited_lines = proj.to_editable_script().splitlines()
    edited_lines[0] = "[00:00.10 - 00:02.20] Спикер 1: [спокойный] Добро пожаловать в студию дубляжа!"
    proj, pending_cnt = dub.save_user_edits(proj.project_id, edited_script="\n".join(edited_lines))
    assert pending_cnt == 2

    proj = dub.synthesize_and_mux(proj.project_id, only_pending=True, export_mp3=False, mux_video=False)
    assert tts_mock.calls == 8  # 2 сегмента * 4 дубля в режиме «Максимум»
    assert all(len(s.takes) == 4 for s in proj.segments)
    assert proj.segments[0].selected_take_number == 3  # Дубль №3 получил высшее сходство 0.94
    assert Path(proj.dubbed_audio_wav_path).exists()
    assert Path(proj.dubbed_srt_path).exists()
    assert Path(proj.zip_bundle_path).exists()

    # Ручное переключение дубля (с 3 на 2) и перегенерация одной реплики
    proj = dub.select_segment_take(proj.project_id, 0, 2, export_mp3=False, mux_video=False)
    assert proj.segments[0].selected_take_number == 2

    tts_mock.calls = 0
    proj = dub.regenerate_segment(
        proj.project_id,
        1,
        new_translation="Вторая реплика обновлена вручную.",
        new_emotion="angry",
        quality_mode="fast",
        export_mp3=False,
        mux_video=False,
    )
    assert tts_mock.calls == 1
    assert proj.segments[1].emotion == "angry"
    assert "Вторая реплика обновлена вручную." in Path(proj.dubbed_srt_path).read_text(encoding="utf-8")


def test_stage4_gradio_ui_builds_cleanly(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = StudioTTSService(config=cfg, register_default_adapters=False)
    app = build_gradio_app(svc)
    assert app is not None
