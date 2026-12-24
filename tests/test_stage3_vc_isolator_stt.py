"""Автотесты этапа 3: Voice Changer, Voice Isolator, Speech-to-Text с таймкодами слов, диаризацией и SRT."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_studio.adapters.speaker_sim import compute_acoustic_voice_embedding
from voice_studio.adapters.voice_changer import (
    BaseVCAdapter,
    ChatterboxVCWorkerBackend,
    OpenVoiceV2WorkerBackend,
    VoiceChangeRequest,
    VoiceChangeResult,
)
from voice_studio.adapters.voice_isolator import (
    BaseVoiceIsolatorAdapter,
    DemucsV4WorkerBackend,
    IsolationRequest,
    IsolationResult,
    MelBandRoFormerWorkerBackend,
)
from voice_studio.adapters.whisper_asr import (
    TranscriptionResult,
    TranscriptSegment,
    TranscriptWord,
)
from voice_studio.audio.media import (
    extract_audio_to_wav,
    split_audio_at_silences,
    stitch_chunks_with_crossfade,
)
from voice_studio.audio.postprocess import measure_integrated_lufs
from voice_studio.config import StudioConfig
from voice_studio.core.env_manager import ENV_SPECS
from voice_studio.services.audio_tools_service import AudioToolsService
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.stt.diarizer import cluster_speaker_embeddings, diarize_transcription
from voice_studio.ui.app import build_gradio_app
from voice_studio.verification import _SyntheticTestAdapter
from voice_studio.voices.library import ConsentRequiredError


def _make_cfg(tmp_path: Path) -> StudioConfig:
    cfg = StudioConfig(
        root_dir=tmp_path / "drive_root",
        cache_dir=tmp_path / "cache",
        envs_dir=tmp_path / "envs",
        min_free_gb=0.01,
    )
    cfg.ensure_directories()
    return cfg


def _write_formant_voice(
    path: Path,
    *,
    duration_sec: float,
    f0_hz: float,
    formant_hz: float,
    sr: int = 24000,
) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    env = (0.6 + 0.35 * np.sin(2.0 * math.pi * 3.0 * t)).astype(np.float32)
    sig = (
        0.25 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.22 * np.sin(2.0 * math.pi * formant_hz * t)
        + 0.12 * np.sin(2.0 * math.pi * (formant_hz * 1.7) * t)
    ) * env
    sig = np.clip(sig, -0.95, 0.95).astype(np.float32)
    sf.write(str(path), sig, sr, subtype="PCM_16")
    return sig


class _ControlledVCAdapter(BaseVCAdapter):
    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self, adapter_id: str = "chatterbox_vc") -> None:
        self.adapter_id = adapter_id
        self.display_name = f"Controlled {adapter_id}"
        self._loaded = False
        self.seen_requests: list[VoiceChangeRequest] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def convert(self, request: VoiceChangeRequest) -> VoiceChangeResult:
        assert self._loaded, "VC вызван без load()"
        self.seen_requests.append(request)
        raw, sr = sf.read(request.source_wav_path, dtype="float32", always_2d=False)
        chunks = split_audio_at_silences(raw, int(sr), max_chunk_sec=22.0, min_chunk_sec=6.0)
        pieces = [seg * 0.85 for _, seg in chunks]
        stitched = stitch_chunks_with_crossfade(pieces, int(sr))
        dst = Path(request.output_wav_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), stitched, int(sr), subtype="PCM_16")
        return VoiceChangeResult(
            wav_path=dst,
            sample_rate=int(sr),
            duration_sec=round(stitched.size / float(sr), 3),
            chunks_converted=len(pieces),
            engine_id=self.adapter_id,
        )


class _ControlledIsolatorAdapter(BaseVoiceIsolatorAdapter):
    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self, adapter_id: str = "mel_band_roformer") -> None:
        self.adapter_id = adapter_id
        self.display_name = f"Controlled {adapter_id}"
        self._loaded = False
        self.calls = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def isolate(self, request: IsolationRequest) -> IsolationResult:
        assert self._loaded, "Isolator вызван без load()"
        self.calls += 1
        raw, sr = sf.read(request.source_wav_path, dtype="float32", always_2d=True)
        vocals = raw * 0.75
        bg = raw * 0.25
        sf.write(request.vocals_output_path, vocals, int(sr), subtype="PCM_16")
        sf.write(request.background_output_path, bg, int(sr), subtype="PCM_16")
        return IsolationResult(
            vocals_wav_path=Path(request.vocals_output_path),
            background_wav_path=Path(request.background_output_path),
            sample_rate=int(sr),
            duration_sec=round(raw.shape[0] / float(sr), 3),
            engine_id=self.adapter_id,
        )


class _WordTimestampWhisperMock:
    adapter_id = "faster_whisper"
    display_name = "Mock Word-Timestamp Whisper"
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
        seg1_words = [
            TranscriptWord("Добрый", 0.10, 0.55, 0.99),
            TranscriptWord("вечер,", 0.58, 1.15, 0.98),
            TranscriptWord("коллеги.", 1.20, 2.10, 0.99),
        ]
        seg2_words = [
            TranscriptWord("Привет!", 2.70, 3.30, 0.97),
            TranscriptWord("Начинаем", 3.35, 4.05, 0.99),
            TranscriptWord("эфир.", 4.10, 4.80, 0.98),
        ]
        seg3_words = [
            TranscriptWord("Отлично,", 5.40, 6.10, 0.99),
            TranscriptWord("микрофоны", 6.15, 6.95, 0.98),
            TranscriptWord("готовы.", 7.00, 7.70, 0.99),
        ]
        return TranscriptionResult(
            text="Добрый вечер, коллеги. Привет! Начинаем эфир. Отлично, микрофоны готовы.",
            language="ru",
            duration_sec=8.0,
            segments=[
                TranscriptSegment(start=0.10, end=2.10, text="Добрый вечер, коллеги.", words=seg1_words),
                TranscriptSegment(start=2.70, end=4.80, text="Привет! Начинаем эфир.", words=seg2_words),
                TranscriptSegment(start=5.40, end=7.70, text="Отлично, микрофоны готовы.", words=seg3_words),
            ],
        )


def test_stage3_env_specs_do_not_override_system_torch() -> None:
    for env_key in ("openvoice", "separator"):
        assert env_key in ENV_SPECS
        spec = ENV_SPECS[env_key]
        assert not any(p.startswith("torch==") or p == "torch" for p in spec.deps_packages)
        assert not any("onnx-weekly" in p for p in spec.deps_packages)


def test_long_audio_silence_splitting_and_crossfade_preserves_duration() -> None:
    sr = 24000
    # 52-секундная запись с отчётливыми паузами на 17.5 с и 35.0 с (превышает 30-секундный лимит s3tokenizer)
    t = np.linspace(0.0, 52.0, sr * 52, endpoint=False, dtype=np.float32)
    wave = (0.2 * np.sin(2.0 * math.pi * 185.0 * t)).astype(np.float32)
    wave[int(17.2 * sr) : int(17.9 * sr)] = 0.0
    wave[int(34.6 * sr) : int(35.3 * sr)] = 0.0

    chunks = split_audio_at_silences(wave, sr, max_chunk_sec=22.0, min_chunk_sec=6.0, overlap_sec=0.12)
    assert len(chunks) == 3
    for span, piece in chunks:
        assert piece.size / sr <= 22.25
        assert span.end_sec > span.start_sec

    stitched = stitch_chunks_with_crossfade([piece for _, piece in chunks], sr, crossfade_sec=0.12)
    assert abs((stitched.size / sr) - 52.0) < 0.25


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required for MP4 extraction test")
def test_extract_audio_from_mp4_video_container(tmp_path: Path) -> None:
    wav_src = tmp_path / "tone.wav"
    _write_formant_voice(wav_src, duration_sec=2.0, f0_hz=180.0, formant_hz=720.0)
    mp4_path = tmp_path / "clip.mp4"

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=160x90:d=2.0",
        "-i",
        str(wav_src),
        "-shortest",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(mp4_path),
    ]
    subprocess.run(cmd, check=True, timeout=60)

    out_wav, dur = extract_audio_to_wav(mp4_path, tmp_path / "extracted.wav", sample_rate=16000, mono=True)
    assert out_wav.exists()
    assert 1.8 <= dur <= 2.2
    data, sr = sf.read(str(out_wav), dtype="float32")
    assert sr == 16000 and data.ndim == 1


def test_voice_changer_consent_gate_vram_eviction_and_long_audio(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = StudioTTSService(config=cfg, register_default_adapters=False)

    qwen_mock = _SyntheticTestAdapter("qwen_custom", "Mock Qwen", freq_hz=180.0)
    vc_mock = _ControlledVCAdapter("chatterbox_vc")
    ov_mock = _ControlledVCAdapter("openvoice_v2")
    iso_mock = _ControlledIsolatorAdapter("mel_band_roformer")

    svc.model_manager.register(qwen_mock)
    svc.model_manager.register(vc_mock)
    svc.model_manager.register(ov_mock)
    svc.model_manager.register(iso_mock)

    tools = AudioToolsService(svc)

    # 1. Длинная 48-секундная запись пользователя
    src_48s = tmp_path / "my_recording_48s.wav"
    _write_formant_voice(src_48s, duration_sec=48.0, f0_hz=160.0, formant_hz=640.0)

    # 2. Образец чужого/своего голоса 7 сек — без галочки согласия должен блокироваться!
    custom_ref = tmp_path / "target_7s.wav"
    _write_formant_voice(custom_ref, duration_sec=7.0, f0_hz=230.0, formant_hz=1150.0)

    with pytest.raises(ConsentRequiredError):
        tools.change_voice(
            src_48s,
            custom_target_sample_path=custom_ref,
            consent_confirmed=False,
            engine="chatterbox_vc",
        )

    # 3. С галочкой согласия + предварительная изоляция шума + OpenVoice V2 -> строго 1 модель в VRAM
    out_custom = tools.change_voice(
        src_48s,
        custom_target_sample_path=custom_ref,
        consent_confirmed=True,
        engine="openvoice_v2",
        pre_isolate_input=True,
        export_mp3=False,
    )
    assert out_custom.wav_path.exists()
    assert out_custom.chunks_converted == 3
    assert iso_mock.calls == 1
    assert not iso_mock.is_loaded and ov_mock.is_loaded
    assert abs(measure_integrated_lufs(sf.read(str(out_custom.wav_path))[0], 24000) - (-14.0)) < 0.9

    # 4. Переключение на встроенный студийный голос Qwen CustomVoice:
    # автоматически синтезирует эталон через Qwen, выгружает Qwen и загружает Chatterbox VC
    out_lib = tools.change_voice(
        src_48s,
        target_voice_id="builtin_ryan",
        engine="chatterbox_vc",
        export_mp3=False,
    )
    assert out_lib.wav_path.exists()
    assert qwen_mock.calls == 1
    assert not qwen_mock.is_loaded and not ov_mock.is_loaded and vc_mock.is_loaded


def test_voice_isolator_outputs_clean_vocals_and_background(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = StudioTTSService(config=cfg, register_default_adapters=False)
    iso_mock = _ControlledIsolatorAdapter("mel_band_roformer")
    demucs_mock = _ControlledIsolatorAdapter("demucs_v4")
    svc.model_manager.register(iso_mock)
    svc.model_manager.register(demucs_mock)

    tools = AudioToolsService(svc)
    noisy_mix = tmp_path / "speech_and_music.wav"
    _write_formant_voice(noisy_mix, duration_sec=4.0, f0_hz=195.0, formant_hz=880.0)

    res = tools.isolate_voice(
        noisy_mix,
        engine="mel_band_roformer",
        normalize_vocals=True,
        export_mp3=False,
    )
    assert res.vocals_wav_path.exists()
    assert res.background_wav_path.exists()
    assert res.vocals_lufs is not None and abs(res.vocals_lufs - (-14.0)) < 0.9

    # Переключение на Demucs v4 выгружает Mel-Band-RoFormer из VRAM
    res2 = tools.isolate_voice(
        noisy_mix,
        engine="demucs_v4",
        normalize_vocals=False,
        export_mp3=False,
    )
    assert res2.vocals_wav_path.exists() and res2.background_wav_path.exists()
    assert not iso_mock.is_loaded and demucs_mock.is_loaded


def test_stt_word_timestamps_multi_speaker_diarization_and_srt_export(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = StudioTTSService(config=cfg, register_default_adapters=False)
    svc.model_manager.register(_WordTimestampWhisperMock())
    tools = AudioToolsService(svc)

    # Собираем 8-секундную запись с двумя отчётливо разными голосами:
    # 0.0..2.4с — Спикер А (низкий баритон 115 Гц / форманта 480 Гц)
    # 2.4..5.1с — Спикер Б (высокий женский 275 Гц / форманта 2350 Гц)
    # 5.1..8.0с — снова Спикер А (115 Гц / 480 Гц)
    sr = 16000
    a1 = _write_formant_voice(tmp_path / "a1.wav", duration_sec=2.4, f0_hz=115.0, formant_hz=480.0, sr=sr)
    b1 = _write_formant_voice(tmp_path / "b1.wav", duration_sec=2.7, f0_hz=275.0, formant_hz=2350.0, sr=sr)
    a2 = _write_formant_voice(tmp_path / "a2.wav", duration_sec=2.9, f0_hz=115.0, formant_hz=480.0, sr=sr)

    dialog_wav = tmp_path / "two_speakers.wav"
    sf.write(str(dialog_wav), np.concatenate([a1, b1, a2]), sr, subtype="PCM_16")

    out = tools.transcribe_and_diarize(
        dialog_wav,
        language="ru",
        num_speakers=None,  # Автоопределение числа говорящих!
        include_speaker_in_srt=True,
    )

    tr = out.transcript
    assert tr.speakers == ["Спикер 1", "Спикер 2"]
    assert len(tr.words) == 9
    assert len(tr.segments) == 3
    assert tr.segments[0].speaker == "Спикер 1"
    assert tr.segments[1].speaker == "Спикер 2"
    assert tr.segments[2].speaker == "Спикер 1"

    srt_text = out.srt_path.read_text(encoding="utf-8")
    assert "00:00:00,100 --> 00:00:02,100" in srt_text
    assert "Спикер 1: Добрый вечер, коллеги." in srt_text
    assert "Спикер 2: Привет! Начинаем эфир." in srt_text

    json_payload = json.loads(out.json_path.read_text(encoding="utf-8"))
    assert len(json_payload["words"]) == 9
    assert json_payload["words"][3]["speaker"] == "Спикер 2"

    dlg_script = tr.to_dialogue_script()
    assert "Спикер 1: [спокойный] Добрый вечер, коллеги." in dlg_script
    assert "Спикер 2: [спокойный] Привет! Начинаем эфир." in dlg_script


def test_single_speaker_monologue_is_not_over_split(tmp_path: Path) -> None:
    sr = 16000
    mono_wav = tmp_path / "monologue.wav"
    _write_formant_voice(mono_wav, duration_sec=8.0, f0_hz=150.0, formant_hz=700.0, sr=sr)

    tr_raw = _WordTimestampWhisperMock()
    tr_raw.load()
    diarized = diarize_transcription(tr_raw.transcribe(mono_wav), mono_wav, num_speakers=None)
    assert diarized.speakers == ["Спикер 1"]
    assert all(w.speaker == "Спикер 1" for w in diarized.words)


def test_worker_backend_contracts_with_lightweight_fakes(tmp_path: Path) -> None:
    """Проверяет внутреннюю логику воркеров ChatterboxVC и MelBandRoFormer без скачивания весов и без GPU."""
    src_wav = tmp_path / "src.wav"
    ref_wav = tmp_path / "ref.wav"
    _write_formant_voice(src_wav, duration_sec=3.0, f0_hz=170.0, formant_hz=800.0)
    _write_formant_voice(ref_wav, duration_sec=6.0, f0_hz=210.0, formant_hz=1100.0)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def squeeze(self):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    # 1. ChatterboxVCWorkerBackend contract
    cb_worker = ChatterboxVCWorkerBackend(cache_dir=str(tmp_path))

    class _FakeChatterboxVC:
        sr = 24000
        ref_dict = {"default": True}

        def set_target_voice(self, p: str) -> None:
            self.ref_dict = {"path": p}

        def generate(self, chunk_path: str, target_voice_path=None):
            arr, _ = sf.read(chunk_path, dtype="float32")
            return _FakeTensor(arr)

    cb_worker._vc = _FakeChatterboxVC()
    cb_worker._default_ref_dict = {"default": True}
    cb_out = cb_worker.convert_file(
        source_wav_path=str(src_wav),
        output_wav_path=str(tmp_path / "cb_out.wav"),
        target_voice_wav_path=str(ref_wav),
    )
    assert Path(cb_out["wav_path"]).exists() and cb_out["chunks_converted"] == 1

    # 2. MelBandRoFormerWorkerBackend residual fallback contract
    rof_worker = MelBandRoFormerWorkerBackend(cache_dir=str(tmp_path))

    class _FakeSeparator:
        output_dir = ""

        def separate(self, src_p: str) -> list[str]:
            arr, sr = sf.read(src_p, dtype="float32")
            out_v = Path(self.output_dir) / "track_(Vocals)_roformer.wav"
            sf.write(str(out_v), arr * 0.7, sr, subtype="PCM_16")
            return [out_v.name]  # Возвращает относительное имя и только вокал — проверяем вычисление фона!

    rof_worker._separator = _FakeSeparator()
    rof_out = rof_worker.separate_file(
        source_wav_path=str(src_wav),
        vocals_output_path=str(tmp_path / "rof_voc.wav"),
        background_output_path=str(tmp_path / "rof_bg.wav"),
    )
    assert Path(rof_out["vocals_wav_path"]).exists()
    assert Path(rof_out["background_wav_path"]).exists()


def test_stage3_gradio_ui_builds_cleanly(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = StudioTTSService(config=cfg, register_default_adapters=False)
    app = build_gradio_app(svc)
    assert app is not None


def test_neural_embeddings_keep_one_real_voice_as_one_speaker() -> None:
    """ECAPA даёт одному голосу на коротких фразах сходство около 0,5: монолог нельзя дробить."""
    from voice_studio.stt.diarizer import NEURAL_ONE_SPEAKER_LINK_SIM

    def voice_phrases(axis: int, first: int, count: int) -> np.ndarray:
        rows = np.zeros((count, 32), dtype=np.float32)
        rows[:, axis] = np.sqrt(0.5)
        rows[np.arange(count), first + np.arange(count)] = np.sqrt(0.5)
        return rows

    one = voice_phrases(0, 2, 5)
    two = np.vstack([one, voice_phrases(1, 10, 5)])
    limit = {"one_speaker_link_sim": NEURAL_ONE_SPEAKER_LINK_SIM}
    assert cluster_speaker_embeddings(one, **limit) == [0] * 5
    assert cluster_speaker_embeddings(one[:2], **limit) == [0, 0]
    assert cluster_speaker_embeddings(two, **limit) == [0] * 5 + [1] * 5
