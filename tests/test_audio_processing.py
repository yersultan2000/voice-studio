"""Тесты финальной обработки звука (-14 LUFS, анти-щелчки, WSOLA-скорость) и очистки образцов для Voice Cloning."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_studio.audio.denoise import prepare_clone_reference
from voice_studio.audio.postprocess import (
    assemble_chunks,
    change_speed_pitch_preserving,
    export_audio,
    master_voice_audio,
    measure_integrated_lufs,
)


def _synth_voice_signal(duration_sec: float, sr: int = 24000, amp: float = 0.15) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    mod = (0.65 + 0.35 * np.sin(2.0 * math.pi * 3.5 * t)).astype(np.float32)
    sig = amp * mod * (
        0.6 * np.sin(2.0 * math.pi * 175.0 * t)
        + 0.3 * np.sin(2.0 * math.pi * 350.0 * t)
        + 0.1 * np.sin(2.0 * math.pi * 525.0 * t)
    )
    return sig.astype(np.float32)


def test_mastering_hits_minus_14_lufs_without_clipping() -> None:
    sr = 24000
    quiet = _synth_voice_signal(2.0, sr=sr, amp=0.02)
    # Вставляем резкий единичный щелчок и длинную тишину по краям
    quiet[sr] = 0.98
    padded = np.concatenate([np.zeros(sr, dtype=np.float32), quiet, np.zeros(sr, dtype=np.float32)])

    mastered, stats = master_voice_audio(padded, sr, target_lufs=-14.0, true_peak_dbtp=-1.0)
    lufs = measure_integrated_lufs(mastered, sr)

    assert abs(lufs - (-14.0)) <= 0.7
    assert stats.peak_dbfs <= -0.95
    assert stats.duration_sec < 2.3  # Краевая секундная тишина успешно убрана


def test_wsola_speed_changes_duration_cleanly() -> None:
    sr = 24000
    sig = _synth_voice_signal(2.0, sr=sr, amp=0.2)

    faster = change_speed_pitch_preserving(sig, sr, speed=1.25)
    slower = change_speed_pitch_preserving(sig, sr, speed=0.80)

    assert 1.45 <= (faster.size / sr) <= 1.75
    assert 2.30 <= (slower.size / sr) <= 2.70
    assert np.all(np.isfinite(faster))
    assert np.all(np.isfinite(slower))


def test_assemble_chunks_levels_loud_and_quiet_voices() -> None:
    sr = 24000
    quiet_seg = _synth_voice_signal(1.4, sr=sr, amp=0.015)
    loud_seg = _synth_voice_signal(1.4, sr=sr, amp=0.75)

    combined, stats = assemble_chunks(
        [(quiet_seg, sr, 300), (loud_seg, sr, 0)],
        target_sr=sr,
        target_lufs=-14.0,
        level_between_segments=True,
    )
    assert abs(stats.lufs - (-14.0)) <= 0.7
    assert stats.peak_dbfs <= -0.95
    # Проверяем, что первая (изначально очень тихая) половина подтянута по уровню ко второй
    first_rms = float(np.sqrt(np.mean(combined[: sr] ** 2)))
    last_rms = float(np.sqrt(np.mean(combined[-sr:] ** 2)))
    ratio_db = abs(20.0 * math.log10(max(first_rms, 1e-6) / max(last_rms, 1e-6)))
    assert ratio_db < 3.0


def test_clone_reference_5_to_30s_validation_and_denoising(tmp_path: Path) -> None:
    sr = 24000
    rng = np.random.default_rng(7)

    # 1. Слишком короткий образец (< 5 сек) -> понятная ошибка
    short_wav = tmp_path / "short_3s.wav"
    sf.write(str(short_wav), _synth_voice_signal(3.2, sr=sr), sr)
    with pytest.raises(ValueError, match="слишком короткий"):
        prepare_clone_reference(short_wav, tmp_path / "out_short.wav")

    # 2. Зашумлённый образец 8 сек -> очистка шума + валидация
    noisy_wav = tmp_path / "noisy_8s.wav"
    voice = _synth_voice_signal(8.0, sr=sr, amp=0.22)
    noise = rng.normal(0.0, 0.045, size=voice.size).astype(np.float32)
    hum = (0.05 * np.sin(2.0 * math.pi * 50.0 * np.arange(voice.size) / sr)).astype(np.float32)
    sf.write(str(noisy_wav), np.clip(voice + noise + hum, -0.95, 0.95), sr)

    report = prepare_clone_reference(noisy_wav, tmp_path / "clean_8s.wav", denoise=True)
    assert report.cleaned_path.exists()
    assert 5.0 <= report.cleaned_duration_sec <= 30.0
    assert report.noise_reduction_db > 2.0

    # 3. Образец > 30 сек -> ошибка без автообрезки, либо выбор лучшего окна 30 сек с автообрезкой
    long_wav = tmp_path / "long_36s.wav"
    sf.write(str(long_wav), _synth_voice_signal(36.0, sr=sr, amp=0.2), sr)
    with pytest.raises(ValueError, match="30"):
        prepare_clone_reference(long_wav, tmp_path / "out_long_err.wav", auto_trim_over_30s=False)

    trimmed_rep = prepare_clone_reference(long_wav, tmp_path / "out_long_ok.wav", auto_trim_over_30s=True)
    assert trimmed_rep.was_trimmed_to_30s is True
    assert trimmed_rep.cleaned_duration_sec <= 30.05


def test_wav_export(tmp_path: Path) -> None:
    sr = 24000
    sig = _synth_voice_signal(1.0, sr=sr)
    wav_out = export_audio(sig, sr, tmp_path / "sample", fmt="wav")
    assert wav_out.exists()
    assert wav_out.suffix == ".wav"
