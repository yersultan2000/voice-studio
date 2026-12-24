"""Оценка высоты голоса, чтобы дубляж мужчины не озвучивался женщиной и наоборот."""

from __future__ import annotations

import numpy as np

from voice_studio.audio.postprocess import to_mono_float32

GENDER_BOUNDARY_HZ = 165.0


def median_pitch_hz(audio: np.ndarray, sample_rate: int) -> float | None:
    """Медианная частота основного тона по автокорреляции; None, если голоса почти нет."""
    mono = to_mono_float32(audio)
    frame, hop = int(sample_rate * 0.05), int(sample_rate * 0.025)
    if mono.size < frame * 4:
        return None
    starts = np.arange(0, mono.size - frame, hop)[:1600]
    frames = mono[starts[:, None] + np.arange(frame)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = (frames**2).sum(axis=1)
    frames = frames[energy > 0.1 * np.percentile(energy, 95)]
    spectrum = np.fft.rfft(frames * np.hanning(frame), n=2 * frame, axis=1)
    corr = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :frame]
    corr = corr / np.maximum(corr[:, :1], 1e-9)
    low, high = int(sample_rate / 400), int(sample_rate / 65)
    window = corr[:, low:high]
    peak = window.max(axis=1)
    voiced = peak > 0.45
    if voiced.sum() < 8:
        return None
    # Берём самый короткий период среди почти равных пиков, иначе тон занижается на октаву
    lag = low + np.argmax(window[voiced] >= 0.9 * peak[voiced, None], axis=1)
    return float(sample_rate / np.median(lag))


def voice_gender(audio: np.ndarray, sample_rate: int) -> str | None:
    pitch = median_pitch_hz(audio, sample_rate)
    if pitch is None:
        return None
    return "f" if pitch >= GENDER_BOUNDARY_HZ else "m"
