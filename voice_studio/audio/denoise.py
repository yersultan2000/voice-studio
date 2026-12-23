"""Проверка образца голоса (5–30 сек) и автоматическая очистка фонового шума для Voice Cloning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from voice_studio.audio.postprocess import (
    normalize_loudness,
    remove_clicks_and_pops,
    resample_audio,
    to_mono_float32,
    trim_excess_silence,
)

MIN_CLONE_SECONDS = 5.0
MAX_CLONE_SECONDS = 30.0


@dataclass
class CloneSampleReport:
    cleaned_path: Path
    sample_rate: int
    original_duration_sec: float
    cleaned_duration_sec: float
    noise_reduction_db: float
    was_trimmed_to_30s: bool
    lufs: float


def spectral_denoise(
    audio: np.ndarray,
    sr: int,
    *,
    highpass_hz: float = 80.0,
    prop_decrease: float = 0.85,
) -> tuple[np.ndarray, float]:
    """
    Автоочистка стационарного шума микрофона и гула комнаты:
    1) Фильтр высоких частот Баттерворта (80 Гц) убирает сетевой гул и задувания микрофона.
    2) Если установлен пакет `noisereduce`, использует его спектральное гейтирование;
       иначе выполняет собственное мягкое STFT-подавление шума по нижнему квантилю спектра.
    Возвращает (очищенный сигнал, оценку снижения шумовой полки в дБ).
    """
    mono = to_mono_float32(audio)
    if mono.size < int(0.2 * sr):
        return mono, 0.0

    # Оцениваем исходный шумовой пол (10-й процентиль RMS коротких окон по 25 мс)
    win = max(64, int(0.025 * sr))
    n_f = mono.size // win
    frames = mono[: n_f * win].reshape(n_f, win)
    frame_rms_before = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    noise_floor_before = float(np.percentile(frame_rms_before, 15))

    # 1. Фильтр высоких частот 80 Гц (4-й порядок, нулевая фаза sosfiltfilt)
    nyq = 0.5 * sr
    if 20.0 < highpass_hz < nyq * 0.8:
        sos = signal.butter(4, highpass_hz / nyq, btype="highpass", output="sos")
        filtered = signal.sosfiltfilt(sos, mono).astype(np.float32)
    else:
        filtered = mono.copy()

    # 2. Спектральное подавление шума
    cleaned: np.ndarray | None = None
    try:
        import noisereduce as nr  # type: ignore[import-not-found]

        cleaned = nr.reduce_noise(
            y=filtered,
            sr=sr,
            stationary=True,
            prop_decrease=prop_decrease,
        ).astype(np.float32)
    except Exception:
        cleaned = None

    if cleaned is None:
        nperseg = min(1024, max(256, int(2 ** round(math.log2(0.032 * sr)))))
        noverlap = (nperseg * 3) // 4
        _, _, stft_mat = signal.stft(filtered, fs=sr, nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(stft_mat)
        phase = np.exp(1j * np.angle(stft_mat))

        # Оценка спектра стационарного шума по самым тихим кадрам
        frame_energy = np.mean(mag * mag, axis=0)
        quiet_thresh = np.percentile(frame_energy, 20)
        quiet_mask = frame_energy <= quiet_thresh
        if np.any(quiet_mask):
            noise_profile = np.median(mag[:, quiet_mask], axis=1, keepdims=True)
        else:
            noise_profile = np.percentile(mag, 15, axis=1, keepdims=True)

        # Плавная спектральная маска Винера без «металлического» звона
        snr = (mag / (noise_profile * 1.65 + 1e-8)) ** 2
        gain = snr / (1.0 + snr)
        min_gain = 1.0 - prop_decrease
        gain = np.clip(gain, min_gain, 1.0)
        # Сглаживание коэффициента усиления по времени и частоте (3x3)
        gain_smooth = signal.medfilt2d(gain.astype(np.float32), kernel_size=3)
        _, rec = signal.istft(
            mag * gain_smooth * phase,
            fs=sr,
            nperseg=nperseg,
            noverlap=noverlap,
        )
        cleaned = rec[: filtered.size].astype(np.float32)
        if cleaned.size < filtered.size:
            cleaned = np.pad(cleaned, (0, filtered.size - cleaned.size))

    frames_after = cleaned[: n_f * win].reshape(n_f, win)
    frame_rms_after = np.sqrt(np.mean(frames_after * frames_after, axis=1) + 1e-12)
    noise_floor_after = float(np.percentile(frame_rms_after, 15))
    reduction_db = max(
        0.0,
        round(20.0 * math.log10(max(noise_floor_before, 1e-9) / max(noise_floor_after, 1e-9)), 2),
    )
    return remove_clicks_and_pops(cleaned, sr), reduction_db


def _select_best_30s_window(audio: np.ndarray, sr: int, max_sec: float = MAX_CLONE_SECONDS) -> np.ndarray:
    max_samples = int(round(max_sec * sr))
    if audio.size <= max_samples:
        return audio
    step = max(1, int(0.25 * sr))
    best_start = 0
    best_energy = -1.0
    for start in range(0, audio.size - max_samples + 1, step):
        seg = audio[start : start + max_samples]
        energy = float(np.mean(seg * seg))
        if energy > best_energy:
            best_energy = energy
            best_start = start
    return audio[best_start : best_start + max_samples]


def prepare_clone_reference(
    input_audio_path: str | Path,
    output_wav_path: str | Path,
    *,
    target_sr: int = 24000,
    denoise: bool = True,
    auto_trim_over_30s: bool = True,
) -> CloneSampleReport:
    """
    Проверяет образец голоса для Voice Cloning (обязательный диапазон 5–30 секунд),
    выполняет автоочистку шума, обрезку краевой тишины и нормализацию до -16 LUFS.
    """
    src = Path(input_audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Файл образца голоса не найден: {src}")

    raw_audio, orig_sr = sf.read(str(src), always_2d=False)
    mono = resample_audio(raw_audio, int(orig_sr), target_sr)
    orig_dur = round(mono.size / float(target_sr), 2)

    if orig_dur < MIN_CLONE_SECONDS:
        raise ValueError(
            f"Образец слишком короткий ({orig_dur:.1f} сек). "
            f"Для качественного клонирования нужна запись от {int(MIN_CLONE_SECONDS)} до {int(MAX_CLONE_SECONDS)} секунд."
        )

    reduction_db = 0.0
    if denoise:
        mono, reduction_db = spectral_denoise(mono, target_sr)

    # Обрезаем тишину по краям, сохраняя естественные вдохи внутри фразы
    mono = trim_excess_silence(
        mono,
        target_sr,
        threshold_db=-42.0,
        pad_start_ms=60,
        pad_end_ms=80,
        max_internal_silence_ms=900,
    )

    active_dur = mono.size / float(target_sr)
    if active_dur < MIN_CLONE_SECONDS:
        raise ValueError(
            f"После удаления тишины осталось только {active_dur:.1f} сек чистой речи "
            f"(нужно минимум {int(MIN_CLONE_SECONDS)} сек). Запишите чуть более длинную фразу."
        )

    was_trimmed = False
    if active_dur > MAX_CLONE_SECONDS:
        if not auto_trim_over_30s:
            raise ValueError(
                f"Образец длиннее {int(MAX_CLONE_SECONDS)} сек ({active_dur:.1f} сек). "
                f"Обрежьте запись до 5–30 секунд или включите автообрезку."
            )
        mono = _select_best_30s_window(mono, target_sr, max_sec=MAX_CLONE_SECONDS)
        was_trimmed = True

    mono, stats = normalize_loudness(mono, target_sr, target_lufs=-16.0, true_peak_dbtp=-1.5)
    dst = Path(output_wav_path).with_suffix(".wav")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), mono, target_sr, subtype="PCM_16")

    return CloneSampleReport(
        cleaned_path=dst,
        sample_rate=target_sr,
        original_duration_sec=orig_dur,
        cleaned_duration_sec=round(mono.size / float(target_sr), 2),
        noise_reduction_db=reduction_db,
        was_trimmed_to_30s=was_trimmed,
        lufs=stats.lufs,
    )
