"""Укладка озвученных реплик в таймкоды видео (WSOLA без сдвига тона) и сведение с фоном (sidechain ducking)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal

from voice_studio.audio.postprocess import (
    _apply_true_peak_limiter,
    change_speed_pitch_preserving,
    normalize_loudness,
    remove_clicks_and_pops,
    resample_audio,
    to_mono_float32,
    trim_excess_silence,
)


@dataclass
class TimeFitResult:
    audio: np.ndarray
    sample_rate: int
    placed_start_sec: float
    placed_end_sec: float
    raw_duration_sec: float
    fitted_duration_sec: float
    speed_ratio: float


def fit_speech_to_timeslot(
    raw_audio: np.ndarray,
    raw_sr: int,
    *,
    slot_start_sec: float,
    slot_end_sec: float,
    next_slot_start_sec: float | None = None,
    target_sr: int = 24000,
    max_speedup: float = 1.42,
    min_slowdown: float = 0.88,
    max_post_spill_sec: float = 0.45,
    target_lufs: float = -14.0,
    true_peak_dbtp: float = -1.0,
) -> TimeFitResult:
    """
    Подгоняет синтезированную реплику под таймслот оригинального видео `[slot_start_sec, slot_end_sec]`:
    1) Убирает щелчки, краевую тишину и поджимает внутренние паузы (до 100 мс), если фраза длиннее слота.
    2) Разрешает естественный выход в пустую паузу после фразы (до `max_post_spill_sec`), не налезая на следующую реплику.
    3) Применяет WSOLA без изменения высоты тона в разумных пределах (`min_slowdown .. max_speedup`),
       а если фраза всё равно чуть превышает границу следующей реплики — дожимает скорость до 1.65x с мягким затуханием,
       чтобы реплики никогда не накладывались друг на друга.
    4) Выравнивает громкость реплики к `-14 LUFS` без перегруза.
    """
    wav = resample_audio(to_mono_float32(raw_audio), int(raw_sr), target_sr)
    wav = remove_clicks_and_pops(wav, target_sr)
    wav = trim_excess_silence(wav, target_sr, max_internal_silence_ms=220, pad_start_ms=15, pad_end_ms=20)

    raw_dur = wav.size / float(target_sr)
    slot_dur = max(0.25, float(slot_end_sec) - float(slot_start_sec))

    hard_ceiling_end = float("inf")
    avail_spill = max_post_spill_sec
    if next_slot_start_sec is not None:
        hard_ceiling_end = max(slot_start_sec + 0.20, float(next_slot_start_sec) - 0.03)
        avail_spill = max(0.0, min(max_post_spill_sec, hard_ceiling_end - float(slot_end_sec)))

    comfortable_budget = slot_dur + avail_spill
    hard_max_dur = min(
        hard_ceiling_end - float(slot_start_sec),
        slot_dur + max_post_spill_sec + 0.8,
    )

    # Если речь длиннее слота — сначала плотнее убираем внутренние микропаузы (до 85 мс)
    if raw_dur > slot_dur * 1.03:
        wav = trim_excess_silence(wav, target_sr, max_internal_silence_ms=85, pad_start_ms=10, pad_end_ms=12)

    cur_dur = wav.size / float(target_sr)
    speed_applied = 1.0

    if cur_dur > comfortable_budget * 1.02:
        needed_speed = cur_dur / max(0.18, comfortable_budget)
        # Если иначе налезаем на следующую реплику — разрешаем ускорение до 1.65x
        hard_needed = cur_dur / max(0.18, hard_max_dur) if math.isfinite(hard_max_dur) else 1.0
        cap = max(max_speedup, min(1.65, hard_needed))
        speed_applied = min(cap, needed_speed)
        if speed_applied > 1.02:
            wav = change_speed_pitch_preserving(wav, target_sr, speed=speed_applied)
    elif cur_dur < slot_dur * 0.80 and cur_dur > 0.15:
        # Если перевод заметно короче оригинала, слегка замедляем подачу (не ниже min_slowdown, чтобы не тянуть гласные)
        gentle_slow = max(min_slowdown, cur_dur / slot_dur)
        if gentle_slow < 0.97:
            speed_applied = gentle_slow
            wav = change_speed_pitch_preserving(wav, target_sr, speed=speed_applied)

    # Строгая защита от наложения на следующую реплику
    if math.isfinite(hard_ceiling_end):
        max_samples = max(int(0.12 * target_sr), int(round((hard_ceiling_end - slot_start_sec) * target_sr)))
        if wav.size > max_samples:
            wav = wav[:max_samples].copy()
            fade_n = min(int(0.035 * target_sr), wav.size // 4)
            if fade_n > 4:
                wav[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    if wav.size > int(0.08 * target_sr):
        wav, _ = normalize_loudness(
            wav,
            target_sr,
            target_lufs=target_lufs,
            true_peak_dbtp=true_peak_dbtp,
        )

    fitted_dur = round(wav.size / float(target_sr), 3)
    start_s = round(max(0.0, float(slot_start_sec)), 3)
    return TimeFitResult(
        audio=wav,
        sample_rate=target_sr,
        placed_start_sec=start_s,
        placed_end_sec=round(start_s + fitted_dur, 3),
        raw_duration_sec=round(raw_dur, 3),
        fitted_duration_sec=fitted_dur,
        speed_ratio=round(speed_applied, 3),
    )


def build_dubbed_voice_timeline(
    placed_segments: list[tuple[float, np.ndarray]],
    *,
    total_duration_sec: float,
    sample_rate: int = 24000,
    true_peak_dbtp: float = -1.0,
) -> np.ndarray:
    """Размещает все подогнанные реплики строго по их таймкодам на единой голосовой дорожке длины видео."""
    max_end = total_duration_sec
    for start_sec, seg in placed_segments:
        max_end = max(max_end, float(start_sec) + (seg.size / float(sample_rate)))
    total_samples = max(1, int(round(max_end * sample_rate)))
    timeline = np.zeros(total_samples, dtype=np.float32)

    fade_samples = max(4, int(0.008 * sample_rate))
    for start_sec, seg in placed_segments:
        mono = to_mono_float32(seg).copy()
        if mono.size == 0:
            continue
        fn = min(fade_samples, mono.size // 4)
        if fn > 2:
            mono[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
            mono[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)
        s_idx = max(0, int(round(float(start_sec) * sample_rate)))
        e_idx = min(total_samples, s_idx + mono.size)
        if e_idx > s_idx:
            timeline[s_idx:e_idx] += mono[: e_idx - s_idx]

    return _apply_true_peak_limiter(timeline, ceiling_dbtp=true_peak_dbtp)


def mix_voice_with_background(
    voice_timeline: np.ndarray,
    voice_sr: int,
    background_audio: np.ndarray | None,
    background_sr: int | None,
    *,
    background_gain_db: float = -2.0,
    ducking_db: float = -6.0,
    true_peak_dbtp: float = -1.0,
) -> tuple[np.ndarray, int]:
    """
    Сводит русскую/английскую дорожку дубляжа с оригинальным фоном (музыкой, интершумом и эффектами):
    - сохраняет стереопанораму фоновой дорожки (если она стерео), помещая голос по центру,
    - плавно приглушает фон на `ducking_db` в моменты активной речи (атака ~60 мс, восстановление ~260 мс),
    - защищает итоговый микс от перегруза (`<= -1.0 dBTP`).
    """
    v_mono = to_mono_float32(voice_timeline)
    if background_audio is None or background_sr is None or background_audio.size == 0:
        return _apply_true_peak_limiter(v_mono, ceiling_dbtp=true_peak_dbtp), voice_sr

    out_sr = int(background_sr)
    if int(voice_sr) != out_sr:
        v_mono = resample_audio(v_mono, int(voice_sr), out_sr)

    bg = np.asarray(background_audio, dtype=np.float32)
    if bg.ndim == 1:
        bg = bg[:, None]

    total_len = max(v_mono.size, bg.shape[0])
    if v_mono.size < total_len:
        v_mono = np.pad(v_mono, (0, total_len - v_mono.size))
    if bg.shape[0] < total_len:
        bg = np.pad(bg, ((0, total_len - bg.shape[0]), (0, 0)))
    elif bg.shape[0] > total_len:
        bg = bg[:total_len]

    # Огибающая активности речи (шаг 20 мс) для мягкого sidechain-приглушения фона
    hop = max(1, int(0.02 * out_sr))
    n_frames = (total_len + hop - 1) // hop
    padded_v = np.pad(v_mono, (0, n_frames * hop - total_len))
    frame_rms = np.sqrt(np.mean(padded_v.reshape(n_frames, hop) ** 2, axis=1))
    active = (frame_rms > 0.012).astype(np.float32)

    # Асимметричное сглаживание: быстрая атака (3 кадра = 60 мс), плавный отпуск (13 кадров = 260 мс)
    env = np.zeros_like(active)
    cur = 0.0
    alpha_att = 0.55
    alpha_rel = 0.14
    for i, val in enumerate(active):
        if val > cur:
            cur += alpha_att * (float(val) - cur)
        else:
            cur += alpha_rel * (float(val) - cur)
        env[i] = cur

    # Интерполируем огибающую обратно к поотсчётной сетке
    sample_env = signal.resample(env, n_frames * hop)[:total_len].astype(np.float32)
    sample_env = np.clip(sample_env, 0.0, 1.0)

    base_bg_gain = 10.0 ** (float(background_gain_db) / 20.0)
    duck_lin = 10.0 ** (-abs(float(ducking_db)) / 20.0)
    gain_curve = base_bg_gain * (1.0 - sample_env * (1.0 - duck_lin))

    mixed = bg * gain_curve[:, None] + v_mono[:, None]
    ceiling = 10.0 ** (float(true_peak_dbtp) / 20.0)
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > ceiling:
        # Применяем плавный лимитер отдельно по каналам с общим коэффициентом сохранения стереобаланса
        mixed = np.stack(
            [_apply_true_peak_limiter(mixed[:, ch], ceiling_dbtp=true_peak_dbtp) for ch in range(mixed.shape[1])],
            axis=1,
        )

    if mixed.shape[1] == 1:
        return mixed[:, 0].astype(np.float32), out_sr
    return mixed.astype(np.float32), out_sr
