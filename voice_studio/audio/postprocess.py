"""Финальная обработка звука: удаление щелчков и лишней тишины, выравнивание, -14 LUFS без перегруза."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal


@dataclass
class AudioStats:
    duration_sec: float
    sample_rate: int
    lufs: float
    peak_dbfs: float


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.astype(np.float32, copy=False)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    mono = to_mono_float32(audio)
    if orig_sr == target_sr or mono.size == 0:
        return mono
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = signal.resample_poly(mono, up, down)
    return resampled.astype(np.float32)


def _k_weighting_filter(audio: np.ndarray, sr: int) -> np.ndarray:
    """Аппроксимация K-взвешивания ITU-R BS.1770-4 для произвольной частоты дискретизации."""
    # Stage 1: high-shelf boost (+4 dB выше ~1.5 кГц)
    f0 = 1681.974450955533
    g = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (g / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b0 = (vh + vb * k / q + k * k) / a0
    b1 = 2.0 * (k * k - vh) / a0
    b2 = (vh - vb * k / q + k * k) / a0
    a1 = 2.0 * (k * k - 1.0) / a0
    a2 = (1.0 - k / q + k * k) / a0
    y = signal.lfilter([b0, b1, b2], [1.0, a1, a2], audio)

    # Stage 2: RLB high-pass (~38 Гц)
    f1 = 38.13547087602444
    q1 = 0.5003270373238773
    k1 = math.tan(math.pi * f1 / sr)
    denom = 1.0 + k1 / q1 + k1 * k1
    hp_b = [1.0 / denom, -2.0 / denom, 1.0 / denom]
    hp_a = [1.0, 2.0 * (k1 * k1 - 1.0) / denom, (1.0 - k1 / q1 + k1 * k1) / denom]
    y = signal.lfilter(hp_b, hp_a, y)
    return y.astype(np.float32)


def measure_integrated_lufs(audio: np.ndarray, sr: int) -> float:
    """Измеряет интегрированную громкость по стандарту ITU-R BS.1770-4 (LUFS)."""
    mono = to_mono_float32(audio)
    if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-7:
        return -70.0

    weighted = _k_weighting_filter(mono, sr)
    block_samples = max(1, int(round(0.4 * sr)))
    step_samples = max(1, int(round(0.1 * sr)))

    if weighted.size < block_samples:
        mean_sq = float(np.mean(weighted * weighted))
        if mean_sq <= 1e-12:
            return -70.0
        return float(-0.691 + 10.0 * math.log10(mean_sq))

    energies: list[float] = []
    for start in range(0, weighted.size - block_samples + 1, step_samples):
        seg = weighted[start : start + block_samples]
        energies.append(float(np.mean(seg * seg)))

    if not energies:
        return -70.0

    arr_e = np.asarray(energies, dtype=np.float64)
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(arr_e, 1e-12))

    # Абсолютный гейт -70 LUFS
    abs_mask = l_blocks > -70.0
    if not np.any(abs_mask):
        return -70.0

    rel_thresh = -0.691 + 10.0 * math.log10(float(np.mean(arr_e[abs_mask]))) - 10.0
    rel_mask = abs_mask & (l_blocks > rel_thresh)
    if not np.any(rel_mask):
        return float(-0.691 + 10.0 * math.log10(float(np.mean(arr_e[abs_mask]))))

    gated_mean = float(np.mean(arr_e[rel_mask]))
    return float(-0.691 + 10.0 * math.log10(max(gated_mean, 1e-12)))


def remove_clicks_and_pops(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Убирает постоянное смещение (DC offset), импульсные щелчки на стыках генерации
    и добавляет микро-фейды по краям фрагмента.
    """
    mono = to_mono_float32(audio).copy()
    if mono.size < 16:
        return mono

    # 1. Снимаем DC offset
    mono -= float(np.mean(mono))

    # 2. Подавляем одиночные импульсные выбросы (щелчки 1-3 отсчёта), сильно выбивающиеся из локальной огибающей
    diff = np.abs(np.diff(mono, prepend=mono[0]))
    win = max(31, int(0.004 * sr) | 1)
    # Быстрая оценка локального RMS через скользящее среднее квадратов
    kernel = np.ones(win, dtype=np.float32) / float(win)
    local_rms = np.sqrt(np.convolve(mono * mono, kernel, mode="same") + 1e-9)
    spike_mask = (diff > np.maximum(0.18, 6.5 * local_rms))
    if np.any(spike_mask):
        median_smoothed = signal.medfilt(mono, kernel_size=5).astype(np.float32)
        # Расширяем маску на 1 соседний отсчёт
        dilated = spike_mask.copy()
        dilated[1:] |= spike_mask[:-1]
        dilated[:-1] |= spike_mask[1:]
        mono[dilated] = median_smoothed[dilated]

    # 3. Плавные микро-фейды (6 мс вход, 12 мс выход) против щелчков в начале и конце
    fade_in = min(mono.size // 4, max(8, int(0.006 * sr)))
    fade_out = min(mono.size // 4, max(8, int(0.012 * sr)))
    if fade_in > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in, dtype=np.float32)))
        mono[:fade_in] *= ramp_in
    if fade_out > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out, dtype=np.float32)))
        mono[-fade_out:] *= ramp_out

    return mono


def trim_excess_silence(
    audio: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -44.0,
    pad_start_ms: int = 25,
    pad_end_ms: int = 45,
    max_internal_silence_ms: int = 750,
) -> np.ndarray:
    """Обрезает краевую пустоту и сжимает затянутые внутренние провалы модели."""
    mono = to_mono_float32(audio)
    if mono.size == 0:
        return mono

    peak = float(np.max(np.abs(mono)))
    if peak < 1e-6:
        return mono

    frame_len = max(64, int(0.015 * sr))
    thresh_amp = peak * (10.0 ** (threshold_db / 20.0))

    n_frames = max(1, (mono.size + frame_len - 1) // frame_len)
    padded = np.pad(mono, (0, n_frames * frame_len - mono.size))
    frames = padded.reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    active = np.flatnonzero(rms > thresh_amp)

    if active.size == 0:
        return mono

    start_sample = max(0, int(active[0]) * frame_len - int(pad_start_ms * sr / 1000))
    end_sample = min(mono.size, int(active[-1] + 1) * frame_len + int(pad_end_ms * sr / 1000))
    trimmed = mono[start_sample:end_sample]

    # Сжимаем случайные внутренние паузы длиннее max_internal_silence_ms
    if max_internal_silence_ms > 0 and trimmed.size > int(sr * (max_internal_silence_ms / 1000.0) * 1.3):
        max_sil_frames = max(2, int(round((max_internal_silence_ms / 1000.0) * sr / frame_len)))
        n_tr = (trimmed.size + frame_len - 1) // frame_len
        pad_tr = np.pad(trimmed, (0, n_tr * frame_len - trimmed.size))
        tr_frames = pad_tr.reshape(n_tr, frame_len)
        tr_active = np.sqrt(np.mean(tr_frames * tr_frames, axis=1)) > thresh_amp

        kept_frames: list[np.ndarray] = []
        silent_run = 0
        for idx, is_act in enumerate(tr_active):
            if is_act:
                silent_run = 0
                kept_frames.append(tr_frames[idx])
            else:
                silent_run += 1
                if silent_run <= max_sil_frames:
                    kept_frames.append(tr_frames[idx])
        rebuilt = np.concatenate(kept_frames) if kept_frames else trimmed
        trimmed = rebuilt[: min(rebuilt.size, trimmed.size)]

    return remove_clicks_and_pops(trimmed, sr)


def _apply_true_peak_limiter(
    audio: np.ndarray,
    *,
    ceiling_dbtp: float = -1.0,
) -> np.ndarray:
    """Мягкий лимитер с 2x передискретизацией: гарантирует отсутствие перегруза (<= -1.0 dBTP)."""
    mono = to_mono_float32(audio)
    if mono.size == 0:
        return mono
    ceiling = 10.0 ** (ceiling_dbtp / 20.0)  # ~0.89125 для -1.0 dBTP

    # Оцениваем true peak на 2x oversampled сигнале
    oversampled = signal.resample_poly(mono, 2, 1) if mono.size >= 16 else mono
    tp = float(np.max(np.abs(oversampled)))
    if tp <= ceiling:
        return mono

    # Плавное мягкое насыщение выше колена (knee = 0.82 * ceiling) + точный потолок
    knee = 0.82 * ceiling
    abs_x = np.abs(mono)
    out = mono.copy()
    over = abs_x > knee
    if np.any(over):
        headroom = ceiling - knee
        compressed = knee + headroom * np.tanh((abs_x[over] - knee) / max(headroom, 1e-6))
        out[over] = np.sign(mono[over]) * compressed

    # Контрольная проверка true-peak после soft-knee
    os2 = signal.resample_poly(out, 2, 1) if out.size >= 16 else out
    tp2 = float(np.max(np.abs(os2)))
    if tp2 > ceiling:
        out *= (ceiling / tp2) * 0.998
    return out.astype(np.float32)


def normalize_loudness(
    audio: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -14.0,
    true_peak_dbtp: float = -1.0,
) -> tuple[np.ndarray, AudioStats]:
    """Приводит сигнал к целевым -14 LUFS без клиппинга и перегруза."""
    mono = to_mono_float32(audio)
    if mono.size == 0:
        return mono, AudioStats(0.0, sr, -70.0, -90.0)

    current_lufs = measure_integrated_lufs(mono, sr)
    if current_lufs > -65.0:
        gain_db = max(-24.0, min(28.0, target_lufs - current_lufs))
        mono = mono * (10.0 ** (gain_db / 20.0))

    mono = _apply_true_peak_limiter(mono, ceiling_dbtp=true_peak_dbtp)

    # Второй проход точной подстройки после лимитера (если пики поджали громкость > 0.6 дБ)
    post_lufs = measure_integrated_lufs(mono, sr)
    if post_lufs > -65.0 and abs(target_lufs - post_lufs) > 0.5:
        second_gain_db = max(-6.0, min(6.0, target_lufs - post_lufs))
        mono = _apply_true_peak_limiter(
            mono * (10.0 ** (second_gain_db / 20.0)),
            ceiling_dbtp=true_peak_dbtp,
        )
        post_lufs = measure_integrated_lufs(mono, sr)

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-9))
    stats = AudioStats(
        duration_sec=round(mono.size / float(sr), 3),
        sample_rate=sr,
        lufs=round(post_lufs, 2),
        peak_dbfs=round(peak_dbfs, 2),
    )
    return mono, stats


def change_speed_pitch_preserving(audio: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """
    Изменяет скорость речи (0.5x – 1.8x) без сдвига высоты тона методом WSOLA
    (Waveform Similarity Overlap-Add).
    """
    mono = to_mono_float32(audio)
    speed = max(0.5, min(1.8, float(speed)))
    if abs(speed - 1.0) < 0.015 or mono.size < int(0.08 * sr):
        return mono

    win_len = max(256, int(round(0.030 * sr)))  # 30 мс окно
    if win_len % 2 == 1:
        win_len += 1
    syn_hop = win_len // 2
    ana_hop = max(1, int(round(syn_hop * speed)))
    tol = max(16, int(round(0.008 * sr)))  # +/- 8 мс поиск наилучшей фазы

    window = np.hanning(win_len).astype(np.float32)
    est_out_len = int(math.ceil(mono.size / speed)) + win_len * 2
    out = np.zeros(est_out_len, dtype=np.float32)
    norm = np.zeros(est_out_len, dtype=np.float32)

    ana_pos = 0
    syn_pos = 0
    prev_natural_next: np.ndarray | None = None

    while ana_pos + win_len < mono.size and syn_pos + win_len < est_out_len:
        best_pos = ana_pos
        if prev_natural_next is not None:
            lo = max(0, ana_pos - tol)
            hi = min(mono.size - win_len, ana_pos + tol)
            if hi > lo:
                # Корреляция с естественным продолжением предыдущего кадра для бесшовного стыка
                best_corr = -1e18
                step = 2 if (hi - lo) > 64 else 1
                ref = prev_natural_next
                ref_norm = float(np.linalg.norm(ref)) + 1e-8
                for cand in range(lo, hi + 1, step):
                    seg = mono[cand : cand + syn_hop]
                    corr = float(np.dot(ref, seg)) / (ref_norm * (float(np.linalg.norm(seg)) + 1e-8))
                    if corr > best_corr:
                        best_corr = corr
                        best_pos = cand

        frame = mono[best_pos : best_pos + win_len]
        out[syn_pos : syn_pos + win_len] += frame * window
        norm[syn_pos : syn_pos + win_len] += window * window

        next_ref_start = best_pos + syn_hop
        if next_ref_start + syn_hop <= mono.size:
            prev_natural_next = mono[next_ref_start : next_ref_start + syn_hop]
        else:
            prev_natural_next = None

        ana_pos += ana_hop
        syn_pos += syn_hop

    valid_len = min(est_out_len, syn_pos + syn_hop)
    out = out[:valid_len]
    norm = norm[:valid_len]
    mask = norm > 1e-4
    out[mask] /= norm[mask]
    return remove_clicks_and_pops(out, sr)


def assemble_chunks(
    segments: list[tuple[np.ndarray, int, int]],
    *,
    target_sr: int = 24000,
    speed: float = 1.0,
    target_lufs: float = -14.0,
    true_peak_dbtp: float = -1.0,
    level_between_segments: bool = True,
) -> tuple[np.ndarray, AudioStats]:
    """
    Собирает список реплик/фрагментов [(audio, sr, pause_after_ms), ...] в единую мастер-дорожку:
    - убирает щелчки и лишнюю тишину у каждого фрагмента,
    - выравнивает громкость фрагментов/голосов между собой,
    - применяет скорость без искажения тембра,
    - вставляет точные паузы и нормализует финал к -14 LUFS без перегруза.
    """
    pieces: list[np.ndarray] = []
    for raw_audio, seg_sr, pause_after_ms in segments:
        wav = resample_audio(raw_audio, seg_sr, target_sr)
        wav = remove_clicks_and_pops(wav, target_sr)
        wav = trim_excess_silence(wav, target_sr)
        if abs(speed - 1.0) >= 0.015:
            wav = change_speed_pitch_preserving(wav, target_sr, speed=speed)
        if level_between_segments and wav.size > int(0.12 * target_sr):
            wav, _ = normalize_loudness(
                wav,
                target_sr,
                target_lufs=target_lufs,
                true_peak_dbtp=true_peak_dbtp,
            )
        pieces.append(wav)
        if pause_after_ms > 0:
            # Масштабируем паузы пропорционально скорости, но в разумных пределах
            adj_pause_ms = int(round(pause_after_ms / max(0.65, min(1.45, speed))))
            sil_len = max(0, int(round(target_sr * adj_pause_ms / 1000.0)))
            if sil_len > 0:
                pieces.append(np.zeros(sil_len, dtype=np.float32))

    if not pieces:
        empty = np.zeros(0, dtype=np.float32)
        return empty, AudioStats(0.0, target_sr, -70.0, -90.0)

    combined = np.concatenate(pieces)
    return normalize_loudness(
        combined,
        target_sr,
        target_lufs=target_lufs,
        true_peak_dbtp=true_peak_dbtp,
    )


def master_voice_audio(
    audio: np.ndarray,
    sr: int,
    *,
    speed: float = 1.0,
    target_lufs: float = -14.0,
    true_peak_dbtp: float = -1.0,
) -> tuple[np.ndarray, AudioStats]:
    return assemble_chunks(
        [(audio, sr, 0)],
        target_sr=sr,
        speed=speed,
        target_lufs=target_lufs,
        true_peak_dbtp=true_peak_dbtp,
        level_between_segments=False,
    )


def export_audio(
    audio: np.ndarray,
    sr: int,
    output_path: Path,
    *,
    fmt: str = "wav",
    mp3_bitrate: str = "192k",
) -> Path:
    """Сохраняет аудио в WAV (PCM_16) или MP3 (через ffmpeg)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mono = to_mono_float32(audio)
    fmt_clean = fmt.lower().lstrip(".")

    if fmt_clean == "wav":
        wav_path = output_path.with_suffix(".wav")
        sf.write(str(wav_path), mono, sr, subtype="PCM_16")
        return wav_path

    if fmt_clean == "mp3":
        mp3_path = output_path.with_suffix(".mp3")
        tmp_wav = output_path.with_suffix(".tmp_export.wav")
        sf.write(str(tmp_wav), mono, sr, subtype="PCM_16")
        try:
            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise RuntimeError(
                    "Для экспорта в MP3 требуется установленный пакет ffmpeg. "
                    "В Google Colab он предустановлен; локально установите: sudo apt-get install ffmpeg"
                )
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(tmp_wav),
                    "-vn",
                    "-ar",
                    str(sr),
                    "-ac",
                    "1",
                    "-b:a",
                    mp3_bitrate,
                    str(mp3_path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Ошибка кодирования MP3 (ffmpeg): {proc.stderr.strip()}")
            return mp3_path
        finally:
            tmp_wav.unlink(missing_ok=True)

    raise ValueError(f"Неподдерживаемый формат экспорта: {fmt}")


def measure_multichannel_lufs(audio: np.ndarray, sr: int) -> float:
    """Громкость моно/стерео `(отсчёты, каналы)` по BS.1770-4: энергии каналов складываются."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] == 0 or float(np.max(np.abs(arr))) < 1e-7:
        return -70.0
    power = np.zeros(arr.shape[0], dtype=np.float64)
    for ch in range(arr.shape[1]):
        weighted = np.asarray(_k_weighting_filter(arr[:, ch], sr), dtype=np.float64)
        power += weighted * weighted

    block = min(arr.shape[0], max(1, int(round(0.4 * sr))))
    step = max(1, int(round(0.1 * sr)))
    cumulative = np.concatenate([[0.0], np.cumsum(power)])
    starts = np.arange(0, arr.shape[0] - block + 1, step)
    energies = (cumulative[starts + block] - cumulative[starts]) / block
    loudness = -0.691 + 10.0 * np.log10(np.maximum(energies, 1e-12))
    gated = energies[loudness > -70.0]
    if gated.size == 0:
        return -70.0
    relative_gate = -0.691 + 10.0 * math.log10(float(np.mean(gated))) - 10.0
    final = energies[(loudness > -70.0) & (loudness > relative_gate)]
    if final.size == 0:
        return -70.0
    return -0.691 + 10.0 * math.log10(float(np.mean(final)))


def _limit_linked(arr: np.ndarray, sr: int, ceiling: float) -> np.ndarray:
    """Лимитер с опережением 5 мс и общей для каналов огибающей; потолок держится по истинному пику."""
    oversampled = np.abs(signal.resample_poly(arr, 4, 1, axis=0)).max(axis=1)
    peaks = oversampled[: arr.shape[0] * 4].reshape(arr.shape[0], 4).max(axis=1)
    wanted = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-9))
    half = max(1, int(0.005 * sr))
    held = ndimage.minimum_filter1d(wanted, size=4 * half + 1, mode="nearest")
    smooth = ndimage.uniform_filter1d(held, size=2 * half + 1, mode="nearest")
    limited = arr * smooth.astype(np.float32)[:, None]
    true_peak = float(np.max(np.abs(signal.resample_poly(limited, 4, 1, axis=0))))
    return limited * min(1.0, ceiling / max(true_peak, 1e-9))


def master_sound(
    audio: np.ndarray,
    sr: int,
    *,
    target_lufs: float,
    true_peak_dbtp: float = -1.0,
    fade_in_sec: float = 0.004,
    fade_out_sec: float = 0.03,
    max_limiting_db: float = 0.0,
) -> tuple[np.ndarray, AudioStats]:
    """
    Мастеринг эффектов и музыки с сохранением стерео и динамики: фейды по краям и единое усиление,
    ограниченное истинным пиком. `max_limiting_db` разрешает прижать редкие пики не более чем
    на указанную величину (для музыки), с одинаковым усилением каналов, чтобы не сдвигать стерео.
    """
    arr = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    if arr.ndim == 1:
        arr = arr[:, None]
    n = arr.shape[0]
    if n == 0 or float(np.max(np.abs(arr))) < 1e-5:
        raise ValueError("Модель вернула тишину. Уточните описание или попробуйте другое зерно.")

    n_in = min(n // 2, int(fade_in_sec * sr))
    n_out = min(n // 2, int(fade_out_sec * sr))
    if n_in > 1:
        arr[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)[:, None]
    if n_out > 1:
        arr[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)[:, None]

    true_peak = float(np.max(np.abs(signal.resample_poly(arr, 4, 1, axis=0))))
    true_peak = max(true_peak, float(np.max(np.abs(arr))), 1e-9)
    loudness_gain = 10.0 ** ((target_lufs - measure_multichannel_lufs(arr, sr)) / 20.0)
    ceiling = 10.0 ** (true_peak_dbtp / 20.0)
    peak_gain = ceiling / true_peak
    gain = min(loudness_gain, peak_gain * 10.0 ** (max_limiting_db / 20.0))
    arr *= gain
    if gain > peak_gain:
        arr = _limit_linked(arr, sr, ceiling)
    stats = AudioStats(
        round(n / float(sr), 3),
        sr,
        round(measure_multichannel_lufs(arr, sr), 2),
        round(20.0 * math.log10(max(float(np.max(np.abs(arr))), 1e-9)), 2),
    )
    return arr, stats
