"""Извлечение аудиодорожки из медиафайлов (WAV/MP3/M4A/MP4/MOV/WEBM) и бесшовная нарезка по паузам."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_studio.audio.postprocess import resample_audio, to_mono_float32


@dataclass(frozen=True)
class AudioChunkSpan:
    index: int
    start_sample: int
    end_sample: int
    start_sec: float
    end_sec: float


def extract_audio_to_wav(
    media_path: str | Path,
    output_wav_path: str | Path,
    *,
    sample_rate: int = 24000,
    mono: bool = True,
) -> tuple[Path, float]:
    """
    Надёжно декодирует любой аудио- или видеофайл (WAV, MP3, OGG, M4A, MP4, MKV, WEBM, MOV)
    в PCM_16 WAV с заданной частотой дискретизации. Возвращает `(путь_к_wav, длительность_сек)`.
    """
    src = Path(media_path)
    if not src.exists():
        raise FileNotFoundError(f"Файл не найден: {src}")

    dst = Path(output_wav_path).with_suffix(".wav")
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Быстрый путь через soundfile для WAV/FLAC/OGG без видеоконтейнера
    video_exts = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".m4a", ".aac", ".3gp"}
    if src.suffix.lower() not in video_exts:
        try:
            raw, sr = sf.read(str(src), dtype="float32", always_2d=True)
            if raw.size == 0:
                raise ValueError("Загруженный аудиофайл пуст.")
            if mono:
                mono_arr = to_mono_float32(raw)
                resampled = resample_audio(mono_arr, int(sr), sample_rate)
                sf.write(str(dst), np.clip(resampled, -1.0, 1.0), sample_rate, subtype="PCM_16")
                return dst, round(resampled.size / float(sample_rate), 3)
            channels = [resample_audio(raw[:, ch], int(sr), sample_rate) for ch in range(raw.shape[1])]
            min_len = min(ch.size for ch in channels)
            stereo = np.stack([ch[:min_len] for ch in channels], axis=1)
            sf.write(str(dst), np.clip(stereo, -1.0, 1.0), sample_rate, subtype="PCM_16")
            return dst, round(min_len / float(sample_rate), 3)
        except Exception:
            pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Для чтения медиаконтейнера «{src.name}» требуется системный пакет ffmpeg."
        )

    channels_arg = "1" if mono else "2"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vn",
        "-ac",
        channels_arg,
        "-ar",
        str(int(sample_rate)),
        "-acodec",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not dst.exists():
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"Не удалось извлечь звуковую дорожку из файла «{src.name}»: {err or 'нет аудиопотока'}"
        )

    info = sf.info(str(dst))
    if info.frames <= 0:
        raise ValueError(f"Извлечённая звуковая дорожка из «{src.name}» пуста.")
    return dst, round(float(info.duration), 3)


def split_audio_at_silences(
    audio: np.ndarray,
    sr: int,
    *,
    max_chunk_sec: float = 22.0,
    min_chunk_sec: float = 6.0,
    overlap_sec: float = 0.12,
) -> list[tuple[AudioChunkSpan, np.ndarray]]:
    """
    Разрезает длинную запись по естественным паузам (минимумам RMS-энергии) на куски <= max_chunk_sec.
    Критично для ChatterboxVC (`s3tokenizer` ограничен ~30-секундным окном), чтобы записи любой длины
    конвертировались без обрезки хвоста и с сохранением интонации и ритма.
    """
    mono = to_mono_float32(audio)
    total = mono.size
    max_samples = max(int(sr * max_chunk_sec), 1)
    min_samples = max(int(sr * min_chunk_sec), 1)
    overlap_samples = max(0, int(sr * overlap_sec))

    if total <= max_samples:
        span = AudioChunkSpan(
            index=0,
            start_sample=0,
            end_sample=total,
            start_sec=0.0,
            end_sec=round(total / float(sr), 3),
        )
        return [(span, mono.copy())]

    win = max(1, int(sr * 0.04))  # 40 мс окно поиска тишины
    hop = max(1, int(sr * 0.02))  # 20 мс шаг

    chunks: list[tuple[AudioChunkSpan, np.ndarray]] = []
    cursor = 0
    idx = 0

    while cursor < total:
        remaining = total - cursor
        if remaining <= max_samples:
            end_pos = total
        else:
            search_start = cursor + min(min_samples, max_samples // 2)
            search_end = min(total, cursor + max_samples)
            if search_end - search_start <= win * 2:
                cut_pos = search_end
            else:
                region = mono[search_start:search_end]
                n_frames = max(1, (region.size - win) // hop + 1)
                best_frame = n_frames - 1
                best_rms = float("inf")
                for f_i in range(n_frames):
                    sl = region[f_i * hop : f_i * hop + win]
                    rms = float(np.sqrt(np.mean(sl * sl) + 1e-12))
                    # Лёгкое предпочтение разрезу ближе к концу окна, если энергия одинаково низкая
                    score = rms - 0.0005 * (f_i / float(max(1, n_frames)))
                    if score < best_rms:
                        best_rms = score
                        best_frame = f_i
                cut_pos = search_start + best_frame * hop + (win // 2)
            end_pos = min(total, max(cursor + min_samples, cut_pos))

        seg_start = max(0, cursor - (overlap_samples if idx > 0 else 0))
        seg = mono[seg_start:end_pos].copy()
        span = AudioChunkSpan(
            index=idx,
            start_sample=seg_start,
            end_sample=end_pos,
            start_sec=round(seg_start / float(sr), 3),
            end_sec=round(end_pos / float(sr), 3),
        )
        chunks.append((span, seg))
        if end_pos >= total:
            break
        cursor = end_pos
        idx += 1

    return chunks


def stitch_chunks_with_crossfade(
    chunks: list[np.ndarray],
    sr: int,
    *,
    crossfade_sec: float = 0.12,
) -> np.ndarray:
    """Склеивает сконвертированные фрагменты с плавным косинусным кроссфейдом без щелчков."""
    valid = [to_mono_float32(c) for c in chunks if c is not None and c.size > 0]
    if not valid:
        return np.zeros(0, dtype=np.float32)
    if len(valid) == 1:
        return valid[0]

    xfade = max(0, int(sr * crossfade_sec))
    acc = valid[0]
    for nxt in valid[1:]:
        n_ov = min(xfade, acc.size // 3, nxt.size // 3)
        if n_ov <= 4:
            acc = np.concatenate([acc, nxt]).astype(np.float32)
            continue
        t = np.linspace(0.0, math.pi / 2.0, n_ov, dtype=np.float32)
        fade_out = np.cos(t) ** 2
        fade_in = np.sin(t) ** 2
        blended = acc[-n_ov:] * fade_out + nxt[:n_ov] * fade_in
        acc = np.concatenate([acc[:-n_ov], blended, nxt[n_ov:]]).astype(np.float32)
    return acc


@dataclass(frozen=True)
class MediaProbeInfo:
    duration_sec: float
    has_video: bool
    has_audio: bool
    video_codec: str = ""
    width: int = 0
    height: int = 0


def probe_media_info(media_path: str | Path) -> MediaProbeInfo:
    """Возвращает длительность и наличие видео/аудиопотоков через ffprobe (или soundfile для чистого WAV)."""
    src = Path(media_path)
    if not src.exists():
        raise FileNotFoundError(f"Медиафайл не найден: {src}")

    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        import json

        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,duration",
            "-of",
            "json",
            str(src),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                data = json.loads(proc.stdout)
                streams = data.get("streams", [])
                has_v = False
                has_a = False
                v_codec = ""
                w, h = 0, 0
                max_s_dur = 0.0
                for st in streams:
                    ctype = str(st.get("codec_type", ""))
                    sd = float(st.get("duration") or 0.0)
                    max_s_dur = max(max_s_dur, sd)
                    if ctype == "video":
                        has_v = True
                        v_codec = str(st.get("codec_name", ""))
                        w = int(st.get("width") or 0)
                        h = int(st.get("height") or 0)
                    elif ctype == "audio":
                        has_a = True
                fmt_dur = float((data.get("format") or {}).get("duration") or 0.0)
                dur = round(max(fmt_dur, max_s_dur), 3)
                return MediaProbeInfo(
                    duration_sec=dur,
                    has_video=has_v,
                    has_audio=has_a,
                    video_codec=v_codec,
                    width=w,
                    height=h,
                )
            except Exception:
                pass

    info = sf.info(str(src))
    return MediaProbeInfo(
        duration_sec=round(float(info.duration), 3),
        has_video=False,
        has_audio=info.frames > 0,
    )


def mux_video_with_audio_mp4(
    source_video_path: str | Path,
    dubbed_audio_wav_path: str | Path,
    output_mp4_path: str | Path,
    *,
    audio_bitrate: str = "192k",
) -> Path:
    """
    Собирает финальное дублированное видео `.mp4` без потери качества видеопотока:
    - если исходный кодек совместим с MP4 (`h264` / `hevc`), выполняет мгновенное `-c:v copy` с `-movflags +faststart`;
    - иначе (VP9/WebM/AV1/AVI или если вход был чистым аудиофайлом) кодирует совместимый H.264 `yuv420p`,
      чтобы готовый `.mp4` гарантированно открывался на телефоне (iOS Safari / Android Chrome).
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Для сборки дублированного MP4-видео требуется системный пакет ffmpeg.")

    src_v = Path(source_video_path)
    src_a = Path(dubbed_audio_wav_path)
    dst = Path(output_mp4_path).with_suffix(".mp4")
    dst.parent.mkdir(parents=True, exist_ok=True)

    probe = probe_media_info(src_v)
    if not probe.has_video:
        # Если на вход дубляжа подали чистый аудиофайл (подкаст/лекцию), создаём компактный MP4 с тёмным студийным фоном
        audio_info = sf.info(str(src_a))
        dur = max(0.5, float(audio_info.duration))
        cmd_black = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x121417:s=1280x720:r=24:d={dur:.3f}",
            "-i",
            str(src_a),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "stillimage",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-movflags",
            "+faststart",
            "-shortest",
            str(dst),
        ]
        proc = subprocess.run(cmd_black, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 or not dst.exists():
            raise RuntimeError(f"Ошибка сборки MP4 из аудиодорожки: {(proc.stderr or '').strip()}")
        return dst

    can_copy = probe.video_codec.lower() in {"h264", "avc1", "hevc", "h265", "mpeg4"}
    if can_copy:
        cmd_copy = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_v),
            "-i",
            str(src_a),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-movflags",
            "+faststart",
            str(dst),
        ]
        proc = subprocess.run(cmd_copy, capture_output=True, text=True, timeout=300)
        if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return dst

    # Резервное перекодирование в мобильно-совместимый H.264 MP4
    cmd_reencode = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_v),
        "-i",
        str(src_a),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        audio_bitrate,
        "-movflags",
        "+faststart",
        str(dst),
    ]
    proc2 = subprocess.run(cmd_reencode, capture_output=True, text=True, timeout=600)
    if proc2.returncode != 0 or not dst.exists():
        raise RuntimeError(f"Не удалось собрать дублированный MP4: {(proc2.stderr or '').strip()}")
    return dst
