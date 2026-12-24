"""Сервис этапа 5: звуковые эффекты (MOSS-SoundEffect v2.0) и музыка (ACE-Step 1.5) по описанию."""

from __future__ import annotations

import random
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import soundfile as sf

from voice_studio.adapters.sound_generator import (
    MUSIC_MAX_SECONDS,
    MUSIC_MIN_SECONDS,
    SFX_MAX_SECONDS,
    BaseSoundGeneratorAdapter,
    SoundRequest,
)
from voice_studio.adapters.translator import BaseTranslatorAdapter
from voice_studio.audio.postprocess import AudioStats, master_sound
from voice_studio.core.storage import HistoryEntry
from voice_studio.services.audio_tools_service import _encode_mp3_preserving_channels
from voice_studio.services.tts_service import StudioTTSService

MAX_VARIANTS = 4
_CYRILLIC_RE = re.compile(r"[а-яё]", re.IGNORECASE)


@dataclass
class SoundVariant:
    number: int
    seed: int
    wav_path: Path
    mp3_path: Path | None
    stats: AudioStats
    history_entry: HistoryEntry


@dataclass
class SoundJobOutput:
    job_id: str
    kind: str  # "sfx" | "music"
    prompt_used: str
    variants: list[SoundVariant]


class SoundService:
    """Генерация эффектов и музыки с переводом русских описаний, вариантами и историей на Google Диске."""

    def __init__(self, tts_service: StudioTTSService) -> None:
        self.config = tts_service.config
        self.model_manager = tts_service.model_manager
        self.history = tts_service.history
        self._prompt_cache: dict[tuple[str, str], str] = {}

    def resolve_prompt(
        self,
        description: str,
        *,
        kind: str,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> str:
        """Возвращает английский промпт: русское описание переводится, английское идёт как есть."""
        text = " ".join((description or "").split())
        if not text:
            raise ValueError("Опишите звук или музыку, которую нужно создать.")
        if not _CYRILLIC_RE.search(text):
            return text
        key = (kind, text)
        if key not in self._prompt_cache:
            if progress_cb:
                progress_cb(0.03, "Перевод описания на английский для модели...")
            translator: BaseTranslatorAdapter = self.model_manager.acquire(  # type: ignore[assignment]
                "qwen_translate",
                progress_cb=(lambda msg: progress_cb(0.05, msg)) if progress_cb else None,
            )
            translated = translator.translate_description(text, kind=kind).strip()
            if not translated or _CYRILLIC_RE.search(translated):
                raise RuntimeError(
                    "Не удалось перевести описание. Напишите его на английском — модель понимает его напрямую."
                )
            self._prompt_cache[key] = translated
        return self._prompt_cache[key]

    def generate_sfx(
        self,
        description: str,
        *,
        duration_sec: float = 5.0,
        variants: int = 2,
        high_quality: bool = False,
        seed: int | None = None,
        export_mp3: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> SoundJobOutput:
        if not 0.5 <= float(duration_sec) <= SFX_MAX_SECONDS:
            raise ValueError(f"Длительность эффекта — от 0,5 до {SFX_MAX_SECONDS:.0f} сек.")
        return self._run(
            kind="sfx",
            engine="moss_sfx",
            description=description,
            duration_sec=float(duration_sec),
            variants=variants,
            steps=100 if high_quality else 50,
            seed=seed,
            target_lufs=-16.0,
            fade_out_sec=0.03,
            export_mp3=export_mp3,
            progress_cb=progress_cb,
        )

    def generate_music(
        self,
        description: str,
        *,
        duration_sec: float = 60.0,
        variants: int = 2,
        lyrics: str = "",
        vocal_language: str = "ru",
        bpm: int | None = None,
        seed: int | None = None,
        export_mp3: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> SoundJobOutput:
        if not MUSIC_MIN_SECONDS <= float(duration_sec) <= MUSIC_MAX_SECONDS:
            raise ValueError(
                f"Длительность музыки — от {MUSIC_MIN_SECONDS:.0f} до {MUSIC_MAX_SECONDS:.0f} сек."
            )
        if bpm and not 30 <= int(bpm) <= 300:
            raise ValueError("Темп должен быть от 30 до 300 BPM (0 — выберет модель).")
        return self._run(
            kind="music",
            engine="ace_step",
            description=description,
            duration_sec=float(duration_sec),
            variants=variants,
            steps=8,
            seed=seed,
            target_lufs=self.config.target_lufs,
            fade_out_sec=1.5,
            export_mp3=export_mp3,
            lyrics=lyrics or "",
            vocal_language=vocal_language,
            bpm=int(bpm) if bpm else None,
            progress_cb=progress_cb,
        )

    def _run(
        self,
        *,
        kind: str,
        engine: str,
        description: str,
        duration_sec: float,
        variants: int,
        steps: int,
        seed: int | None,
        target_lufs: float,
        fade_out_sec: float,
        export_mp3: bool,
        lyrics: str = "",
        vocal_language: str = "unknown",
        bpm: int | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> SoundJobOutput:
        self.config.require_disk_space()
        count = max(1, min(MAX_VARIANTS, int(variants)))
        prompt = self.resolve_prompt(description, kind=kind, progress_cb=progress_cb)

        if progress_cb:
            progress_cb(0.10, "Подготовка модели...")
        adapter: BaseSoundGeneratorAdapter = self.model_manager.acquire(  # type: ignore[assignment]
            engine,
            progress_cb=(lambda msg: progress_cb(0.12, msg)) if progress_cb else None,
        )

        job_id = f"{kind}_{uuid.uuid4().hex[:10]}"
        out_dir = self.config.exports_dir / job_id
        work_dir = self.config.cache_dir / "sound_jobs" / job_id
        base_seed = int(seed) if seed is not None else random.randrange(1, 2**31 - MAX_VARIANTS)
        ready: list[SoundVariant] = []
        try:
            for number in range(1, count + 1):
                if progress_cb:
                    progress_cb(0.20 + 0.75 * (number - 1) / count, f"Вариант {number} из {count}...")
                variant_seed = base_seed + number - 1
                raw = adapter.generate(
                    SoundRequest(
                        prompt=prompt,
                        output_path=str((work_dir / f"raw_{number}.wav").resolve()),
                        duration_sec=duration_sec,
                        seed=variant_seed,
                        steps=steps,
                        lyrics=lyrics,
                        vocal_language=vocal_language,
                        bpm=bpm,
                    )
                )
                audio, sr = sf.read(str(raw.wav_path), dtype="float32", always_2d=True)
                mastered, stats = master_sound(
                    audio,
                    int(sr),
                    target_lufs=target_lufs,
                    true_peak_dbtp=self.config.true_peak_dbtp,
                    fade_out_sec=fade_out_sec,
                    max_limiting_db=6.0 if kind == "music" else 0.0,
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                wav_path = out_dir / f"{kind}_{number}.wav"
                sf.write(str(wav_path), mastered, int(sr), subtype="PCM_16")
                mp3_path = (
                    _encode_mp3_preserving_channels(wav_path, wav_path.with_suffix(".mp3"))
                    if export_mp3
                    else None
                )
                # Каждый вариант сразу попадает в историю: обрыв Colab не теряет уже готовое
                entry = self.history.add_entry(
                    kind=kind,
                    engine=engine,
                    voice_id="",
                    voice_name="Музыка" if kind == "music" else "Эффект",
                    language="en",
                    raw_text=description.strip(),
                    prepared_text=prompt,
                    source_audio_path=wav_path,
                    duration_sec=stats.duration_sec,
                    sample_rate=int(sr),
                    lufs=stats.lufs,
                    params={"seed": variant_seed, "steps": steps, "bpm": bpm, "lyrics": lyrics},
                )
                ready.append(SoundVariant(number, variant_seed, wav_path, mp3_path, stats, entry))
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        return SoundJobOutput(job_id=job_id, kind=kind, prompt_used=prompt, variants=ready)
