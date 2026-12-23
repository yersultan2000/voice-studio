"""Главный сервис этапа 1: TTS длинных текстов с докачкой после обрыва, Voice Design (3 варианта), Voice Cloning."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest, VoiceDesignCandidate
from voice_studio.adapters.chatterbox_tts import ChatterboxMultilingualV3Adapter
from voice_studio.adapters.qwen_tts import (
    Qwen3TTSBaseCloneAdapter,
    Qwen3TTSCustomVoiceAdapter,
    Qwen3TTSVoiceDesignAdapter,
)
from voice_studio.audio.denoise import CloneSampleReport
from voice_studio.audio.postprocess import (
    AudioStats,
    assemble_chunks,
    export_audio,
    master_voice_audio,
)
from voice_studio.config import StudioConfig, resolve_studio_config
from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import ModelManager
from voice_studio.core.storage import (
    CheckpointStore,
    HistoryEntry,
    HistoryStore,
    PreferencesStore,
    SynthesisCheckpoint,
)
from voice_studio.text.chunker import TextChunk, split_text_to_chunks
from voice_studio.text.normalizer import PreparedText, TextNormalizer
from voice_studio.text.pronunciation import PronunciationDictionary
from voice_studio.voices.library import VoiceLibrary, VoiceProfile

DEFAULT_DESIGN_PREVIEW_RU = (
    "Здравствуйте! Это пробная запись нового голоса в студии Дубль. "
    "Проверяем чёткость дикции, дыхание и глубину тембра."
)
DEFAULT_DESIGN_PREVIEW_EN = (
    "Hello! This is a voice design audition in Dubl Studio. "
    "Checking clarity, pacing, warmth, and natural vocal presence."
)


@dataclass
class TTSJobOutput:
    job_id: str
    wav_path: Path
    mp3_path: Path | None
    stats: AudioStats
    prepared: PreparedText
    total_chunks: int
    resumed_chunks: int
    engine_used: str
    voice_used: VoiceProfile
    history_entry: HistoryEntry


class StudioTTSService:
    """Единый фасад озвучки, подготовки текста, дизайна и клонирования голосов."""

    def __init__(
        self,
        config: StudioConfig | None = None,
        *,
        model_manager: ModelManager | None = None,
        register_default_adapters: bool = True,
    ) -> None:
        self.config = config or resolve_studio_config()
        self.env_manager = IsolatedEnvManager(self.config)
        self.model_manager = model_manager or ModelManager(self.config, self.env_manager)
        self.dictionary = PronunciationDictionary(self.config.pronunciation_dict_path)
        self.normalizer = TextNormalizer(self.dictionary)
        self.voices = VoiceLibrary(self.config)
        self.history = HistoryStore(self.config)
        self.checkpoints = CheckpointStore(self.config)
        self.preferences = PreferencesStore(self.config)

        if register_default_adapters:
            self._register_default_adapters()

    def _register_default_adapters(self) -> None:
        existing = set(self.model_manager.list_registered())
        defaults: tuple[BaseTTSAdapter, ...] = (
            Qwen3TTSCustomVoiceAdapter(self.env_manager, self.config.cache_dir),
            Qwen3TTSBaseCloneAdapter(self.env_manager, self.config.cache_dir),
            Qwen3TTSVoiceDesignAdapter(self.env_manager, self.config.cache_dir),
            ChatterboxMultilingualV3Adapter(self.env_manager, self.config.cache_dir),
        )
        for adapter in defaults:
            if adapter.adapter_id not in existing:
                self.model_manager.register(adapter)

    def resolve_engine_for_voice(self, requested_engine: str, voice: VoiceProfile) -> str:
        """Автоматически подбирает совместимый адаптер Qwen (CustomVoice vs Base) под тип голоса."""
        if requested_engine in ("qwen", "qwen_custom", "qwen_base"):
            if voice.supports_qwen_custom:
                return "qwen_custom"
            if voice.has_reference_audio:
                return "qwen_base"
            raise ValueError(
                f"Голос «{voice.name}» не содержит эталонного аудио для Qwen3-TTS. "
                "Выберите движок Chatterbox Multilingual V3 или другой голос."
            )
        if requested_engine == "chatterbox_v3":
            if voice.supports_qwen_custom and not voice.has_reference_audio:
                raise ValueError(
                    f"Голос «{voice.name}» встроен в Qwen3-TTS CustomVoice. "
                    "Для Chatterbox Multilingual V3 выберите «Студийный базовый (Chatterbox V3)», "
                    "клонированный или созданный через Voice Design голос."
                )
            return "chatterbox_v3"
        return requested_engine

    def preview_text(
        self,
        text: str,
        *,
        language: str = "auto",
        engine: str = "qwen_custom",
        restore_yo: bool = True,
        apply_dictionary: bool = True,
        max_chunk_chars: int = 240,
        sentence_pause_ms: int = 280,
    ) -> tuple[PreparedText, list[TextChunk]]:
        if not text or not text.strip():
            raise ValueError("Введите текст для подготовки и озвучки.")
        prepared = self.normalizer.prepare(
            text,
            language=language,
            engine=engine,
            restore_yo_letters=restore_yo,
            apply_dictionary=apply_dictionary,
        )
        chunks = split_text_to_chunks(
            prepared.normalized_canonical,
            engine=engine,
            max_chars=max_chunk_chars,
            sentence_pause_ms=sentence_pause_ms,
            paragraph_pause_ms=max(sentence_pause_ms + 260, int(sentence_pause_ms * 1.9)),
        )
        return prepared, chunks

    def synthesize_text(
        self,
        text: str,
        *,
        voice_id: str,
        engine: str = "qwen_custom",
        language: str = "auto",
        speed: float = 1.0,
        sentence_pause_ms: int = 280,
        stability: float = 0.65,
        expressiveness: float = 0.50,
        style_instruct: str = "",
        restore_yo: bool = True,
        apply_dictionary: bool = True,
        export_mp3: bool = False,
        seed: int | None = None,
        resume_if_exists: bool = True,
        explicit_job_id: str | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> TTSJobOutput:
        """
        Озвучивает короткие и длинные тексты с чекпоинтом после каждого фрагмента
        и финальным мастерингом до -14 LUFS без перегруза.
        """
        if not text or not text.strip():
            raise ValueError("Поле текста пустое. Введите текст на русском или английском языке.")

        self.config.require_disk_space()
        voice = self.voices.get_voice(voice_id)
        actual_engine = self.resolve_engine_for_voice(engine, voice)

        prepared, chunks = self.preview_text(
            text,
            language=language,
            engine=actual_engine,
            restore_yo=restore_yo,
            apply_dictionary=apply_dictionary,
            sentence_pause_ms=sentence_pause_ms,
        )
        if not chunks:
            raise ValueError("После очистки служебных тегов не осталось текста для озвучки.")

        params_fp = {
            "stability": round(float(stability), 3),
            "expressiveness": round(float(expressiveness), 3),
            "style_instruct": style_instruct.strip(),
            "sentence_pause_ms": int(sentence_pause_ms),
            "speed": round(float(speed), 3),
        }
        job_id = explicit_job_id or self.checkpoints.compute_job_id(
            engine=actual_engine,
            voice_id=voice.voice_id,
            language=prepared.language,
            prepared_chunks=[c.engine_text for c in chunks],
            params_fingerprint=params_fp,
        )
        job_dir = self.checkpoints.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        chunk_dicts = [
            {
                "index": c.index,
                "engine_text": c.engine_text,
                "inspector_text": c.inspector_text,
                "pause_after_ms": c.pause_after_ms,
            }
            for c in chunks
        ]
        if not resume_if_exists and self.checkpoints.manifest_path(job_id).exists():
            # Принудительная перегенерация с нуля
            for old_wav in job_dir.glob("chunk_*.wav"):
                old_wav.unlink(missing_ok=True)
            self.checkpoints.manifest_path(job_id).unlink(missing_ok=True)

        ckpt = self.checkpoints.load_or_create(
            job_id=job_id,
            engine=actual_engine,
            voice_id=voice.voice_id,
            language=prepared.language,
            raw_text=text,
            chunks=chunk_dicts,
            params=params_fp,
        )

        # Определяем, нужно ли вообще загружать модель (вдруг все фрагменты уже были готовы до обрыва)
        pending_indices = [
            c.index
            for c in chunks
            if not (
                str(c.index) in ckpt.completed_chunks
                and Path(ckpt.completed_chunks[str(c.index)]).exists()
            )
        ]
        resumed_count = len(chunks) - len(pending_indices)

        adapter: BaseTTSAdapter | None = None
        if pending_indices:
            if progress_cb:
                progress_cb(0.05, f"Подготовка модели ({actual_engine})...")
            adapter_proto = self.model_manager.acquire(
                actual_engine,
                progress_cb=(lambda msg: progress_cb(0.08, msg)) if progress_cb else None,
            )
            adapter = adapter_proto  # type: ignore[assignment]

        ref_wav = voice.resolve_reference_for_emotion(prepared.detected_emotion)
        cross_lingual = bool(
            ref_wav
            and voice.language_hint
            and voice.language_hint.lower()[:2] != prepared.language.lower()[:2]
        )

        assembled_inputs: list[tuple[np.ndarray, int, int]] = []
        total = len(chunks)

        for chunk in chunks:
            idx_key = str(chunk.index)
            chunk_wav_path = job_dir / f"chunk_{chunk.index:04d}.wav"

            if idx_key in ckpt.completed_chunks and Path(ckpt.completed_chunks[idx_key]).exists():
                saved_path = Path(ckpt.completed_chunks[idx_key])
                seg_audio, seg_sr = sf.read(str(saved_path), dtype="float32", always_2d=False)
            else:
                assert adapter is not None
                if progress_cb:
                    frac = 0.12 + 0.76 * (chunk.index / max(1, total))
                    progress_cb(
                        frac,
                        f"Озвучка фрагмента {chunk.index + 1} из {total}...",
                    )
                chunk_seed = (seed + chunk.index) if seed is not None else None
                req = SynthesisRequest(
                    text=chunk.engine_text,
                    language=prepared.language,
                    speaker_id=voice.qwen_speaker_id,
                    reference_wav=ref_wav,
                    reference_text=voice.reference_text,
                    style_instruct=style_instruct,
                    stability=stability,
                    expressiveness=expressiveness,
                    seed=chunk_seed,
                    extra={"cross_lingual_clone": cross_lingual},
                )
                res = adapter.synthesize(req)
                sf.write(str(chunk_wav_path), res.audio, res.sample_rate, subtype="PCM_16")
                self.checkpoints.mark_chunk_done(ckpt, chunk.index, chunk_wav_path)
                seg_audio, seg_sr = res.audio, res.sample_rate

            assembled_inputs.append(
                (np.asarray(seg_audio, dtype=np.float32), int(seg_sr), chunk.pause_after_ms)
            )

        if progress_cb:
            progress_cb(0.92, "Мастеринг звука: удаление щелчков, выравнивание и -14 LUFS...")

        master_audio, stats = assemble_chunks(
            assembled_inputs,
            target_sr=self.config.default_sample_rate,
            speed=speed,
            target_lufs=self.config.target_lufs,
            true_peak_dbtp=self.config.true_peak_dbtp,
            level_between_segments=(total > 1),
        )

        stamp = int(time.time())
        base_out = self.config.exports_dir / f"tts_{stamp}_{uuid.uuid4().hex[:6]}"
        wav_path = export_audio(master_audio, stats.sample_rate, base_out, fmt="wav")
        mp3_path = (
            export_audio(master_audio, stats.sample_rate, base_out, fmt="mp3")
            if export_mp3
            else None
        )

        ckpt.status = "completed"
        self.checkpoints.save(ckpt)

        history_entry = self.history.add_entry(
            kind="tts",
            engine=actual_engine,
            voice_id=voice.voice_id,
            voice_name=voice.name,
            language=prepared.language,
            raw_text=text,
            prepared_text=prepared.inspector_text,
            source_audio_path=wav_path,
            duration_sec=stats.duration_sec,
            sample_rate=stats.sample_rate,
            lufs=stats.lufs,
            params={**params_fp, "resumed_chunks": resumed_count, "total_chunks": total},
        )

        if progress_cb:
            progress_cb(1.0, "Готово.")

        return TTSJobOutput(
            job_id=job_id,
            wav_path=wav_path,
            mp3_path=mp3_path,
            stats=stats,
            prepared=prepared,
            total_chunks=total,
            resumed_chunks=resumed_count,
            engine_used=actual_engine,
            voice_used=voice,
            history_entry=history_entry,
        )

    def get_incomplete_checkpoint(self) -> SynthesisCheckpoint | None:
        return self.checkpoints.find_latest_incomplete()

    def resume_latest_incomplete(
        self,
        *,
        export_mp3: bool = False,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> TTSJobOutput:
        """Продолжает последнюю оборванную озвучку с первой недостающей реплики."""
        ckpt = self.checkpoints.find_latest_incomplete()
        if ckpt is None:
            raise ValueError("Нет незавершённых задач озвучки для продолжения.")
        params = ckpt.params or {}
        return self.synthesize_text(
            ckpt.raw_text,
            voice_id=ckpt.voice_id,
            engine=ckpt.engine,
            language=ckpt.language,
            speed=float(params.get("speed", 1.0)),
            sentence_pause_ms=int(params.get("sentence_pause_ms", 280)),
            stability=float(params.get("stability", 0.65)),
            expressiveness=float(params.get("expressiveness", 0.50)),
            style_instruct=str(params.get("style_instruct", "")),
            export_mp3=export_mp3,
            resume_if_exists=True,
            explicit_job_id=ckpt.job_id,
            progress_cb=progress_cb,
        )

    def design_voice_variants(
        self,
        description: str,
        *,
        preview_text: str = "",
        language: str = "ru",
        base_seed: int = 42,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> list[VoiceDesignCandidate]:
        """
        Генерирует 3 различных варианта голоса по текстовому описанию через Qwen3-TTS VoiceDesign,
        чтобы пользователь прослушал все три и сохранил лучший в библиотеку.
        """
        desc = description.strip()
        if len(desc) < 5:
            raise ValueError(
                "Опишите желаемый голос подробнее (пол, возраст, тембр, темп, характер подачи)."
            )

        self.config.require_disk_space()
        lang = "ru" if language.lower().startswith("ru") else "en"
        sample_phrase = preview_text.strip() or (
            DEFAULT_DESIGN_PREVIEW_RU if lang == "ru" else DEFAULT_DESIGN_PREVIEW_EN
        )
        prepared = self.normalizer.prepare(sample_phrase, language=lang, engine="qwen_design")

        if progress_cb:
            progress_cb(0.08, "Загрузка модели Qwen3-TTS VoiceDesign...")

        adapter: BaseTTSAdapter = self.model_manager.acquire(  # type: ignore[assignment]
            "qwen_design",
            progress_cb=(lambda msg: progress_cb(0.12, msg)) if progress_cb else None,
        )

        nuances_ru = (
            ("Вариант 1 — Точный баланс", "", 0.68),
            ("Вариант 2 — Мягкий ближний тембр", "Тёплый мягкий ближний микрофонный план, спокойное дыхание.", 0.55),
            ("Вариант 3 — Выразительный плотный", "Чуть более фактурный тембр, уверенная живая динамика.", 0.42),
        )
        nuances_en = (
            ("Вариант 1 — Точный баланс", "", 0.68),
            ("Вариант 2 — Мягкий ближний тембр", "Warm intimate close-mic presence, smooth natural breathing.", 0.55),
            ("Вариант 3 — Выразительный плотный", "Rich textured resonance with lively confident articulation.", 0.42),
        )
        nuance_list = nuances_ru if lang == "ru" else nuances_en

        design_dir = self.config.cache_dir / "voice_design_candidates"
        design_dir.mkdir(parents=True, exist_ok=True)
        batch_tag = uuid.uuid4().hex[:8]

        candidates: list[VoiceDesignCandidate] = []
        for idx, (label, extra_nuance, stab) in enumerate(nuance_list, start=1):
            if progress_cb:
                progress_cb(0.15 + 0.26 * (idx - 1), f"Синтез: {label} ({idx}/3)...")
            full_prompt = f"{desc}. {extra_nuance}".strip() if extra_nuance else desc
            res = adapter.synthesize(
                SynthesisRequest(
                    text=prepared.engine_text,
                    language=lang,
                    style_instruct=full_prompt,
                    stability=stab,
                    expressiveness=0.55,
                    seed=int(base_seed) + idx * 137,
                )
            )
            mastered, stats = master_voice_audio(
                res.audio,
                res.sample_rate,
                target_lufs=self.config.target_lufs,
                true_peak_dbtp=self.config.true_peak_dbtp,
            )
            cand_path = design_dir / f"design_{batch_tag}_v{idx}.wav"
            sf.write(str(cand_path), mastered, stats.sample_rate, subtype="PCM_16")
            candidates.append(
                VoiceDesignCandidate(
                    variant_index=idx,
                    label=label,
                    prompt_used=full_prompt,
                    preview_text=prepared.engine_text,
                    wav_path=cand_path,
                    sample_rate=stats.sample_rate,
                    duration_sec=stats.duration_sec,
                    lufs=stats.lufs,
                )
            )

        if progress_cb:
            progress_cb(1.0, "Три варианта голоса готовы к прослушиванию.")
        return candidates

    def save_designed_voice(
        self,
        *,
        name: str,
        candidate: VoiceDesignCandidate,
        language: str = "ru",
    ) -> VoiceProfile:
        profile = self.voices.add_designed_voice(
            name=name,
            generated_wav_path=candidate.wav_path,
            reference_text=candidate.preview_text,
            design_prompt=candidate.prompt_used,
            language_hint=language,
        )
        self.history.add_entry(
            kind="voice_design",
            engine="qwen_design",
            voice_id=profile.voice_id,
            voice_name=profile.name,
            language=language,
            raw_text=candidate.preview_text,
            prepared_text=candidate.preview_text,
            source_audio_path=Path(profile.reference_wav or candidate.wav_path),
            duration_sec=candidate.duration_sec,
            sample_rate=candidate.sample_rate,
            lufs=candidate.lufs,
            params={"prompt": candidate.prompt_used, "variant": candidate.variant_index},
        )
        return profile

    def clone_voice(
        self,
        *,
        name: str,
        sample_audio_path: str | Path,
        consent_confirmed: bool,
        reference_text: str = "",
        description: str = "",
        language: str = "ru",
        denoise: bool = True,
        auto_trim_over_30s: bool = True,
    ) -> tuple[VoiceProfile, CloneSampleReport]:
        profile, report = self.voices.add_cloned_voice(
            name=name,
            sample_audio_path=sample_audio_path,
            consent_confirmed=consent_confirmed,
            reference_text=reference_text,
            description=description,
            language_hint=language,
            denoise=denoise,
            auto_trim_over_30s=auto_trim_over_30s,
        )
        return profile, report
