"""Полный сервис дубляжа видео (Этап 4):
1) Видео -> отделение голоса от музыки/фона -> распознавание с таймкодами и спикерами -> перевод с укладкой.
2) Ручная правка перевода, эмоций и голосов спикеров пользователем.
3) Озвучка (с докачкой с последней готовой реплики после обрыва Colab) -> подгонка по времени (WSOLA) ->
   сведение с фоном (sidechain ducking) -> сборка готового `.mp4`, `.srt`, `.wav`, `.mp3` и `.zip`.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest
from voice_studio.adapters.speaker_sim import SpeakerSimilarityAdapter
from voice_studio.adapters.translator import BaseTranslatorAdapter, TranslationSegmentInput
from voice_studio.adapters.voice_isolator import BaseVoiceIsolatorAdapter, IsolationRequest
from voice_studio.adapters.whisper_asr import FasterWhisperAdapter
from voice_studio.audio.media import (
    extract_audio_to_wav,
    mux_video_with_audio_mp4,
    probe_media_info,
)
from voice_studio.audio.pitch import voice_gender
from voice_studio.audio.postprocess import export_audio, measure_integrated_lufs, to_mono_float32
from voice_studio.dubbing.project import (
    DubbingProject,
    DubbingProjectStore,
    DubbingSegment,
    apply_editable_script_to_project,
)
from voice_studio.dubbing.time_align import (
    build_dubbed_voice_timeline,
    fit_speech_to_timeslot,
    mix_voice_with_background,
)
from voice_studio.export.exporter import SubtitleCue, write_srt_file
from voice_studio.quality.take_selector import (
    TakeCandidate,
    evaluate_transcript_accuracy,
    select_best_take,
)
from voice_studio.services.tts_service import StudioTTSService, synthesize_plausible
from voice_studio.stt.diarizer import diarize_transcription
from voice_studio.voices.library import BUILTIN_VOICES, resolve_emotion_prosody

_DUB_MAX_STABILITY_STEPS = (0.72, 0.62, 0.54, 0.68)


class DubbingService:
    """Управление полным конвейером дубляжа видео с соблюдением лимита 1 модели в VRAM."""

    def __init__(self, tts_service: StudioTTSService) -> None:
        self.tts = tts_service
        self.config = tts_service.config
        self.model_manager = tts_service.model_manager
        self.store = DubbingProjectStore(self.config)

    def default_speaker_voices(
        self,
        speakers: list[str],
        *,
        engine: str = "qwen_custom",
        existing: dict[str, str] | None = None,
        genders: dict[str, str] | None = None,
    ) -> dict[str, str]:
        available = self.tts.voices.list_voices("chatterbox_v3" if engine == "chatterbox_v3" else None)
        if engine != "chatterbox_v3":
            available = [v for v in available if v.supports_qwen_custom or v.has_reference_audio]
        if not available:
            available = list(BUILTIN_VOICES)
        return self.tts.voices.cast_characters(speakers, available, existing, genders)

    @staticmethod
    def _speaker_genders(segments: list[Any], vocals_wav: Path) -> dict[str, str]:
        """Определяет пол каждого говорящего по высоте его голоса в исходном видео."""
        audio, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=False)
        pieces: dict[str, list[np.ndarray]] = {}
        for seg in segments:
            pieces.setdefault(seg.speaker, []).append(audio[int(seg.start * sr) : int(seg.end * sr)])
        found = {spk: voice_gender(np.concatenate(parts), int(sr)) for spk, parts in pieces.items()}
        return {spk: gender for spk, gender in found.items() if gender}

    def analyze_and_translate_video(
        self,
        source_video_path: str | Path,
        *,
        title: str = "",
        source_lang: str = "auto",
        target_lang: str = "ru",
        num_speakers: int | None = None,
        tts_engine: str = "qwen_custom",
        quality_mode: str = "fast",
        separate_background: bool = True,
        isolator_engine: str = "mel_band_roformer",
        background_gain_db: float = -2.0,
        ducking_db: float = -6.5,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> DubbingProject:
        """
        Фаза 1 дубляжа:
        - сохраняет исходное видео в проект на Google Drive,
        - отделяет чистый голос от музыки/интершума (сохраняя фон для финального сведения),
        - распознаёт речь с таймкодами и разделяет по говорящим,
        - переводит реплики на целевой язык с укладкой под длительность слотов,
        - возвращает проект, готовый к ручной правке текста перевода пользователем.
        """
        src = Path(source_video_path)
        if not src.exists():
            raise FileNotFoundError(f"Видеофайл не найден: {src}")

        # Копия исходника + готовое видео + WAV-дорожки голоса, фона и дубляжа
        needed_gb = (2 * src.stat().st_size + probe_media_info(src).duration_sec * 1_200_000) / 1024**3
        self.config.require_disk_space(required_gb=self.config.min_free_gb + needed_gb)
        project_id = self.store.new_project_id()
        proj_dir = self.store.project_dir(project_id)

        ext = src.suffix.lower() or ".mp4"
        stored_video = proj_dir / f"source_media{ext}"
        if src.resolve() != stored_video.resolve():
            shutil.copy2(src, stored_video)

        if progress_cb:
            progress_cb(0.05, "Проверка видеоконтейнера и извлечение звука...")
        media_info = probe_media_info(stored_video)
        stereo_44k_wav, dur_44k = extract_audio_to_wav(
            stored_video,
            proj_dir / "source_audio_44k.wav",
            sample_rate=44100,
            mono=False,
        )
        video_dur = max(media_info.duration_sec, dur_44k)

        vocals_wav = proj_dir / "vocals_clean.wav"
        bg_wav = proj_dir / "background_stem.wav"

        if separate_background:
            if progress_cb:
                progress_cb(0.14, f"Отделение голоса от фоновой музыки и шума ({isolator_engine})...")
            iso_adapter: BaseVoiceIsolatorAdapter = self.model_manager.acquire(
                isolator_engine,
                progress_cb=(lambda m: progress_cb(0.18, m)) if progress_cb else None,
            )
            iso_adapter.isolate(
                IsolationRequest(
                    source_wav_path=str(stereo_44k_wav),
                    vocals_output_path=str(vocals_wav),
                    background_output_path=str(bg_wav),
                )
            )
            asr_source_wav, _ = extract_audio_to_wav(
                vocals_wav,
                proj_dir / "asr_16k.wav",
                sample_rate=16000,
                mono=True,
            )
        else:
            # Режим закадрового войсовера (voice-over): приглушённый оригинал выступает фоном
            shutil.copy2(stereo_44k_wav, bg_wav)
            asr_source_wav, _ = extract_audio_to_wav(
                stereo_44k_wav,
                proj_dir / "asr_16k.wav",
                sample_rate=16000,
                mono=True,
            )
            vocals_wav = asr_source_wav

        if progress_cb:
            progress_cb(0.38, "Распознавание речи и таймкодов (faster-whisper)...")
        whisper: FasterWhisperAdapter = self.model_manager.acquire(
            "faster_whisper",
            progress_cb=(lambda m: progress_cb(0.42, m)) if progress_cb else None,
        )
        lang_arg = None if source_lang in ("auto", "") else source_lang
        raw_tr = whisper.transcribe(
            asr_source_wav,
            language=lang_arg,
            word_timestamps=True,
            vad_filter=True,
        )

        embed_fn = None
        if num_speakers != 1 and "speaker_sim" in self.model_manager.list_registered():
            if progress_cb:
                progress_cb(0.58, "Разделение по говорящим (ECAPA-TDNN)...")
            spk_adapter: SpeakerSimilarityAdapter = self.model_manager.acquire(
                "speaker_sim",
                progress_cb=(lambda m: progress_cb(0.60, m)) if progress_cb else None,
            )
            if hasattr(spk_adapter, "embed_segments"):
                embed_fn = lambda paths: spk_adapter.embed_segments(paths)

        diarized = diarize_transcription(
            raw_tr,
            asr_source_wav,
            num_speakers=num_speakers,
            embed_fn=embed_fn,
        )
        if not diarized.segments:
            raise ValueError("В загруженном видео не обнаружена речь для распознавания и дубляжа.")

        detected_lang = diarized.language or (source_lang if source_lang != "auto" else "en")
        tr_inputs = [
            TranslationSegmentInput(
                index=s.index,
                start_sec=s.start,
                end_sec=s.end,
                speaker=s.speaker,
                text=s.text,
            )
            for s in diarized.segments
        ]

        if detected_lang.lower()[:2] == target_lang.lower()[:2]:
            translations = [s.text.strip() for s in diarized.segments]
        else:
            if progress_cb:
                progress_cb(0.74, "Перевод с укладкой под длительность реплик (Qwen3-4B)...")
            translator: BaseTranslatorAdapter = self.model_manager.acquire(
                "qwen_translate",
                progress_cb=(lambda m: progress_cb(0.78, m)) if progress_cb else None,
            )
            translations = translator.translate_segments(
                tr_inputs,
                source_lang=detected_lang,
                target_lang=target_lang,
            )

        voice_map = self.default_speaker_voices(
            diarized.speakers, engine=tts_engine, genders=self._speaker_genders(diarized.segments, vocals_wav)
        )
        dub_segments: list[DubbingSegment] = []
        for idx, seg in enumerate(diarized.segments):
            tr_txt = translations[idx].strip() if idx < len(translations) and translations[idx].strip() else seg.text.strip()
            vid = voice_map[seg.speaker]
            voice = self.tts.voices.get_voice(vid)
            actual_eng = self.tts.resolve_engine_for_voice(tts_engine, voice)
            dub_segments.append(
                DubbingSegment(
                    segment_index=idx,
                    start_sec=seg.start,
                    end_sec=seg.end,
                    speaker=seg.speaker,
                    original_text=seg.text.strip(),
                    translated_text=tr_txt,
                    emotion="calm",
                    voice_id=vid,
                    engine_used=actual_eng,
                    status="pending",
                )
            )

        for dub_seg, emotion in zip(
            dub_segments, self.tts.detect_emotions([s.translated_text for s in dub_segments], target_lang)
        ):
            dub_seg.emotion = emotion

        orig_srt = diarized.write_srt(proj_dir / "original_subtitles.srt", include_speaker=True)
        dub_srt = write_srt_file(
            [
                SubtitleCue(
                    index=s.segment_index + 1,
                    start_sec=s.start_sec,
                    end_sec=s.end_sec,
                    text=s.translated_text,
                    speaker=s.speaker,
                )
                for s in dub_segments
            ],
            proj_dir / "dubbed_subtitles.srt",
            include_speaker=False,
        )

        clean_title = title.strip() or f"Дубляж — {src.stem[:28]}"
        project = DubbingProject(
            project_id=project_id,
            title=clean_title,
            source_video_path=str(stored_video),
            video_duration_sec=round(max(video_dur, diarized.duration_sec), 3),
            source_lang=detected_lang,
            target_lang=target_lang,
            tts_engine=tts_engine,
            quality_mode=quality_mode,
            isolator_engine=isolator_engine,
            separate_background=separate_background,
            background_gain_db=background_gain_db,
            ducking_db=ducking_db,
            vocals_wav_path=str(vocals_wav),
            background_wav_path=str(bg_wav),
            speaker_voices=voice_map,
            segments=dub_segments,
            dubbed_srt_path=str(dub_srt),
            original_srt_path=str(orig_srt),
        )
        self.store.save(project)
        if progress_cb:
            progress_cb(1.0, "Распознавание и перевод готовы — проверьте текст перед озвучкой.")
        return project

    def save_user_edits(
        self,
        project_id: str,
        *,
        edited_script: str | None = None,
        speaker_voices: dict[str, str] | None = None,
        tts_engine: str | None = None,
        quality_mode: str | None = None,
        background_gain_db: float | None = None,
        ducking_db: float | None = None,
    ) -> tuple[DubbingProject, int]:
        """
        Сохраняет ручные правки перевода, эмоций и назначенных голосов на Google Drive.
        Возвращает `(project, кол-во_реплик_для_переозвучки)`.
        """
        project = self.store.load(project_id)
        if tts_engine is not None and tts_engine != project.tts_engine:
            project.tts_engine = tts_engine
        if quality_mode is not None and quality_mode != project.quality_mode:
            project.quality_mode = quality_mode
            for s in project.segments:
                s.status = "pending"
        if background_gain_db is not None:
            project.background_gain_db = float(background_gain_db)
        if ducking_db is not None:
            project.ducking_db = float(ducking_db)

        if edited_script is not None and edited_script.strip():
            apply_editable_script_to_project(project, edited_script)

        speakers = list(dict.fromkeys(s.speaker for s in project.segments))
        merged_map = dict(project.speaker_voices)
        if speaker_voices:
            merged_map.update(speaker_voices)
        project.speaker_voices = self.default_speaker_voices(
            speakers,
            engine=project.tts_engine,
            existing=merged_map,
        )

        for seg in project.segments:
            new_vid = project.speaker_voices[seg.speaker]
            voice = self.tts.voices.get_voice(new_vid)
            new_eng = self.tts.resolve_engine_for_voice(project.tts_engine, voice)
            if new_vid != seg.voice_id or new_eng != seg.engine_used:
                seg.voice_id = new_vid
                seg.engine_used = new_eng
                seg.status = "pending"

        proj_dir = self.store.project_dir(project.project_id)
        dub_srt = write_srt_file(
            [
                SubtitleCue(
                    index=s.segment_index + 1,
                    start_sec=s.start_sec,
                    end_sec=s.end_sec,
                    text=s.translated_text,
                    speaker=s.speaker,
                )
                for s in project.segments
            ],
            proj_dir / "dubbed_subtitles.srt",
            include_speaker=False,
        )
        project.dubbed_srt_path = str(dub_srt)
        self.store.save(project)

        pending_cnt = sum(1 for s in project.segments if not s.is_ready)
        return project, pending_cnt

    def synthesize_and_mux(
        self,
        project_id: str,
        *,
        only_pending: bool = True,
        export_mp3: bool = True,
        mux_video: bool = True,
        base_seed: int = 3100,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> DubbingProject:
        """
        Фаза 2 дубляжа:
        - продолжает с последней готовой реплики после обрыва Colab (`only_pending=True`),
        - озвучивает реплики в режиме «Быстро» (1 дубль) или «Максимум» (4 дубля + Whisper + ECAPA),
        - подгоняет каждую реплику под таймкод оригинального видео без сдвига тона (WSOLA),
        - микширует с фоновой дорожкой музыки/шумов (плавный sidechain ducking) и собирает готовый `.mp4`.
        """
        self.config.require_disk_space()
        project = self.store.load(project_id)
        if not project.segments:
            raise ValueError("В проекте дубляжа нет сегментов для озвучки.")

        pending_indices = [
            s.segment_index
            for s in project.segments
            if (not only_pending) or (not s.is_ready)
        ]

        if pending_indices:
            self._synthesize_and_timefit_segments(
                project,
                segment_indices=pending_indices,
                base_seed=base_seed,
                progress_cb=progress_cb,
            )

        if progress_cb:
            progress_cb(0.88, "Сведение дубляжа с оригинальным фоном и сборка видео MP4...")
        self._render_final_outputs(project, export_mp3=export_mp3, mux_video=mux_video)

        if project.dubbed_audio_wav_path and Path(project.dubbed_audio_wav_path).exists():
            mix_arr, mix_sr = sf.read(project.dubbed_audio_wav_path, dtype="float32", always_2d=False)
            mix_lufs = measure_integrated_lufs(to_mono_float32(mix_arr), int(mix_sr))
            out_label = (
                Path(project.dubbed_video_mp4_path).name
                if project.dubbed_video_mp4_path
                else Path(project.dubbed_audio_wav_path).name
            )
            self.tts.history.add_entry(
                kind="dubbing",
                engine=f"{project.tts_engine} ({project.quality_mode})",
                voice_id="video_dub",
                voice_name=f"Дубляж ({len(project.speaker_voices)} спик.)",
                language=project.target_lang,
                raw_text=f"[Дубляж видео] {project.title}",
                prepared_text=f"Сегментов: {len(project.segments)}, выход: {out_label}",
                source_audio_path=Path(project.dubbed_audio_wav_path),
                duration_sec=project.video_duration_sec,
                sample_rate=int(mix_sr),
                lufs=mix_lufs,
                params={
                    "project_id": project.project_id,
                    "mp4_path": project.dubbed_video_mp4_path,
                    "srt_path": project.dubbed_srt_path,
                    "zip_path": project.zip_bundle_path,
                },
            )

        if progress_cb:
            progress_cb(1.0, "Готовое дублированное видео MP4 собрано!")
        return project

    def regenerate_segment(
        self,
        project_id: str,
        segment_index: int,
        *,
        new_translation: str | None = None,
        new_emotion: str | None = None,
        quality_mode: str | None = None,
        export_mp3: bool = True,
        mux_video: bool = True,
        seed: int = 8400,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> DubbingProject:
        """Перегенерирует ровно одну реплику дубляжа, подгоняет её по времени и пересобирает MP4."""
        project = self.store.load(project_id)
        if not (0 <= segment_index < len(project.segments)):
            raise IndexError(f"Сегмент №{segment_index + 1} не найден в проекте дубляжа.")

        seg = project.segments[segment_index]
        if new_translation is not None and new_translation.strip():
            seg.translated_text = new_translation.strip()
        if new_emotion is not None:
            seg.emotion = new_emotion
        seg.status = "pending"

        saved_mode = project.quality_mode
        if quality_mode is not None:
            project.quality_mode = quality_mode
        try:
            self._synthesize_and_timefit_segments(
                project,
                segment_indices=[segment_index],
                base_seed=seed,
                progress_cb=progress_cb,
            )
        finally:
            if quality_mode is not None:
                project.quality_mode = saved_mode

        self._render_final_outputs(project, export_mp3=export_mp3, mux_video=mux_video)
        return project

    def select_segment_take(
        self,
        project_id: str,
        segment_index: int,
        take_number: int,
        *,
        export_mp3: bool = True,
        mux_video: bool = True,
    ) -> DubbingProject:
        """Переключает дубль (1..4) выбранного сегмента, заново подгоняет его под таймслот и обновляет MP4."""
        project = self.store.load(project_id)
        if not (0 <= segment_index < len(project.segments)):
            raise IndexError(f"Сегмент №{segment_index + 1} не найден.")

        seg = project.segments[segment_index]
        chosen: TakeCandidate | None = None
        for tk in seg.takes:
            tk.is_selected = tk.take_index == take_number
            if tk.is_selected:
                tk.selection_reason = "Выбран вручную пользователем"
                chosen = tk
        if chosen is None or not Path(chosen.wav_path).exists():
            raise ValueError(f"У сегмента №{segment_index + 1} нет сохранённого дубля №{take_number}.")

        seg.selected_take_number = take_number
        self._apply_time_fit_to_segment(project, segment_index, Path(chosen.wav_path))
        self.store.save(project)
        self._render_final_outputs(project, export_mp3=export_mp3, mux_video=mux_video)
        return project

    def _synthesize_and_timefit_segments(
        self,
        project: DubbingProject,
        *,
        segment_indices: list[int],
        base_seed: int,
        progress_cb: Callable[[float, str], None] | None,
    ) -> None:
        is_max = project.quality_mode == "maximum"
        num_takes = 4 if is_max else 1
        segs_dir = self.store.segments_dir(project.project_id)

        by_engine: dict[str, list[int]] = {}
        for idx in segment_indices:
            seg = project.segments[idx]
            voice = self.tts.voices.get_voice(seg.voice_id)
            seg.engine_used = self.tts.resolve_engine_for_voice(project.tts_engine, voice)
            by_engine.setdefault(seg.engine_used, []).append(idx)

        done = 0
        total_takes = max(1, len(segment_indices) * num_takes)

        # 1. Синтез реплик (группировка по движку — 1 модель в VRAM)
        for eng_id, indices in by_engine.items():
            if progress_cb:
                progress_cb(0.08, f"Загрузка синтезатора речи ({eng_id})...")
            adapter: BaseTTSAdapter = self.model_manager.acquire(
                eng_id,
                progress_cb=(lambda m: progress_cb(0.10, m)) if progress_cb else None,
            )

            for idx in indices:
                seg = project.segments[idx]
                voice = self.tts.voices.get_voice(seg.voice_id)
                prepared = self.tts.normalizer.prepare(
                    seg.translated_text,
                    language=project.target_lang,
                    engine=eng_id,
                )
                eff_emo = seg.emotion if seg.emotion != "calm" else (prepared.detected_emotion or seg.emotion)
                ref_wav = voice.resolve_reference_for_emotion(eff_emo)
                ref_txt = voice.resolve_reference_text_for_emotion(eff_emo)
                style_inst, expr_val = resolve_emotion_prosody(eff_emo, project.target_lang, "", 0.52)
                cross_lingual = bool(
                    ref_wav
                    and voice.language_hint
                    and voice.language_hint.lower()[:2] != project.target_lang.lower()[:2]
                )

                takes: list[TakeCandidate] = []
                for t_num in range(1, num_takes + 1):
                    stab = _DUB_MAX_STABILITY_STEPS[(t_num - 1) % len(_DUB_MAX_STABILITY_STEPS)] if is_max else 0.66
                    expr_t = max(0.1, min(0.95, expr_val + (t_num - 2) * 0.04)) if is_max else expr_val
                    seed_t = base_seed + idx * 17 + t_num

                    request = SynthesisRequest(
                        text=prepared.engine_text,
                        language=project.target_lang,
                        speaker_id=voice.qwen_speaker_id,
                        reference_wav=ref_wav,
                        reference_text=ref_txt,
                        style_instruct=style_inst,
                        stability=stab,
                        expressiveness=expr_t,
                        seed=seed_t,
                        extra={"cross_lingual_clone": cross_lingual},
                    )
                    # В «Максимум» брак отсеивает Whisper, в «Быстро» — проверка темпа речи
                    res = adapter.synthesize(request) if is_max else synthesize_plausible(adapter, request)
                    mono_take = to_mono_float32(res.audio)
                    take_sr = int(res.sample_rate)
                    take_path = segs_dir / f"seg_{idx + 1:04d}_take_{t_num}.wav"
                    sf.write(str(take_path), mono_take, take_sr, subtype="PCM_16")
                    dur = round(mono_take.size / float(take_sr), 3)
                    take_lufs = round(measure_integrated_lufs(mono_take, take_sr), 2)
                    takes.append(
                        TakeCandidate(
                            take_index=t_num,
                            wav_path=str(take_path),
                            duration_sec=dur,
                            lufs=take_lufs,
                            seed=seed_t,
                            is_selected=(t_num == 1),
                            selection_reason="Режим «Быстро» (1 дубль)" if not is_max else "",
                        )
                    )
                    done += 1
                    if progress_cb:
                        frac = 0.12 + 0.48 * (done / total_takes)
                        progress_cb(frac, f"Озвучка сегмента {idx + 1}/{len(project.segments)} (дубль {t_num}/{num_takes})")

                seg.takes = takes
                if not is_max:
                    seg.selected_take_number = 1
                    self._apply_time_fit_to_segment(project, idx, Path(takes[0].wav_path))
                    # Немедленный чекпоинт на Google Drive после каждого готового сегмента!
                    self.store.save(project)

        # 2. В режиме «Максимум»: пакетная верификация 4 дублей через faster-whisper + ECAPA-TDNN
        if is_max:
            if "faster_whisper" in self.model_manager.list_registered():
                if progress_cb:
                    progress_cb(0.64, "Проверка 4 дублей через faster-whisper...")
                whisper: FasterWhisperAdapter = self.model_manager.acquire("faster_whisper")
                for idx in segment_indices:
                    seg = project.segments[idx]
                    expected_norm = self.tts.normalizer.prepare(
                        seg.translated_text,
                        language=project.target_lang,
                        engine="qwen_custom",
                    ).engine_text
                    for tk in seg.takes:
                        tr_res = whisper.transcribe(tk.wav_path, language=project.target_lang, word_timestamps=False)
                        acc = evaluate_transcript_accuracy(
                            expected_norm,
                            tr_res.text,
                            language=project.target_lang,
                            normalizer=self.tts.normalizer,
                        )
                        tk.transcript = tr_res.text
                        tk.missing_words = acc.missing_words
                        tk.extra_words = acc.extra_words
                        tk.substituted_words = acc.substituted_words
                        tk.wer = acc.wer
                        tk.passed_word_check = acc.passed

            has_sim = "speaker_sim" in self.model_manager.list_registered()
            sim_adapter: SpeakerSimilarityAdapter | None = None
            if has_sim:
                if progress_cb:
                    progress_cb(0.75, "Оценка сходства голоса дублей (ECAPA-TDNN)...")
                sim_adapter = self.model_manager.acquire("speaker_sim")

            for idx in segment_indices:
                seg = project.segments[idx]
                voice = self.tts.voices.get_voice(seg.voice_id)
                ref_p = voice.resolve_reference_for_emotion(seg.emotion)
                if sim_adapter is not None:
                    scores = sim_adapter.score_takes([tk.wav_path for tk in seg.takes], reference_wav=ref_p)
                    for tk, sc in zip(seg.takes, scores):
                        tk.voice_similarity = round(float(sc), 4)
                best_idx = select_best_take(seg.takes)
                best = seg.takes[best_idx]
                seg.selected_take_number = best.take_index
                self._apply_time_fit_to_segment(project, idx, Path(best.wav_path))
                self.store.save(project)

    def _apply_time_fit_to_segment(
        self,
        project: DubbingProject,
        segment_index: int,
        raw_take_wav: Path,
    ) -> None:
        seg = project.segments[segment_index]
        next_start: float | None = None
        if segment_index + 1 < len(project.segments):
            next_start = project.segments[segment_index + 1].start_sec

        raw_arr, raw_sr = sf.read(str(raw_take_wav), dtype="float32", always_2d=False)
        fit_res = fit_speech_to_timeslot(
            raw_arr,
            int(raw_sr),
            slot_start_sec=seg.start_sec,
            slot_end_sec=seg.end_sec,
            next_slot_start_sec=next_start,
            target_sr=self.config.default_sample_rate,
            target_lufs=self.config.target_lufs,
            true_peak_dbtp=self.config.true_peak_dbtp,
        )
        segs_dir = self.store.segments_dir(project.project_id)
        fitted_path = segs_dir / f"seg_{segment_index + 1:04d}_fitted.wav"
        sf.write(str(fitted_path), fit_res.audio, fit_res.sample_rate, subtype="PCM_16")

        seg.fitted_wav_path = str(fitted_path)
        seg.placed_start_sec = fit_res.placed_start_sec
        seg.placed_end_sec = fit_res.placed_end_sec
        seg.fitted_duration_sec = fit_res.fitted_duration_sec
        seg.speed_ratio = fit_res.speed_ratio
        seg.status = "ready"

    def _render_final_outputs(
        self,
        project: DubbingProject,
        *,
        export_mp3: bool = True,
        mux_video: bool = True,
    ) -> None:
        proj_dir = self.store.project_dir(project.project_id)
        voice_sr = self.config.default_sample_rate

        placed: list[tuple[float, np.ndarray]] = []
        cues: list[SubtitleCue] = []

        for seg in project.segments:
            if not seg.is_ready:
                raise RuntimeError(
                    f"Сегмент №{seg.segment_index + 1} ещё не озвучен — невозможно собрать итоговое видео."
                )
            seg_arr, seg_sr = sf.read(seg.fitted_wav_path, dtype="float32", always_2d=False)
            if int(seg_sr) != voice_sr:
                from voice_studio.audio.postprocess import resample_audio

                seg_arr = resample_audio(to_mono_float32(seg_arr), int(seg_sr), voice_sr)
            placed.append((seg.placed_start_sec, to_mono_float32(seg_arr)))
            cues.append(
                SubtitleCue(
                    index=seg.segment_index + 1,
                    start_sec=seg.placed_start_sec,
                    end_sec=max(seg.placed_end_sec, seg.placed_start_sec + 0.35),
                    text=seg.translated_text,
                    speaker=seg.speaker,
                )
            )

        voice_timeline = build_dubbed_voice_timeline(
            placed,
            total_duration_sec=project.video_duration_sec,
            sample_rate=voice_sr,
            true_peak_dbtp=self.config.true_peak_dbtp,
        )
        voice_only_wav = proj_dir / "dubbed_voice_only.wav"
        sf.write(str(voice_only_wav), voice_timeline, voice_sr, subtype="PCM_16")

        bg_arr: np.ndarray | None = None
        bg_sr: int | None = None
        if project.background_wav_path and Path(project.background_wav_path).exists():
            bg_arr, bg_sr_raw = sf.read(project.background_wav_path, dtype="float32", always_2d=False)
            bg_sr = int(bg_sr_raw)

        # В режиме без изоляции оригинал нужно приглушить сильнее, чем чистый музыкальный стем
        eff_bg_gain = project.background_gain_db if project.separate_background else min(-9.0, project.background_gain_db)
        eff_duck = project.ducking_db if project.separate_background else max(11.0, abs(project.ducking_db))

        mixed_audio, mix_sr = mix_voice_with_background(
            voice_timeline,
            voice_sr,
            bg_arr,
            bg_sr,
            background_gain_db=eff_bg_gain,
            ducking_db=eff_duck,
            true_peak_dbtp=self.config.true_peak_dbtp,
        )

        mix_wav = self.config.exports_dir / f"{project.project_id}_dubbed_audio.wav"
        sf.write(str(mix_wav), np.clip(mixed_audio, -1.0, 1.0), mix_sr, subtype="PCM_16")
        project.dubbed_audio_wav_path = str(mix_wav)

        if export_mp3:
            mp3_dst = export_audio(to_mono_float32(mixed_audio), mix_sr, mix_wav, fmt="mp3")
            project.dubbed_audio_mp3_path = str(mp3_dst)

        dub_srt = write_srt_file(cues, self.config.exports_dir / f"{project.project_id}_dubbed.srt", include_speaker=False)
        project.dubbed_srt_path = str(dub_srt)

        out_mp4 = self.config.exports_dir / f"{project.project_id}_dubbed.mp4"
        if mux_video:
            mux_video_with_audio_mp4(
                project.source_video_path,
                mix_wav,
                out_mp4,
            )
            project.dubbed_video_mp4_path = str(out_mp4)

        zip_dst = self.config.exports_dir / f"{project.project_id}_bundle.zip"
        with zipfile.ZipFile(zip_dst, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            if out_mp4.exists():
                zf.write(out_mp4, arcname="dubbed_video.mp4")
            if mix_wav.exists():
                zf.write(mix_wav, arcname="dubbed_mix.wav")
            if voice_only_wav.exists():
                zf.write(voice_only_wav, arcname="dubbed_voice_only.wav")
            if project.background_wav_path and Path(project.background_wav_path).exists():
                zf.write(project.background_wav_path, arcname="background_stem.wav")
            if dub_srt.exists():
                zf.write(dub_srt, arcname="dubbed.srt")
            if project.original_srt_path and Path(project.original_srt_path).exists():
                zf.write(project.original_srt_path, arcname="original.srt")
            for seg in project.segments:
                if seg.is_ready:
                    zf.write(seg.fitted_wav_path, arcname=f"segments/{seg.segment_index + 1:04d}_{seg.speaker}.wav")
            zf.writestr("dub_project.json", json.dumps(project.to_dict(), ensure_ascii=False, indent=2).encode("utf-8"))

        project.zip_bundle_path = str(zip_dst)
        self.store.save(project)
