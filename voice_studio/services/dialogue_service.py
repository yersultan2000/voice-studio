"""Сервис многоголосых диалогов, эмоций персонажей, режима «Максимум» (4 дубля) и экспорта WAV/MP3/SRT/ZIP."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest
from voice_studio.adapters.speaker_sim import SpeakerSimilarityAdapter
from voice_studio.adapters.whisper_asr import FasterWhisperAdapter
from voice_studio.audio.postprocess import (
    AudioStats,
    _apply_true_peak_limiter,
    change_speed_pitch_preserving,
    export_audio,
    master_voice_audio,
    normalize_loudness,
    remove_clicks_and_pops,
    resample_audio,
    trim_excess_silence,
)
from voice_studio.dialogue.parser import ParsedDialogueLine, extract_characters, parse_dialogue_script
from voice_studio.dialogue.project import DialogueLineState, DialogueProject, ProjectStore
from voice_studio.export.exporter import SubtitleCue, export_project_bundle, write_srt_file
from voice_studio.quality.take_selector import (
    TakeCandidate,
    evaluate_transcript_accuracy,
    select_best_take,
)
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.voices.library import BUILTIN_VOICES, resolve_emotion_prosody

MAXIMUM_TAKE_STABILITY_STEPS = (0.72, 0.62, 0.52, 0.66)


def assemble_timed_lines(
    line_wavs: list[tuple[Path, int]],
    *,
    target_sr: int = 24000,
    speed: float = 1.0,
    target_lufs: float = -14.0,
    true_peak_dbtp: float = -1.0,
) -> tuple[np.ndarray, AudioStats, list[tuple[float, float]]]:
    """
    Склеивает реплики диалога [(wav_path, pause_after_ms), ...] в мастер-дорожку -14 LUFS:
    - убирает щелчки и краевую тишину,
    - применяет скорость WSOLA без изменения высоты тона,
    - выравнивает голоса разных персонажей между собой к общему опорному уровню,
    - возвращает точные таймкоды (start_sec, end_sec) каждой реплики для SRT.
    """
    pieces: list[np.ndarray] = []
    timings: list[tuple[float, float]] = []
    cursor_samples = 0

    for idx, (wav_path, pause_after_ms) in enumerate(line_wavs):
        raw_audio, orig_sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        wav = resample_audio(raw_audio, int(orig_sr), target_sr)
        wav = remove_clicks_and_pops(wav, target_sr)
        wav = trim_excess_silence(wav, target_sr)
        if abs(speed - 1.0) >= 0.015:
            wav = change_speed_pitch_preserving(wav, target_sr, speed=speed)
        if wav.size > int(0.10 * target_sr):
            wav, _ = normalize_loudness(
                wav,
                target_sr,
                target_lufs=target_lufs,
                true_peak_dbtp=true_peak_dbtp,
            )

        start_sec = round(cursor_samples / float(target_sr), 3)
        cursor_samples += wav.size
        end_sec = round(cursor_samples / float(target_sr), 3)
        timings.append((start_sec, end_sec))
        pieces.append(wav)

        is_last = idx == len(line_wavs) - 1
        if not is_last and pause_after_ms > 0:
            adj_pause_ms = int(round(pause_after_ms / max(0.65, min(1.45, speed))))
            sil_samples = max(0, int(round(target_sr * adj_pause_ms / 1000.0)))
            if sil_samples > 0:
                pieces.append(np.zeros(sil_samples, dtype=np.float32))
                cursor_samples += sil_samples

    if not pieces:
        empty = np.zeros(0, dtype=np.float32)
        return empty, AudioStats(0.0, target_sr, -70.0, -90.0), []

    combined = np.concatenate(pieces)
    master, stats = normalize_loudness(
        combined,
        target_sr,
        target_lufs=target_lufs,
        true_peak_dbtp=true_peak_dbtp,
    )
    master = _apply_true_peak_limiter(master, ceiling_dbtp=true_peak_dbtp)
    return master, stats, timings


class DialogueService:
    """Управление многоголосыми диалогами, режимом «Максимум» (4 дубля) и экспортом проектов."""

    def __init__(self, tts_service: StudioTTSService) -> None:
        self.tts = tts_service
        self.config = tts_service.config
        self.projects = ProjectStore(self.config)

    def default_character_voice_map(
        self,
        characters: list[str],
        *,
        engine: str = "qwen_custom",
        existing_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Подбирает каждому новому персонажу свой голос по умолчанию."""
        available = self.tts.voices.list_voices(
            "chatterbox_v3" if engine == "chatterbox_v3" else None
        )
        if engine != "chatterbox_v3":
            available = [v for v in available if v.supports_qwen_custom or v.has_reference_audio]
        if not available:
            available = list(BUILTIN_VOICES)

        valid_ids = {v.voice_id for v in available}
        assigned: dict[str, str] = {}
        existing = existing_map or {}
        for idx, char_name in enumerate(characters):
            prev_vid = existing.get(char_name)
            if prev_vid and prev_vid in valid_ids:
                assigned[char_name] = prev_vid
            else:
                assigned[char_name] = available[idx % len(available)].voice_id
        return assigned

    def prepare_project(
        self,
        *,
        script_text: str,
        title: str = "",
        project_id: str | None = None,
        character_voices: dict[str, str] | None = None,
        engine: str = "qwen_custom",
        language: str = "auto",
        quality_mode: str = "fast",
        pause_between_lines_ms: int = 360,
        speed: float = 1.0,
        stability: float = 0.65,
        expressiveness: float = 0.50,
    ) -> DialogueProject:
        """
        Создаёт или обновляет проект диалога на Google Диске.
        Уже озвученные реплики, чей текст/персонаж/эмоция/голос/режим не изменились,
        сохраняются (не пересчитываются заново при редактировании соседних строк или после обрыва Colab).
        """
        parsed_lines = parse_dialogue_script(script_text)
        chars = extract_characters(parsed_lines)

        prev_proj: DialogueProject | None = None
        if project_id:
            try:
                prev_proj = self.projects.load(project_id)
            except KeyError:
                prev_proj = None

        base_map = prev_proj.character_voices if prev_proj else {}
        if character_voices:
            base_map = {**base_map, **character_voices}
        voice_map = self.default_character_voice_map(chars, engine=engine, existing_map=base_map)

        prev_by_sig: dict[tuple[int, str, str, str, str, str], DialogueLineState] = {}
        if prev_proj is not None and prev_proj.quality_mode == quality_mode:
            for old_ln in prev_proj.lines:
                if old_ln.is_ready:
                    sig = (
                        old_ln.line_index,
                        old_ln.speaker,
                        old_ln.emotion,
                        old_ln.raw_replica,
                        old_ln.voice_id,
                        old_ln.engine_used,
                    )
                    prev_by_sig[sig] = old_ln

        line_states: list[DialogueLineState] = []
        for pl in parsed_lines:
            vid = voice_map[pl.speaker]
            voice = self.tts.voices.get_voice(vid)
            actual_eng = self.tts.resolve_engine_for_voice(engine, voice)
            prepared = self.tts.normalizer.prepare(
                pl.raw_replica,
                language=language,
                engine=actual_eng,
            )
            sig = (pl.line_index, pl.speaker, pl.emotion, pl.raw_replica, vid, actual_eng)
            reused = prev_by_sig.get(sig)
            pause_ms = pl.pause_after_ms if pl.pause_after_ms is not None else pause_between_lines_ms

            if reused is not None:
                reused.pause_after_ms = pause_ms
                line_states.append(reused)
            else:
                line_states.append(
                    DialogueLineState(
                        line_index=pl.line_index,
                        speaker=pl.speaker,
                        emotion=pl.emotion,
                        raw_replica=pl.raw_replica,
                        subtitle_text=pl.subtitle_text,
                        prepared_text=prepared.engine_text,
                        inspector_text=prepared.inspector_text,
                        voice_id=vid,
                        engine_used=actual_eng,
                        pause_after_ms=pause_ms,
                        status="pending",
                    )
                )

        if prev_proj is not None:
            prev_proj.title = title.strip() or prev_proj.title
            prev_proj.script_text = script_text
            prev_proj.language = language
            prev_proj.engine = engine
            prev_proj.quality_mode = quality_mode
            prev_proj.character_voices = voice_map
            prev_proj.pause_between_lines_ms = pause_between_lines_ms
            prev_proj.speed = speed
            prev_proj.stability = stability
            prev_proj.expressiveness = expressiveness
            prev_proj.lines = line_states
            self.projects.save(prev_proj)
            return prev_proj

        return self.projects.create_project(
            title=title,
            script_text=script_text,
            language=language,
            engine=engine,
            quality_mode=quality_mode,
            character_voices=voice_map,
            pause_between_lines_ms=pause_between_lines_ms,
            speed=speed,
            stability=stability,
            expressiveness=expressiveness,
            lines=line_states,
        )

    def synthesize_project(
        self,
        project_id: str,
        *,
        only_pending: bool = True,
        export_mp3: bool = False,
        base_seed: int = 1000,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> DialogueProject:
        """
        Озвучивает диалог с соблюдением лимита 1 модели в VRAM:
        1) Генерирует аудио всех реплик (1 дубль в «Быстро» или 4 дубля в «Максимум»), группируя по TTS-движку.
        2) В режиме «Максимум» один раз загружает faster-whisper, проверяет все дубли на пропуски/лишние слова.
        3) В режиме «Максимум» один раз загружает SpeechBrain ECAPA-TDNN, сравнивает сходство с эталоном голоса
           и выбирает лучший дубль (оставляя все 4 дубля пользователю для ручного переключения).
        4) Выравнивает голоса персонажей между собой, собирает мастер -14 LUFS, SRT и ZIP.
        """
        self.config.require_disk_space()
        project = self.projects.load(project_id)
        target_indices = [
            ln.line_index
            for ln in project.lines
            if (not only_pending) or (not ln.is_ready)
        ]

        if target_indices:
            self._generate_and_score_lines(
                project,
                line_indices=target_indices,
                base_seed=base_seed,
                progress_cb=progress_cb,
            )

        if progress_cb:
            progress_cb(0.92, "Сведение диалога (-14 LUFS), генерация SRT и ZIP-архива...")
        self._assemble_and_export(project, export_mp3=export_mp3)

        if project.master_wav_path and Path(project.master_wav_path).exists():
            self.tts.history.add_entry(
                kind="dialogue",
                engine=f"{project.engine} ({project.quality_mode})",
                voice_id="multi_speaker",
                voice_name=f"Диалог ({len(project.character_voices)} перс.)",
                language=project.language,
                raw_text=project.script_text[:500],
                prepared_text=f"Реплик: {len(project.lines)}, режим: {project.quality_mode}",
                source_audio_path=Path(project.master_wav_path),
                duration_sec=project.master_duration_sec,
                sample_rate=self.config.default_sample_rate,
                lufs=project.master_lufs,
                params={"project_id": project.project_id, "quality_mode": project.quality_mode},
            )

        if progress_cb:
            progress_cb(1.0, "Диалог готов.")
        return project

    def regenerate_line(
        self,
        project_id: str,
        line_index: int,
        *,
        new_replica_text: str | None = None,
        new_emotion: str | None = None,
        new_voice_id: str | None = None,
        quality_mode: str | None = None,
        export_mp3: bool = False,
        seed: int = 7700,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> DialogueProject:
        """Перегенерирует ровно одну реплику диалога и пересобирает мастер-дорожку, SRT и ZIP."""
        project = self.projects.load(project_id)
        if not (0 <= line_index < len(project.lines)):
            raise IndexError(f"Реплика №{line_index + 1} отсутствует в проекте.")

        ln = project.lines[line_index]
        if new_emotion is not None:
            ln.emotion = new_emotion
        if new_voice_id is not None:
            ln.voice_id = new_voice_id
            project.character_voices[ln.speaker] = new_voice_id
        voice = self.tts.voices.get_voice(ln.voice_id)
        ln.engine_used = self.tts.resolve_engine_for_voice(project.engine, voice)

        if new_replica_text is not None and new_replica_text.strip():
            # Перепарсиваем текст одной реплики, чтобы обновить subtitle_text и prepared_text
            parsed_single = parse_dialogue_script(f"{ln.speaker}: [{ln.emotion}] {new_replica_text.strip()}")[0]
            ln.raw_replica = parsed_single.raw_replica
            ln.subtitle_text = parsed_single.subtitle_text
            if parsed_single.pause_after_ms is not None:
                ln.pause_after_ms = parsed_single.pause_after_ms

        prepared = self.tts.normalizer.prepare(
            ln.raw_replica,
            language=project.language,
            engine=ln.engine_used,
        )
        ln.prepared_text = prepared.engine_text
        ln.inspector_text = prepared.inspector_text
        ln.status = "pending"

        saved_mode = project.quality_mode
        if quality_mode is not None:
            project.quality_mode = quality_mode

        try:
            self._generate_and_score_lines(
                project,
                line_indices=[line_index],
                base_seed=seed,
                progress_cb=progress_cb,
            )
        finally:
            if quality_mode is not None:
                project.quality_mode = saved_mode

        self._assemble_and_export(project, export_mp3=export_mp3)
        return project

    def select_line_take(
        self,
        project_id: str,
        line_index: int,
        take_number: int,
        *,
        export_mp3: bool = False,
    ) -> DialogueProject:
        """Ручной выбор любого из 4 сохранённых дублей реплики с мгновенной пересборкой мастера и SRT."""
        project = self.projects.load(project_id)
        if not (0 <= line_index < len(project.lines)):
            raise IndexError(f"Реплика №{line_index + 1} не найдена.")
        ln = project.lines[line_index]
        if not any(t.take_index == take_number for t in ln.takes):
            raise ValueError(
                f"У реплики №{line_index + 1} нет дубля №{take_number} (доступно дублей: {len(ln.takes)})."
            )
        ln.selected_take_number = take_number
        for t in ln.takes:
            t.is_selected = t.take_index == take_number
            if t.is_selected:
                t.selection_reason = "Выбран вручную пользователем"

        self._assemble_and_export(project, export_mp3=export_mp3)
        return project

    def _generate_and_score_lines(
        self,
        project: DialogueProject,
        *,
        line_indices: list[int],
        base_seed: int,
        progress_cb: Callable[[float, str], None] | None,
    ) -> None:
        is_max = project.quality_mode == "maximum"
        num_takes = 4 if is_max else 1
        lines_dir = self.projects.lines_dir(project.project_id)

        # Группируем реплики по движку, чтобы не перезагружать одну и ту же TTS-модель лишний раз
        by_engine: dict[str, list[int]] = {}
        for idx in line_indices:
            eng = project.lines[idx].engine_used
            by_engine.setdefault(eng, []).append(idx)

        done_steps = 0
        total_synth_steps = max(1, len(line_indices) * num_takes)

        # Фаза A: Синтез дублей (1 дубль в «Быстро», 4 дубля в «Максимум»)
        for eng_id, indices in by_engine.items():
            if progress_cb:
                progress_cb(0.06, f"Загрузка синтезатора {eng_id}...")
            adapter: BaseTTSAdapter = self.tts.model_manager.acquire(  # type: ignore[assignment]
                eng_id,
                progress_cb=(lambda m: progress_cb(0.08, m)) if progress_cb else None,
            )

            for idx in indices:
                ln = project.lines[idx]
                voice = self.tts.voices.get_voice(ln.voice_id)
                lang = (
                    self.tts.normalizer.detect_language(ln.raw_replica)
                    if project.language in ("auto", "")
                    else project.language
                )
                ref_wav = voice.resolve_reference_for_emotion(ln.emotion)
                ref_txt = voice.resolve_reference_text_for_emotion(ln.emotion)
                style_inst, emo_expr = resolve_emotion_prosody(
                    ln.emotion,
                    lang,
                    base_style_instruct="",
                    base_expressiveness=project.expressiveness,
                )
                cross_lingual = bool(
                    ref_wav
                    and voice.language_hint
                    and voice.language_hint.lower()[:2] != lang.lower()[:2]
                )

                new_takes: list[TakeCandidate] = []
                for t_num in range(1, num_takes + 1):
                    done_steps += 1
                    if progress_cb:
                        frac = 0.10 + (0.45 if is_max else 0.78) * (done_steps / total_synth_steps)
                        progress_cb(
                            frac,
                            f"Реплика {idx + 1}/{len(project.lines)} ({ln.speaker}), дубль {t_num}/{num_takes}...",
                        )
                    take_stab = (
                        MAXIMUM_TAKE_STABILITY_STEPS[(t_num - 1) % len(MAXIMUM_TAKE_STABILITY_STEPS)]
                        if is_max
                        else project.stability
                    )
                    take_seed = int(base_seed) + idx * 97 + t_num * 31
                    res = adapter.synthesize(
                        SynthesisRequest(
                            text=ln.prepared_text,
                            language=lang,
                            speaker_id=voice.qwen_speaker_id,
                            reference_wav=ref_wav,
                            reference_text=ref_txt,
                            style_instruct=style_inst,
                            stability=take_stab,
                            expressiveness=emo_expr,
                            seed=take_seed,
                            extra={"cross_lingual_clone": cross_lingual},
                        )
                    )
                    mastered_take, t_stats = master_voice_audio(
                        res.audio,
                        res.sample_rate,
                        target_lufs=self.config.target_lufs,
                        true_peak_dbtp=self.config.true_peak_dbtp,
                    )
                    take_wav = lines_dir / f"line_{idx:04d}_take_{t_num}.wav"
                    sf.write(str(take_wav), mastered_take, t_stats.sample_rate, subtype="PCM_16")
                    new_takes.append(
                        TakeCandidate(
                            take_index=t_num,
                            wav_path=str(take_wav),
                            duration_sec=t_stats.duration_sec,
                            lufs=t_stats.lufs,
                            seed=take_seed,
                            is_selected=(t_num == 1),
                            selection_reason="Режим «Быстро» (единственный дубль)" if not is_max else "",
                        )
                    )

                ln.takes = new_takes
                ln.selected_take_number = 1
                if not is_max:
                    ln.status = "ready"
                # Сразу пишем чекпоинт проекта на Google Диск на случай обрыва Colab
                self.projects.save(project)

        if not is_max:
            return

        # Фаза B: Распознавание всех 4 дублей каждой реплики через faster-whisper (1 модель в VRAM!)
        if progress_cb:
            progress_cb(0.58, "Проверка дублей через faster-whisper (поиск пропусков и лишних слов)...")
        whisper: FasterWhisperAdapter = self.tts.model_manager.acquire(  # type: ignore[assignment]
            "faster_whisper",
            progress_cb=(lambda m: progress_cb(0.60, m)) if progress_cb else None,
        )

        for pos, idx in enumerate(line_indices):
            ln = project.lines[idx]
            lang = (
                self.tts.normalizer.detect_language(ln.raw_replica)
                if project.language in ("auto", "")
                else project.language
            )
            for tk in ln.takes:
                tr = whisper.transcribe(tk.wav_path, language=lang, word_timestamps=False)
                report = evaluate_transcript_accuracy(
                    ln.prepared_text,
                    tr.text,
                    language=lang,
                    normalizer=self.tts.normalizer,
                )
                tk.transcript = tr.text
                tk.missing_words = report.missing_words
                tk.extra_words = report.extra_words
                tk.substituted_words = report.substituted_words
                tk.wer = report.wer
                tk.passed_word_check = report.passed
            if progress_cb:
                progress_cb(
                    0.60 + 0.16 * ((pos + 1) / max(1, len(line_indices))),
                    f"Распознаны дубли реплики {idx + 1}/{len(project.lines)}...",
                )

        # Фаза C: Оценка сходства тембра с эталонным образцом голоса (SpeechBrain ECAPA-TDNN)
        if progress_cb:
            progress_cb(0.78, "Сравнение сходства дублей с эталоном голоса...")
        sim_adapter: SpeakerSimilarityAdapter = self.tts.model_manager.acquire(  # type: ignore[assignment]
            "speaker_sim",
            progress_cb=(lambda m: progress_cb(0.80, m)) if progress_cb else None,
        )

        for idx in line_indices:
            ln = project.lines[idx]
            voice = self.tts.voices.get_voice(ln.voice_id)
            ref_wav = voice.resolve_reference_for_emotion(ln.emotion)
            cand_paths = [tk.wav_path for tk in ln.takes]
            scores = sim_adapter.score_takes(cand_paths, reference_wav=ref_wav)
            for tk, sc in zip(ln.takes, scores):
                tk.voice_similarity = round(float(sc), 4)

            best_zero_based = select_best_take(ln.takes)
            ln.selected_take_number = ln.takes[best_zero_based].take_index
            ln.status = "ready"
            self.projects.save(project)

    def _assemble_and_export(self, project: DialogueProject, *, export_mp3: bool = False) -> None:
        ready_inputs: list[tuple[Path, int]] = []
        ready_lines: list[DialogueLineState] = []
        for ln in project.lines:
            sel = ln.selected_take
            if sel is None:
                continue
            ready_inputs.append((Path(sel.wav_path), ln.pause_after_ms))
            ready_lines.append(ln)

        if not ready_inputs:
            self.projects.save(project)
            return

        master_audio, stats, timings = assemble_timed_lines(
            ready_inputs,
            target_sr=self.config.default_sample_rate,
            speed=project.speed,
            target_lufs=self.config.target_lufs,
            true_peak_dbtp=self.config.true_peak_dbtp,
        )

        cues: list[SubtitleCue] = []
        for ln, (st_sec, en_sec) in zip(ready_lines, timings):
            ln.start_sec = st_sec
            ln.end_sec = en_sec
            cues.append(
                SubtitleCue(
                    index=ln.line_index + 1,
                    start_sec=st_sec,
                    end_sec=en_sec,
                    text=ln.subtitle_text,
                    speaker=ln.speaker,
                )
            )

        exp_dir = self.projects.exports_dir(project.project_id)
        base_file = exp_dir / f"{project.project_id}_master"
        wav_p = export_audio(master_audio, stats.sample_rate, base_file, fmt="wav")
        project.master_wav_path = str(wav_p)
        project.master_lufs = stats.lufs
        project.master_duration_sec = stats.duration_sec

        if export_mp3:
            mp3_p = export_audio(master_audio, stats.sample_rate, base_file, fmt="mp3")
            project.master_mp3_path = str(mp3_p)

        srt_p = write_srt_file(cues, exp_dir / f"{project.project_id}.srt", include_speaker=True)
        project.srt_path = str(srt_p)

        zip_p = export_project_bundle(project, exp_dir / f"{project.project_id}_bundle.zip")
        project.zip_path = str(zip_p)

        self.projects.save(project)
