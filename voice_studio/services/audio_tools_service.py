"""Сервис этапа 3: Voice Changer (замена голоса с сохранением интонации), Voice Isolator и Speech-to-Text + SRT."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from voice_studio.adapters.base import SynthesisRequest
from voice_studio.adapters.voice_changer import BaseVCAdapter, VoiceChangeRequest
from voice_studio.adapters.voice_isolator import BaseVoiceIsolatorAdapter, IsolationRequest
from voice_studio.audio.denoise import prepare_clone_reference
from voice_studio.audio.media import extract_audio_to_wav
from voice_studio.audio.postprocess import (
    AudioStats,
    export_audio,
    master_voice_audio,
    normalize_loudness,
    remove_clicks_and_pops,
    resample_audio,
    to_mono_float32,
)
from voice_studio.core.storage import HistoryEntry
from voice_studio.services.tts_service import DEFAULT_DESIGN_PREVIEW_RU, StudioTTSService
from voice_studio.stt.diarizer import DiarizedTranscript, diarize_transcription
from voice_studio.voices.library import ConsentRequiredError, VoiceProfile


@dataclass
class VoiceChangerOutput:
    job_id: str
    wav_path: Path
    mp3_path: Path | None
    isolated_input_wav_path: Path | None
    stats: AudioStats
    engine_used: str
    target_voice_name: str
    chunks_converted: int
    history_entry: HistoryEntry


@dataclass
class VoiceIsolatorOutput:
    job_id: str
    vocals_wav_path: Path
    vocals_mp3_path: Path | None
    background_wav_path: Path
    background_mp3_path: Path | None
    duration_sec: float
    vocals_lufs: float | None
    engine_used: str
    history_entry: HistoryEntry


@dataclass
class STTJobOutput:
    job_id: str
    transcript: DiarizedTranscript
    srt_path: Path
    json_path: Path
    txt_path: Path
    extracted_wav_path: Path
    history_entry: HistoryEntry


def _encode_mp3_preserving_channels(wav_path: Path, mp3_path: Path, bitrate: str = "192k") -> Path | None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    mp3_dst = mp3_path.with_suffix(".mp3")
    mp3_dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-vn",
            "-b:a",
            bitrate,
            str(mp3_dst),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0 or not mp3_dst.exists():
        return None
    return mp3_dst


class AudioToolsService:
    """Единый сервис этапа 3: Voice Changer, Voice Isolator и Speech-to-Text с диаризацией и SRT."""

    def __init__(self, tts_service: StudioTTSService) -> None:
        self.tts = tts_service
        self.config = tts_service.config
        self.model_manager = tts_service.model_manager
        self.voices = tts_service.voices
        self.history = tts_service.history

    def _resolve_target_voice_reference(
        self,
        *,
        target_voice_id: str | None,
        custom_target_sample_path: str | Path | None,
        consent_confirmed: bool,
        engine: str,
        work_dir: Path,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> tuple[str | None, str, str]:
        """
        Определяет эталонный WAV целевого голоса и проверяет обязательное согласие.
        Возвращает `(путь_к_reference_wav | None, id_голоса, название_голоса)`.
        """
        if custom_target_sample_path:
            if not consent_confirmed:
                raise ConsentRequiredError(
                    "Замена на загруженный образец голоса заблокирована: отметьте галочку "
                    "«Это мой голос или есть разрешение»."
                )
            cleaned_target = work_dir / "custom_target_reference.wav"
            prepare_clone_reference(
                custom_target_sample_path,
                cleaned_target,
                target_sr=self.config.default_sample_rate,
                denoise=True,
                auto_trim_over_30s=True,
            )
            return str(cleaned_target), "custom_upload", "Загруженный образец (5–30 с)"

        if not target_voice_id:
            raise ValueError(
                "Выберите целевой голос из библиотеки или загрузите собственный образец 5–30 секунд."
            )

        voice: VoiceProfile = self.voices.get_voice(target_voice_id)
        if voice.has_reference_audio and voice.reference_wav:
            return voice.reference_wav, voice.voice_id, voice.name

        if voice.source == "builtin_chatterbox":
            if engine == "chatterbox_vc":
                return None, voice.voice_id, voice.name
            raise ValueError(
                "Голос «Студийный базовый (Chatterbox V3)» доступен в режиме Chatterbox VC. "
                "Для OpenVoice V2 выберите студийный/клонированный голос или загрузите образец 5–30 сек."
            )

        # Для встроенных голосов Qwen3-TTS CustomVoice создаём и кешируем чистый студийный эталон 1 раз
        if voice.supports_qwen_custom:
            cached_dir = self.config.voices_dir / "_builtin_vc_refs"
            cached_dir.mkdir(parents=True, exist_ok=True)
            cached_ref = cached_dir / f"{voice.voice_id}_ref.wav"
            if not cached_ref.exists():
                if progress_cb:
                    progress_cb(0.15, f"Подготовка студийного эталона голоса «{voice.name}»...")
                qwen_adapter = self.model_manager.acquire(
                    "qwen_custom",
                    progress_cb=(lambda m: progress_cb(0.18, m)) if progress_cb else None,
                )
                ref_res = qwen_adapter.synthesize(
                    SynthesisRequest(
                        text=DEFAULT_DESIGN_PREVIEW_RU,
                        language="ru",
                        speaker_id=voice.qwen_speaker_id,
                        stability=0.72,
                        expressiveness=0.45,
                    )
                )
                ref_24k = resample_audio(
                    to_mono_float32(ref_res.audio),
                    int(ref_res.sample_rate),
                    self.config.default_sample_rate,
                )
                master_ref, _ = master_voice_audio(
                    ref_24k,
                    self.config.default_sample_rate,
                    target_lufs=-16.0,
                    true_peak_dbtp=self.config.true_peak_dbtp,
                )
                export_audio(master_ref, self.config.default_sample_rate, cached_ref, fmt="wav")
            return str(cached_ref), voice.voice_id, voice.name

        raise ValueError(
            f"Профиль голоса «{voice.name}» не содержит эталонного аудиофайла."
        )

    def change_voice(
        self,
        source_media_path: str | Path,
        *,
        target_voice_id: str | None = None,
        custom_target_sample_path: str | Path | None = None,
        consent_confirmed: bool = False,
        engine: str = "chatterbox_vc",
        tau: float = 0.30,
        pre_isolate_input: bool = False,
        isolator_engine: str = "mel_band_roformer",
        export_mp3: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> VoiceChangerOutput:
        """
        Конвертирует запись пользователя в другой голос с сохранением исходной интонации, пауз и подачи.
        Соблюдает правило одной модели в VRAM: изолятор (если включён) -> выгрузка -> Voice Changer -> мастеринг -14 LUFS.
        """
        if engine not in ("chatterbox_vc", "openvoice_v2"):
            raise ValueError(f"Неизвестный движок Voice Changer: {engine}")

        self.config.require_disk_space()
        job_id = f"vc_{uuid.uuid4().hex[:10]}"
        work_dir = self.config.exports_dir / f"vc_{job_id}"
        work_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(0.05, "Декодирование исходной записи...")
        source_wav, src_dur = extract_audio_to_wav(
            source_media_path,
            work_dir / "source_input.wav",
            sample_rate=self.config.default_sample_rate,
            mono=True,
        )
        if src_dur < 0.4:
            raise ValueError("Исходная запись слишком короткая (менее 0.4 секунды).")

        # Проверяем согласие ДО запуска тяжёлых моделей, чтобы мгновенно блокировать неразрешённый образец
        if custom_target_sample_path and not consent_confirmed:
            raise ConsentRequiredError(
                "Замена на загруженный образец голоса заблокирована: отметьте галочку "
                "«Это мой голос или есть разрешение»."
            )

        isolated_input: Path | None = None
        vc_input_wav = source_wav
        if pre_isolate_input:
            if progress_cb:
                progress_cb(0.12, "Предварительная очистка записи от шума и музыки...")
            iso_adapter: BaseVoiceIsolatorAdapter = self.model_manager.acquire(
                isolator_engine,
                progress_cb=(lambda m: progress_cb(0.15, m)) if progress_cb else None,
            )
            iso_res = iso_adapter.isolate(
                IsolationRequest(
                    source_wav_path=str(source_wav),
                    vocals_output_path=str(work_dir / "input_vocals_clean.wav"),
                    background_output_path=str(work_dir / "input_background.wav"),
                )
            )
            isolated_input = iso_res.vocals_wav_path
            vc_input_wav = isolated_input

        target_ref_wav, resolved_vid, resolved_vname = self._resolve_target_voice_reference(
            target_voice_id=target_voice_id,
            custom_target_sample_path=custom_target_sample_path,
            consent_confirmed=consent_confirmed,
            engine=engine,
            work_dir=work_dir,
            progress_cb=progress_cb,
        )

        if progress_cb:
            progress_cb(0.32, f"Загрузка модели конверсии голоса ({engine})...")
        vc_adapter: BaseVCAdapter = self.model_manager.acquire(
            engine,
            progress_cb=(lambda m: progress_cb(0.38, m)) if progress_cb else None,
        )

        if progress_cb:
            progress_cb(0.55, "Перенос тембра с сохранением интонации...")
        raw_vc_wav = work_dir / "raw_converted.wav"
        vc_res = vc_adapter.convert(
            VoiceChangeRequest(
                source_wav_path=str(vc_input_wav),
                output_wav_path=str(raw_vc_wav),
                target_voice_wav_path=target_ref_wav,
                tau=float(tau),
            )
        )

        if progress_cb:
            progress_cb(0.86, "Финальный мастеринг (-14 LUFS, лимитер -1 dBTP)...")
        conv_audio, conv_sr = sf.read(str(vc_res.wav_path), dtype="float32", always_2d=False)
        out_sr = self.config.default_sample_rate
        mono_conv = resample_audio(to_mono_float32(conv_audio), int(conv_sr), out_sr)
        declicked = remove_clicks_and_pops(mono_conv, out_sr)
        # Сохраняем исходный тайминг начала/конца записи без обрезки краёв для синхронного монтажа
        master_arr, stats = normalize_loudness(
            declicked,
            out_sr,
            target_lufs=self.config.target_lufs,
            true_peak_dbtp=self.config.true_peak_dbtp,
        )

        final_base = self.config.exports_dir / f"{job_id}_master"
        wav_path = export_audio(master_arr, out_sr, final_base, fmt="wav")
        mp3_path = export_audio(master_arr, out_sr, final_base, fmt="mp3") if export_mp3 else None

        src_name = Path(source_media_path).name
        entry = self.history.add_entry(
            kind="voice_changer",
            engine=engine,
            voice_id=resolved_vid,
            voice_name=resolved_vname,
            language="vc",
            raw_text=f"[Изменение голоса] {src_name} -> {resolved_vname}",
            prepared_text=f"Фрагментов: {vc_res.chunks_converted}, очистка входа: {'да' if pre_isolate_input else 'нет'}",
            source_audio_path=wav_path,
            duration_sec=stats.duration_sec,
            sample_rate=out_sr,
            lufs=stats.lufs,
            params={
                "tau": tau,
                "chunks_converted": vc_res.chunks_converted,
                "pre_isolate_input": pre_isolate_input,
                "mp3_path": str(mp3_path) if mp3_path else None,
            },
        )
        if progress_cb:
            progress_cb(1.0, "Готово!")

        return VoiceChangerOutput(
            job_id=job_id,
            wav_path=wav_path,
            mp3_path=mp3_path,
            isolated_input_wav_path=isolated_input,
            stats=stats,
            engine_used=engine,
            target_voice_name=resolved_vname,
            chunks_converted=vc_res.chunks_converted,
            history_entry=entry,
        )

    def isolate_voice(
        self,
        source_media_path: str | Path,
        *,
        engine: str = "mel_band_roformer",
        normalize_vocals: bool = True,
        export_mp3: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> VoiceIsolatorOutput:
        """
        Отделяет чистый голос от фоновой музыки и шума (поддерживает аудио- и видеофайлы).
        Сохраняет обе дорожки: `vocals` и `background`.
        """
        if engine not in ("mel_band_roformer", "demucs_v4"):
            raise ValueError(f"Неизвестный движок изоляции голоса: {engine}")

        self.config.require_disk_space()
        job_id = f"iso_{uuid.uuid4().hex[:10]}"
        out_dir = self.config.exports_dir / job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(0.08, "Извлечение звуковой дорожки...")
        # Сохраняем стерео 44.1 кГц, чтобы музыкальный/фоновый стем не терял панораму для дубляжа
        prepared_wav, _ = extract_audio_to_wav(
            source_media_path,
            out_dir / "source_44k.wav",
            sample_rate=44100,
            mono=False,
        )

        if progress_cb:
            progress_cb(0.22, f"Загрузка модели изоляции ({engine})...")
        adapter: BaseVoiceIsolatorAdapter = self.model_manager.acquire(
            engine,
            progress_cb=(lambda m: progress_cb(0.28, m)) if progress_cb else None,
        )

        if progress_cb:
            progress_cb(0.45, "Разделение дорожек: чистый голос и фон (музыка/шум)...")
        raw_vocals = out_dir / "vocals_raw.wav"
        bg_final = self.config.exports_dir / f"{job_id}_background.wav"
        iso_res = adapter.isolate(
            IsolationRequest(
                source_wav_path=str(prepared_wav),
                vocals_output_path=str(raw_vocals),
                background_output_path=str(bg_final),
            )
        )

        voc_base = self.config.exports_dir / f"{job_id}_vocals"
        vocals_lufs: float | None = None

        v_arr, v_sr = sf.read(str(iso_res.vocals_wav_path), dtype="float32", always_2d=False)
        v_sr_int = int(v_sr)
        if normalize_vocals:
            if progress_cb:
                progress_cb(0.84, "Выравнивание громкости выделенного голоса (-14 LUFS)...")
            declicked_v = remove_clicks_and_pops(to_mono_float32(v_arr), v_sr_int)
            master_v, v_stats = normalize_loudness(
                declicked_v,
                v_sr_int,
                target_lufs=self.config.target_lufs,
                true_peak_dbtp=self.config.true_peak_dbtp,
            )
            voc_final = export_audio(master_v, v_sr_int, voc_base, fmt="wav")
            voc_mp3 = export_audio(master_v, v_sr_int, voc_base, fmt="mp3") if export_mp3 else None
            vocals_lufs = v_stats.lufs
            dur_sec = v_stats.duration_sec
        else:
            voc_final = voc_base.with_suffix(".wav")
            sf.write(str(voc_final), np.clip(v_arr, -1.0, 1.0), v_sr_int, subtype="PCM_16")
            voc_mp3 = _encode_mp3_preserving_channels(voc_final, voc_base) if export_mp3 else None
            dur_sec = iso_res.duration_sec

        bg_mp3 = _encode_mp3_preserving_channels(bg_final, bg_final) if export_mp3 else None

        src_name = Path(source_media_path).name
        entry = self.history.add_entry(
            kind="voice_isolator",
            engine=engine,
            voice_id="isolator",
            voice_name="Изоляция голоса",
            language="audio",
            raw_text=f"[Изоляция голоса] {src_name}",
            prepared_text=f"Чистый голос: {voc_final.name} | Фон: {bg_final.name}",
            source_audio_path=voc_final,
            duration_sec=dur_sec,
            sample_rate=v_sr_int,
            lufs=vocals_lufs if vocals_lufs is not None else -14.0,
            params={
                "background_wav": str(bg_final),
                "background_mp3": str(bg_mp3) if bg_mp3 else None,
            },
        )
        if progress_cb:
            progress_cb(1.0, "Разделение завершено!")

        return VoiceIsolatorOutput(
            job_id=job_id,
            vocals_wav_path=voc_final,
            vocals_mp3_path=voc_mp3,
            background_wav_path=bg_final,
            background_mp3_path=bg_mp3,
            duration_sec=dur_sec,
            vocals_lufs=vocals_lufs,
            engine_used=engine,
            history_entry=entry,
        )

    def transcribe_and_diarize(
        self,
        source_media_path: str | Path,
        *,
        language: str = "auto",
        num_speakers: int | None = None,
        pre_isolate: bool = False,
        isolator_engine: str = "mel_band_roformer",
        include_speaker_in_srt: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> STTJobOutput:
        """
        Распознаёт речь из аудио или видео с пословными таймкодами (`faster-whisper`),
        разделяет по говорящим (`ECAPA-TDNN` + косинусная кластеризация) и сохраняет `.srt`, `.json`, `.txt`.
        В каждый момент в VRAM загружена ровно одна модель.
        """
        self.config.require_disk_space()
        job_id = f"stt_{uuid.uuid4().hex[:10]}"
        work_dir = self.config.exports_dir / job_id
        work_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(0.06, "Извлечение звуковой дорожки...")
        extracted_wav, _ = extract_audio_to_wav(
            source_media_path,
            work_dir / "speech_16k.wav",
            sample_rate=16000,
            mono=True,
        )

        asr_input_wav = extracted_wav
        if pre_isolate:
            if progress_cb:
                progress_cb(0.14, "Очистка дорожки от фоновой музыки перед распознаванием...")
            iso_adapter: BaseVoiceIsolatorAdapter = self.model_manager.acquire(
                isolator_engine,
                progress_cb=(lambda m: progress_cb(0.18, m)) if progress_cb else None,
            )
            iso_res = iso_adapter.isolate(
                IsolationRequest(
                    source_wav_path=str(extracted_wav),
                    vocals_output_path=str(work_dir / "vocals_for_asr.wav"),
                    background_output_path=str(work_dir / "bg_unused.wav"),
                )
            )
            asr_input_wav = iso_res.vocals_wav_path

        if progress_cb:
            progress_cb(0.32, "Загрузка faster-whisper large-v3-turbo...")
        whisper = self.model_manager.acquire(
            "faster_whisper",
            progress_cb=(lambda m: progress_cb(0.36, m)) if progress_cb else None,
        )

        if progress_cb:
            progress_cb(0.48, "Распознавание речи и таймкодов каждого слова...")
        lang_arg = None if language in ("auto", "") else language
        raw_tr = whisper.transcribe(
            asr_input_wav,
            language=lang_arg,
            word_timestamps=True,
            vad_filter=True,
        )

        embed_fn = None
        if num_speakers != 1 and "speaker_sim" in self.model_manager.list_registered():
            if progress_cb:
                progress_cb(0.74, "Разделение по говорящим (ECAPA-TDNN)...")
            spk_adapter = self.model_manager.acquire(
                "speaker_sim",
                progress_cb=(lambda m: progress_cb(0.76, m)) if progress_cb else None,
            )
            if hasattr(spk_adapter, "embed_segments"):
                embed_fn = lambda paths: spk_adapter.embed_segments(paths)

        diarized = diarize_transcription(
            raw_tr,
            asr_input_wav,
            num_speakers=num_speakers,
            embed_fn=embed_fn,
        )

        srt_path = diarized.write_srt(
            self.config.exports_dir / f"{job_id}.srt",
            include_speaker=include_speaker_in_srt,
        )
        json_path = diarized.write_json(self.config.exports_dir / f"{job_id}_words.json")
        txt_path = diarized.write_txt(self.config.exports_dir / f"{job_id}_transcript.txt")

        src_name = Path(source_media_path).name
        entry = self.history.add_entry(
            kind="stt",
            engine="faster_whisper",
            voice_id="stt_diarization",
            voice_name=f"Распознавание ({len(diarized.speakers)} спик.)",
            language=diarized.language,
            raw_text=f"[Распознавание] {src_name}: {diarized.full_text[:200]}",
            prepared_text=diarized.to_speaker_text()[:400],
            source_audio_path=asr_input_wav,
            duration_sec=diarized.duration_sec,
            sample_rate=16000,
            lufs=-14.0,
            params={
                "srt_path": str(srt_path),
                "json_path": str(json_path),
                "speakers": diarized.speakers,
                "words_count": len(diarized.words),
            },
        )
        if progress_cb:
            progress_cb(1.0, "Распознавание и сборка SRT завершены!")

        return STTJobOutput(
            job_id=job_id,
            transcript=diarized,
            srt_path=srt_path,
            json_path=json_path,
            txt_path=txt_path,
            extracted_wav_path=asr_input_wav,
            history_entry=entry,
        )
