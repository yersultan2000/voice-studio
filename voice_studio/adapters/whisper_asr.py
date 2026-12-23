"""Адаптер распознавания речи faster-whisper (MIT) для проверки дублей в режиме «Максимум» и субтитров."""

from __future__ import annotations

import gc
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import SubprocessWorkerClient


@dataclass
class TranscriptWord:
    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: list[TranscriptWord] = field(default_factory=list)
    speaker: str | None = None


@dataclass
class TranscriptionResult:
    text: str
    language: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    duration_sec: float = 0.0


class FasterWhisperWorkerBackend:
    """Бэкенд faster-whisper для запуска в изолированном процессе (CTranslate2)."""

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        cache_dir: str = "",
    ) -> None:
        self.model_size = model_size
        self.cache_dir = cache_dir
        self._model: Any = None
        self._device_used: str = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        dl_root: str | None = None
        if self.cache_dir:
            hf_dir = Path(self.cache_dir) / "huggingface"
            hf_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(hf_dir))
            w_dir = Path(self.cache_dir) / "faster_whisper"
            w_dir.mkdir(parents=True, exist_ok=True)
            dl_root = str(w_dir)

        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        has_cuda = False
        try:
            import ctranslate2  # type: ignore[import-not-found]

            has_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            try:
                import torch

                has_cuda = torch.cuda.is_available()
            except Exception:
                has_cuda = False

        if has_cuda:
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device="cuda",
                    compute_type="float16",
                    download_root=dl_root,
                )
                self._device_used = "cuda"
                return
            except Exception:
                pass

        self._model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type="int8",
            download_root=dl_root,
        )
        self._device_used = "cpu"

    def unload(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def transcribe_file(
        self,
        *,
        audio_path: str,
        language: str | None = None,
        word_timestamps: bool = True,
        vad_filter: bool = True,
    ) -> dict[str, Any]:
        if self._model is None:
            self.load()

        lang_arg: str | None = None
        if language and language.lower() not in ("auto", ""):
            lang_arg = language.lower()[:2]

        segments_iter, info = self._model.transcribe(
            audio_path,
            language=lang_arg,
            beam_size=4,
            word_timestamps=word_timestamps,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
        )

        out_segments: list[dict[str, Any]] = []
        full_parts: list[str] = []
        for seg in segments_iter:
            txt = (seg.text or "").strip()
            if txt:
                full_parts.append(txt)
            words_list: list[dict[str, Any]] = []
            for w in getattr(seg, "words", None) or []:
                words_list.append(
                    asdict(
                        TranscriptWord(
                            word=str(w.word).strip(),
                            start=round(float(w.start), 3),
                            end=round(float(w.end), 3),
                            probability=round(float(getattr(w, "probability", 1.0)), 3),
                        )
                    )
                )
            out_segments.append(
                {
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": txt,
                    "words": words_list,
                }
            )

        return {
            "text": " ".join(full_parts).strip(),
            "language": str(getattr(info, "language", lang_arg or "ru")),
            "duration_sec": round(float(getattr(info, "duration", 0.0)), 3),
            "segments": out_segments,
            "device": self._device_used,
        }


class FasterWhisperAdapter:
    """Адаптер faster-whisper с интеграцией в ModelManager (1 модель в VRAM)."""

    adapter_id = "faster_whisper"
    display_name = "faster-whisper large-v3-turbo (ASR)"
    env_name = "whisper"
    estimated_vram_gb = 2.2

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        model_size: str = "large-v3-turbo",
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.env_manager = env_manager
        self.cache_dir = cache_dir
        self.model_size = model_size
        self.use_subprocess = use_subprocess
        self._backend_factory = backend_factory
        self._worker: SubprocessWorkerClient | None = None
        self._inproc_backend: Any = None

    @property
    def is_loaded(self) -> bool:
        if self._inproc_backend is not None:
            return True
        return self._worker is not None and self._worker.is_running

    def load(self, progress_cb: Callable[[str], None] | None = None) -> None:
        if self.is_loaded:
            return
        if self._backend_factory is not None:
            self._inproc_backend = self._backend_factory()
            self._inproc_backend.load()
            return
        if not self.use_subprocess:
            backend = FasterWhisperWorkerBackend(
                model_size=self.model_size,
                cache_dir=str(self.cache_dir),
            )
            backend.load()
            self._inproc_backend = backend
            return

        self._worker = SubprocessWorkerClient(
            env_manager=self.env_manager,
            env_name="whisper",
            adapter_module="voice_studio.adapters.whisper_asr",
            backend_class="FasterWhisperWorkerBackend",
            init_kwargs={
                "model_size": self.model_size,
                "cache_dir": str(self.cache_dir),
            },
        )
        self._worker.start(progress_cb=progress_cb)

    def unload(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        if self._inproc_backend is not None:
            if hasattr(self._inproc_backend, "unload"):
                self._inproc_backend.unload()
            self._inproc_backend = None

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str | None = None,
        word_timestamps: bool = True,
        vad_filter: bool = True,
    ) -> TranscriptionResult:
        if not self.is_loaded:
            self.load()
        payload = {
            "audio_path": str(Path(audio_path).resolve()),
            "language": language,
            "word_timestamps": word_timestamps,
            "vad_filter": vad_filter,
        }
        if self._inproc_backend is not None:
            raw = self._inproc_backend.transcribe_file(**payload)
        else:
            assert self._worker is not None
            raw = self._worker.call("transcribe_file", **payload)

        segments: list[TranscriptSegment] = []
        for s in raw.get("segments", []):
            words = [TranscriptWord(**w) for w in s.get("words", [])]
            segments.append(
                TranscriptSegment(
                    start=float(s["start"]),
                    end=float(s["end"]),
                    text=str(s["text"]),
                    words=words,
                )
            )
        return TranscriptionResult(
            text=str(raw.get("text", "")),
            language=str(raw.get("language", language or "ru")),
            segments=segments,
            duration_sec=float(raw.get("duration_sec", 0.0)),
        )
