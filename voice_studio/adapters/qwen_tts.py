"""Адаптеры семейства Qwen3-TTS (Apache-2.0): CustomVoice, VoiceDesign и Base (клонирование)."""

from __future__ import annotations

import gc
import importlib.util
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest, SynthesisResult
from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import SubprocessWorkerClient

QWEN_LANG_MAP: dict[str, str] = {
    "ru": "Russian",
    "russian": "Russian",
    "en": "English",
    "english": "English",
    "auto": "Auto",
}


def map_qwen_language(lang: str) -> str:
    return QWEN_LANG_MAP.get(lang.strip().lower(), "Auto")


def build_qwen_style_instruction(
    style_instruct: str,
    expressiveness: float,
    language: str,
) -> str:
    """Формирует естественную инструкцию подачи для Qwen3-TTS CustomVoice."""
    user_inst = style_instruct.strip()
    if user_inst:
        return user_inst
    is_ru = language.lower().startswith("ru")
    if expressiveness >= 0.78:
        return (
            "Говори очень выразительно, живо и эмоционально, с яркой актёрской интонацией."
            if is_ru
            else "Speak with vivid emotion, expressive dynamic intonation, and dramatic energy."
        )
    if expressiveness <= 0.25:
        return (
            "Говори спокойно, ровно, сдержанно и нейтрально, в дикторской манере."
            if is_ru
            else "Speak calmly, steadily, and neutrally in a composed broadcast tone."
        )
    return ""


class Qwen3TTSWorkerBackend:
    """Внутренний бэкенд Qwen3-TTS, исполняемый в изолированном процессе (transformers==4.57.3)."""

    def __init__(self, model_id: str, mode: str, cache_dir: str = "") -> None:
        self.model_id = model_id
        self.mode = mode  # "custom" | "design" | "base"
        self.cache_dir = cache_dir
        self._model: Any = None
        self._clone_prompt_cache: dict[tuple[str, float, str], Any] = {}

    def load(self) -> None:
        if self._model is not None:
            return
        if self.cache_dir:
            os.environ.setdefault("HF_HOME", str(Path(self.cache_dir) / "huggingface"))

        import torch
        from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            device_map = "cuda:0"
            major, _ = torch.cuda.get_device_properties(0).major, torch.cuda.get_device_properties(0).minor
            has_fa2 = major >= 8 and importlib.util.find_spec("flash_attn") is not None
            dtype = torch.bfloat16 if major >= 8 else torch.float16
            attn_impl = "flash_attention_2" if has_fa2 else "sdpa"
        else:
            device_map = "cpu"
            dtype = torch.float32
            attn_impl = "eager"

        try:
            self._model = Qwen3TTSModel.from_pretrained(
                self.model_id,
                device_map=device_map,
                dtype=dtype,
                attn_implementation=attn_impl,
            )
        except Exception:
            # Резервная загрузка с eager-вниманием, если сборка transformers/torch не поддерживает sdpa для модели
            self._model = Qwen3TTSModel.from_pretrained(
                self.model_id,
                device_map=device_map,
                dtype=dtype,
                attn_implementation="eager",
            )

    def unload(self) -> None:
        self._clone_prompt_cache.clear()
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def synthesize_to_file(
        self,
        *,
        output_wav_path: str,
        text: str,
        language: str,
        speaker_id: str | None = None,
        reference_wav: str | None = None,
        reference_text: str = "",
        style_instruct: str = "",
        stability: float = 0.65,
        expressiveness: float = 0.50,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if self._model is None:
            self.load()

        import torch

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        qwen_lang = map_qwen_language(language)
        temperature = round(max(0.30, min(1.10, 1.02 - 0.60 * float(stability))), 3)
        top_p = round(max(0.70, min(0.98, 0.96 - 0.15 * float(stability))), 3)
        gen_kwargs = {
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": True,
        }

        if self.mode == "custom":
            spk = speaker_id or "Ryan"
            inst = build_qwen_style_instruction(style_instruct, expressiveness, language)
            call_kwargs: dict[str, Any] = {
                "text": text,
                "language": qwen_lang,
                "speaker": spk,
                **gen_kwargs,
            }
            if inst:
                call_kwargs["instruct"] = inst
            wavs, sr = self._model.generate_custom_voice(**call_kwargs)

        elif self.mode == "design":
            if not style_instruct.strip():
                raise ValueError("Для создания голоса (Voice Design) необходимо текстовое описание.")
            wavs, sr = self._model.generate_voice_design(
                text=text,
                language=qwen_lang,
                instruct=style_instruct.strip(),
                **gen_kwargs,
            )

        elif self.mode == "base":
            if not reference_wav or not Path(reference_wav).exists():
                raise FileNotFoundError(
                    "Для Qwen3-TTS Base требуется эталонный аудиофайл голоса (reference_wav)."
                )
            ref_path = Path(reference_wav)
            mtime = ref_path.stat().st_mtime
            ref_txt_clean = reference_text.strip()
            cache_key = (str(ref_path.resolve()), mtime, ref_txt_clean)
            clone_prompt = self._clone_prompt_cache.get(cache_key)
            if clone_prompt is None:
                use_xvec_only = not bool(ref_txt_clean)
                clone_prompt = self._model.create_voice_clone_prompt(
                    ref_audio=str(ref_path),
                    ref_text=ref_txt_clean if not use_xvec_only else None,
                    x_vector_only_mode=use_xvec_only,
                )
                if len(self._clone_prompt_cache) >= 8:
                    self._clone_prompt_cache.clear()
                self._clone_prompt_cache[cache_key] = clone_prompt

            wavs, sr = self._model.generate_voice_clone(
                text=text,
                language=qwen_lang,
                voice_clone_prompt=clone_prompt,
                **gen_kwargs,
            )
        else:
            raise ValueError(f"Неизвестный режим Qwen3-TTS: {self.mode}")

        audio_np = np.asarray(wavs[0], dtype=np.float32).squeeze()
        out_p = Path(output_wav_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_p), audio_np, int(sr), subtype="PCM_16")
        return {
            "sample_rate": int(sr),
            "num_samples": int(audio_np.size),
            "temperature": temperature,
            "top_p": top_p,
        }


class _BaseQwen3Adapter(BaseTTSAdapter):
    """Общий адаптер Qwen3-TTS с поддержкой изолированного subprocess-воркера и in-process режима."""

    env_name = "qwen_tts"

    def __init__(
        self,
        *,
        adapter_id: str,
        display_name: str,
        model_id: str,
        mode: str,
        estimated_vram_gb: float,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.adapter_id = adapter_id
        self.display_name = display_name
        self.model_id = model_id
        self.mode = mode
        self.estimated_vram_gb = estimated_vram_gb
        self.env_manager = env_manager
        self.cache_dir = cache_dir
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
            backend = Qwen3TTSWorkerBackend(
                model_id=self.model_id,
                mode=self.mode,
                cache_dir=str(self.cache_dir),
            )
            backend.load()
            self._inproc_backend = backend
            return

        self._worker = SubprocessWorkerClient(
            env_manager=self.env_manager,
            env_name="qwen_tts",
            adapter_module="voice_studio.adapters.qwen_tts",
            backend_class="Qwen3TTSWorkerBackend",
            init_kwargs={
                "model_id": self.model_id,
                "mode": self.mode,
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

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if not self.is_loaded:
            self.load()

        tmp_dir = self.cache_dir / "ipc_wavs"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_wav = tmp_dir / f"qwen_{self.mode}_{uuid.uuid4().hex}.wav"
        payload = {
            "output_wav_path": str(out_wav),
            "text": request.text,
            "language": request.language,
            "speaker_id": request.speaker_id,
            "reference_wav": request.reference_wav,
            "reference_text": request.reference_text,
            "style_instruct": request.style_instruct,
            "stability": request.stability,
            "expressiveness": request.expressiveness,
            "seed": request.seed,
        }
        try:
            if self._inproc_backend is not None:
                meta = self._inproc_backend.synthesize_to_file(**payload)
            else:
                assert self._worker is not None
                meta = self._worker.call("synthesize_to_file", **payload)
            audio, sr = sf.read(str(out_wav), dtype="float32", always_2d=False)
            return SynthesisResult(
                audio=np.asarray(audio, dtype=np.float32),
                sample_rate=int(sr),
                engine_id=self.adapter_id,
                metadata=meta or {},
            )
        finally:
            out_wav.unlink(missing_ok=True)


class Qwen3TTSCustomVoiceAdapter(_BaseQwen3Adapter):
    """Готовые студийные тембры Qwen3-TTS с поддержкой текстовых инструкций подачи."""

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        vram = 2.4 if "0.6B" in model_id else 4.6
        super().__init__(
            adapter_id="qwen_custom",
            display_name=f"Qwen3-TTS CustomVoice ({'0.6B' if '0.6B' in model_id else '1.7B'})",
            model_id=model_id,
            mode="custom",
            estimated_vram_gb=vram,
            env_manager=env_manager,
            cache_dir=cache_dir,
            use_subprocess=use_subprocess,
            backend_factory=backend_factory,
        )


class Qwen3TTSVoiceDesignAdapter(_BaseQwen3Adapter):
    """Создание новых голосов по текстовому описанию (Qwen3-TTS-12Hz-1.7B-VoiceDesign)."""

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(
            adapter_id="qwen_design",
            display_name="Qwen3-TTS VoiceDesign (1.7B)",
            model_id=model_id,
            mode="design",
            estimated_vram_gb=4.6,
            env_manager=env_manager,
            cache_dir=cache_dir,
            use_subprocess=use_subprocess,
            backend_factory=backend_factory,
        )


class Qwen3TTSBaseCloneAdapter(_BaseQwen3Adapter):
    """Клонирование голоса по образцу 5–30 сек (Qwen3-TTS-12Hz-1.7B-Base)."""

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        vram = 2.4 if "0.6B" in model_id else 4.6
        super().__init__(
            adapter_id="qwen_base",
            display_name=f"Qwen3-TTS Base Клон ({'0.6B' if '0.6B' in model_id else '1.7B'})",
            model_id=model_id,
            mode="base",
            estimated_vram_gb=vram,
            env_manager=env_manager,
            cache_dir=cache_dir,
            use_subprocess=use_subprocess,
            backend_factory=backend_factory,
        )
