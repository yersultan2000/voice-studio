"""Адаптер Chatterbox Multilingual V3 (MIT) с поддержкой русских ударений U+0301 и клонирования."""

from __future__ import annotations

import copy
import gc
import inspect
import os
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest, SynthesisResult
from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import SubprocessWorkerClient


def compute_chatterbox_params(
    *,
    stability: float,
    expressiveness: float,
    cross_lingual_clone: bool = False,
    explicit_cfg_weight: float | None = None,
) -> tuple[float, float, float]:
    """
    Переводит студийные регуляторы Стабильность / Выразительность в параметры Chatterbox V3:
    (exaggeration, cfg_weight, temperature).
    Согласно документации Chatterbox V3:
    - при высоком exaggeration (>= 0.7) речь ускоряется, поэтому cfg_weight снижается к ~0.3;
    - при кросс-языковом клонировании снижение cfg_weight убирает иностранный акцент образца.
    """
    exaggeration = round(max(0.10, min(1.15, 0.15 + 0.85 * float(expressiveness))), 3)
    temperature = round(max(0.35, min(1.05, 1.02 - 0.55 * float(stability))), 3)

    if explicit_cfg_weight is not None:
        cfg_weight = round(max(0.0, min(1.0, float(explicit_cfg_weight))), 3)
    elif cross_lingual_clone:
        cfg_weight = 0.20
    elif exaggeration >= 0.70:
        cfg_weight = 0.30
    else:
        cfg_weight = round(max(0.25, min(0.70, 0.35 + 0.25 * float(stability))), 3)

    return exaggeration, cfg_weight, temperature


class ChatterboxWorkerBackend:
    """Бэкенд Chatterbox Multilingual V3 для запуска в изолированном процессе (transformers==5.2.0)."""

    def __init__(self, t3_model: str = "v3", cache_dir: str = "") -> None:
        self.t3_model = t3_model
        self.cache_dir = cache_dir
        self._model: Any = None
        self._default_conds: Any = None
        self._loaded_ref_key: tuple[str, float] | None = None
        self._active_variant: str = "unknown"

    def load(self) -> None:
        if self._model is not None:
            return
        if self.cache_dir:
            os.environ.setdefault("HF_HOME", str(Path(self.cache_dir) / "huggingface"))

        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore[import-not-found]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        sig = inspect.signature(ChatterboxMultilingualTTS.from_pretrained)
        if "t3_model" in sig.parameters:
            self._model = ChatterboxMultilingualTTS.from_pretrained(
                device=device,
                t3_model=self.t3_model,
            )
            self._active_variant = f"multilingual-{self.t3_model}"
        else:
            self._model = ChatterboxMultilingualTTS.from_pretrained(device=device)
            self._active_variant = "multilingual-v2-compat"

        if getattr(self._model, "conds", None) is not None:
            self._default_conds = copy.deepcopy(self._model.conds)

    def unload(self) -> None:
        self._default_conds = None
        self._loaded_ref_key = None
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
        reference_wav: str | None = None,
        stability: float = 0.65,
        expressiveness: float = 0.50,
        seed: int | None = None,
        cross_lingual_clone: bool = False,
        explicit_cfg_weight: float | None = None,
    ) -> dict[str, Any]:
        if self._model is None:
            self.load()

        import torch

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        lang_id = "ru" if language.lower().startswith("ru") else "en"
        exaggeration, cfg_weight, temperature = compute_chatterbox_params(
            stability=stability,
            expressiveness=expressiveness,
            cross_lingual_clone=cross_lingual_clone,
            explicit_cfg_weight=explicit_cfg_weight,
        )

        audio_prompt_arg: str | None = None
        if reference_wav and Path(reference_wav).exists():
            ref_p = Path(reference_wav).resolve()
            ref_key = (str(ref_p), ref_p.stat().st_mtime)
            if self._loaded_ref_key != ref_key:
                audio_prompt_arg = str(ref_p)
                self._loaded_ref_key = ref_key
        else:
            # Возвращаем базовые встроенные веса голоса, если до этого клонировали кастомный голос
            if self._loaded_ref_key is not None and self._default_conds is not None:
                self._model.conds = copy.deepcopy(self._default_conds)
                self._loaded_ref_key = None

        wav_tensor = self._model.generate(
            text=text,
            language_id=lang_id,
            audio_prompt_path=audio_prompt_arg,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
        )

        if hasattr(wav_tensor, "detach"):
            wav_np = wav_tensor.detach().cpu().numpy()
        else:
            wav_np = np.asarray(wav_tensor)
        wav_np = np.asarray(wav_np, dtype=np.float32).squeeze()

        sr = int(getattr(self._model, "sr", 24000))
        out_p = Path(output_wav_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_p), wav_np, sr, subtype="PCM_16")

        return {
            "sample_rate": sr,
            "num_samples": int(wav_np.size),
            "variant": self._active_variant,
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight,
            "temperature": temperature,
        }


class ChatterboxMultilingualV3Adapter(BaseTTSAdapter):
    """Адаптер Chatterbox Multilingual V3 с изоляцией зависимостей."""

    adapter_id = "chatterbox_v3"
    display_name = "Chatterbox Multilingual V3 (0.5B)"
    env_name = "chatterbox"
    estimated_vram_gb = 3.2

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        t3_model: str = "v3",
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.env_manager = env_manager
        self.cache_dir = cache_dir
        self.t3_model = t3_model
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
            backend = ChatterboxWorkerBackend(
                t3_model=self.t3_model,
                cache_dir=str(self.cache_dir),
            )
            backend.load()
            self._inproc_backend = backend
            return

        self._worker = SubprocessWorkerClient(
            env_manager=self.env_manager,
            env_name="chatterbox",
            adapter_module="voice_studio.adapters.chatterbox_tts",
            backend_class="ChatterboxWorkerBackend",
            init_kwargs={
                "t3_model": self.t3_model,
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
        out_wav = tmp_dir / f"cb_v3_{uuid.uuid4().hex}.wav"
        payload = {
            "output_wav_path": str(out_wav),
            "text": request.text,
            "language": request.language,
            "reference_wav": request.reference_wav,
            "stability": request.stability,
            "expressiveness": request.expressiveness,
            "seed": request.seed,
            "cross_lingual_clone": bool(request.extra.get("cross_lingual_clone", False)),
            "explicit_cfg_weight": request.extra.get("cfg_weight"),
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
