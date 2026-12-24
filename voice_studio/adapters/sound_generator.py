"""Адаптеры этапа 5:
1. MOSS-SoundEffect v2.0 (`OpenMOSS-Team/MOSS-SoundEffect-v2.0`, Apache-2.0) — звуковые эффекты до 30 сек, 48 кГц моно.
2. ACE-Step 1.5 turbo (`ACE-Step/Ace-Step1.5`, MIT) — музыка и песни по описанию, 48 кГц стерео.
"""

from __future__ import annotations

import gc
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import SubprocessWorkerClient
from voice_studio.core.torch_compat import restore_removed_torch_api

SFX_MAX_SECONDS = 30.0
MUSIC_MIN_SECONDS = 10.0
MUSIC_MAX_SECONDS = 240.0


@dataclass
class SoundRequest:
    """Запрос генерации. `prompt` — описание на английском (родной язык обеих моделей)."""

    prompt: str
    output_path: str
    duration_sec: float
    seed: int
    steps: int
    lyrics: str = ""
    vocal_language: str = "unknown"
    bpm: int | None = None


@dataclass
class SoundResult:
    wav_path: Path
    sample_rate: int
    duration_sec: float
    engine_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _write_wav(audio: Any, sample_rate: int, output_path: str) -> dict[str, Any]:
    """Сохраняет тензор `(каналы, отсчёты)` в WAV через soundfile (torchaudio.save требует torchcodec)."""
    arr = audio.detach().cpu().float().numpy() if hasattr(audio, "detach") else np.asarray(audio)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.size == 0 or not np.isfinite(arr).all():
        raise RuntimeError("Модель вернула повреждённый звук (NaN). Повторите с другим зерном или длительностью.")
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), arr.T, int(sample_rate), subtype="FLOAT")
    return {
        "wav_path": str(dst),
        "sample_rate": int(sample_rate),
        "duration_sec": round(arr.shape[1] / float(sample_rate), 3),
    }


def _release_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def decode_latents_in_windows(
    decode: Callable[[Any], Any],
    latents: Any,
    *,
    hop_length: int,
    needed_samples: int,
    window_frames: int,
    margin_frames: int,
) -> Any:
    """
    Декодирует латенты `(B, D, T)` короткими окнами с запасом по краям и только до нужной длины.
    Декодер свёрточный, поэтому после отбрасывания запаса стыки совпадают с цельным декодированием.
    """
    import torch

    total = min(latents.shape[-1], -(-needed_samples // hop_length))
    pieces: list[Any] = []
    for start in range(0, total, window_frames):
        end = min(total, start + window_frames)
        left = max(0, start - margin_frames)
        right = min(latents.shape[-1], end + margin_frames)
        wav = decode(latents[..., left:right])
        pieces.append(wav[..., (start - left) * hop_length : (end - left) * hop_length].cpu())
    return torch.cat(pieces, dim=-1)


class MossSoundEffectWorkerBackend:
    """Официальный `MossSoundEffectPipeline` (DiT 1.4B + DAC VAE + текстовый энкодер Qwen3-1.7B)."""

    def __init__(self, model_id: str = "OpenMOSS-Team/MOSS-SoundEffect-v2.0", cache_dir: str = "") -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir
        self._pipe: Any = None
        self._needed_samples = 0

    def load(self) -> None:
        if self._pipe is not None:
            return
        if self.cache_dir:
            os.environ.setdefault("HF_HOME", str(Path(self.cache_dir) / "huggingface"))
        # torch.compile с Triton CUDA Graph на T4 только добавляет минуты прогрева
        os.environ["TORCHDYNAMO_DISABLE"] = "1"

        import torch
        restore_removed_torch_api()
        from moss_soundeffect_v2 import MossSoundEffectPipeline  # type: ignore[import-not-found]

        self._pipe = MossSoundEffectPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        # Модель всегда декодирует полные 30 секунд одним куском, а на T4 рядом с ~11,5 ГБ весов
        # на это не остаётся памяти. Декодируем только запрошенную длину короткими окнами.
        vae = self._pipe.engine.vae
        full_decode = vae.decode
        hop = int(vae.hop_length)
        frames_per_sec = max(1, round(self._pipe.sample_rate / hop))
        vae.decode = lambda latents: decode_latents_in_windows(
            full_decode,
            latents,
            hop_length=hop,
            needed_samples=self._needed_samples,
            window_frames=4 * frames_per_sec,
            margin_frames=frames_per_sec,
        )

    def unload(self) -> None:
        self._pipe = None
        _release_cuda()

    def generate_file(
        self,
        *,
        prompt: str,
        output_path: str,
        duration_sec: float,
        seed: int,
        steps: int,
        **_: Any,
    ) -> dict[str, Any]:
        if self._pipe is None:
            self.load()
        self._needed_samples = int(self._pipe.sample_rate * float(duration_sec))
        audio = self._pipe(
            prompt=prompt,
            seconds=float(duration_sec),
            num_inference_steps=int(steps),
            cfg_scale=4.0,
            sigma_shift=5.0,
            seed=int(seed),
        )
        out = _write_wav(audio[0], self._pipe.sample_rate, output_path)
        out["model"] = self.model_id
        return out


class AceStepWorkerBackend:
    """ACE-Step 1.5 turbo в режиме «только DiT» (8 шагов, без языковой модели-планировщика)."""

    CONFIG_NAME = "acestep-v15-turbo"
    REPO_ID = "ACE-Step/Ace-Step1.5"
    COMPONENTS = ("acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B")

    def __init__(self, cache_dir: str = "") -> None:
        self.cache_dir = cache_dir
        self._handler: Any = None

    def load(self) -> None:
        if self._handler is not None:
            return
        base = Path(self.cache_dir or "/tmp/voice_studio_cache")
        os.environ.setdefault("HF_HOME", str(base / "huggingface"))
        project_root = base / "ace_step"
        checkpoints = project_root / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)

        import torch
        from acestep import model_downloader  # type: ignore[import-not-found]
        from acestep.handler import AceStepHandler  # type: ignore[import-not-found]
        from huggingface_hub import snapshot_download

        # Планировщик acestep-5Hz-lm-1.7B (3,7 ГБ) студии не нужен: не скачиваем его
        # и убираем из списка обязательных частей, иначе загрузчик докачает весь репозиторий.
        snapshot_download(
            self.REPO_ID,
            local_dir=str(checkpoints),
            allow_patterns=[f"{name}/*" for name in self.COMPONENTS],
        )
        model_downloader.MAIN_MODEL_COMPONENTS[:] = list(self.COMPONENTS)

        handler = AceStepHandler()
        status, ok = handler.initialize_service(
            project_root=str(project_root),
            config_path=self.CONFIG_NAME,
            device="cuda" if torch.cuda.is_available() else "cpu",
            prefer_source="huggingface",
        )
        if not ok:
            raise RuntimeError(f"ACE-Step не загрузился: {str(status)[:900]}")
        self._handler = handler

    def unload(self) -> None:
        self._handler = None
        _release_cuda()

    def generate_file(
        self,
        *,
        prompt: str,
        output_path: str,
        duration_sec: float,
        seed: int,
        steps: int,
        lyrics: str = "",
        vocal_language: str = "unknown",
        bpm: int | None = None,
    ) -> dict[str, Any]:
        if self._handler is None:
            self.load()
        from acestep.inference import (  # type: ignore[import-not-found]
            GenerationConfig,
            GenerationParams,
            generate_music,
        )

        has_lyrics = bool(lyrics.strip())
        params = GenerationParams(
            caption=prompt,
            lyrics=lyrics.strip() if has_lyrics else "[Instrumental]",
            instrumental=not has_lyrics,
            vocal_language=vocal_language if has_lyrics else "unknown",
            bpm=int(bpm) if bpm else None,
            duration=float(duration_sec),
            inference_steps=int(steps),
            shift=3.0,  # рекомендация авторов для turbo-чекпоинта
            thinking=False,
            use_cot_metas=False,
            use_cot_caption=False,
            use_cot_language=False,
        )
        config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[int(seed)])
        result = generate_music(self._handler, None, params, config, save_dir=None)
        if not result.success or not result.audios:
            raise RuntimeError(f"ACE-Step не создал музыку: {result.error or result.status_message}")
        item = result.audios[0]
        out = _write_wav(item["tensor"], item["sample_rate"], output_path)
        out["model"] = self.CONFIG_NAME
        return out


class BaseSoundGeneratorAdapter(ABC):
    """Контракт генератора звука (одна модель в VRAM)."""

    adapter_id: str
    display_name: str
    env_name: str | None
    estimated_vram_gb: float

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def load(self, progress_cb: Callable[[str], None] | None = None) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def generate(self, request: SoundRequest) -> SoundResult: ...


class _SubprocessSoundGenerator(BaseSoundGeneratorAdapter):
    backend_class_name: str

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.env_manager = env_manager
        self.cache_dir = cache_dir
        self._backend_factory = backend_factory
        self._inproc_backend: Any = None
        self._worker: SubprocessWorkerClient | None = None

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
        assert self.env_name is not None
        self._worker = SubprocessWorkerClient(
            env_manager=self.env_manager,
            env_name=self.env_name,
            adapter_module="voice_studio.adapters.sound_generator",
            backend_class=self.backend_class_name,
            init_kwargs={"cache_dir": str(self.cache_dir)},
        )
        self._worker.start(progress_cb=progress_cb)

    def unload(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        if self._inproc_backend is not None:
            self._inproc_backend.unload()
            self._inproc_backend = None

    def generate(self, request: SoundRequest) -> SoundResult:
        if not self.is_loaded:
            self.load()
        payload = asdict(request)
        if self._inproc_backend is not None:
            raw = self._inproc_backend.generate_file(**payload)
        else:
            assert self._worker is not None
            raw = self._worker.call("generate_file", **payload)
        return SoundResult(
            wav_path=Path(raw["wav_path"]),
            sample_rate=int(raw["sample_rate"]),
            duration_sec=float(raw["duration_sec"]),
            engine_id=self.adapter_id,
            metadata={"model": raw.get("model", "")},
        )


class MossSoundEffectAdapter(_SubprocessSoundGenerator):
    adapter_id = "moss_sfx"
    display_name = "MOSS-SoundEffect v2.0 (звуковые эффекты, Apache-2.0)"
    env_name = "moss_sfx"
    estimated_vram_gb = 11.5  # DiT 5,7 + энкодер 4,1 + VAE 1,5 ГБ
    backend_class_name = "MossSoundEffectWorkerBackend"


class AceStepMusicAdapter(_SubprocessSoundGenerator):
    adapter_id = "ace_step"
    display_name = "ACE-Step 1.5 turbo (музыка, MIT)"
    env_name = "ace_step"
    estimated_vram_gb = 7.5
    backend_class_name = "AceStepWorkerBackend"
