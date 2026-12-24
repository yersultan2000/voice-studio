"""Адаптеры Voice Isolator (отделение чистого голоса от фоновой музыки и сложного шума):
1. Mel-Band-RoFormer (`model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt` через `audio-separator`, MIT) — основной выбор (~12.6+ дБ SDR).
2. Demucs v4 (`htdemucs`, MIT) — быстрый 4-дорожечный PyTorch-сепаратор.
Оба адаптера сохраняют и чистый голос, и отделённую фоновую дорожку (для монтажа и дубляжа видео на этапе 4).
"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from voice_studio.audio.postprocess import resample_audio, to_mono_float32
from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import SubprocessWorkerClient


@dataclass
class IsolationRequest:
    source_wav_path: str
    vocals_output_path: str
    background_output_path: str


@dataclass
class IsolationResult:
    vocals_wav_path: Path
    background_wav_path: Path
    sample_rate: int
    duration_sec: float
    engine_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseVoiceIsolatorAdapter(ABC):
    """Абстрактный адаптер отделения голоса от музыки и шума (1 модель в VRAM)."""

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
    def isolate(self, request: IsolationRequest) -> IsolationResult: ...


def _write_residual_background(
    source_wav: Path,
    vocals_wav: Path,
    background_dst: Path,
) -> None:
    """Вычисляет остаточную дорожку фона (source - vocals), если чекпоинт вернул только вокальный стем."""
    v_audio, v_sr = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
    s_audio, s_sr = sf.read(str(source_wav), dtype="float32", always_2d=True)

    if int(s_sr) != int(v_sr):
        chans = [resample_audio(s_audio[:, c], int(s_sr), int(v_sr)) for c in range(s_audio.shape[1])]
        min_c = min(c.size for c in chans)
        s_audio = np.stack([c[:min_c] for c in chans], axis=1)

    if s_audio.shape[1] == 1 and v_audio.shape[1] == 2:
        s_audio = np.repeat(s_audio, 2, axis=1)
    elif s_audio.shape[1] == 2 and v_audio.shape[1] == 1:
        s_audio = np.mean(s_audio, axis=1, keepdims=True)

    n = min(s_audio.shape[0], v_audio.shape[0])
    residual = np.clip(s_audio[:n] - v_audio[:n], -1.0, 1.0)
    background_dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(background_dst), residual, int(v_sr), subtype="PCM_16")


class MelBandRoFormerWorkerBackend:
    """Бэкенд Mel-Band-RoFormer (`audio-separator`, MIT) для студийной очистки вокала от музыки и реверберации."""

    def __init__(
        self,
        model_filename: str = "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        cache_dir: str = "",
    ) -> None:
        self.model_filename = model_filename
        self.cache_dir = cache_dir
        self._separator: Any = None
        self._model_dir: Path | None = None

    def load(self) -> None:
        if self._separator is not None:
            return
        base_cache = Path(self.cache_dir or "/tmp/voice_studio_cache")
        self._model_dir = base_cache / "audio_separator_models"
        self._model_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(base_cache / "huggingface"))

        from audio_separator.separator import Separator  # type: ignore[import-not-found]

        self._separator = Separator(
            model_file_dir=str(self._model_dir),
            output_format="WAV",
        )
        self._separator.load_model(model_filename=self.model_filename)

    def unload(self) -> None:
        self._separator = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def separate_file(
        self,
        *,
        source_wav_path: str,
        vocals_output_path: str,
        background_output_path: str,
    ) -> dict[str, Any]:
        if self._separator is None:
            self.load()

        src = Path(source_wav_path)
        if not src.exists():
            raise FileNotFoundError(f"Исходный файл для изоляции голоса не найден: {src}")

        voc_dst = Path(vocals_output_path)
        bg_dst = Path(background_output_path)
        voc_dst.parent.mkdir(parents=True, exist_ok=True)
        bg_dst.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="roformer_out_") as tmp:
            tmp_dir = Path(tmp)
            self._separator.output_dir = str(tmp_dir)
            output_files = self._separator.separate(str(src))

            resolved_files: list[Path] = []
            for item in output_files:
                cand = Path(item)
                if not cand.exists():
                    cand = tmp_dir / cand.name
                if cand.exists():
                    resolved_files.append(cand)

            if not resolved_files:
                raise RuntimeError("Mel-Band-RoFormer не создал выходных аудиофайлов.")

            vocals_src: Path | None = None
            inst_src: Path | None = None
            for f in resolved_files:
                low = f.name.lower()
                if "(vocals)" in low or "_vocals" in low or ("vocal" in low and "no_vocal" not in low):
                    vocals_src = f
                elif any(k in low for k in ("(instrumental)", "(other)", "no_vocal", "inst", "noise")):
                    inst_src = f

            if vocals_src is None:
                vocals_src = resolved_files[0]
            if inst_src is None and len(resolved_files) >= 2:
                others = [f for f in resolved_files if f != vocals_src]
                if others:
                    inst_src = others[0]

            shutil.copy2(vocals_src, voc_dst)
            if inst_src is not None and inst_src.exists():
                shutil.copy2(inst_src, bg_dst)
            else:
                _write_residual_background(src, voc_dst, bg_dst)

        info = sf.info(str(voc_dst))
        return {
            "vocals_wav_path": str(voc_dst),
            "background_wav_path": str(bg_dst),
            "sample_rate": int(info.samplerate),
            "duration_sec": round(float(info.duration), 3),
            "model": self.model_filename,
        }


class DemucsV4WorkerBackend:
    """Бэкенд Demucs v4 (`htdemucs`, MIT): разделяет `vocals` и сумму `drums + bass + other`."""

    def __init__(
        self,
        model_name: str = "htdemucs",
        cache_dir: str = "",
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        if self.cache_dir:
            base_cache = Path(self.cache_dir)
            torch_dir = base_cache / "torch_hub"
            torch_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TORCH_HOME", str(torch_dir))
            os.environ.setdefault("HF_HOME", str(base_cache / "huggingface"))

        import torch
        from demucs.pretrained import get_model  # type: ignore[import-not-found]

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = get_model(self.model_name)
        self._model.to(self._device)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def separate_file(
        self,
        *,
        source_wav_path: str,
        vocals_output_path: str,
        background_output_path: str,
    ) -> dict[str, Any]:
        if self._model is None:
            self.load()

        import torch
        from demucs.apply import apply_model  # type: ignore[import-not-found]

        src = Path(source_wav_path)
        if not src.exists():
            raise FileNotFoundError(f"Исходный файл для Demucs не найден: {src}")

        raw, in_sr = sf.read(str(src), dtype="float32", always_2d=True)
        target_sr = int(getattr(self._model, "samplerate", 44100))
        target_ch = int(getattr(self._model, "audio_channels", 2))

        if int(in_sr) != target_sr:
            chans = [resample_audio(raw[:, c], int(in_sr), target_sr) for c in range(raw.shape[1])]
            min_len = min(c.size for c in chans)
            raw = np.stack([c[:min_len] for c in chans], axis=1)

        if raw.shape[1] == 1 and target_ch == 2:
            stereo = np.repeat(raw, 2, axis=1)
        elif raw.shape[1] > target_ch:
            stereo = raw[:, :target_ch]
        elif raw.shape[1] < target_ch:
            stereo = np.repeat(to_mono_float32(raw)[:, None], target_ch, axis=1)
        else:
            stereo = raw

        # Формат Demucs: (channels, length) с нормализацией по среднеквадратичному уровню микса
        wav_t = torch.from_numpy(stereo.T.copy()).float()
        ref = wav_t.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std() + 1e-8
        wav_norm = (wav_t - ref_mean) / ref_std

        with torch.no_grad():
            sources = apply_model(
                self._model,
                wav_norm[None],
                device=self._device,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
            )[0]
            sources = sources * ref_std + ref_mean

        source_names: list[str] = list(getattr(self._model, "sources", ["drums", "bass", "other", "vocals"]))
        if "vocals" not in source_names:
            raise RuntimeError(f"Модель Demucs {self.model_name} не содержит дорожки vocals: {source_names}")

        v_idx = source_names.index("vocals")
        vocals_arr = sources[v_idx].detach().cpu().numpy().T  # (T, C)
        bg_indices = [i for i in range(len(source_names)) if i != v_idx]
        bg_tensor = sum(sources[i] for i in bg_indices)
        bg_arr = bg_tensor.detach().cpu().numpy().T  # (T, C)

        voc_dst = Path(vocals_output_path)
        bg_dst = Path(background_output_path)
        voc_dst.parent.mkdir(parents=True, exist_ok=True)
        bg_dst.parent.mkdir(parents=True, exist_ok=True)

        sf.write(str(voc_dst), np.clip(vocals_arr, -1.0, 1.0), target_sr, subtype="PCM_16")
        sf.write(str(bg_dst), np.clip(bg_arr, -1.0, 1.0), target_sr, subtype="PCM_16")

        duration_sec = round(vocals_arr.shape[0] / float(target_sr), 3)
        return {
            "vocals_wav_path": str(voc_dst),
            "background_wav_path": str(bg_dst),
            "sample_rate": target_sr,
            "duration_sec": duration_sec,
            "model": self.model_name,
            "device": self._device,
        }


class _SubprocessIsolatorBase(BaseVoiceIsolatorAdapter):
    """Общая обёртка subprocess/in-process воркера для адаптеров Voice Isolator."""

    backend_class_name: str

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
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

    def _create_default_backend(self) -> Any:
        cls = globals()[self.backend_class_name]
        return cls(cache_dir=str(self.cache_dir))

    def load(self, progress_cb: Callable[[str], None] | None = None) -> None:
        if self.is_loaded:
            return
        if self._backend_factory is not None:
            self._inproc_backend = self._backend_factory()
            self._inproc_backend.load()
            return
        if not self.use_subprocess or not self.env_name:
            backend = self._create_default_backend()
            backend.load()
            self._inproc_backend = backend
            return

        self._worker = SubprocessWorkerClient(
            env_manager=self.env_manager,
            env_name=self.env_name,
            adapter_module="voice_studio.adapters.voice_isolator",
            backend_class=self.backend_class_name,
            init_kwargs={"cache_dir": str(self.cache_dir)},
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

    def isolate(self, request: IsolationRequest) -> IsolationResult:
        if not self.is_loaded:
            self.load()
        payload = {
            "source_wav_path": str(Path(request.source_wav_path).resolve()),
            "vocals_output_path": str(Path(request.vocals_output_path).resolve()),
            "background_output_path": str(Path(request.background_output_path).resolve()),
        }
        if self._inproc_backend is not None:
            raw = self._inproc_backend.separate_file(**payload)
        else:
            assert self._worker is not None
            raw = self._worker.call("separate_file", **payload)

        return IsolationResult(
            vocals_wav_path=Path(raw["vocals_wav_path"]),
            background_wav_path=Path(raw["background_wav_path"]),
            sample_rate=int(raw["sample_rate"]),
            duration_sec=float(raw["duration_sec"]),
            engine_id=self.adapter_id,
            metadata={"model": raw.get("model", "")},
        )


class MelBandRoFormerIsolatorAdapter(_SubprocessIsolatorBase):
    """Основной изолятор вокала Mel-Band-RoFormer (~12.6+ дБ SDR, `MIT`)."""

    adapter_id = "mel_band_roformer"
    display_name = "Mel-Band-RoFormer (максимальная очистка голоса, MIT)"
    env_name = "separator"
    estimated_vram_gb = 3.8
    backend_class_name = "MelBandRoFormerWorkerBackend"


class DemucsV4IsolatorAdapter(_SubprocessIsolatorBase):
    """Быстрый 4-дорожечный сепаратор Demucs v4 (`htdemucs`, `MIT`)."""

    adapter_id = "demucs_v4"
    display_name = "Demucs v4 htdemucs (быстрое разделение голос/фон, MIT)"
    env_name = "separator"
    estimated_vram_gb = 2.4
    backend_class_name = "DemucsV4WorkerBackend"
