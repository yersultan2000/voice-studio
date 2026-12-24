"""Адаптеры Voice Changer (замена тембра голоса с сохранением интонации, пауз и подачи):
1. ChatterboxVC (`ResembleAI/chatterbox`, S3Gen zero-shot, MIT) — основной движок.
2. OpenVoice V2 (`myshell-ai/OpenVoiceV2`, ToneColorConverter, MIT) — быстрая лёгкая альтернатива.
"""

from __future__ import annotations

import copy
import gc
import os
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from voice_studio.audio.media import split_audio_at_silences, stitch_chunks_with_crossfade
from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import SubprocessWorkerClient
from voice_studio.core.torch_compat import restore_removed_torch_api


@dataclass
class VoiceChangeRequest:
    source_wav_path: str
    output_wav_path: str
    target_voice_wav_path: str | None = None
    tau: float = 0.3  # Интенсивность переноса тембра для OpenVoice V2 (0.1..0.8)


@dataclass
class VoiceChangeResult:
    wav_path: Path
    sample_rate: int
    duration_sec: float
    chunks_converted: int
    engine_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseVCAdapter(ABC):
    """Абстрактный адаптер конверсии голоса (интеграция с ModelManager — 1 модель в VRAM)."""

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
    def convert(self, request: VoiceChangeRequest) -> VoiceChangeResult: ...


class ChatterboxVCWorkerBackend:
    """
    Бэкенд ChatterboxVC (`chatterbox.vc.ChatterboxVC`, MIT) для изолированного процесса.
    Учитывает ограничение окна `s3tokenizer` (~30 сек): записи длиннее 22 сек автоматически
    разрезаются по паузам (минимумам RMS) и бесшовно склеиваются с кроссфейдом.
    """

    def __init__(self, cache_dir: str = "") -> None:
        self.cache_dir = cache_dir
        self._vc: Any = None
        self._device: str = "cpu"
        self._default_ref_dict: Any = None
        self._cached_target_key: tuple[str, float] | None = None

    def load(self) -> None:
        if self._vc is not None:
            return
        if self.cache_dir:
            hf_dir = Path(self.cache_dir) / "huggingface"
            hf_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(hf_dir))

        import torch
        from chatterbox.vc import ChatterboxVC  # type: ignore[import-not-found]

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._vc = ChatterboxVC.from_pretrained(self._device)
        if getattr(self._vc, "ref_dict", None) is not None:
            self._default_ref_dict = copy.deepcopy(self._vc.ref_dict)

    def unload(self) -> None:
        self._vc = None
        self._default_ref_dict = None
        self._cached_target_key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _prepare_target(self, target_voice_wav_path: str | None) -> None:
        if target_voice_wav_path:
            p = Path(target_voice_wav_path)
            if not p.exists():
                raise FileNotFoundError(f"Образец целевого голоса не найден: {p}")
            key = (str(p.resolve()), p.stat().st_mtime)
            if self._cached_target_key != key:
                self._vc.set_target_voice(str(p))
                self._cached_target_key = key
        else:
            if self._default_ref_dict is None:
                raise ValueError(
                    "Встроенный эталон Chatterbox VC недоступен. Выберите голос с образцом или загрузите файл 5–30 сек."
                )
            self._vc.ref_dict = copy.deepcopy(self._default_ref_dict)
            self._cached_target_key = None

    def convert_file(
        self,
        *,
        source_wav_path: str,
        output_wav_path: str,
        target_voice_wav_path: str | None = None,
        tau: float = 0.3,
    ) -> dict[str, Any]:
        del tau
        if self._vc is None:
            self.load()

        src_path = Path(source_wav_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Исходная запись не найдена: {src_path}")

        self._prepare_target(target_voice_wav_path)
        raw, src_sr = sf.read(str(src_path), dtype="float32", always_2d=False)
        chunks = split_audio_at_silences(
            raw,
            int(src_sr),
            max_chunk_sec=22.0,
            min_chunk_sec=6.0,
            overlap_sec=0.12,
        )

        out_sr = int(getattr(self._vc, "sr", 24000))
        converted_pieces: list[np.ndarray] = []

        with tempfile.TemporaryDirectory(prefix="cb_vc_chunks_") as tmp:
            tmp_dir = Path(tmp)
            for span, chunk_audio in chunks:
                chunk_file = tmp_dir / f"chunk_{span.index:04d}.wav"
                sf.write(str(chunk_file), np.clip(chunk_audio, -1.0, 1.0), int(src_sr), subtype="PCM_16")
                wav_tensor = self._vc.generate(str(chunk_file), target_voice_path=None)
                wav_np = wav_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
                converted_pieces.append(wav_np)

        stitched = stitch_chunks_with_crossfade(converted_pieces, out_sr, crossfade_sec=0.12)
        dst = Path(output_wav_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), np.clip(stitched, -1.0, 1.0), out_sr, subtype="PCM_16")

        return {
            "wav_path": str(dst),
            "sample_rate": out_sr,
            "duration_sec": round(stitched.size / float(out_sr), 3),
            "chunks_converted": len(converted_pieces),
            "device": self._device,
        }


def _patch_openvoice_compat() -> None:
    """
    Патчит устаревшие вызовы OpenVoice V2 (`librosa==0.9.1` позиционный `mel` и `torch.stft(return_complex=False)`)
    для полной совместимости с Python 3.12, `librosa>=0.10` и PyTorch 2.4+/2.6+ в Google Colab.
    """
    import librosa
    import torch
    import openvoice.mel_processing as mp  # type: ignore[import-not-found]

    def _compat_mel_fn(sr: int, n_fft: int, n_mels: int = 128, fmin: float = 0.0, fmax: float | None = None):
        return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)

    def _compat_spectrogram_torch(y, n_fft, sampling_rate, hop_size, win_size, center=False):
        del sampling_rate
        dtype_device = f"{y.dtype}_{y.device}"
        wnsize_key = f"{win_size}_{dtype_device}"
        if wnsize_key not in mp.hann_window:
            mp.hann_window[wnsize_key] = torch.hann_window(win_size).to(dtype=y.dtype, device=y.device)

        pad = int((n_fft - hop_size) / 2)
        padded = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec_c = torch.stft(
            padded,
            n_fft,
            hop_length=hop_size,
            win_length=win_size,
            window=mp.hann_window[wnsize_key],
            center=center,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        spec_r = torch.view_as_real(spec_c)
        return torch.sqrt(spec_r.pow(2).sum(-1) + 1e-6)

    mp.librosa_mel_fn = _compat_mel_fn
    mp.spectrogram_torch = _compat_spectrogram_torch

    import openvoice.api as ov_api  # type: ignore[import-not-found]

    ov_api.spectrogram_torch = _compat_spectrogram_torch


def _build_converter_without_watermark(converter_cls: Any, cfg_path: str, device: str) -> Any:
    """
    Официальный `ToneColorConverter(enable_watermark=False)` падает: он передаёт этот аргумент
    базовому классу, который его не принимает. Инициализируем базовый класс напрямую.
    """
    converter = converter_cls.__new__(converter_cls)
    converter_cls.__mro__[1].__init__(converter, cfg_path, device=device)
    converter.watermark_model = None
    converter.version = getattr(converter.hps, "_version_", "v1")
    return converter


class OpenVoiceV2WorkerBackend:
    """Бэкенд OpenVoice V2 (`myshell-ai/OpenVoiceV2`, ToneColorConverter, MIT)."""

    def __init__(
        self,
        repo_id: str = "myshell-ai/OpenVoiceV2",
        cache_dir: str = "",
    ) -> None:
        self.repo_id = repo_id
        self.cache_dir = cache_dir
        self._converter: Any = None
        self._device: str = "cpu"
        self._sample_rate: int = 22050
        self._cached_tgt_se: tuple[str, float, Any] | None = None

    def load(self) -> None:
        if self._converter is not None:
            return
        hf_dir: Path | None = None
        if self.cache_dir:
            hf_dir = Path(self.cache_dir) / "huggingface"
            hf_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(hf_dir))

        import torch
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        restore_removed_torch_api()
        _patch_openvoice_compat()
        from openvoice.api import ToneColorConverter  # type: ignore[import-not-found]

        self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cfg_path = hf_hub_download(
            repo_id=self.repo_id,
            filename="converter/config.json",
            cache_dir=str(hf_dir) if hf_dir else None,
        )
        ckpt_path = hf_hub_download(
            repo_id=self.repo_id,
            filename="converter/checkpoint.pth",
            cache_dir=str(hf_dir) if hf_dir else None,
        )
        self._converter = _build_converter_without_watermark(ToneColorConverter, cfg_path, self._device)
        self._converter.load_ckpt(ckpt_path)
        self._sample_rate = int(self._converter.hps.data.sampling_rate)

    def unload(self) -> None:
        self._converter = None
        self._cached_tgt_se = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def convert_file(
        self,
        *,
        source_wav_path: str,
        output_wav_path: str,
        target_voice_wav_path: str | None = None,
        tau: float = 0.3,
    ) -> dict[str, Any]:
        if self._converter is None:
            self.load()
        if not target_voice_wav_path:
            raise ValueError(
                "Для OpenVoice V2 требуется образец целевого голоса (клонированный/созданный голос или файл 5–30 сек)."
            )
        src_path = Path(source_wav_path)
        tgt_path = Path(target_voice_wav_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Исходная запись не найдена: {src_path}")
        if not tgt_path.exists():
            raise FileNotFoundError(f"Образец целевого голоса не найден: {tgt_path}")

        tgt_key = (str(tgt_path.resolve()), tgt_path.stat().st_mtime)
        if self._cached_tgt_se is not None and self._cached_tgt_se[:2] == tgt_key:
            tgt_se = self._cached_tgt_se[2]
        else:
            tgt_se = self._converter.extract_se([str(tgt_path)])
            self._cached_tgt_se = (tgt_key[0], tgt_key[1], tgt_se)

        src_se = self._converter.extract_se([str(src_path)])

        raw, src_sr = sf.read(str(src_path), dtype="float32", always_2d=False)
        chunks = split_audio_at_silences(
            raw,
            int(src_sr),
            max_chunk_sec=28.0,
            min_chunk_sec=6.0,
            overlap_sec=0.10,
        )

        converted_pieces: list[np.ndarray] = []
        tau_clamped = float(max(0.05, min(0.95, tau)))

        with tempfile.TemporaryDirectory(prefix="ov2_vc_chunks_") as tmp:
            tmp_dir = Path(tmp)
            for span, chunk_audio in chunks:
                chunk_file = tmp_dir / f"chunk_{span.index:04d}.wav"
                sf.write(str(chunk_file), np.clip(chunk_audio, -1.0, 1.0), int(src_sr), subtype="PCM_16")
                out_arr = self._converter.convert(
                    audio_src_path=str(chunk_file),
                    src_se=src_se,
                    tgt_se=tgt_se,
                    output_path=None,
                    tau=tau_clamped,
                )
                converted_pieces.append(np.asarray(out_arr, dtype=np.float32).ravel())

        stitched = stitch_chunks_with_crossfade(converted_pieces, self._sample_rate, crossfade_sec=0.10)
        dst = Path(output_wav_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), np.clip(stitched, -1.0, 1.0), self._sample_rate, subtype="PCM_16")

        return {
            "wav_path": str(dst),
            "sample_rate": self._sample_rate,
            "duration_sec": round(stitched.size / float(self._sample_rate), 3),
            "chunks_converted": len(converted_pieces),
            "device": self._device,
        }


class _SubprocessVCAdapterBase(BaseVCAdapter):
    """Общая обёртка subprocess/in-process воркера для адаптеров Voice Changer."""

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
            adapter_module="voice_studio.adapters.voice_changer",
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

    def convert(self, request: VoiceChangeRequest) -> VoiceChangeResult:
        if not self.is_loaded:
            self.load()
        payload = {
            "source_wav_path": str(Path(request.source_wav_path).resolve()),
            "output_wav_path": str(Path(request.output_wav_path).resolve()),
            "target_voice_wav_path": (
                str(Path(request.target_voice_wav_path).resolve())
                if request.target_voice_wav_path
                else None
            ),
            "tau": float(request.tau),
        }
        if self._inproc_backend is not None:
            raw = self._inproc_backend.convert_file(**payload)
        else:
            assert self._worker is not None
            raw = self._worker.call("convert_file", **payload)

        return VoiceChangeResult(
            wav_path=Path(raw["wav_path"]),
            sample_rate=int(raw["sample_rate"]),
            duration_sec=float(raw["duration_sec"]),
            chunks_converted=int(raw.get("chunks_converted", 1)),
            engine_id=self.adapter_id,
            metadata={"device": raw.get("device", "unknown")},
        )


class ChatterboxVCAdapter(_SubprocessVCAdapterBase):
    """Основной адаптер Voice Changer на базе Chatterbox S3Gen (`MIT`)."""

    adapter_id = "chatterbox_vc"
    display_name = "Chatterbox VC (S3Gen zero-shot, MIT)"
    env_name = "chatterbox"
    estimated_vram_gb = 2.8
    backend_class_name = "ChatterboxVCWorkerBackend"


class OpenVoiceV2VCAdapter(_SubprocessVCAdapterBase):
    """Лёгкий адаптер Voice Changer на базе MyShell OpenVoice V2 (`MIT`)."""

    adapter_id = "openvoice_v2"
    display_name = "OpenVoice V2 (ToneColorConverter, MIT)"
    env_name = "openvoice"
    estimated_vram_gb = 1.6
    backend_class_name = "OpenVoiceV2WorkerBackend"
