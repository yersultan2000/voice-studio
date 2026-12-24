"""Адаптер оценки сходства тембра голоса (SpeechBrain ECAPA-TDNN, Apache-2.0) для режима «Максимум»."""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal

from voice_studio.audio.postprocess import resample_audio, to_mono_float32
from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import SubprocessWorkerClient


def compute_acoustic_voice_embedding(audio: np.ndarray, sr: int, n_bands: int = 40) -> np.ndarray:
    """
    Чистый DSP-дескриптор тембра (лог-мел огибающая + дисперсия формантных полос) на случай,
    когда сравнение запускается в среде без весов ECAPA-TDNN.
    """
    mono = resample_audio(to_mono_float32(audio), sr, 16000)
    if mono.size < 400:
        return np.zeros(n_bands * 2, dtype=np.float32)

    # Преэмфазис высоких частот для выделения формантной структуры голоса
    emphasized = np.append(mono[0], mono[1:] - 0.97 * mono[:-1]).astype(np.float32)
    _, _, zxx = signal.stft(emphasized, fs=16000, nperseg=512, noverlap=384)
    power = np.abs(zxx) ** 2  # (257, T)

    # Оставляем только голосовые кадры (верхние 65% по энергии)
    frame_e = np.sum(power, axis=0)
    if frame_e.size > 4:
        thresh = np.percentile(frame_e, 35)
        voiced = power[:, frame_e >= thresh]
        if voiced.shape[1] > 0:
            power = voiced

    # Треугольный мел-банк (80 Гц .. 7600 Гц)
    def _hz_to_mel(f: float) -> float:
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def _mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_pts = np.linspace(_hz_to_mel(80.0), _hz_to_mel(7600.0), n_bands + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts])
    bins = np.floor((512 + 1) * hz_pts / 16000.0).astype(int)

    fb = np.zeros((n_bands, power.shape[0]), dtype=np.float32)
    for m in range(1, n_bands + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, power.shape[0])):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(center, min(right, power.shape[0])):
            fb[m - 1, k] = (right - k) / float(right - center)

    mel_e = np.log(np.maximum(fb @ power, 1e-10))
    # Вычитаем средний наклон канала (cepstral/spectral mean normalization)
    mean_vec = np.mean(mel_e, axis=1)
    std_vec = np.std(mel_e, axis=1)
    feat = np.concatenate([mean_vec - np.mean(mean_vec), std_vec]).astype(np.float32)
    norm = float(np.linalg.norm(feat)) + 1e-8
    return feat / norm


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float32).ravel()
    b = np.asarray(vec_b, dtype=np.float32).ravel()
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    denom = (float(np.linalg.norm(a)) * float(np.linalg.norm(b))) + 1e-9
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


class SpeakerSimilarityWorkerBackend:
    """Нейросетевой бэкенд SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`, Apache-2.0)."""

    def __init__(
        self,
        model_id: str = "speechbrain/spkrec-ecapa-voxceleb",
        cache_dir: str = "",
    ) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir
        self._classifier: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if self._classifier is not None:
            return
        save_dir = Path(self.cache_dir or "/tmp/voice_studio_cache") / "ecapa_voxceleb"
        save_dir.mkdir(parents=True, exist_ok=True)
        if self.cache_dir:
            os.environ.setdefault("HF_HOME", str(Path(self.cache_dir) / "huggingface"))

        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            from speechbrain.inference.speaker import EncoderClassifier  # type: ignore[import-not-found]
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier  # type: ignore[import-not-found]

        self._classifier = EncoderClassifier.from_hparams(
            source=self.model_id,
            savedir=str(save_dir),
            run_opts={"device": self._device},
        )

    def unload(self) -> None:
        self._classifier = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _embed_wav(self, wav_path: str) -> np.ndarray:
        if self._classifier is None:
            self.load()
        import torch

        raw, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        wav_16k = resample_audio(to_mono_float32(raw), int(sr), 16000)
        tensor = torch.from_numpy(wav_16k).unsqueeze(0).to(self._device)
        with torch.no_grad():
            emb = self._classifier.encode_batch(tensor)
        vec = emb.squeeze().detach().cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(vec)) + 1e-9
        return vec / norm

    def score_candidates(
        self,
        *,
        reference_wav: str | None,
        candidate_wavs: list[str],
    ) -> dict[str, Any]:
        if not candidate_wavs:
            return {"scores": []}

        cand_embs = [self._embed_wav(p) for p in candidate_wavs]
        if reference_wav and Path(reference_wav).exists():
            ref_emb = self._embed_wav(reference_wav)
        else:
            # Для встроенных голосов без отдельного файла референса сравниваем с центроидом партии дублей,
            # чтобы отсечь дубли со случайным срывом тембра.
            centroid = np.mean(np.stack(cand_embs, axis=0), axis=0)
            ref_emb = centroid / (float(np.linalg.norm(centroid)) + 1e-9)

        scores = [round(cosine_similarity(ref_emb, ce), 4) for ce in cand_embs]
        return {"scores": scores}

    def embed_files(self, *, wav_paths: list[str]) -> dict[str, Any]:
        if not wav_paths:
            return {"embeddings": []}
        vectors = [self._embed_wav(p).tolist() for p in wav_paths]
        return {"embeddings": vectors}


class SpeakerSimilarityAdapter:
    """Адаптер сравнения тембра дублей и извлечения голосовых эмбеддингов дикторов (ECAPA-TDNN)."""

    adapter_id = "speaker_sim"
    display_name = "SpeechBrain ECAPA-TDNN (сходство голоса и дикторы)"
    env_name = "speaker_sim"
    estimated_vram_gb = 0.6

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        model_id: str = "speechbrain/spkrec-ecapa-voxceleb",
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.env_manager = env_manager
        self.cache_dir = cache_dir
        self.model_id = model_id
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
            backend = SpeakerSimilarityWorkerBackend(
                model_id=self.model_id,
                cache_dir=str(self.cache_dir),
            )
            backend.load()
            self._inproc_backend = backend
            return

        self._worker = SubprocessWorkerClient(
            env_manager=self.env_manager,
            env_name="speaker_sim",
            adapter_module="voice_studio.adapters.speaker_sim",
            backend_class="SpeakerSimilarityWorkerBackend",
            init_kwargs={
                "model_id": self.model_id,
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

    def score_takes(
        self,
        candidate_wavs: list[str | Path],
        *,
        reference_wav: str | Path | None = None,
    ) -> list[float]:
        if not candidate_wavs:
            return []
        if not self.is_loaded:
            self.load()
        payload = {
            "reference_wav": str(Path(reference_wav).resolve()) if reference_wav else None,
            "candidate_wavs": [str(Path(p).resolve()) for p in candidate_wavs],
        }
        if self._inproc_backend is not None:
            res = self._inproc_backend.score_candidates(**payload)
        else:
            assert self._worker is not None
            res = self._worker.call("score_candidates", **payload)
        return [float(s) for s in res.get("scores", [])]

    def embed_segments(self, wav_paths: list[str | Path]) -> np.ndarray:
        """Возвращает L2-нормированную матрицу эмбеддингов (N, D) для списка аудиофрагментов."""
        if not wav_paths:
            return np.zeros((0, 0), dtype=np.float32)
        if not self.is_loaded:
            self.load()
        payload = {"wav_paths": [str(Path(p).resolve()) for p in wav_paths]}
        if self._inproc_backend is not None:
            res = self._inproc_backend.embed_files(**payload)
        else:
            assert self._worker is not None
            res = self._worker.call("embed_files", **payload)
        embs = np.asarray(res.get("embeddings", []), dtype=np.float32)
        if embs.ndim == 1 and embs.size > 0:
            embs = embs[None, :]
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        return (embs / norms).astype(np.float32)
