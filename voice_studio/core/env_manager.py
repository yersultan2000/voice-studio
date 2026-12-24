"""Изоляция конфликтующих Python-зависимостей по overlay-окружениям."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import site
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from voice_studio.config import MODEL_DOWNLOAD_MIN_FREE_GB, StudioConfig

# Пакеты CUDA-стека, которые уже есть в Colab. Их нельзя ставить в overlay: `pip --target` игнорирует
# системные пакеты и скачал бы второй torch на несколько ГБ, собранный под другую версию CUDA.
_HOST_CUDA_STACK_RE = re.compile(
    r"^(torch|torchaudio|torchvision|triton|cuda[-_].*|nvidia[-_].*)$", re.IGNORECASE
)
_HOST_TORCH_PACKAGES = ("torch", "torchaudio", "torchvision")


def host_torch_versions() -> dict[str, str]:
    """Версии системного PyTorch без локального суффикса (`2.10.0+cu128` -> `2.10.0`)."""
    found: dict[str, str] = {}
    for name in _HOST_TORCH_PACKAGES:
        try:
            found[name] = importlib.metadata.version(name).split("+")[0]
        except importlib.metadata.PackageNotFoundError:
            continue
    return found


def pinned_requirements_without_cuda_stack(report: dict) -> list[str]:
    """Превращает отчёт `pip --report` в точные версии, исключая системный CUDA-стек."""
    pins: list[str] = []
    for item in report.get("install", []):
        meta = item["metadata"]
        name = meta["name"]
        if _HOST_CUDA_STACK_RE.match(name):
            continue
        pins.append(f"{name}=={meta['version']}")
    return pins


@dataclass(frozen=True)
class IsolatedEnvSpec:
    """Описание изолированного окружения для конкретного движка."""

    name: str
    title: str
    probe_module: str
    deps_packages: tuple[str, ...] = field(default_factory=tuple)
    no_deps_packages: tuple[str, ...] = field(default_factory=tuple)
    fallback_no_deps_packages: tuple[str, ...] = field(default_factory=tuple)

    @property
    def fingerprint(self) -> str:
        packages = (*self.deps_packages, "--no-deps", *self.no_deps_packages)
        # Окружение собрано под конкретные Python и PyTorch: с другими его надо ставить заново
        host = (sys.version.split()[0], *(f"{n}=={v}" for n, v in host_torch_versions().items()))
        return hashlib.sha256("\n".join((*packages, *host)).encode()).hexdigest()[:16]


ENV_SPECS: dict[str, IsolatedEnvSpec] = {
    "qwen_tts": IsolatedEnvSpec(
        name="qwen_tts",
        title="Qwen3-TTS (transformers 4.57.3)",
        probe_module="qwen_tts",
        deps_packages=(
            "transformers==4.57.3",
            "accelerate>=1.2.0",
            "huggingface_hub>=0.26.0,<1.0.0",
            "tokenizers>=0.21.0,<0.23.0",
            "safetensors>=0.4.5",
            "einops>=0.7.0",
            "onnxruntime>=1.18.0",
            "sox>=1.5.0",
            "librosa>=0.10.2",
            "soundfile>=0.12.1",
        ),
        no_deps_packages=("qwen-tts==0.1.1",),
    ),
    "chatterbox": IsolatedEnvSpec(
        name="chatterbox",
        title="Chatterbox Multilingual V3 (transformers 5.2.0)",
        probe_module="chatterbox.mtl_tts",
        deps_packages=(
            "transformers==5.2.0",
            "tokenizers>=0.21.0",
            "diffusers==0.29.0",
            "huggingface_hub>=0.28.0",
            "librosa==0.11.0",
            "setuptools<81",  # resemble-perth импортирует pkg_resources, удалённый в новых версиях
            "s3tokenizer>=0.1.7",
            "resemble-perth>=1.0.0",
            "conformer==0.3.2",
            "safetensors>=0.5.3",
            "omegaconf>=2.3.0",
            "pyloudnorm>=0.1.1",
            "pykakasi==2.3.0",
            "spacy-pkuseg>=1.0.0",
            "einops>=0.7.0",
            "importlib_metadata>=7.0.0",
        ),
        no_deps_packages=("git+https://github.com/resemble-ai/chatterbox.git",),
        fallback_no_deps_packages=("chatterbox-tts==0.1.7",),
    ),
    "whisper": IsolatedEnvSpec(
        name="whisper",
        title="faster-whisper (CTranslate2 ASR)",
        probe_module="faster_whisper",
        deps_packages=(
            "ctranslate2>=4.0.0,<5.0.0",
            "huggingface_hub>=0.26.0",
            "tokenizers>=0.20.0,<1.0.0",
            "onnxruntime>=1.18.0,<2.0.0",
            "av>=12.0.0,<19",
            "tqdm>=4.65.0",
        ),
        # CTranslate2 собран под CUDA 12, а в Colab уже CUDA 13: свою cuBLAS кладём рядом.
        # Отдельным списком, потому что из зависимостей CUDA-пакеты намеренно исключаются.
        no_deps_packages=(
            "faster-whisper==1.2.1",
            "nvidia-cublas-cu12>=12.4.0,<13",
            "nvidia-cuda-nvrtc-cu12>=12.4.0,<13",
        ),
    ),
    "speaker_sim": IsolatedEnvSpec(
        name="speaker_sim",
        title="SpeechBrain ECAPA-TDNN (сходство голоса, Apache-2.0)",
        probe_module="speechbrain.inference.speaker",
        deps_packages=(
            "hyperpyyaml>=1.2.0",
            "ruamel.yaml>=0.17.28",
            "joblib>=1.3.0",
            "requests>=2.31.0",
            "sentencepiece>=0.2.0",
            "huggingface_hub>=0.26.0",
            "soundfile>=0.12.1",
            "tqdm>=4.65.0",
        ),
        no_deps_packages=("speechbrain==1.1.2",),
    ),
    "openvoice": IsolatedEnvSpec(
        name="openvoice",
        title="OpenVoice V2 ToneColorConverter (MIT)",
        probe_module="openvoice.api",
        deps_packages=(
            "librosa>=0.10.2",
            "soundfile>=0.12.1",
            "huggingface_hub>=0.26.0",
            "pydub>=0.25.1",
            "inflect>=7.0.0",
            "unidecode>=1.3.7",
            "eng_to_ipa>=0.0.2",
            "pypinyin>=0.50.0",
            "cn2an>=0.5.22",
            "setuptools<81",  # cn2an импортирует pkg_resources
            "jieba>=0.42.1",
        ),
        no_deps_packages=("git+https://github.com/myshell-ai/OpenVoice.git",),
    ),
    "separator": IsolatedEnvSpec(
        name="separator",
        title="Mel-Band-RoFormer + Demucs v4 (изоляция голоса, MIT)",
        probe_module="audio_separator.separator",
        deps_packages=(
            "audioread>=3.0.1",
            "beartype>=0.18.5,<0.19.0",
            "diffq>=0.2.4",
            "einops>=0.7.0",
            "huggingface_hub>=0.26.0",
            "julius>=0.2.7",
            "lameenc>=1.7.0",
            "librosa>=0.10.2",
            "ml_collections",
            "onnxruntime>=1.18.0",
            "packaging>=23.0",
            "pydub>=0.25.1",
            "pyyaml>=6.0",
            "requests>=2.31.0",
            "resampy>=0.4.3",
            "rotary-embedding-torch>=0.6.1,<0.7.0",
            "safetensors>=0.4.5",
            "scipy>=1.13.0,<2.0.0",
            "six>=1.16.0",
            "soundfile>=0.12.1",
            "sphn>=0.1.12",
            "tqdm>=4.65.0",
        ),
        no_deps_packages=(
            "audio-separator==0.49.1",
            "demucs==4.1.0",
        ),
    ),
    "llm_translate": IsolatedEnvSpec(
        name="llm_translate",
        title="Qwen3-4B-Instruct-2507 (перевод дубляжа с укладкой, Apache-2.0)",
        probe_module="transformers",
        deps_packages=(
            "transformers>=4.51.0,<5.0.0",
            "accelerate>=1.2.0",
            "huggingface_hub>=0.26.0,<1.0.0",
            "tokenizers>=0.21.0",
            "safetensors>=0.4.5",
            "sentencepiece>=0.2.0",
        ),
    ),
    "moss_sfx": IsolatedEnvSpec(
        name="moss_sfx",
        title="MOSS-SoundEffect v2.0 (звуковые эффекты, Apache-2.0)",
        probe_module="moss_soundeffect_v2",
        deps_packages=(
            "numpy>=2.1.0,<3",  # numpy 1.x несовместим с Python 3.13 и системными пакетами Colab
            "transformers==4.57.1",
            "diffusers==0.37.1",
            "huggingface_hub>=0.34.0,<1.0.0",
            "safetensors>=0.4.5",
            "einops>=0.8.0",
            "ftfy>=6.3.1",
            "regex",
            "pillow",
            "tqdm>=4.65.0",
            "soundfile>=0.12.1",
            "descript-audiotools==0.7.2",
        ),
        no_deps_packages=(
            "git+https://github.com/OpenMOSS/MOSS-TTS.git"
            "@6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0#subdirectory=moss_soundeffect_v2",
        ),
    ),
    "ace_step": IsolatedEnvSpec(
        name="ace_step",
        title="ACE-Step 1.5 turbo (музыка, MIT)",
        probe_module="acestep.handler",
        deps_packages=(
            "transformers>=4.51.0,<4.58.0",
            "diffusers>=0.37.0,<0.38.0",
            "huggingface_hub>=0.34.0,<1.0.0",
            "accelerate>=1.12.0",
            "vector-quantize-pytorch>=1.27.15",
            "pytorch-wavelets>=1.3.0",
            "setuptools<81",  # pytorch-wavelets импортирует pkg_resources; без него качество молча падает
            "pywavelets>=1.9.0",
            "einops>=0.8.1",
            "loguru>=0.7.3",
            "safetensors>=0.4.5",
            "soundfile>=0.13.1",
            "tqdm>=4.65.0",
        ),
        no_deps_packages=(
            "git+https://github.com/ace-step/ACE-Step-1.5.git"
            "@2e59c9d00d62c86ddb3d3b779203a20663f001f7",
        ),
    ),
}


def _discover_cuda_library_dirs() -> list[str]:
    """Находит системные пути к libcudnn/libcublas внутри PyTorch/NVIDIA wheel-пакетов Colab."""
    found: list[str] = []
    candidates: list[Path] = []
    for sp in site.getsitepackages():
        base = Path(sp)
        candidates.append(base / "torch" / "lib")
        nvidia_dir = base / "nvidia"
        if nvidia_dir.exists():
            for lib_dir in sorted(nvidia_dir.glob("*/lib")):
                candidates.append(lib_dir)
    for c in candidates:
        if c.is_dir():
            s = str(c)
            if s not in found:
                found.append(s)
    return found


class IsolatedEnvManager:
    """Управляет установкой конфликтующих пакетов в изолированные каталоги site_packages."""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config

    def site_packages_dir(self, env_name: str) -> Path:
        return self.config.envs_dir / env_name / "site_packages"

    def marker_path(self, env_name: str) -> Path:
        return self.config.envs_dir / env_name / ".installed_ok"

    def build_pythonpath(self, env_name: str) -> str:
        repo_root = Path(__file__).resolve().parents[2]
        overlay = self.site_packages_dir(env_name)
        parts = [str(overlay), str(repo_root)]
        existing = os.environ.get("PYTHONPATH", "")
        if existing:
            parts.append(existing)
        return os.pathsep.join(parts)

    def build_subprocess_env(self, env_name: str) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = self.build_pythonpath(env_name)
        env["PYTHONNOUSERSITE"] = "1"
        env["TORCHDYNAMO_DISABLE"] = "1"
        env.setdefault("HF_HOME", str(self.config.cache_dir / "huggingface"))

        own_cuda = sorted(self.site_packages_dir(env_name).glob("nvidia/*/lib"))
        cuda_libs = [str(p) for p in own_cuda] + _discover_cuda_library_dirs()
        if cuda_libs:
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            ld_parts = cuda_libs + ([existing_ld] if existing_ld else [])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)
        return env

    def is_installed(self, env_name: str) -> bool:
        if env_name not in ENV_SPECS:
            raise KeyError(f"Неизвестное окружение: {env_name}")
        try:
            installed = self.marker_path(env_name).read_text(encoding="utf-8").strip()
        except OSError:
            return False
        # Метка пишется только после удачного импорта, поэтому повторять его (до минуты) не нужно.
        # Если состав окружения изменился после обновления студии, ставим заново даже в живой сессии.
        return installed == ENV_SPECS[env_name].fingerprint

    def _probe_error(self, env_name: str) -> str | None:
        """Импортирует пакет в отдельном процессе; возвращает конец текста ошибки или None."""
        cmd = [sys.executable, "-c", (
            "from voice_studio.core.torch_compat import hide_host_kernels, restore_removed_torch_api; "
            f"hide_host_kernels(); restore_removed_torch_api(); import {ENV_SPECS[env_name].probe_module}"
        )]
        try:
            # Первый импорт torch на холодном диске Colab занимает десятки секунд
            res = subprocess.run(
                cmd,
                env=self.build_subprocess_env(env_name),
                capture_output=True,
                text=True,
                timeout=240,
            )
        except subprocess.TimeoutExpired:
            return "импорт не завершился за 240 секунд"
        return None if res.returncode == 0 else (res.stderr or "")[-600:]

    @contextmanager
    def _install_lock(self, env_name: str) -> Iterator[None]:
        """Фоновая подготовка и сама озвучка не должны ставить одно окружение одновременно."""
        env_dir = self.config.envs_dir / env_name
        env_dir.mkdir(parents=True, exist_ok=True)
        with (env_dir / ".lock").open("w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            yield

    def ensure_installed(
        self,
        env_name: str,
        progress_cb: Callable[[str], None] | None = None,
    ) -> Path:
        if env_name not in ENV_SPECS:
            raise KeyError(f"Неизвестное окружение: {env_name}")
        with self._install_lock(env_name):
            return self._ensure_installed(env_name, progress_cb)

    def _ensure_installed(self, env_name: str, progress_cb: Callable[[str], None] | None) -> Path:
        spec = ENV_SPECS[env_name]
        target_dir = self.site_packages_dir(env_name)

        if self.is_installed(env_name):
            return target_dir

        self.config.require_disk_space(
            target=self.config.envs_dir,
            required_gb=MODEL_DOWNLOAD_MIN_FREE_GB,
        )
        target_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(f"Установка изолированного окружения {spec.title}...")

        if spec.deps_packages:
            self._install_with_dependencies(target_dir, list(spec.deps_packages))

        if spec.no_deps_packages:
            try:
                self._pip_install_target(target_dir, list(spec.no_deps_packages), no_deps=True)
            except RuntimeError:
                if not spec.fallback_no_deps_packages:
                    raise
                if progress_cb:
                    progress_cb(
                        f"Переключение на резервный пакет PyPI для {spec.title}..."
                    )
                self._pip_install_target(
                    target_dir, list(spec.fallback_no_deps_packages), no_deps=True
                )

        probe_error = self._probe_error(env_name)
        if probe_error is not None:
            raise RuntimeError(
                f"Пакет {spec.probe_module} установлен, но не прошёл проверку импорта "
                f"в изолированном окружении {env_name}:\n{probe_error}"
            )
        self.marker_path(env_name).write_text(f"{spec.fingerprint}\n", encoding="utf-8")
        return target_dir

    def _install_with_dependencies(self, target_dir: Path, packages: list[str]) -> None:
        """
        Ставит пакеты с зависимостями, но переиспользует системный CUDA `torch` из Colab:
        сначала pip только рассчитывает точные версии, затем они ставятся без CUDA-стека.
        """
        host_torch = host_torch_versions()
        if "torch" not in host_torch:
            self._pip_install_target(target_dir, packages, no_deps=False)
            return

        with tempfile.TemporaryDirectory(prefix="dubl_pip_") as tmp:
            constraints = Path(tmp) / "constraints.txt"
            constraints.write_text(
                "".join(f"{n}=={v}\n" for n, v in host_torch.items()), encoding="utf-8"
            )
            pins = self._resolve_with_uv(packages, constraints)
            if pins is not None:
                self._pip_install_target(target_dir, pins, no_deps=True)
                return
            report_path = Path(tmp) / "report.json"
            cmd = [
                sys.executable, "-m", "pip", "install", "--dry-run", "--quiet",
                "--ignore-installed", "--report", str(report_path),
                "--constraint", str(constraints), *packages,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "")[-1200:]
                raise RuntimeError(f"Не удалось подобрать версии пакетов ({', '.join(packages)}):\n{tail}")
            report = json.loads(report_path.read_text(encoding="utf-8"))

        self._pip_install_target(
            target_dir, pinned_requirements_without_cuda_stack(report), no_deps=True
        )

    @staticmethod
    def _resolve_with_uv(packages: list[str], constraints: Path) -> list[str] | None:
        """Подбирает версии через uv за секунды; None, если uv нет или он не справился (тогда работает pip)."""
        uv = shutil.which("uv")
        if uv is None:
            return None
        cmd = [
            uv, "pip", "compile", "-", "--quiet", "--no-header", "--no-annotate",
            "--python", sys.executable, "--constraint", str(constraints),
        ]
        proc = subprocess.run(cmd, input="\n".join(packages), capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            return None
        lines = [line.split(";")[0].strip() for line in proc.stdout.splitlines()]
        return [line for line in lines if line and not _HOST_CUDA_STACK_RE.match(line.split("==")[0])]

    @staticmethod
    def _pip_install_target(
        target_dir: Path,
        packages: list[str],
        *,
        no_deps: bool,
    ) -> None:
        uv = shutil.which("uv")
        if uv is not None and no_deps:
            uv_cmd = [
                uv, "pip", "install", "--quiet", "--upgrade", "--no-deps",
                "--python", sys.executable, "--target", str(target_dir), *packages,
            ]
            # При неудаче (например, пакет запрещает эту версию Python) ниже сработает обычный pip
            if subprocess.run(uv_cmd, capture_output=True, text=True, timeout=1800).returncode == 0:
                return
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--no-warn-script-location",
            "--target",
            str(target_dir),
        ]
        if no_deps:
            # Зависимости подобраны вручную и проверяются импортом, поэтому заявленный пакетом
            # предел версии Python не мешает (ACE-Step запрещает 3.13, хотя работает на нём)
            cmd += ["--no-deps", "--ignore-requires-python"]
        cmd.extend(packages)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-1200:]
            raise RuntimeError(
                f"Ошибка установки пакетов ({', '.join(packages)}):\n{tail}"
            )
