"""Изоляция конфликтующих Python-зависимостей по overlay-окружениям."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from voice_studio.config import MODEL_DOWNLOAD_MIN_FREE_GB, StudioConfig


@dataclass(frozen=True)
class IsolatedEnvSpec:
    """Описание изолированного окружения для конкретного движка."""

    name: str
    title: str
    probe_module: str
    deps_packages: tuple[str, ...] = field(default_factory=tuple)
    no_deps_packages: tuple[str, ...] = field(default_factory=tuple)
    fallback_no_deps_packages: tuple[str, ...] = field(default_factory=tuple)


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
        probe_module="chatterbox",
        deps_packages=(
            "transformers==5.2.0",
            "tokenizers>=0.21.0",
            "diffusers==0.29.0",
            "huggingface_hub>=0.28.0",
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
        # V3 доступен в master-ветке официального репозитория Resemble AI;
        # если GitHub недоступен, используем PyPI-колесо chatterbox-tts==0.1.7.
        no_deps_packages=("git+https://github.com/resemble-ai/chatterbox.git",),
        fallback_no_deps_packages=("chatterbox-tts==0.1.7",),
    ),
}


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
        return env

    def is_installed(self, env_name: str) -> bool:
        if env_name not in ENV_SPECS:
            raise KeyError(f"Неизвестное окружение: {env_name}")
        if not self.marker_path(env_name).exists():
            return False
        spec = ENV_SPECS[env_name]
        cmd = [sys.executable, "-c", f"import {spec.probe_module}"]
        res = subprocess.run(
            cmd,
            env=self.build_subprocess_env(env_name),
            capture_output=True,
            text=True,
            timeout=30,
        )
        return res.returncode == 0

    def ensure_installed(
        self,
        env_name: str,
        progress_cb: Callable[[str], None] | None = None,
    ) -> Path:
        if env_name not in ENV_SPECS:
            raise KeyError(f"Неизвестное окружение: {env_name}")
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
            self._pip_install_target(target_dir, list(spec.deps_packages), no_deps=False)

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

        self.marker_path(env_name).write_text("ok\n", encoding="utf-8")
        if not self.is_installed(env_name):
            self.marker_path(env_name).unlink(missing_ok=True)
            raise RuntimeError(
                f"Пакет {spec.probe_module} установлен, но не прошёл проверку импорта "
                f"в изолированном окружении {env_name}."
            )
        return target_dir

    @staticmethod
    def _pip_install_target(
        target_dir: Path,
        packages: list[str],
        *,
        no_deps: bool,
    ) -> None:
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
            cmd.append("--no-deps")
        cmd.extend(packages)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-1200:]
            raise RuntimeError(
                f"Ошибка установки пакетов ({', '.join(packages)}):\n{tail}"
            )
