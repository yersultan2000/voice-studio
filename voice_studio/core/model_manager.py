"""Менеджер моделей и VRAM: в памяти строго одна модель, у каждой свой адаптер."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from voice_studio.config import MODEL_DOWNLOAD_MIN_FREE_GB, StudioConfig
from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.usage_log import logged_step


class ModelAdapterProtocol(Protocol):
    adapter_id: str
    display_name: str
    env_name: str | None
    estimated_vram_gb: float

    def load(self, progress_cb: Callable[[str], None] | None = None) -> None: ...
    def unload(self) -> None: ...
    @property
    def is_loaded(self) -> bool: ...


@dataclass
class GPUStatus:
    available: bool
    device_name: str
    compute_capability: tuple[int, int] | None
    total_vram_gb: float
    used_vram_gb: float
    free_vram_gb: float

    @property
    def supports_flash_attn_2(self) -> bool:
        # FlashAttention-2 требует Ampere (sm_80+); на T4 (Turing sm_75) используем SDPA.
        if not self.available or self.compute_capability is None:
            return False
        major, _ = self.compute_capability
        return major >= 8


def probe_gpu() -> GPUStatus:
    """Проверяет наличие CUDA GPU (например, NVIDIA T4 16 ГБ в Colab) без падения на CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            gb = 1024**3
            total_gb = round(total_b / gb, 2)
            free_gb = round(free_b / gb, 2)
            used_gb = round(max(0.0, total_gb - free_gb), 2)
            return GPUStatus(
                available=True,
                device_name=props.name,
                compute_capability=(props.major, props.minor),
                total_vram_gb=total_gb,
                used_vram_gb=used_gb,
                free_vram_gb=free_gb,
            )
    except Exception:
        pass

    # Резервная проверка через nvidia-smi, если torch не установлен в хост-процессе
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 5:
                cc_parts = parts[4].split(".")
                cc = (int(cc_parts[0]), int(cc_parts[1])) if len(cc_parts) == 2 else None
                return GPUStatus(
                    available=True,
                    device_name=parts[0],
                    compute_capability=cc,
                    total_vram_gb=round(float(parts[1]) / 1024.0, 2),
                    used_vram_gb=round(float(parts[2]) / 1024.0, 2),
                    free_vram_gb=round(float(parts[3]) / 1024.0, 2),
                )
    except Exception:
        pass

    return GPUStatus(
        available=False,
        device_name="CPU (GPU не обнаружен)",
        compute_capability=None,
        total_vram_gb=0.0,
        used_vram_gb=0.0,
        free_vram_gb=0.0,
    )


def clear_cuda_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


class SubprocessWorkerClient:
    """Клиент к изолированному процессу модели (гарантирует освобождение 100% VRAM при выгрузке)."""

    def __init__(
        self,
        *,
        env_manager: IsolatedEnvManager,
        env_name: str,
        adapter_module: str,
        backend_class: str,
        init_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.env_manager = env_manager
        self.env_name = env_name
        self.adapter_module = adapter_module
        self.backend_class = backend_class
        self.init_kwargs = init_kwargs or {}
        self._proc: subprocess.Popen[str] | None = None
        self.log_path: Path = env_manager.config.cache_dir / "logs" / f"worker_{env_name}.log"
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, progress_cb: Callable[[str], None] | None = None) -> None:
        if self.is_running:
            return
        with logged_step(self.env_manager.config.root_dir, f"{self.backend_class}: установка и загрузка"):
            self._start(progress_cb)

    def _start(self, progress_cb: Callable[[str], None] | None) -> None:
        self.env_manager.ensure_installed(self.env_name, progress_cb=progress_cb)
        sub_env = self.env_manager.build_subprocess_env(self.env_name)
        if progress_cb:
            progress_cb("Запуск изолированного процесса модели и загрузка весов...")
        # stderr пишем в файл, а не в PIPE: прогресс-бары загрузки весов переполнили бы
        # непрочитанный буфер канала (64 КБ), и процесс модели завис бы навсегда.
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("wb") as log_file:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "voice_studio.core.worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_file,
                text=True,
                bufsize=1,
                env=sub_env,
            )
        try:
            self._request(
                {
                    "action": "init",
                    "adapter_module": self.adapter_module,
                    "backend_class": self.backend_class,
                    "init_kwargs": self.init_kwargs,
                }
            )
        except Exception:
            self.stop()
            raise

    def call(self, method: str, **kwargs: Any) -> Any:
        if not self.is_running:
            raise RuntimeError("Рабочий процесс модели не запущен.")
        with logged_step(self.env_manager.config.root_dir, f"{self.backend_class}.{method}"):
            return self._request({"action": "call", "method": method, "kwargs": kwargs})

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin and proc.stdout:
                proc.stdin.write(json.dumps({"action": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=8)
        except Exception:
            pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        clear_cuda_memory()

    def _request(self, payload: dict[str, Any]) -> Any:
        with self._lock:
            proc = self._proc
            if proc is None or proc.stdin is None or proc.stdout is None:
                raise RuntimeError("Канал связи с процессом модели закрыт.")
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            raw = proc.stdout.readline()
            if not raw:
                stderr_tail = ""
                if self.log_path.exists():
                    stderr_tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(
                    f"Процесс модели неожиданно завершился. Подробности:\n{stderr_tail}"
                )
            resp = json.loads(raw)
            if not resp.get("ok"):
                err = resp.get("error", "Неизвестная ошибка модели")
                raise RuntimeError(err)
            return resp.get("result")


class ModelManager:
    """Координатор адаптеров: гарантирует, что в памяти находится только одна модель."""

    def __init__(
        self,
        config: StudioConfig,
        env_manager: IsolatedEnvManager | None = None,
    ) -> None:
        self.config = config
        self.env_manager = env_manager or IsolatedEnvManager(config)
        self._adapters: dict[str, ModelAdapterProtocol] = {}
        self._active_id: str | None = None
        self._lock = threading.RLock()

    def register(self, adapter: ModelAdapterProtocol) -> None:
        with self._lock:
            self._adapters[adapter.adapter_id] = adapter

    def list_registered(self) -> list[str]:
        return list(self._adapters.keys())

    @property
    def active_adapter_id(self) -> str | None:
        return self._active_id

    @property
    def active_adapter(self) -> ModelAdapterProtocol | None:
        if self._active_id is None:
            return None
        return self._adapters.get(self._active_id)

    def acquire(
        self,
        adapter_id: str,
        progress_cb: Callable[[str], None] | None = None,
    ) -> ModelAdapterProtocol:
        """Выгружает текущую модель (если она другая) и загружает запрошенный адаптер."""
        if self._lock.acquire(blocking=False):
            self._lock.release()
        elif progress_cb:
            progress_cb("Модель ещё загружается, озвучка начнётся сразу после этого...")
        with self._lock:
            if adapter_id not in self._adapters:
                raise KeyError(
                    f"Адаптер «{adapter_id}» не зарегистрирован. "
                    f"Доступны: {', '.join(self._adapters)}"
                )
            target = self._adapters[adapter_id]
            if self._active_id == adapter_id and target.is_loaded:
                return target

            # Строго одна модель в памяти: сначала выгружаем предыдущую
            if self._active_id is not None:
                prev = self._adapters.get(self._active_id)
                if prev is not None and prev.is_loaded:
                    if progress_cb:
                        progress_cb(f"Выгрузка «{prev.display_name}» из видеопамяти...")
                    prev.unload()
                self._active_id = None
                clear_cuda_memory()

            # Проверяем свободное место на локальном диске кэша перед ленивой загрузкой весов
            self.config.require_disk_space(
                target=self.config.cache_dir,
                required_gb=min(MODEL_DOWNLOAD_MIN_FREE_GB, max(1.5, target.estimated_vram_gb * 0.8)),
            )

            if progress_cb:
                progress_cb(f"Загрузка «{target.display_name}»...")
            target.load(progress_cb=progress_cb)
            self._active_id = adapter_id
            return target

    def unload_active(self) -> str | None:
        """Принудительно освобождает VRAM."""
        with self._lock:
            prev_id = self._active_id
            if prev_id is not None:
                adapter = self._adapters.get(prev_id)
                if adapter is not None and adapter.is_loaded:
                    adapter.unload()
                self._active_id = None
            clear_cuda_memory()
            return prev_id

    def status_summary(self) -> dict[str, Any]:
        gpu = probe_gpu()
        cache_disk = self.config.check_disk_space(self.config.cache_dir)
        drive_disk = self.config.check_disk_space(self.config.root_dir)
        active = self.active_adapter
        return {
            "active_adapter_id": self._active_id,
            "active_display_name": active.display_name if active else "Нет загруженной модели",
            "gpu": gpu,
            "cache_disk": cache_disk,
            "drive_disk": drive_disk,
        }
