"""Конфигурация путей, Google Drive и контроля свободного места."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


# Минута озвучки весит около 3 МБ, поэтому на бесплатном Диске (15 ГБ) хватает небольшого запаса.
# Дубляж считает место отдельно по размеру видео, веса моделей — по MODEL_DOWNLOAD_MIN_FREE_GB.
DEFAULT_MIN_FREE_GB = 0.2
MODEL_DOWNLOAD_MIN_FREE_GB = 4.0
DRIVE_MOUNT_POINT = Path("/content/drive")


@dataclass
class DiskStatus:
    path: Path
    total_gb: float
    used_gb: float
    free_gb: float
    is_low: bool
    warning: str = ""


@dataclass
class StudioConfig:
    """Настройки хранилища и среды исполнения студии «Дубль»."""

    root_dir: Path
    cache_dir: Path
    envs_dir: Path
    is_colab: bool = False
    drive_mounted: bool = False
    min_free_gb: float = DEFAULT_MIN_FREE_GB
    target_lufs: float = -14.0
    true_peak_dbtp: float = -1.0
    default_sample_rate: int = 24000
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def voices_dir(self) -> Path:
        return self.root_dir / "voices"

    @property
    def history_dir(self) -> Path:
        return self.root_dir / "history"

    @property
    def projects_dir(self) -> Path:
        return self.root_dir / "projects"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root_dir / "checkpoints"

    @property
    def exports_dir(self) -> Path:
        return self.root_dir / "exports"

    @property
    def comparisons_dir(self) -> Path:
        return self.root_dir / "comparisons"

    @property
    def dictionaries_dir(self) -> Path:
        return self.root_dir / "dictionaries"

    @property
    def pronunciation_dict_path(self) -> Path:
        return self.dictionaries_dir / "pronunciation_ru.json"

    @property
    def preferences_path(self) -> Path:
        return self.root_dir / "preferences.json"

    def ensure_directories(self) -> None:
        for directory in (
            self.root_dir,
            self.voices_dir,
            self.history_dir,
            self.projects_dir,
            self.checkpoints_dir,
            self.exports_dir,
            self.comparisons_dir,
            self.dictionaries_dir,
            self.cache_dir,
            self.envs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def check_disk_space(
        self,
        target: Path | None = None,
        required_gb: float | None = None,
    ) -> DiskStatus:
        check_path = target or self.root_dir
        check_path.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(check_path)
        gb = 1024**3
        total_gb = round(usage.total / gb, 2)
        used_gb = round(usage.used / gb, 2)
        free_gb = round(usage.free / gb, 2)
        threshold = required_gb if required_gb is not None else self.min_free_gb
        is_low = free_gb < threshold
        warning = ""
        if is_low:
            warning = (
                f"Мало свободного места в {check_path}: осталось {free_gb:.2f} ГБ "
                f"(нужно не менее {threshold:.2f} ГБ). Удалите ненужное из папок exports и projects "
                "или освободите место на Google Диске и очистите его корзину."
            )
        return DiskStatus(
            path=check_path,
            total_gb=total_gb,
            used_gb=used_gb,
            free_gb=free_gb,
            is_low=is_low,
            warning=warning,
        )

    def require_disk_space(
        self,
        target: Path | None = None,
        required_gb: float | None = None,
    ) -> DiskStatus:
        status = self.check_disk_space(target=target, required_gb=required_gb)
        if status.is_low:
            raise OSError(status.warning)
        return status


def detect_colab() -> bool:
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"))


def mount_drive_if_colab(mount_point: Path | None = None) -> tuple[bool, Path | None]:
    """Подключает Google Drive в Colab, если он ещё не подключён."""
    mount_point = mount_point or DRIVE_MOUNT_POINT
    my_drive = mount_point / "MyDrive"
    if my_drive.exists():
        return True, my_drive

    if not detect_colab():
        return False, None

    try:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount(str(mount_point), force_remount=False)
        if my_drive.exists():
            return True, my_drive
    except Exception:
        return False, None
    return False, None


def resolve_studio_config(
    custom_root: str | Path | None = None,
    auto_mount_drive: bool = True,
) -> StudioConfig:
    """
    Создаёт конфигурацию студии с автосохранением в Google Drive при запуске в Colab.
    `auto_mount_drive=False` только не запрашивает доступ заново: уже подключённый Диск используется всегда.
    """
    env_root = os.environ.get("VOICE_STUDIO_HOME")
    is_colab = detect_colab()
    drive_mounted = False

    if custom_root is not None:
        root_dir = Path(custom_root).expanduser().resolve()
        drive_mounted = "/drive/" in str(root_dir)
    elif env_root:
        root_dir = Path(env_root).expanduser().resolve()
        drive_mounted = "/drive/" in str(root_dir)
    else:
        my_drive: Path | None = None
        if auto_mount_drive:
            drive_mounted, my_drive = mount_drive_if_colab()
        elif (DRIVE_MOUNT_POINT / "MyDrive").exists():
            drive_mounted, my_drive = True, DRIVE_MOUNT_POINT / "MyDrive"
        if drive_mounted and my_drive is not None:
            root_dir = my_drive / "VoiceStudio_Dubl"
        elif is_colab:
            root_dir = Path("/content/voice_studio_data")
        else:
            root_dir = Path.home() / ".voice_studio_dubl"

    cache_dir = Path(
        os.environ.get(
            "VOICE_STUDIO_CACHE",
            "/content/voice_studio_cache" if is_colab else "/tmp/voice_studio_cache",
        )
    )
    envs_dir = Path(
        os.environ.get(
            "VOICE_STUDIO_ENVS",
            "/content/voice_studio_envs" if is_colab else "/tmp/voice_studio_envs",
        )
    )

    # Храним тяжёлые веса Hugging Face на локальном SSD виртуальной машины Colab
    # (чтобы не забивать 15 ГБ квоты Google Drive), а голоса/проекты/историю — на Google Drive.
    hf_cache = cache_dir / "huggingface"
    os.environ.setdefault("HF_HOME", str(hf_cache))

    cfg = StudioConfig(
        root_dir=root_dir,
        cache_dir=cache_dir,
        envs_dir=envs_dir,
        is_colab=is_colab,
        drive_mounted=drive_mounted,
    )
    cfg.ensure_directories()
    return cfg
