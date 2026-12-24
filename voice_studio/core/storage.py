"""Постоянное хранилище в Google Drive: история, чекпоинты после обрыва Colab и настройки."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voice_studio.config import StudioConfig


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


@dataclass
class HistoryEntry:
    entry_id: str
    created_at: str
    kind: str  # "tts", "voice_design", "voice_clone", "dialogue", etc.
    engine: str
    voice_id: str
    voice_name: str
    language: str
    raw_text: str
    prepared_text: str
    audio_path: str
    duration_sec: float
    sample_rate: int
    lufs: float
    params: dict[str, Any] = field(default_factory=dict)


class HistoryStore:
    """Журнал готовых генераций на Google Drive."""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self.index_path = self.config.history_dir / "index.json"

    def list_entries(self, limit: int = 100) -> list[HistoryEntry]:
        raw_items = _read_json(self.index_path, [])
        entries: list[HistoryEntry] = []
        for item in raw_items[:limit]:
            try:
                entries.append(HistoryEntry(**item))
            except TypeError:
                continue
        return entries

    def add_entry(
        self,
        *,
        kind: str,
        engine: str,
        voice_id: str,
        voice_name: str,
        language: str,
        raw_text: str,
        prepared_text: str,
        source_audio_path: Path,
        duration_sec: float,
        sample_rate: int,
        lufs: float,
        params: dict[str, Any] | None = None,
    ) -> HistoryEntry:
        self.config.require_disk_space()
        entry_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        audio_dir = self.config.history_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        ext = source_audio_path.suffix or ".wav"
        stored_audio = audio_dir / f"{entry_id}{ext}"
        if source_audio_path.resolve() != stored_audio.resolve():
            shutil.copy2(source_audio_path, stored_audio)

        entry = HistoryEntry(
            entry_id=entry_id,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            kind=kind,
            engine=engine,
            voice_id=voice_id,
            voice_name=voice_name,
            language=language,
            raw_text=raw_text,
            prepared_text=prepared_text,
            audio_path=str(stored_audio),
            duration_sec=round(duration_sec, 2),
            sample_rate=sample_rate,
            lufs=round(lufs, 2),
            params=params or {},
        )
        raw_items = _read_json(self.index_path, [])
        raw_items.insert(0, asdict(entry))
        _atomic_write_json(self.index_path, raw_items[:500])
        return entry

    def delete_entry(self, entry_id: str) -> bool:
        raw_items = _read_json(self.index_path, [])
        kept: list[dict[str, Any]] = []
        removed = False
        for item in raw_items:
            if item.get("entry_id") == entry_id:
                removed = True
                audio_file = Path(item.get("audio_path", ""))
                if audio_file.exists():
                    audio_file.unlink(missing_ok=True)
            else:
                kept.append(item)
        if removed:
            _atomic_write_json(self.index_path, kept)
        return removed


@dataclass
class SynthesisCheckpoint:
    job_id: str
    created_at: float
    updated_at: float
    engine: str
    voice_id: str
    language: str
    raw_text: str
    chunks: list[dict[str, Any]]
    completed_chunks: dict[str, str]  # str(index) -> path to wav file
    params: dict[str, Any]
    status: str = "in_progress"  # "in_progress" | "completed"

    @property
    def total_count(self) -> int:
        return len(self.chunks)

    @property
    def completed_count(self) -> int:
        count = 0
        for idx in range(len(self.chunks)):
            wav_path = self.completed_chunks.get(str(idx))
            if wav_path and Path(wav_path).exists():
                count += 1
        return count


class CheckpointStore:
    """Чекпоинты реплик/фрагментов для продолжения после обрыва Google Colab."""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self.base_dir = self.config.checkpoints_dir

    @staticmethod
    def compute_job_id(
        *,
        engine: str,
        voice_id: str,
        language: str,
        prepared_chunks: list[str],
        params_fingerprint: dict[str, Any],
    ) -> str:
        payload = json.dumps(
            {
                "engine": engine,
                "voice_id": voice_id,
                "language": language,
                "chunks": prepared_chunks,
                "params": params_fingerprint,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return "job_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def job_dir(self, job_id: str) -> Path:
        return self.base_dir / job_id

    def manifest_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "manifest.json"

    def get_checkpoint(self, job_id: str) -> SynthesisCheckpoint | None:
        manifest = self.manifest_path(job_id)
        if not manifest.exists():
            return None
        data = _read_json(manifest, None)
        if not isinstance(data, dict):
            return None
        try:
            return SynthesisCheckpoint(**data)
        except TypeError:
            return None

    def load_or_create(
        self,
        *,
        job_id: str,
        engine: str,
        voice_id: str,
        language: str,
        raw_text: str,
        chunks: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> SynthesisCheckpoint:
        manifest = self.manifest_path(job_id)
        if manifest.exists():
            data = _read_json(manifest, None)
            if isinstance(data, dict) and len(data.get("chunks", [])) == len(chunks):
                valid_completed: dict[str, str] = {}
                for k, wav_str in data.get("completed_chunks", {}).items():
                    if wav_str and Path(wav_str).exists():
                        valid_completed[str(k)] = wav_str
                data["completed_chunks"] = valid_completed
                return SynthesisCheckpoint(**data)

        now = time.time()
        ckpt = SynthesisCheckpoint(
            job_id=job_id,
            created_at=now,
            updated_at=now,
            engine=engine,
            voice_id=voice_id,
            language=language,
            raw_text=raw_text,
            chunks=chunks,
            completed_chunks={},
            params=params,
            status="in_progress",
        )
        self.save(ckpt)
        return ckpt

    def save(self, ckpt: SynthesisCheckpoint) -> None:
        ckpt.updated_at = time.time()
        _atomic_write_json(self.manifest_path(ckpt.job_id), asdict(ckpt))

    def mark_chunk_done(self, ckpt: SynthesisCheckpoint, index: int, wav_path: Path) -> None:
        ckpt.completed_chunks[str(index)] = str(wav_path)
        if ckpt.completed_count >= ckpt.total_count:
            ckpt.status = "completed"
        self.save(ckpt)

    def find_latest_incomplete(self) -> SynthesisCheckpoint | None:
        if not self.base_dir.exists():
            return None
        candidates: list[SynthesisCheckpoint] = []
        for manifest in self.base_dir.glob("job_*/manifest.json"):
            data = _read_json(manifest, None)
            if not isinstance(data, dict):
                continue
            try:
                ckpt = SynthesisCheckpoint(**data)
            except TypeError:
                continue
            if ckpt.status != "completed" and ckpt.completed_count < ckpt.total_count:
                candidates.append(ckpt)
        if not candidates:
            return None
        candidates.sort(key=lambda c: c.updated_at, reverse=True)
        return candidates[0]


class PreferencesStore:
    """Хранение пользовательских настроек по умолчанию на Google Drive."""

    DEFAULT_PREFERENCES: dict[str, Any] = {
        "default_engine": "chatterbox_v3",
        "default_language": "ru",
        "default_speed": 1.0,
        "default_pause_ms": 280,
        "default_stability": 0.65,
        "default_expressiveness": 0.5,
        "target_lufs": -14.0,
    }

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self.path = self.config.preferences_path

    def load(self) -> dict[str, Any]:
        stored = _read_json(self.path, {})
        merged = dict(self.DEFAULT_PREFERENCES)
        if isinstance(stored, dict):
            merged.update(stored)
        return merged

    def update(self, **kwargs: Any) -> dict[str, Any]:
        current = self.load()
        current.update(kwargs)
        _atomic_write_json(self.path, current)
        return current
