"""Хранение проектов диалогов и дублей реплик на Google Диске (переживает перезапуск и обрыв Colab)."""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voice_studio.config import StudioConfig
from voice_studio.quality.take_selector import TakeCandidate


def _atomic_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


@dataclass
class DialogueLineState:
    line_index: int
    speaker: str
    emotion: str
    raw_replica: str
    subtitle_text: str
    prepared_text: str = ""
    inspector_text: str = ""
    voice_id: str = ""
    engine_used: str = ""
    pause_after_ms: int = 360
    takes: list[TakeCandidate] = field(default_factory=list)
    selected_take_number: int = 1  # 1..len(takes)
    start_sec: float = 0.0
    end_sec: float = 0.0
    status: str = "pending"  # "pending" | "ready"

    @property
    def selected_take(self) -> TakeCandidate | None:
        if not self.takes:
            return None
        for t in self.takes:
            if t.take_index == self.selected_take_number and Path(t.wav_path).exists():
                return t
        for t in self.takes:
            if t.is_selected and Path(t.wav_path).exists():
                return t
        for t in self.takes:
            if Path(t.wav_path).exists():
                return t
        return None

    @property
    def is_ready(self) -> bool:
        return self.status == "ready" and self.selected_take is not None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["takes"] = [t.to_dict() for t in self.takes]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_dir: Path | None = None) -> "DialogueLineState":
        raw_takes = data.get("takes") or []
        takes: list[TakeCandidate] = []
        for rt in raw_takes:
            tc = TakeCandidate.from_dict(rt)
            if project_dir is not None and tc.wav_path and not Path(tc.wav_path).exists():
                cand = project_dir / "lines" / Path(tc.wav_path).name
                if cand.exists():
                    tc.wav_path = str(cand)
            takes.append(tc)
        copy_d = dict(data)
        copy_d["takes"] = takes
        return cls(**copy_d)


@dataclass
class DialogueProject:
    project_id: str
    title: str
    created_at: str
    updated_at: str
    script_text: str
    language: str = "auto"
    engine: str = "qwen_custom"
    quality_mode: str = "fast"  # "fast" (1 дубль) | "maximum" (4 дубля + Whisper + сходство)
    character_voices: dict[str, str] = field(default_factory=dict)
    pause_between_lines_ms: int = 360
    speed: float = 1.0
    stability: float = 0.65
    expressiveness: float = 0.50
    lines: list[DialogueLineState] = field(default_factory=list)
    master_wav_path: str = ""
    master_mp3_path: str = ""
    srt_path: str = ""
    zip_path: str = ""
    master_lufs: float = -14.0
    master_duration_sec: float = 0.0

    @property
    def completed_lines_count(self) -> int:
        return sum(1 for ln in self.lines if ln.is_ready)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["lines"] = [ln.to_dict() for ln in self.lines]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_dir: Path | None = None) -> "DialogueProject":
        raw_lines = data.get("lines") or []
        lines = [DialogueLineState.from_dict(item, project_dir=project_dir) for item in raw_lines]
        copy_d = dict(data)
        copy_d["lines"] = lines
        if project_dir is not None:
            for attr, sub in (
                ("master_wav_path", "exports"),
                ("master_mp3_path", "exports"),
                ("srt_path", "exports"),
                ("zip_path", "exports"),
            ):
                val = copy_d.get(attr, "")
                if val and not Path(val).exists():
                    cand = project_dir / sub / Path(val).name
                    if cand.exists():
                        copy_d[attr] = str(cand)
        return cls(**copy_d)


class ProjectStore:
    """Хранилище проектов озвучки и диалогов на Google Диске."""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self.projects_dir = self.config.projects_dir
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def project_dir(self, project_id: str) -> Path:
        return self.projects_dir / project_id

    def lines_dir(self, project_id: str) -> Path:
        d = self.project_dir(project_id) / "lines"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def exports_dir(self, project_id: str) -> Path:
        d = self.project_dir(project_id) / "exports"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def manifest_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def create_project(
        self,
        *,
        title: str,
        script_text: str,
        language: str = "auto",
        engine: str = "qwen_custom",
        quality_mode: str = "fast",
        character_voices: dict[str, str] | None = None,
        pause_between_lines_ms: int = 360,
        speed: float = 1.0,
        stability: float = 0.65,
        expressiveness: float = 0.50,
        lines: list[DialogueLineState] | None = None,
    ) -> DialogueProject:
        self.config.require_disk_space()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        pid = "proj_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        clean_title = title.strip() or f"Диалог {now[:16].replace('T', ' ')}"
        proj = DialogueProject(
            project_id=pid,
            title=clean_title,
            created_at=now,
            updated_at=now,
            script_text=script_text,
            language=language,
            engine=engine,
            quality_mode=quality_mode,
            character_voices=dict(character_voices or {}),
            pause_between_lines_ms=pause_between_lines_ms,
            speed=speed,
            stability=stability,
            expressiveness=expressiveness,
            lines=list(lines or []),
        )
        self.save(proj)
        return proj

    def save(self, project: DialogueProject) -> None:
        project.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _atomic_save(self.manifest_path(project.project_id), project.to_dict())

    def load(self, project_id: str) -> DialogueProject:
        manifest = self.manifest_path(project_id)
        if not manifest.exists():
            raise KeyError(f"Проект «{project_id}» не найден на диске.")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return DialogueProject.from_dict(data, project_dir=self.project_dir(project_id))

    def list_projects(self, limit: int = 50) -> list[DialogueProject]:
        loaded: list[DialogueProject] = []
        for manifest in self.projects_dir.glob("proj_*/project.json"):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                loaded.append(DialogueProject.from_dict(data, project_dir=manifest.parent))
            except Exception:
                continue
        loaded.sort(key=lambda p: p.updated_at, reverse=True)
        return loaded[:limit]

    def delete_project(self, project_id: str) -> bool:
        p_dir = self.project_dir(project_id)
        if not p_dir.exists():
            return False
        shutil.rmtree(p_dir)
        return True
