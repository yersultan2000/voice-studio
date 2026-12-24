"""Модель проекта дубляжа видео на Google Drive и мобильный редактор переведённых реплик с таймкодами."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voice_studio.config import StudioConfig
from voice_studio.quality.take_selector import TakeCandidate
from voice_studio.text.normalizer import EMOTION_ALIASES
from voice_studio.voices.library import EMOTION_LABELS_RU

_TIMECODE_LINE_RE = re.compile(
    r"^\s*\[\s*(\d{1,2}:\d{2}(?:[.,]\d{1,3})?|\d+(?:[.,]\d+)?)\s*-\s*"
    r"(\d{1,2}:\d{2}(?:[.,]\d{1,3})?|\d+(?:[.,]\d+)?)\s*\]\s*"
    r"([^:\n]{1,48}?)\s*:\s*(.+?)\s*$"
)
_PLAIN_SPEAKER_LINE_RE = re.compile(r"^\s*([^:\n]{1,48}?)\s*:\s*(.+?)\s*$")
_LEADING_EMOTION_RE = re.compile(r"^\s*\[([^\[\]]{2,24})\]\s*(.*)$")


def _parse_time_token(tok: str) -> float:
    clean = tok.strip().replace(",", ".")
    if ":" in clean:
        parts = clean.split(":")
        if len(parts) == 2:
            return max(0.0, int(parts[0]) * 60.0 + float(parts[1]))
        if len(parts) == 3:
            return max(0.0, int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2]))
    return max(0.0, float(clean))


def _fmt_time_token(sec: float) -> str:
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def _extract_emotion_tag(text: str, default_emotion: str = "calm") -> tuple[str, str]:
    m = _LEADING_EMOTION_RE.match(text.strip())
    if not m:
        return default_emotion, text.strip()
    raw_tag = m.group(1).strip().lower()
    mapped = EMOTION_ALIASES.get(raw_tag)
    if mapped:
        mapped = default_emotion if mapped == "auto" else mapped
        rest = m.group(2).strip()
        return mapped, (rest if rest else text.strip())
    return default_emotion, text.strip()


@dataclass
class DubbingSegment:
    segment_index: int
    start_sec: float
    end_sec: float
    speaker: str
    original_text: str
    translated_text: str
    emotion: str = "calm"
    voice_id: str = ""
    engine_used: str = "qwen_custom"
    takes: list[TakeCandidate] = field(default_factory=list)
    selected_take_number: int = 1
    fitted_wav_path: str = ""
    placed_start_sec: float = 0.0
    placed_end_sec: float = 0.0
    fitted_duration_sec: float = 0.0
    speed_ratio: float = 1.0
    status: str = "pending"

    @property
    def slot_duration_sec(self) -> float:
        return round(max(0.25, float(self.end_sec) - float(self.start_sec)), 3)

    @property
    def is_ready(self) -> bool:
        return (
            self.status == "ready"
            and bool(self.fitted_wav_path)
            and Path(self.fitted_wav_path).exists()
        )

    @property
    def selected_take(self) -> TakeCandidate | None:
        for tk in self.takes:
            if tk.take_index == self.selected_take_number:
                return tk
        return self.takes[0] if self.takes else None


@dataclass
class DubbingProject:
    project_id: str
    title: str
    source_video_path: str
    video_duration_sec: float
    source_lang: str = "auto"
    target_lang: str = "ru"
    tts_engine: str = "qwen_custom"
    quality_mode: str = "fast"
    isolator_engine: str = "mel_band_roformer"
    separate_background: bool = True
    background_gain_db: float = -2.0
    ducking_db: float = -6.5
    vocals_wav_path: str = ""
    background_wav_path: str = ""
    speaker_voices: dict[str, str] = field(default_factory=dict)
    segments: list[DubbingSegment] = field(default_factory=list)
    dubbed_video_mp4_path: str = ""
    dubbed_audio_wav_path: str = ""
    dubbed_audio_mp3_path: str = ""
    dubbed_srt_path: str = ""
    original_srt_path: str = ""
    zip_bundle_path: str = ""
    created_at: str = ""
    updated_at: str = ""

    @property
    def completed_segments_count(self) -> int:
        return sum(1 for s in self.segments if s.is_ready)

    def to_editable_script(self) -> str:
        """
        Компактный одноколоночный формат редактирования перевода с телефона:
        `[00:01.20 - 00:03.80] Спикер 1: [спокойный] Переведённая фраза`
        """
        lines: list[str] = []
        for seg in self.segments:
            emo_ru = EMOTION_LABELS_RU.get(seg.emotion, "Спокойный").lower()
            ts = f"[{_fmt_time_token(seg.start_sec)} - {_fmt_time_token(seg.end_sec)}]"
            lines.append(f"{ts} {seg.speaker}: [{emo_ru}] {seg.translated_text.strip()}")
        return "\n".join(lines)

    def to_original_reference_text(self) -> str:
        """Справочный текст распознанного оригинала с длительностью каждого слота."""
        lines: list[str] = []
        for seg in self.segments:
            ts = f"[{_fmt_time_token(seg.start_sec)} - {_fmt_time_token(seg.end_sec)} | {seg.slot_duration_sec:.1f}с]"
            lines.append(f"#{seg.segment_index + 1} {ts} {seg.speaker}: {seg.original_text.strip()}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DubbingProject":
        raw_segs = data.get("segments", [])
        segs: list[DubbingSegment] = []
        for item in raw_segs:
            raw_takes = item.get("takes", [])
            takes = [TakeCandidate(**t) for t in raw_takes]
            seg_copy = {k: v for k, v in item.items() if k != "takes"}
            segs.append(DubbingSegment(**seg_copy, takes=takes))
        proj_copy = {k: v for k, v in data.items() if k != "segments"}
        return cls(**proj_copy, segments=segs)


def apply_editable_script_to_project(project: DubbingProject, edited_script: str) -> int:
    """
    Применяет ручные правки перевода из текстового редактора к сегментам проекта.
    Если пользователь изменил перевод, эмоцию, спикера или таймкоды строки,
    сбрасывает `status="pending"` ТОЛЬКО у изменённых сегментов (готовые соседние реплики сохраняются).
    Возвращает количество изменённых сегментов.
    """
    non_empty = [ln.strip() for ln in edited_script.splitlines() if ln.strip()]
    if not non_empty:
        raise ValueError("Поле перевода пустое. Оставьте хотя бы одну реплику для дубляжа.")

    changed_count = 0
    # Если число строк совпадает с числом сегментов — сопоставляем 1-к-1 по порядку
    if len(non_empty) == len(project.segments):
        for seg, line in zip(project.segments, non_empty):
            new_start = seg.start_sec
            new_end = seg.end_sec
            new_spk = seg.speaker
            body = line

            m_tc = _TIMECODE_LINE_RE.match(line)
            if m_tc:
                new_start = round(_parse_time_token(m_tc.group(1)), 3)
                new_end = round(max(new_start + 0.25, _parse_time_token(m_tc.group(2))), 3)
                new_spk = m_tc.group(3).strip()
                body = m_tc.group(4).strip()
            else:
                m_pl = _PLAIN_SPEAKER_LINE_RE.match(line)
                if m_pl:
                    new_spk = m_pl.group(1).strip()
                    body = m_pl.group(2).strip()

            new_emo, new_tr = _extract_emotion_tag(body, default_emotion=seg.emotion)
            if not new_tr:
                raise ValueError(f"Пустой текст перевода в реплике №{seg.segment_index + 1}.")

            if (
                new_tr != seg.translated_text
                or new_emo != seg.emotion
                or new_spk != seg.speaker
                or abs(new_start - seg.start_sec) > 0.01
                or abs(new_end - seg.end_sec) > 0.01
            ):
                seg.start_sec = new_start
                seg.end_sec = new_end
                seg.speaker = new_spk
                seg.emotion = new_emo
                seg.translated_text = new_tr
                seg.status = "pending"
                changed_count += 1
        return changed_count

    # Если пользователь добавил или объединил строки с явными таймкодами `[MM:SS.xx - MM:SS.xx] Имя: текст`
    rebuilt: list[DubbingSegment] = []
    for idx, line in enumerate(non_empty):
        m_tc = _TIMECODE_LINE_RE.match(line)
        if not m_tc:
            raise ValueError(
                f"Строка №{idx + 1} не содержит таймкода `[ММ:СС.сс - ММ:СС.сс] Спикер: текст`. "
                "При добавлении или удалении строк сохраняйте формат таймкода в начале строки."
            )
        st = round(_parse_time_token(m_tc.group(1)), 3)
        en = round(max(st + 0.25, _parse_time_token(m_tc.group(2))), 3)
        spk = m_tc.group(3).strip()
        emo, tr = _extract_emotion_tag(m_tc.group(4).strip(), default_emotion="calm")
        orig_txt = project.segments[idx].original_text if idx < len(project.segments) else ""
        vid = project.speaker_voices.get(spk, "")
        rebuilt.append(
            DubbingSegment(
                segment_index=idx,
                start_sec=st,
                end_sec=en,
                speaker=spk,
                original_text=orig_txt,
                translated_text=tr,
                emotion=emo,
                voice_id=vid,
                engine_used=project.tts_engine,
                status="pending",
            )
        )
    project.segments = rebuilt
    return len(rebuilt)


class DubbingProjectStore:
    """Хранилище проектов дубляжа видео на Google Drive (переживает обрыв и перезапуск Colab)."""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self.base_dir = self.config.projects_dir / "dubbing"
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def project_dir(self, project_id: str) -> Path:
        d = self.base_dir / project_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def segments_dir(self, project_id: str) -> Path:
        d = self.project_dir(project_id) / "segments"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def manifest_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "dub_project.json"

    def new_project_id(self) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return f"dub_{ts}_{uuid.uuid4().hex[:6]}"

    def save(self, project: DubbingProject) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not project.created_at:
            project.created_at = now
        project.updated_at = now
        path = self.manifest_path(project.project_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(project.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def load(self, project_id: str) -> DubbingProject:
        path = self.manifest_path(project_id)
        if not path.exists():
            raise KeyError(f"Проект дубляжа «{project_id}» не найден на диске.")
        data = json.loads(path.read_text(encoding="utf-8"))
        return DubbingProject.from_dict(data)

    def list_projects(self, limit: int = 30) -> list[DubbingProject]:
        found: list[DubbingProject] = []
        for mf in self.base_dir.glob("dub_*/dub_project.json"):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                found.append(DubbingProject.from_dict(data))
            except Exception:
                continue
        found.sort(key=lambda p: p.updated_at or p.created_at, reverse=True)
        return found[:limit]
