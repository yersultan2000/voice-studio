"""Экспорт субтитров SRT и ZIP-архивов (мастер WAV/MP3 + отдельные реплики + дубли + SRT + манифест)."""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from voice_studio.dialogue.project import DialogueProject


@dataclass
class SubtitleCue:
    index: int
    start_sec: float
    end_sec: float
    text: str
    speaker: str | None = None


def format_srt_timestamp(seconds: float) -> str:
    """Форматирует время в стандарт SubRip: HH:MM:SS,mmm."""
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt_content(cues: list[SubtitleCue], *, include_speaker: bool = True) -> str:
    """Собирает валидный UTF-8 текст файла `.srt` из списка реплик с таймкодами."""
    blocks: list[str] = []
    out_idx = 1
    for cue in cues:
        clean_txt = cue.text.strip()
        if not clean_txt:
            continue
        start_s = max(0.0, float(cue.start_sec))
        end_s = max(start_s + 0.08, float(cue.end_sec))
        line_body = (
            f"{cue.speaker}: {clean_txt}"
            if (include_speaker and cue.speaker)
            else clean_txt
        )
        blocks.append(
            f"{out_idx}\n"
            f"{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}\n"
            f"{line_body}"
        )
        out_idx += 1
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def write_srt_file(
    cues: list[SubtitleCue],
    output_path: str | Path,
    *,
    include_speaker: bool = True,
) -> Path:
    dst = Path(output_path).with_suffix(".srt")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(build_srt_content(cues, include_speaker=include_speaker), encoding="utf-8")
    return dst


def _safe_filename_part(name: str) -> str:
    cleaned = re.sub(r"[^\wА-Яа-яЁё\-]+", "_", name.strip())
    return cleaned.strip("_")[:32] or "speaker"


def export_project_bundle(
    project: "DialogueProject",
    zip_output_path: str | Path,
    *,
    include_all_takes: bool = True,
) -> Path:
    """
    Упаковывает полный монтажный пакет проекта в ZIP:
    - master.wav (и master.mp3, если создан)
    - subtitles.srt
    - lines/001_<Имя>.wav (выбранный дубль каждой реплики отдельно для NLE-монтажа)
    - takes/line_001_take_1.wav ... (все 4 дубля режима «Максимум» для архива)
    - manifest.json
    """
    dst = Path(zip_output_path).with_suffix(".zip")
    dst.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(dst, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if project.master_wav_path and Path(project.master_wav_path).exists():
            zf.write(project.master_wav_path, arcname="master.wav")
        if project.master_mp3_path and Path(project.master_mp3_path).exists():
            zf.write(project.master_mp3_path, arcname="master.mp3")
        if project.srt_path and Path(project.srt_path).exists():
            zf.write(project.srt_path, arcname="subtitles.srt")

        for ln in project.lines:
            sel = ln.selected_take
            spk_slug = _safe_filename_part(ln.speaker)
            if sel is not None and Path(sel.wav_path).exists():
                zf.write(
                    sel.wav_path,
                    arcname=f"lines/{ln.line_index + 1:03d}_{spk_slug}.wav",
                )
            if include_all_takes and len(ln.takes) > 1:
                for tk in ln.takes:
                    if Path(tk.wav_path).exists():
                        zf.write(
                            tk.wav_path,
                            arcname=f"takes/line_{ln.line_index + 1:03d}_{spk_slug}_take_{tk.take_index}.wav",
                        )

        manifest_bytes = json.dumps(project.to_dict(), ensure_ascii=False, indent=2).encode("utf-8")
        zf.writestr("manifest.json", manifest_bytes)

    return dst
