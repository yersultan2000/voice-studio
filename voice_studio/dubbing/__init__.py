"""Пакет полного конвейера дубляжа видео (Этап 4)."""

from voice_studio.dubbing.project import (
    DubbingProject,
    DubbingProjectStore,
    DubbingSegment,
    apply_editable_script_to_project,
)
from voice_studio.dubbing.time_align import (
    TimeFitResult,
    build_dubbed_voice_timeline,
    fit_speech_to_timeslot,
    mix_voice_with_background,
)

__all__ = [
    "DubbingProject",
    "DubbingProjectStore",
    "DubbingSegment",
    "TimeFitResult",
    "apply_editable_script_to_project",
    "build_dubbed_voice_timeline",
    "fit_speech_to_timeslot",
    "mix_voice_with_background",
]
