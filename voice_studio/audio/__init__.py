"""Обработка аудио: мастеринг -14 LUFS, удаление щелчков и тишины, WSOLA-скорость и очистка шума."""

from voice_studio.audio.denoise import CloneSampleReport, prepare_clone_reference
from voice_studio.audio.postprocess import (
    AudioStats,
    assemble_chunks,
    change_speed_pitch_preserving,
    export_audio,
    master_voice_audio,
    measure_integrated_lufs,
    remove_clicks_and_pops,
    trim_excess_silence,
)

__all__ = [
    "AudioStats",
    "CloneSampleReport",
    "assemble_chunks",
    "change_speed_pitch_preserving",
    "export_audio",
    "master_voice_audio",
    "measure_integrated_lufs",
    "prepare_clone_reference",
    "remove_clicks_and_pops",
    "trim_excess_silence",
]
