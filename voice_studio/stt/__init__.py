"""Распознавание речи с пословными таймкодами, разделением по говорящим (диаризацией) и экспортом SRT."""

from voice_studio.stt.diarizer import (
    DiarizedSegment,
    DiarizedTranscript,
    DiarizedWord,
    cluster_speaker_embeddings,
    diarize_transcription,
)

__all__ = [
    "DiarizedSegment",
    "DiarizedTranscript",
    "DiarizedWord",
    "cluster_speaker_embeddings",
    "diarize_transcription",
]
