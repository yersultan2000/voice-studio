"""Контроль качества речи: режим «Максимум» (4 дубля + Whisper + сходство голоса)."""

from voice_studio.quality.take_selector import (
    TakeCandidate,
    WordCheckReport,
    canonicalize_words_for_comparison,
    evaluate_transcript_accuracy,
    select_best_take,
)

__all__ = [
    "TakeCandidate",
    "WordCheckReport",
    "canonicalize_words_for_comparison",
    "evaluate_transcript_accuracy",
    "select_best_take",
]
