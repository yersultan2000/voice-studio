"""Адаптеры моделей: Qwen3-TTS, Chatterbox V3, faster-whisper и SpeechBrain ECAPA-TDNN."""

from voice_studio.adapters.base import (
    BaseTTSAdapter,
    SynthesisRequest,
    SynthesisResult,
    VoiceDesignCandidate,
)
from voice_studio.adapters.chatterbox_tts import ChatterboxMultilingualV3Adapter
from voice_studio.adapters.qwen_tts import (
    Qwen3TTSBaseCloneAdapter,
    Qwen3TTSCustomVoiceAdapter,
    Qwen3TTSVoiceDesignAdapter,
)
from voice_studio.adapters.speaker_sim import (
    SpeakerSimilarityAdapter,
    compute_acoustic_voice_embedding,
    cosine_similarity,
)
from voice_studio.adapters.whisper_asr import (
    FasterWhisperAdapter,
    TranscriptionResult,
    TranscriptSegment,
    TranscriptWord,
)

__all__ = [
    "BaseTTSAdapter",
    "ChatterboxMultilingualV3Adapter",
    "FasterWhisperAdapter",
    "Qwen3TTSBaseCloneAdapter",
    "Qwen3TTSCustomVoiceAdapter",
    "Qwen3TTSVoiceDesignAdapter",
    "SpeakerSimilarityAdapter",
    "SynthesisRequest",
    "SynthesisResult",
    "TranscriptSegment",
    "TranscriptWord",
    "TranscriptionResult",
    "VoiceDesignCandidate",
    "compute_acoustic_voice_embedding",
    "cosine_similarity",
]
