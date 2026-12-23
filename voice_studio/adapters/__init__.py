"""Адаптеры TTS-моделей: Qwen3-TTS (CustomVoice, VoiceDesign, Base) и Chatterbox Multilingual V3."""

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

__all__ = [
    "BaseTTSAdapter",
    "ChatterboxMultilingualV3Adapter",
    "Qwen3TTSBaseCloneAdapter",
    "Qwen3TTSCustomVoiceAdapter",
    "Qwen3TTSVoiceDesignAdapter",
    "SynthesisRequest",
    "SynthesisResult",
    "VoiceDesignCandidate",
]
