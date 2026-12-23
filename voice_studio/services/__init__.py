"""Прикладные сервисы студии «Дубль»."""

from voice_studio.services.dialogue_service import DialogueService, assemble_timed_lines
from voice_studio.services.tts_service import StudioTTSService, TTSJobOutput

__all__ = ["DialogueService", "StudioTTSService", "TTSJobOutput", "assemble_timed_lines"]
