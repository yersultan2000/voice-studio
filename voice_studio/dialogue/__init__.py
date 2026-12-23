"""Многоголосые диалоги: парсер сценариев «Имя: [эмоция] реплика» и проекты на Google Диске."""

from voice_studio.dialogue.parser import ParsedDialogueLine, extract_characters, parse_dialogue_script
from voice_studio.dialogue.project import DialogueLineState, DialogueProject, ProjectStore

__all__ = [
    "DialogueLineState",
    "DialogueProject",
    "ParsedDialogueLine",
    "ProjectStore",
    "extract_characters",
    "parse_dialogue_script",
]
