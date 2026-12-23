"""Подготовка текста: числа, даты, сокращения, буква ё, ударения и разбиение длинных текстов."""

from voice_studio.text.chunker import TextChunk, split_text_to_chunks
from voice_studio.text.normalizer import EngineStressMode, PreparedText, TextNormalizer
from voice_studio.text.pronunciation import PronunciationDictionary

__all__ = [
    "EngineStressMode",
    "PreparedText",
    "PronunciationDictionary",
    "TextChunk",
    "TextNormalizer",
    "split_text_to_chunks",
]
