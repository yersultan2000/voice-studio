"""Разбиение длинных текстов на естественные речевые фрагменты с управлением паузами."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from voice_studio.text.normalizer import ENGINE_STRESS_MAP, EngineStressMode
from voice_studio.text.pronunciation import format_stress_for_engine


@dataclass
class TextChunk:
    index: int
    engine_text: str
    inspector_text: str
    pause_after_ms: int
    emotion: str | None = None  # None: обычная подача без эмоциональной окраски


_MARKER_RE = re.compile(r"\[\[(PAUSE|EMO):(\w+)\]\]")
_MIN_UNIT_LETTERS = 14
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]
    # Пробуем резать по точке с запятой, тире, двоеточию или запятой
    clauses = re.split(r"(?<=[;:—,])\s+", sentence)
    pieces: list[str] = []
    current = ""
    for clause in clauses:
        if not current:
            current = clause
        elif len(current) + 1 + len(clause) <= max_chars:
            current = f"{current} {clause}"
        else:
            pieces.append(current)
            current = clause
    if current:
        pieces.append(current)

    # Если отдельная клауза всё ещё длиннее max_chars — режем по словам
    final: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            final.append(piece)
            continue
        words = piece.split()
        buf = ""
        for word in words:
            if not buf:
                buf = word
            elif len(buf) + 1 + len(word) <= max_chars:
                buf = f"{buf} {word}"
            else:
                final.append(buf)
                buf = word
        if buf:
            final.append(buf)
    return final


def _merge_tiny_sentences(sentences: list[str]) -> list[str]:
    """Приклеивает «Да.» и «Ого!» к соседней фразе: отдельно модели произносят их плохо."""
    units: list[str] = []
    prefix = ""
    for sentence in sentences:
        text = f"{prefix} {sentence}".strip()
        if sum(c.isalpha() for c in text) < _MIN_UNIT_LETTERS:
            prefix = text
        else:
            units.append(text)
            prefix = ""
    if prefix:
        if units:
            units[-1] = f"{units[-1]} {prefix}"
        else:
            units.append(prefix)
    return units


def split_text_to_chunks(
    normalized_canonical: str,
    *,
    engine: str = "qwen_custom",
    max_chars: int = 240,
    sentence_pause_ms: int = 280,
    paragraph_pause_ms: int = 580,
    emotion_fn: Callable[[list[str]], list[str]] | None = None,
) -> list[TextChunk]:
    """
    Разбивает подготовленный текст сколь угодно большой длины на фрагменты <= max_chars,
    учитывая абзацы, знаки препинания, теги пауз [[PAUSE:ms]] и эмоций [[EMO:имя]].
    Тег эмоции действует до следующего тега; без тега эмоцию каждой фразы даёт `emotion_fn`.
    """
    stress_mode = ENGINE_STRESS_MAP.get(engine, EngineStressMode.QWEN_DEFAULT)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+|\n+", normalized_canonical) if p.strip()]
    raw_segments: list[tuple[str, int, str | None]] = []
    tagged_emotion: str | None = None

    def set_last_pause(pause_ms: int) -> None:
        text, _, emotion = raw_segments[-1]
        raw_segments[-1] = (text, pause_ms, emotion)

    for p_idx, paragraph in enumerate(paragraphs):
        pause_is_explicit = False
        has_text = False
        # parts = [text0, вид1, значение1, text1, ...]
        parts = _MARKER_RE.split(paragraph)
        for i in range(0, len(parts), 3):
            if i:
                kind, value = parts[i - 2], parts[i - 1]
                if kind == "EMO":
                    tagged_emotion = None if value == "auto" else value
                elif raw_segments:
                    extend = pause_is_explicit or not has_text
                    set_last_pause(int(value) + (raw_segments[-1][1] if extend else 0))
                    pause_is_explicit = has_text

            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(parts[i].strip()) if s.strip()]
            if not sentences:
                continue
            units = _merge_tiny_sentences(sentences)
            if tagged_emotion is not None:
                emotions: list[str | None] = [tagged_emotion] * len(units)
            elif emotion_fn is not None:
                emotions = [None if e == "calm" else e for e in emotion_fn(units)]
            else:
                emotions = [None] * len(units)

            buf, buf_emotion = "", None
            for unit, emotion in zip(units, emotions):
                for sub in _split_long_sentence(unit, max_chars=max_chars):
                    if buf and emotion == buf_emotion and len(buf) + 1 + len(sub) <= max_chars:
                        buf = f"{buf} {sub}"
                        continue
                    if buf:
                        raw_segments.append((buf, sentence_pause_ms, buf_emotion))
                    buf, buf_emotion = sub, emotion
            raw_segments.append((buf, sentence_pause_ms, buf_emotion))
            has_text, pause_is_explicit = True, False

        if has_text and not pause_is_explicit and p_idx < len(paragraphs) - 1:
            set_last_pause(paragraph_pause_ms)

    chunks: list[TextChunk] = []
    for idx, (canon_seg, pause_ms, emotion) in enumerate(raw_segments):
        is_final = idx == len(raw_segments) - 1
        eng_txt = format_stress_for_engine(canon_seg, stress_mode.value)
        insp_txt = format_stress_for_engine(canon_seg, EngineStressMode.INSPECT_PLUS.value)
        chunks.append(
            TextChunk(
                index=idx,
                engine_text=eng_txt,
                inspector_text=insp_txt,
                pause_after_ms=0 if is_final else pause_ms,
                emotion=emotion,
            )
        )
    return chunks
