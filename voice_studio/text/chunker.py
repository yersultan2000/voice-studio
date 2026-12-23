"""Разбиение длинных текстов на естественные речевые фрагменты с управлением паузами."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voice_studio.text.normalizer import ENGINE_STRESS_MAP, EngineStressMode
from voice_studio.text.pronunciation import format_stress_for_engine


@dataclass
class TextChunk:
    index: int
    engine_text: str
    inspector_text: str
    pause_after_ms: int


_PAUSE_TOKEN_RE = re.compile(r"\[\[PAUSE:(\d+)\]\]")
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


def split_text_to_chunks(
    normalized_canonical: str,
    *,
    engine: str = "qwen_custom",
    max_chars: int = 240,
    sentence_pause_ms: int = 280,
    paragraph_pause_ms: int = 580,
) -> list[TextChunk]:
    """
    Разбивает подготовленный текст сколь угодно большой длины на фрагменты <= max_chars,
    учитывая абзацы, знаки препинания и явные теги пауз [[PAUSE:ms]].
    """
    stress_mode = ENGINE_STRESS_MAP.get(engine, EngineStressMode.QWEN_DEFAULT)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+|\n+", normalized_canonical) if p.strip()]
    raw_segments: list[tuple[str, int]] = []

    for p_idx, paragraph in enumerate(paragraphs):
        is_last_para = p_idx == len(paragraphs) - 1
        # Разрезаем абзац по явным маркерам [[PAUSE:ms]]
        parts = _PAUSE_TOKEN_RE.split(paragraph)
        # parts = [text0, ms0, text1, ms1, ..., textN]
        for i in range(0, len(parts), 2):
            seg_text = parts[i].strip()
            explicit_pause = int(parts[i + 1]) if (i + 1) < len(parts) else None
            if not seg_text:
                if explicit_pause is not None and raw_segments:
                    prev_txt, prev_ms = raw_segments[-1]
                    raw_segments[-1] = (prev_txt, prev_ms + explicit_pause)
                continue

            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(seg_text) if s.strip()]
            grouped: list[str] = []
            buf = ""
            for sent in sentences:
                for sub in _split_long_sentence(sent, max_chars=max_chars):
                    if not buf:
                        buf = sub
                    elif len(buf) + 1 + len(sub) <= max_chars:
                        buf = f"{buf} {sub}"
                    else:
                        grouped.append(buf)
                        buf = sub
            if buf:
                grouped.append(buf)

            for g_idx, g_text in enumerate(grouped):
                is_last_in_part = g_idx == len(grouped) - 1
                if is_last_in_part and explicit_pause is not None:
                    pause = explicit_pause
                elif is_last_in_part and (i >= len(parts) - 2) and not is_last_para:
                    pause = paragraph_pause_ms
                else:
                    pause = sentence_pause_ms
                raw_segments.append((g_text, pause))

    chunks: list[TextChunk] = []
    for idx, (canon_seg, pause_ms) in enumerate(raw_segments):
        is_final = idx == len(raw_segments) - 1
        eng_txt = format_stress_for_engine(canon_seg, stress_mode.value)
        insp_txt = format_stress_for_engine(canon_seg, EngineStressMode.INSPECT_PLUS.value)
        chunks.append(
            TextChunk(
                index=idx,
                engine_text=eng_txt,
                inspector_text=insp_txt,
                pause_after_ms=0 if is_final else pause_ms,
            )
        )
    return chunks
