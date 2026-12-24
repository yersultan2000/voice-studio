"""Парсер сценариев диалога в формате «Имя: [эмоция] реплика»."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voice_studio.text.normalizer import EMOTION_ALIASES
from voice_studio.text.pronunciation import ACUTE, RU_VOWELS


@dataclass
class ParsedDialogueLine:
    line_index: int
    speaker: str
    emotion: str  # один из SUPPORTED_EMOTION_SLOTS
    raw_replica: str
    subtitle_text: str  # Чистый текст реплики без [эмоций], [пауз] и служебных знаков ударений '+'
    pause_after_ms: int | None = None
    emotion_is_tagged: bool = False  # без тега эмоцию подбирает студия по смыслу реплики


# Пример строки: "Анна: [радостный] Привет! Как дела?" или "[шёпот] Виктор: Тише..."
_SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:\[([^\[\]]{1,24})\]\s*)?([A-Za-zА-Яа-яЁё0-9_][A-Za-zА-Яа-яЁё0-9_\-\. ]{0,34}?)\s*:\s*(.+?)\s*$"
)
_LEADING_EMOTION_RE = re.compile(r"^\s*\[([^\[\]]{1,24})\]\s*(.*)$", flags=re.DOTALL)
_INLINE_TAG_RE = re.compile(r"\[([^\[\]]{1,32})\]")
_PAUSE_TAG_RE = re.compile(
    r"\[\s*(?:пауза|pause)(?:\s+(\d+(?:[.,]\d+)?)\s*(мс|ms|с|сек|s|sec)?)?\s*\]",
    flags=re.IGNORECASE,
)


def _clean_subtitle_text(raw_replica: str) -> str:
    """Очищает реплику для отображения в субтитрах SRT (без [злой], [пауза ...] и знаков '+')."""
    txt = _PAUSE_TAG_RE.sub(" ", raw_replica)

    def _strip_known_tags(m: re.Match[str]) -> str:
        key = m.group(1).strip().lower()
        if key in EMOTION_ALIASES or key in {"laugh", "chuckle", "sigh", "cough", "gasp"}:
            return " "
        return m.group(0)

    txt = _INLINE_TAG_RE.sub(_strip_known_tags, txt)
    # Снимаем ручные знаки ударения '+а' и U+0301 из текста субтитров
    txt = re.sub(rf"\+([{RU_VOWELS}])", r"\1", txt)
    txt = txt.replace(ACUTE, "")
    txt = re.sub(r"\s{2,}", " ", txt).strip()
    return txt


def _extract_trailing_pause(replica: str) -> tuple[str, int | None]:
    """Если в самом конце реплики стоит [пауза X], переносит её в межрепликовую паузу."""
    m = re.search(
        r"\[\s*(?:пауза|pause)(?:\s+(\d+(?:[.,]\d+)?)\s*(мс|ms|с|сек|s|sec)?)?\s*\]\s*$",
        replica,
        flags=re.IGNORECASE,
    )
    if not m:
        return replica, None
    val_str = m.group(1)
    unit = (m.group(2) or "s").lower()
    if not val_str:
        ms = 500
    else:
        val = float(val_str.replace(",", "."))
        ms = int(round(val)) if unit in ("мс", "ms") else int(round(val * 1000))
    ms = max(50, min(10000, ms))
    trimmed = replica[: m.start()].strip()
    return trimmed, ms


def parse_dialogue_script(script_text: str) -> list[ParsedDialogueLine]:
    """
    Разбирает сценарий вида:
        Анна: [радостный] Привет!
        Виктор: [злой] Почему так долго?
    Поддерживает перенос длинной реплики на следующую строку (без «Имя:») и комментарии `# ...`.
    """
    if not script_text or not script_text.strip():
        raise ValueError(
            "Сценарий диалога пуст. Введите реплики в формате «Имя: [эмоция] реплика»."
        )

    raw_records: list[tuple[str, str | None, str]] = []
    for line_no, raw_line in enumerate(script_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue

        m = _SPEAKER_LINE_RE.match(stripped)
        # Защита от ложного срабатывания на время вроде "14:30 — встреча"
        is_time_prefix = bool(m and m.group(2).isdigit() and m.group(3)[:2].isdigit())
        if m and not is_time_prefix:
            pre_tag = m.group(1)
            speaker = re.sub(r"\s{2,}", " ", m.group(2).strip())
            body = m.group(3).strip()
            raw_records.append((speaker, pre_tag, body))
        else:
            if raw_records:
                prev_spk, prev_tag, prev_body = raw_records[-1]
                raw_records[-1] = (prev_spk, prev_tag, f"{prev_body} {stripped}")
            else:
                raise ValueError(
                    f"Строка {line_no}: ожидается формат «Имя: [эмоция] реплика», получено: «{stripped[:60]}»"
                )

    parsed: list[ParsedDialogueLine] = []
    for speaker, pre_tag, body in raw_records:
        tag: str | None = None
        if pre_tag and pre_tag.strip().lower() in EMOTION_ALIASES:
            tag = EMOTION_ALIASES[pre_tag.strip().lower()]

        lead_m = _LEADING_EMOTION_RE.match(body)
        if lead_m and lead_m.group(1).strip().lower() in EMOTION_ALIASES:
            tag = EMOTION_ALIASES[lead_m.group(1).strip().lower()]
            body = lead_m.group(2).strip()
        else:
            # Проверяем первый внутренний тег эмоции в реплике (например "Привет! [радостный] Как ты?")
            for tag_m in _INLINE_TAG_RE.finditer(body):
                t_key = tag_m.group(1).strip().lower()
                if t_key in EMOTION_ALIASES:
                    tag = EMOTION_ALIASES[t_key]
                    break

        is_tagged = tag is not None and tag != "auto"
        body_wo_trail, trail_pause = _extract_trailing_pause(body)
        sub_txt = _clean_subtitle_text(body_wo_trail)
        if not sub_txt:
            continue

        parsed.append(
            ParsedDialogueLine(
                line_index=len(parsed),
                speaker=speaker,
                emotion=tag if is_tagged and tag else "calm",
                raw_replica=body_wo_trail,
                subtitle_text=sub_txt,
                pause_after_ms=trail_pause,
                emotion_is_tagged=is_tagged,
            )
        )

    if not parsed:
        raise ValueError("В сценарии не найдено ни одной реплики с текстом.")
    return parsed


def extract_characters(script_or_lines: str | list[ParsedDialogueLine]) -> list[str]:
    """Возвращает список уникальных персонажей в порядке первого появления в сценарии."""
    lines = (
        parse_dialogue_script(script_or_lines)
        if isinstance(script_or_lines, str)
        else script_or_lines
    )
    seen: list[str] = []
    for ln in lines:
        if ln.speaker not in seen:
            seen.append(ln.speaker)
    return seen
