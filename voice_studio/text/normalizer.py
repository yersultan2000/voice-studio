"""Нормализация русского и английского текста и подготовка ударений под конкретную TTS-модель."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from voice_studio.text.pronunciation import (
    PronunciationDictionary,
    disambiguate_homographs,
    format_stress_for_engine,
    normalize_user_stress_markers,
    restore_yo,
)


class EngineStressMode(str, Enum):
    """Формат ударений, который реально понимает конкретный движок."""

    QWEN_DEFAULT = "none"       # Qwen3-TTS: понимает «ё» и фонетику, но U+0301/+ в базе нужно снимать
    QWEN_STRESS_LORA = "acute"  # Qwen3-TTS со сторонним стресс-адаптером: U+0301 после гласной
    CHATTERBOX_V3 = "acute"     # Chatterbox Multilingual V3: MTLTokenizer ждёт U+0301 после гласной
    INSPECT_PLUS = "plus"       # Режим наглядного предпросмотра «+а»


ENGINE_STRESS_MAP: dict[str, EngineStressMode] = {
    "qwen_custom": EngineStressMode.QWEN_DEFAULT,
    "qwen_base": EngineStressMode.QWEN_DEFAULT,
    "qwen_design": EngineStressMode.QWEN_DEFAULT,
    "qwen_stress_lora": EngineStressMode.QWEN_STRESS_LORA,
    "chatterbox_v3": EngineStressMode.CHATTERBOX_V3,
}

EMOTION_ALIASES: dict[str, str] = {
    "спокойный": "calm",
    "спокойно": "calm",
    "нейтральный": "calm",
    "calm": "calm",
    "neutral": "calm",
    "злой": "angry",
    "зло": "angry",
    "яростный": "angry",
    "гневный": "angry",
    "angry": "angry",
    "грустный": "sad",
    "грустно": "sad",
    "печальный": "sad",
    "sad": "sad",
    "радостный": "happy",
    "радостно": "happy",
    "весёлый": "happy",
    "веселый": "happy",
    "happy": "happy",
    "шёпот": "whisper",
    "шепот": "whisper",
    "шёпотом": "whisper",
    "шепотом": "whisper",
    "whisper": "whisper",
    "испуганный": "fear",
    "испуганно": "fear",
    "страх": "fear",
    "fear": "fear",
    "scared": "fear",
    "удивлённый": "surprise",
    "удивленный": "surprise",
    "удивлённо": "surprise",
    "удивленно": "surprise",
    "surprise": "surprise",
    "surprised": "surprise",
    "нежный": "tender",
    "нежно": "tender",
    "ласково": "tender",
    "tender": "tender",
    # Возвращает выбор эмоции по смыслу после ручного тега
    "авто": "auto",
    "auto": "auto",
}

EMOTION_TAGS_RU: dict[str, str] = {
    "calm": "спокойный",
    "angry": "злой",
    "sad": "грустный",
    "happy": "радостный",
    "fear": "испуганный",
    "surprise": "удивлённый",
    "tender": "нежный",
    "whisper": "шёпот",
    "auto": "авто",
}

CHATTERBOX_PARALINGUISTIC_TAGS = {"laugh", "chuckle", "sigh", "cough", "gasp"}


@dataclass
class PreparedText:
    raw_text: str
    normalized_canonical: str  # с каноническими U+0301 и маркерами [[PAUSE:ms]] и [[EMO:имя]]
    engine_text: str           # готовый текст под выбранный движок (без маркеров пауз)
    inspector_text: str        # наглядный вид с «+» перед ударными гласными и паузами
    language: str
    detected_emotion: str | None = None


# --- Русские числительные ---

_RU_UNITS_M = (
    "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
)
_RU_UNITS_F = (
    "ноль", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
)
_RU_TENS = (
    "", "", "двадцать", "тридцать", "сорок", "пятьдесят",
    "шестьдесят", "семьдесят", "восемьдесят", "девяносто",
)
_RU_HUNDREDS = (
    "", "сто", "двести", "триста", "четыреста", "пятьсот",
    "шестьсот", "семьсот", "восемьсот", "девятьсот",
)


def ru_plural(n: int, forms: tuple[str, str, str]) -> str:
    n_abs = abs(n) % 100
    if 11 <= n_abs <= 19:
        return forms[2]
    rem = n_abs % 10
    if rem == 1:
        return forms[0]
    if 2 <= rem <= 4:
        return forms[1]
    return forms[2]


def _ru_triplet(n: int, feminine: bool = False) -> list[str]:
    assert 0 <= n < 1000
    if n == 0:
        return []
    words: list[str] = []
    h = n // 100
    rem = n % 100
    if h:
        words.append(_RU_HUNDREDS[h])
    units = _RU_UNITS_F if feminine else _RU_UNITS_M
    if rem < 20:
        if rem > 0:
            words.append(units[rem])
    else:
        t = rem // 10
        u = rem % 10
        words.append(_RU_TENS[t])
        if u:
            words.append(units[u])
    return words


def ru_int_to_words(n: int, feminine: bool = False) -> str:
    """Переводит целое число в русские слова с согласованием рода."""
    if n == 0:
        return "ноль"
    parts: list[str] = []
    if n < 0:
        parts.append("минус")
        n = -n

    scales: tuple[tuple[int, bool, tuple[str, str, str]], ...] = (
        (10**12, False, ("триллион", "триллиона", "триллионов")),
        (10**9, False, ("миллиард", "миллиарда", "миллиардов")),
        (10**6, False, ("миллион", "миллиона", "миллионов")),
        (10**3, True, ("тысяча", "тысячи", "тысяч")),
    )
    rem = n
    for divisor, is_fem, forms in scales:
        chunk = rem // divisor
        rem %= divisor
        if chunk:
            if chunk >= 1000:
                parts.append(ru_int_to_words(chunk, feminine=is_fem))
            else:
                parts.extend(_ru_triplet(chunk, feminine=is_fem))
            parts.append(ru_plural(chunk, forms))

    if rem:
        parts.extend(_ru_triplet(rem, feminine=feminine))
    return " ".join(parts)


def ru_decimal_to_words(int_str: str, frac_str: str) -> str:
    negative = int_str.startswith("-")
    clean_int = int(int_str.lstrip("+-") or "0")
    prefix = "минус " if negative else ("плюс " if int_str.startswith("+") else "")

    whole_word = ru_int_to_words(clean_int, feminine=True)
    whole_unit = "целая" if (clean_int % 10 == 1 and clean_int % 100 != 11) else "целых"

    frac_clean = frac_str.rstrip("0") or "0"
    if len(frac_str) == 1 or len(frac_clean) == 1 and len(frac_str) == 1:
        denom_forms = ("десятая", "десятых", "десятых")
        frac_val = int(frac_str)
    elif len(frac_str) == 2:
        denom_forms = ("сотая", "сотых", "сотых")
        frac_val = int(frac_str)
    elif len(frac_str) == 3:
        denom_forms = ("тысячная", "тысячных", "тысячных")
        frac_val = int(frac_str)
    else:
        digits = " ".join(_RU_UNITS_M[int(d)] for d in frac_str)
        return f"{prefix}{ru_int_to_words(clean_int)} и {digits}"

    frac_word = ru_int_to_words(frac_val, feminine=True)
    denom = denom_forms[0] if (frac_val % 10 == 1 and frac_val % 100 != 11) else denom_forms[1]
    return f"{prefix}{whole_word} {whole_unit} {frac_word} {denom}"


# --- Русские порядковые даты и годы ---

_RU_DAY_NEUTER_NOM: dict[int, str] = {
    1: "первое", 2: "второе", 3: "третье", 4: "четвёртое", 5: "пятое",
    6: "шестое", 7: "седьмое", 8: "восьмое", 9: "девятое", 10: "десятое",
    11: "одиннадцатое", 12: "двенадцатое", 13: "тринадцатое", 14: "четырнадцатое",
    15: "пятнадцатое", 16: "шестнадцатое", 17: "семнадцатое", 18: "восемнадцатое",
    19: "девятнадцатое", 20: "двадцатое", 21: "двадцать первое", 22: "двадцать второе",
    23: "двадцать третье", 24: "двадцать четвёртое", 25: "двадцать пятое",
    26: "двадцать шестое", 27: "двадцать седьмое", 28: "двадцать восьмое",
    29: "двадцать девятое", 30: "тридцатое", 31: "тридцать первое",
}

_RU_MONTH_GEN: dict[int, str] = {
    1: "января", 2: "февраля", 3: "марта", 4: "апреля", 5: "мая", 6: "июня",
    7: "июля", 8: "августа", 9: "сентября", 10: "октября", 11: "ноября", 12: "декабря",
}

_RU_ORD_UNITS_M_NOM = (
    "", "первый", "второй", "третий", "четвёртый", "пятый",
    "шестой", "седьмой", "восьмой", "девятый", "десятый",
    "одиннадцатый", "двенадцатый", "тринадцатый", "четырнадцатый", "пятнадцатый",
    "шестнадцатый", "семнадцатый", "восемнадцатый", "девятнадцатый",
)
_RU_ORD_UNITS_M_GEN = (
    "", "первого", "второго", "третьего", "четвёртого", "пятого",
    "шестого", "седьмого", "восьмого", "девятого", "десятого",
    "одиннадцатого", "двенадцатого", "тринадцатого", "четырнадцатого", "пятнадцатого",
    "шестнадцатого", "семнадцатого", "восемнадцатого", "девятнадцатого",
)
_RU_ORD_UNITS_M_PREP = (
    "", "первом", "втором", "третьем", "четвёртом", "пятом",
    "шестом", "седьмом", "восьмом", "девятом", "десятом",
    "одиннадцатом", "двенадцатом", "тринадцатом", "четырнадцатом", "пятнадцатом",
    "шестнадцатом", "семнадцатом", "восемнадцатом", "девятнадцатом",
)
_RU_ORD_TENS_NOM = (
    "", "десятый", "двадцатый", "тридцатый", "сороковой", "пятидесятый",
    "шестидесятый", "семидесятый", "восьмидесятый", "девяностый",
)
_RU_ORD_TENS_GEN = (
    "", "десятого", "двадцатого", "тридцатого", "сорокового", "пятидесятого",
    "шестидесятого", "семидесятого", "восьмидесятого", "девяностого",
)
_RU_ORD_TENS_PREP = (
    "", "десятом", "двадцатом", "тридцатом", "сороковом", "пятидесятом",
    "шестидесятом", "семидесятом", "восьмидесятом", "девяностом",
)
_RU_ORD_HUNDREDS_STEM = (
    "", "сто", "двухсот", "трёхсот", "четырёхсот", "пятисот",
    "шестисот", "семисот", "восьмисот", "девятисот",
)


def ru_year_ordinal(year: int, case: str = "nom") -> str:
    """Склоняет номер года по-русски ('nom': шестой, 'gen': шестого, 'prep': шестом)."""
    if year == 2000:
        return {"nom": "двухтысячный", "gen": "двухтысячного", "prep": "двухтысячном"}[case]
    if year == 1000:
        return {"nom": "тысячный", "gen": "тысячного", "prep": "тысячном"}[case]

    parts: list[str] = []
    thousands = year // 1000
    rem = year % 1000

    if thousands and rem == 0:
        prefixes = {1: "тысячный", 2: "двухтысячный", 3: "трёхтысячный"}
        if thousands in prefixes:
            base = prefixes[thousands][:-2]
            suffix = {"nom": "ый", "gen": "ого", "prep": "ом"}[case]
            return base + suffix

    if thousands == 1:
        parts.append("тысяча")
    elif thousands == 2:
        parts.append("две тысячи")
    elif thousands > 2:
        parts.append(f"{ru_int_to_words(thousands, feminine=True)} {ru_plural(thousands, ('тысяча', 'тысячи', 'тысяч'))}")

    h = rem // 100
    last2 = rem % 100
    if h and last2 == 0:
        stem = _RU_ORD_HUNDREDS_STEM[h]
        suffix = {"nom": "ый", "gen": "ого", "prep": "ом"}[case]
        if h == 1:
            parts.append({"nom": "сотый", "gen": "сотого", "prep": "сотом"}[case])
        else:
            parts.append(stem + suffix)
        return " ".join(parts)

    if h:
        parts.append(_RU_HUNDREDS[h])

    u_map = {"nom": _RU_ORD_UNITS_M_NOM, "gen": _RU_ORD_UNITS_M_GEN, "prep": _RU_ORD_UNITS_M_PREP}[case]
    t_map = {"nom": _RU_ORD_TENS_NOM, "gen": _RU_ORD_TENS_GEN, "prep": _RU_ORD_TENS_PREP}[case]

    if 0 < last2 < 20:
        parts.append(u_map[last2])
    elif last2 >= 20:
        t = last2 // 10
        u = last2 % 10
        if u == 0:
            parts.append(t_map[t])
        else:
            parts.append(_RU_TENS[t])
            parts.append(u_map[u])

    return " ".join(parts)


# --- Английские числительные ---

_EN_UNITS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)


def en_int_to_words(n: int) -> str:
    if n == 0:
        return "zero"
    if n < 0:
        return "minus " + en_int_to_words(-n)
    parts: list[str] = []
    for divisor, label in ((10**9, "billion"), (10**6, "million"), (10**3, "thousand")):
        chunk = n // divisor
        n %= divisor
        if chunk:
            parts.append(f"{en_int_to_words(chunk)} {label}")
    if n >= 100:
        parts.append(f"{_EN_UNITS[n // 100]} hundred")
        n %= 100
    if n >= 20:
        t, u = divmod(n, 10)
        parts.append(f"{_EN_TENS[t]}-{_EN_UNITS[u]}" if u else _EN_TENS[t])
    elif n > 0:
        parts.append(_EN_UNITS[n])
    return " ".join(parts)


class TextNormalizer:
    """Полный конвейер подготовки русского и английского текста для озвучки."""

    def __init__(self, dictionary: PronunciationDictionary | None = None) -> None:
        self.dictionary = dictionary or PronunciationDictionary()

    @staticmethod
    def detect_language(text: str) -> str:
        cyr = sum(1 for c in text if "а" <= c.lower() <= "я" or c.lower() == "ё")
        lat = sum(1 for c in text if "a" <= c.lower() <= "z")
        return "ru" if cyr >= lat else "en"

    def prepare(
        self,
        text: str,
        *,
        language: str = "auto",
        engine: str = "qwen_custom",
        restore_yo_letters: bool = True,
        apply_dictionary: bool = True,
    ) -> PreparedText:
        raw = text.strip()
        lang = self.detect_language(raw) if language in ("auto", "") else language.lower()
        if lang.startswith("ru"):
            lang = "ru"
        elif lang.startswith("en"):
            lang = "en"

        working, detected_emotion = self._extract_tags_and_pauses(raw, engine=engine)

        if lang == "ru":
            working = self._normalize_russian(
                working,
                restore_yo_letters=restore_yo_letters,
                apply_dictionary=apply_dictionary,
            )
        else:
            working = self._normalize_english(working, apply_dictionary=apply_dictionary)

        stress_mode = ENGINE_STRESS_MAP.get(engine, EngineStressMode.QWEN_DEFAULT)
        # Для движка убираем служебные маркеры пауз (сами паузы вставляет chunker как тишину),
        # чтобы модель гарантированно не пыталась их произнести.
        without_pause_tokens = re.sub(r"\s*\[\[(?:PAUSE:\d+|EMO:\w+)\]\]\s*", " ", working).strip()
        without_pause_tokens = re.sub(r"\s{2,}", " ", without_pause_tokens)

        engine_text = format_stress_for_engine(without_pause_tokens, stress_mode.value)
        inspector_preview = format_stress_for_engine(working, EngineStressMode.INSPECT_PLUS.value)
        inspector_preview = re.sub(
            r"\[\[PAUSE:(\d+)\]\]",
            lambda m: f"[пауза {int(m.group(1))}мс]",
            inspector_preview,
        )
        inspector_preview = re.sub(
            r"\s*\[\[EMO:(\w+)\]\]\s*",
            lambda m: f" [{EMOTION_TAGS_RU[m.group(1)]}] ",
            inspector_preview,
        ).strip()

        return PreparedText(
            raw_text=raw,
            normalized_canonical=working,
            engine_text=engine_text,
            inspector_text=inspector_preview,
            language=lang,
            detected_emotion=detected_emotion,
        )

    def _extract_tags_and_pauses(self, text: str, *, engine: str) -> tuple[str, str | None]:
        detected_emotion: str | None = None

        # 1. Явные теги пауз: [пауза 0.8с], [пауза 500мс], [pause 1.2s], [пауза]
        def _pause_repl(match: re.Match[str]) -> str:
            val_str = match.group(1)
            unit = (match.group(2) or "s").lower()
            if not val_str:
                ms = 500
            else:
                val = float(val_str.replace(",", "."))
                if unit in ("мс", "ms"):
                    ms = int(round(val))
                else:
                    ms = int(round(val * 1000))
            ms = max(50, min(10000, ms))
            return f" [[PAUSE:{ms}]] "

        out = re.sub(
            r"\[\s*(?:пауза|pause)(?:\s+(\d+(?:[.,]\d+)?)\s*(мс|ms|с|сек|s|sec)?)?\s*\]",
            _pause_repl,
            text,
            flags=re.IGNORECASE,
        )

        # 2. Эмоциональные и паралингвистические теги в квадратных скобках: [злой], [шёпот], [laugh]
        def _bracket_repl(match: re.Match[str]) -> str:
            nonlocal detected_emotion
            full = match.group(0)
            inner = match.group(1).strip()
            if inner.startswith("PAUSE:"):
                return full
            key = inner.lower()
            if key in EMOTION_ALIASES:
                emotion = EMOTION_ALIASES[key]
                if detected_emotion is None and emotion != "auto":
                    detected_emotion = emotion
                # Тег не читается вслух: chunker переключает по нему подачу следующих фраз
                return f" [[EMO:{emotion}]] "
            if key in CHATTERBOX_PARALINGUISTIC_TAGS:
                if engine == "chatterbox_v3":
                    return f"[{key}]"
                return " "
            return full

        out = re.sub(r"\[([^\[\]]{1,32})\]", _bracket_repl, out)
        return out, detected_emotion

    def _normalize_russian(
        self,
        text: str,
        *,
        restore_yo_letters: bool,
        apply_dictionary: bool,
    ) -> str:
        out = text

        # 0. Склеиваем разряды в больших числах ("1 250 000" -> "1250000"), не склеивая даты и время
        out = re.sub(r"(?<=\d)[\s\u00A0](?=\d{3}\b)", "", out)

        # 1. Сначала сохраняем уже расставленные пользователем ударения
        out = normalize_user_stress_markers(out)

        # 2. Даты ДД.ММ.ГГГГ и ДД/ММ/ГГГГ
        def _ru_date_repl(m: re.Match[str]) -> str:
            day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if not (1 <= day <= 31 and 1 <= month <= 12 and 1000 <= year <= 2999):
                return m.group(0)
            day_w = _RU_DAY_NEUTER_NOM[day]
            month_w = _RU_MONTH_GEN[month]
            year_w = ru_year_ordinal(year, case="gen")
            return f"{day_w} {month_w} {year_w} года"

        out = re.sub(r"\b([0-3]?\d)[./]([01]?\d)[./]([12]\d{3})\b", _ru_date_repl, out)

        # 3. Конструкции с годом: "в 2026 году", "в 2026 г.", "2026 г.", "2026 год", "2026 года"
        out = re.sub(
            r"\b([вВ])\s+([12]\d{3})\s*(?:году|г\.)(?=\s|$|[.,!?;:])",
            lambda m: f"{m.group(1)} {ru_year_ordinal(int(m.group(2)), case='prep')} году",
            out,
        )
        out = re.sub(
            r"\b([12]\d{3})\s*года\b",
            lambda m: f"{ru_year_ordinal(int(m.group(1)), case='gen')} года",
            out,
        )
        out = re.sub(
            r"\b([12]\d{3})\s*(?:год|г\.)(?=\s|$|[.,!?;:])",
            lambda m: f"{ru_year_ordinal(int(m.group(1)), case='nom')} год",
            out,
        )

        # 4. Время ЧЧ:ММ
        def _ru_time_repl(m: re.Match[str]) -> str:
            hh, mm = int(m.group(1)), int(m.group(2))
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                return m.group(0)
            h_word = ru_int_to_words(hh, feminine=False)
            h_unit = ru_plural(hh, ("час", "часа", "часов"))
            if mm == 0:
                return f"{h_word} {h_unit} ровно"
            m_word = ru_int_to_words(mm, feminine=True)
            m_unit = ru_plural(mm, ("минута", "минуты", "минут"))
            return f"{h_word} {h_unit} {m_word} {m_unit}"

        out = re.sub(r"\b([0-2]?\d):([0-5]\d)\b", _ru_time_repl, out)

        # 5. Температура: +23°C, -5 °C, 20°С (латинская C и кириллическая С)
        def _ru_temp_repl(m: re.Match[str]) -> str:
            sign = m.group(1) or ""
            val = int(m.group(2))
            prefix = "плюс " if sign == "+" else ("минус " if sign == "-" else "")
            unit = ru_plural(val, ("градус", "градуса", "градусов"))
            return f"{prefix}{ru_int_to_words(val)} {unit} Цельсия"

        out = re.sub(r"([+-])?(\d+)\s*°\s*[CСcс]\b", _ru_temp_repl, out)

        # 6. Валюты: $100, 100$, €50, 1500 ₽, 1500 руб.
        out = re.sub(
            r"\$\s*(\d+)\b",
            lambda m: f"{ru_int_to_words(int(m.group(1)))} {ru_plural(int(m.group(1)), ('доллар', 'доллара', 'долларов'))}",
            out,
        )
        out = re.sub(
            r"\b(\d+)\s*\$",
            lambda m: f"{ru_int_to_words(int(m.group(1)))} {ru_plural(int(m.group(1)), ('доллар', 'доллара', 'долларов'))}",
            out,
        )
        out = re.sub(
            r"€\s*(\d+)\b|\b(\d+)\s*€",
            lambda m: f"{ru_int_to_words(int(m.group(1) or m.group(2)))} евро",
            out,
        )
        out = re.sub(
            r"\b(\d+)\s*(?:₽|руб\.?|рублей)(?=\s|$|[.,!?;:])",
            lambda m: f"{ru_int_to_words(int(m.group(1)))} {ru_plural(int(m.group(1)), ('рубль', 'рубля', 'рублей'))}",
            out,
            flags=re.IGNORECASE,
        )

        # 7. Сокращения величин с числами: 16 ГБ, 3,14 ГБ, 5 сек, 10 км, 25 кг, 3 млн, 2 тыс.
        unit_patterns: tuple[tuple[str, bool, tuple[str, str, str]], ...] = (
            (r"ГБ|Гб", False, ("гигабайт", "гигабайта", "гигабайт")),
            (r"МБ|Мб", False, ("мегабайт", "мегабайта", "мегабайт")),
            (r"кГц", False, ("килогерц", "килогерца", "килогерц")),
            (r"Гц", False, ("герц", "герца", "герц")),
            (r"км", False, ("километр", "километра", "километров")),
            (r"кг", False, ("килограмм", "килограмма", "килограммов")),
            (r"сек\.?", True, ("секунда", "секунды", "секунд")),
            (r"мин\.?", True, ("минута", "минуты", "минут")),
            (r"млрд\.?", False, ("миллиард", "миллиарда", "миллиардов")),
            (r"млн\.?", False, ("миллион", "миллиона", "миллионов")),
            (r"тыс\.?", True, ("тысяча", "тысячи", "тысяч")),
        )
        for abbr_pat, is_fem, forms in unit_patterns:
            # Десятичная дробь + единица измерения -> родительный падеж ед. числа (forms[1])
            out = re.sub(
                rf"(?<![.,\d])([+-]?\d+)[,.](\d+)\s*(?:{abbr_pat})(?=\s|$|[.,!?;:\)])",
                lambda m, f=forms: f"{ru_decimal_to_words(m.group(1), m.group(2))} {f[1]}",
                out,
            )
            out = re.sub(
                rf"(?<![.,\d])(\d+)\s*(?:{abbr_pat})(?=\s|$|[.,!?;:\)])",
                lambda m, fem=is_fem, f=forms: (
                    f"{ru_int_to_words(int(m.group(1)), feminine=fem)} "
                    f"{ru_plural(int(m.group(1)), f)}"
                ),
                out,
            )

        # 8. Проценты: 15%, 3,5%
        out = re.sub(
            r"([+-]?\d+)[,.](\d+)\s*%",
            lambda m: f"{ru_decimal_to_words(m.group(1), m.group(2))} процента",
            out,
        )
        out = re.sub(
            r"([+-]?\d+)\s*%",
            lambda m: (
                f"{'плюс ' if m.group(1).startswith('+') else ''}"
                f"{ru_int_to_words(int(m.group(1).lstrip('+')))} "
                f"{ru_plural(abs(int(m.group(1))), ('процент', 'процента', 'процентов'))}"
            ),
            out,
        )

        # 9. Диапазоны целых чисел: "5–30" / "5-30"
        out = re.sub(
            r"\b(\d+)\s*[–—-]\s*(\d+)\b",
            lambda m: f"{ru_int_to_words(int(m.group(1)))} — {ru_int_to_words(int(m.group(2)))}",
            out,
        )

        # 10. Десятичные дроби (3,14 или 3.14)
        out = re.sub(
            r"(?<![.\d])([+-]?\d+)[,.](\d+)(?![.\d])",
            lambda m: ru_decimal_to_words(m.group(1), m.group(2)),
            out,
        )

        # 11. Оставшиеся целые числа (сохраняя [[PAUSE:500]])
        def _int_repl(m: re.Match[str]) -> str:
            start = m.start()
            prefix_ctx = out[max(0, start - 8) : start]
            if "PAUSE:" in prefix_ctx:
                return m.group(0)
            token = m.group(0)
            plus = "плюс " if token.startswith("+") else ""
            val = int(token.lstrip("+"))
            return plus + ru_int_to_words(val)

        out = re.sub(r"(?<![A-Za-zА-Яа-яЁё\d])([+-]?\d+)\b", _int_repl, out)

        # 12. Частые русские сокращения
        abbr_replacements: tuple[tuple[str, str], ...] = (
            (r"\bи\s+т\.\s*д\.", "и так далее"),
            (r"\bи\s+т\.\s*п\.", "и тому подобное"),
            (r"\bт\.\s*е\.", "то есть"),
            (r"\bт\.\s*к\.", "так как"),
            (r"\bт\.\s*н\.", "так называемый"),
            (r"\bдо\s+н\.\s*э\.", "до нашей эры"),
            (r"\bн\.\s*э\.", "нашей эры"),
            (r"\bг\.\s+(?=[А-ЯЁ][а-яё]+)", "город "),
            (r"\bул\.\s+(?=[А-ЯЁ0-9])", "улица "),
            (r"\bпр-т\.?\s+(?=[А-ЯЁ0-9])", "проспект "),
            (r"\bобл\.(?=\s|$|,)", "область"),
            (r"\bим\.\s+(?=[А-ЯЁ])", "имени "),
            (r"\bстр\.\s*(?=[а-яё0-9])", "страница "),
            (r"\bрис\.\s*(?=[а-яё0-9])", "рисунок "),
            (r"\bи\s+др\.(?=\s|$|[.,;:])", "и другие"),
        )
        for pat, repl in abbr_replacements:
            out = re.sub(pat, repl, out, flags=re.IGNORECASE)

        # 13. Пользовательский словарь произношения и ударений
        if apply_dictionary:
            out = self.dictionary.apply(out)

        # 14. Восстановление буквы «ё» и контекстное разрешение омографов
        if restore_yo_letters:
            out = restore_yo(out)
        out = disambiguate_homographs(out)
        out = normalize_user_stress_markers(out)
        out = re.sub(r"[ \t]{2,}", " ", out).strip()
        return out

    def _normalize_english(self, text: str, *, apply_dictionary: bool) -> str:
        out = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)

        # Abbreviations
        en_abbr: tuple[tuple[str, str], ...] = (
            (r"\bDr\.", "Doctor"),
            (r"\bMr\.", "Mister"),
            (r"\bMrs\.", "Missus"),
            (r"\bMs\.", "Miss"),
            (r"\bvs\.", "versus"),
            (r"\betc\.", "et cetera"),
            (r"\be\.g\.", "for example"),
            (r"\bi\.e\.", "that is"),
        )
        for pat, repl in en_abbr:
            out = re.sub(pat, repl, out)

        # Currencies: $42.50, $100
        def _usd_repl(m: re.Match[str]) -> str:
            dollars = int(m.group(1))
            cents_s = m.group(2)
            d_word = "dollar" if dollars == 1 else "dollars"
            res = f"{en_int_to_words(dollars)} {d_word}"
            if cents_s is not None:
                cents = int(cents_s.ljust(2, "0")[:2])
                if cents:
                    c_word = "cent" if cents == 1 else "cents"
                    res += f" and {en_int_to_words(cents)} {c_word}"
            return res

        out = re.sub(r"\$(\d+)(?:\.(\d{1,2}))?\b", _usd_repl, out)

        # Percentages: 25%, 3.5%
        out = re.sub(
            r"\b(\d+)\.(\d+)\s*%",
            lambda m: (
                f"{en_int_to_words(int(m.group(1)))} point "
                + " ".join(_EN_UNITS[int(d)] for d in m.group(2))
                + " percent"
            ),
            out,
        )
        out = re.sub(
            r"\b(\d+)\s*%",
            lambda m: f"{en_int_to_words(int(m.group(1)))} percent",
            out,
        )

        # Ordinals: 1st, 2nd, 3rd, 4th..20th
        ord_map = {
            1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
            6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
            11: "eleventh", 12: "twelfth", 13: "thirteenth", 20: "twentieth",
            21: "twenty-first", 22: "twenty-second", 23: "twenty-third", 30: "thirtieth",
        }
        out = re.sub(
            r"\b(\d+)(?:st|nd|rd|th)\b",
            lambda m: ord_map.get(int(m.group(1)), en_int_to_words(int(m.group(1))) + "th"),
            out,
            flags=re.IGNORECASE,
        )

        # Decimals
        out = re.sub(
            r"(?<![.\d])(\d+)\.(\d+)(?![.\d])",
            lambda m: (
                f"{en_int_to_words(int(m.group(1)))} point "
                + " ".join(_EN_UNITS[int(d)] for d in m.group(2))
            ),
            out,
        )

        # Integers (skipping [[PAUSE:500]])
        def _en_int_repl(m: re.Match[str]) -> str:
            start = m.start()
            if "PAUSE:" in out[max(0, start - 8) : start]:
                return m.group(0)
            return en_int_to_words(int(m.group(0)))

        out = re.sub(r"(?<![A-Za-z\d])(-?\d+)\b", _en_int_repl, out)

        if apply_dictionary:
            out = self.dictionary.apply(out)
        out = re.sub(r"[ \t]{2,}", " ", out).strip()
        return out
