"""Редактируемый словарь произношения, восстановление буквы «ё» и управление ударениями."""

from __future__ import annotations

import json
import re
from pathlib import Path

ACUTE = "\u0301"
RU_VOWELS_LOWER = "аеёиоуыэюя"
RU_VOWELS_UPPER = "АЕЁИОУЫЭЮЯ"
RU_VOWELS = RU_VOWELS_LOWER + RU_VOWELS_UPPER

# Базовый словарь произношения по умолчанию, который пользователь может свободно править в UI.
# Формат ударения в словаре: знак «+» перед ударной гласной (удобно вводить с телефона),
# акут U+0301 после гласной («а́») или одна заглавная гласная внутри строчного слова («зАмок»).
DEFAULT_USER_DICTIONARY: dict[str, str] = {
    "ИИ": "и+и",
    "США": "Сэ Шэ +А",
    "РФ": "Эр +Эф",
    "СССР": "Эс Эс Эс +Эр",
    "МВД": "Эм Вэ Д+э",
    "ФСБ": "Эф Эс Б+э",
    "ЖКХ": "Жэ Ка Х+а",
    "НДС": "Эн Дэ +Эс",
    "ВВП": "Вэ Вэ П+э",
    "TTS": "ти-ти-+эс",
    "STT": "эс-ти-т+и",
    "GPU": "джи-пи-й+у",
    "CPU": "си-пи-й+у",
    "VRAM": "ви-р+ам",
    "LUFS": "л+уфс",
    "SRT": "эс-эр-т+э",
    "YouTube": "Ют+уб",
    "Telegram": "Телегр+ам",
    "Google": "Г+угл",
    "Colab": "Кол+аб",
    "договор": "догов+ор",
    "договоры": "догов+оры",
    "звонит": "звон+ит",
    "звонят": "звон+ят",
    "позвонит": "позвон+ит",
    "каталог": "катал+ог",
    "квартал": "кварт+ал",
    "кварталы": "кварт+алы",
    "торты": "т+орты",
    "банты": "б+анты",
    "шарфы": "ш+арфы",
    "средства": "ср+едства",
    "красивее": "крас+ивее",
    "обеспечение": "обесп+ечение",
    "ходатайство": "ход+атайство",
    "жалюзи": "жалюз+и",
    "маркетинг": "м+аркетинг",
    "феномен": "фен+омен",
    "эксперт": "эксп+ерт",
    "кремень": "крем+ень",
    "щавель": "щав+ель",
    "цемент": "цем+ент",
    "баловать": "балов+ать",
    "включишь": "включ+ишь",
    "включит": "включ+ит",
    "вручит": "вруч+ит",
}

# Безопасный словарь однозначного восстановления буквы «ё» (без омографов вроде все/всё, узнаем/узнаём).
UNAMBIGUOUS_YO_MAP: dict[str, str] = {
    "еще": "ещё",
    "елка": "ёлка",
    "елки": "ёлки",
    "елку": "ёлку",
    "елкой": "ёлкой",
    "ежик": "ёжик",
    "емкость": "ёмкость",
    "емкий": "ёмкий",
    "объем": "объём",
    "объемы": "объёмы",
    "объема": "объёма",
    "съемка": "съёмка",
    "съемки": "съёмки",
    "съемку": "съёмку",
    "подъем": "подъём",
    "прием": "приём",
    "приема": "приёма",
    "проем": "проём",
    "разъем": "разъём",
    "счет": "счёт",
    "расчет": "расчёт",
    "отчет": "отчёт",
    "учет": "учёт",
    "зачет": "зачёт",
    "почет": "почёт",
    "ребенок": "ребёнок",
    "ребенка": "ребёнка",
    "ребенку": "ребёнку",
    "актер": "актёр",
    "актеры": "актёры",
    "режиссер": "режиссёр",
    "звукорежиссер": "звукорежиссёр",
    "монтажер": "монтажёр",
    "дирижер": "дирижёр",
    "стажер": "стажёр",
    "шофер": "шофёр",
    "партнер": "партнёр",
    "партнеры": "партнёры",
    "тренажер": "тренажёр",
    "самолет": "самолёт",
    "вертолет": "вертолёт",
    "полет": "полёт",
    "пилот": "пилот",
    "вперед": "вперёд",
    "тяжелый": "тяжёлый",
    "тяжелая": "тяжёлая",
    "тяжелое": "тяжёлое",
    "зеленый": "зелёный",
    "черный": "чёрный",
    "черная": "чёрная",
    "черное": "чёрное",
    "желтый": "жёлтый",
    "теплый": "тёплый",
    "теплая": "тёплая",
    "теплое": "тёплое",
    "темный": "тёмный",
    "темная": "тёмная",
    "темное": "тёмное",
    "легкий": "лёгкий",
    "легкая": "лёгкая",
    "легкое": "лёгкое",
    "четкий": "чёткий",
    "четкая": "чёткая",
    "четкое": "чёткое",
    "четко": "чётко",
    "жесткий": "жёсткий",
    "жестко": "жёстко",
    "дешевый": "дешёвый",
    "веселый": "весёлый",
    "серьезный": "серьёзный",
    "серьезная": "серьёзная",
    "серьезно": "серьёзно",
    "надежный": "надёжный",
    "надежная": "надёжная",
    "надежно": "надёжно",
    "учеба": "учёба",
    "ученый": "учёный",
    "ученые": "учёные",
    "свекла": "свёкла",
    "звездный": "звёздный",
    "звезды": "звёзды",
    "слезы": "слёзы",
    "колеса": "колёса",
    "озера": "озёра",
    "сестры": "сёстры",
    "медом": "мёдом",
    "мед": "мёд",
    "лед": "лёд",
    "льдом": "льдом",
    "пес": "пёс",
    "орел": "орёл",
    "ковер": "ковёр",
    "костер": "костёр",
    "шатер": "шатёр",
    "актерский": "актёрский",
    "ее": "её",
    "мое": "моё",
    "твое": "твоё",
    "свое": "своё",
    "вдвоем": "вдвоём",
    "втроем": "втроём",
    "причем": "причём",
    "нипочем": "нипочём",
    "идет": "идёт",
    "ведет": "ведёт",
    "ждет": "ждёт",
    "несет": "несёт",
    "берет": "берёт",
    "дает": "даёт",
    "поет": "поёт",
    "живет": "живёт",
    "зовет": "зовёт",
    "растет": "растёт",
    "начнет": "начнёт",
    "поймет": "поймёт",
    "придет": "придёт",
    "уйдет": "уйдёт",
    "найдет": "найдёт",
    "вернется": "вернётся",
    "начнется": "начнётся",
    "придется": "придётся",
    "удается": "удаётся",
    "остается": "остаётся",
    "произойдет": "произойдёт",
    "подойдет": "подойдёт",
}

# Контекстные подсказки для снятия омографии в частых парах (если ударение не проставлено автором).
HOMOGRAPH_RULES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "замок": (
        ("зам+ок", ("ключ", "двер", "скважин", "висяч", "взлом", "запер", "отпер", "закры", "откры", "код")),
        ("з+амок", ("рыцар", "башн", "королев", "ров", "средневеков", "дворец", "принцесс", "стен", "дракон")),
    ),
    "замка": (
        ("замк+а", ("ключ", "двер", "скважин", "взлом")),
        ("з+амка", ("рыцар", "башн", "королев", "ров", "средневеков", "ворота", "стен")),
    ),
    "мука": (
        ("мук+а", ("печь", "хлеб", "тест", "пшенич", "пирог", "блин", "стакан", "грамм", "рецепт")),
        ("м+ука", ("боль", "страдан", "тяжк", "адск", "терп", "испытан")),
    ),
    "белки": (
        ("б+елки", ("лес", "орех", "дерев", "хвост", "рыж", "пушист", "ветк")),
        ("белк+и", ("жир", "углевод", "яйц", "мышц", "аминокислот", "питан", "диет")),
    ),
    "стрелки": (
        ("стр+елки", ("час", "циферблат", "компас", "врем", "минут", "секунд", "поворот")),
        ("стрелк+и", ("лук", "ружь", "винтовк", "снайпер", "огонь", "отряд")),
    ),
    "атлас": (
        ("+атлас", ("карт", "географ", "мир", "дорог", "стран", "глобус")),
        ("атл+ас", ("ткань", "шёлк", "шелк", "плать", "лент", "костюм")),
    ),
}

_CYRILLIC_WORD_RE = re.compile(r"[А-Яа-яЁё\+\u0301]+")


def match_case(source: str, replacement: str) -> str:
    """Переносит регистр исходного слова на замену (сохраняя метки ударений)."""
    letters_only = [ch for ch in source if ch.isalpha()]
    if not letters_only:
        return replacement
    if all(ch.isupper() for ch in letters_only) and len(letters_only) > 1:
        # Если сама замена содержит внутренний разбор аббревиатуры ("Сэ Шэ +А"), не портим её
        if " " in replacement or "-" in replacement:
            return replacement
        return replacement.upper()
    if letters_only[0].isupper():
        # Делаем заглавной первую букву замены (даже если перед ней стоит «+»)
        chars = list(replacement)
        for i, ch in enumerate(chars):
            if ch.isalpha():
                chars[i] = ch.upper()
                break
        return "".join(chars)
    return replacement


def normalize_user_stress_markers(text: str) -> str:
    """
    Приводит все пользовательские способы записи ударения к единому канону (гласная + U+0301):
    1) '+а' -> 'а\\u0301' (формат RUAccent / телефонной клавиатуры)
    2) 'зАмок' -> 'за\\u0301мок' (одна заглавная гласная внутри строчного слова из >=2 букв)
    3) 'а\\u0301' -> сохраняется без дублирования
    """
    # 1. Конвертируем '+гласная' в 'гласная + U+0301' (не трогая '2 + 2' или '+23°C')
    text = re.sub(
        rf"\+([{RU_VOWELS}])",
        lambda m: m.group(1) + ACUTE,
        text,
    )

    # 2. Конвертируем одиночную заглавную гласную внутри кириллического слова ('зАмок', 'замОк')
    def _camel_stress(match: re.Match[str]) -> str:
        word = match.group(0)
        if ACUTE in word or len(word) < 2:
            return word
        alpha = [c for c in word if c.isalpha()]
        if len(alpha) < 2:
            return word
        upper_indices = [i for i, c in enumerate(word) if c.isupper()]
        # Если заглавная буква ровно одна, она НЕ первая буква слова (чтобы не трогать 'Анна', 'Ольга')
        # и она является гласной, а остальные буквы строчные — это ручное ударение ('зАмок', 'договОр').
        if (
            len(upper_indices) == 1
            and upper_indices[0] > 0
            and word[upper_indices[0]] in RU_VOWELS_UPPER
            and any(c.islower() for c in alpha)
        ):
            idx = upper_indices[0]
            lowered = word[idx].lower()
            return word[:idx] + lowered + ACUTE + word[idx + 1 :]
        return word

    text = re.sub(r"\b[А-Яа-яЁё]{2,}\b", _camel_stress, text)
    # Убираем случайное задвоение U+0301
    text = re.sub(f"{ACUTE}+", ACUTE, text)
    return text


def format_stress_for_engine(text: str, mode: str) -> str:
    """
    Форматирует канонические ударения (U+0301) под конкретную модель:
    - 'acute': оставляет U+0301 после ударной гласной (родной формат Chatterbox Multilingual V3).
    - 'plus': ставит '+' перед ударной гласной (формат инспектора / RUAccent / Silero).
    - 'none': снимает U+0301 и '+', сохраняя букву 'ё' и фонетические замены словаря
              (основной режим для базовых чекпоинтов Qwen3-TTS, чтобы избежать роботизации).
    """
    canonical = normalize_user_stress_markers(text)
    if mode == "acute":
        return canonical
    if mode == "plus":
        return re.sub(rf"([{RU_VOWELS}]){ACUTE}", r"+\1", canonical)
    if mode == "none":
        return canonical.replace(ACUTE, "")
    raise ValueError(f"Неизвестный режим форматирования ударений: {mode}")


def restore_yo(text: str) -> str:
    """Восстанавливает букву «ё» в однозначных русских словах с сохранением регистра."""

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        if ACUTE in word or "+" in word or "ё" in word.lower():
            return word
        replacement = UNAMBIGUOUS_YO_MAP.get(word.lower())
        if replacement is None:
            return word
        return match_case(word, replacement)

    return _CYRILLIC_WORD_RE.sub(_replace, text)


def disambiguate_homographs(text: str) -> str:
    """Проставляет ударение в частых омографах по контексту предложения."""
    lower_ctx = text.lower()

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        if ACUTE in word or "+" in word:
            return word
        rules = HOMOGRAPH_RULES.get(word.lower())
        if not rules:
            return word
        for stressed_form, clues in rules:
            if any(clue in lower_ctx for clue in clues):
                return normalize_user_stress_markers(match_case(word, stressed_form))
        return word

    return _CYRILLIC_WORD_RE.sub(_replace, text)


class PronunciationDictionary:
    """Пользовательский словарь произношения и ударений с сохранением в Google Drive."""

    def __init__(self, path: Path | None = None, entries: dict[str, str] | None = None) -> None:
        self.path = path
        if entries is not None:
            self._entries: dict[str, str] = dict(entries)
        elif path is not None and path.exists():
            self._entries = self._load_from_disk(path)
        else:
            self._entries = dict(DEFAULT_USER_DICTIONARY)
            if path is not None:
                self.save()

    @staticmethod
    def _load_from_disk(path: Path) -> dict[str, str]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip()}
        except (OSError, json.JSONDecodeError):
            pass
        return dict(DEFAULT_USER_DICTIONARY)

    @property
    def entries(self) -> dict[str, str]:
        return dict(self._entries)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def set_entry(self, source: str, target: str) -> None:
        key = source.strip()
        val = target.strip()
        if not key or not val:
            raise ValueError("Слово и его произношение не могут быть пустыми.")
        self._entries[key] = val
        self.save()

    def remove_entry(self, source: str) -> bool:
        key = source.strip()
        existed = key in self._entries
        if not existed:
            # Пробуем без учёта регистра
            for k in list(self._entries.keys()):
                if k.lower() == key.lower():
                    del self._entries[k]
                    existed = True
                    break
        else:
            del self._entries[key]
        if existed:
            self.save()
        return existed

    def reset_defaults(self) -> None:
        self._entries = dict(DEFAULT_USER_DICTIONARY)
        self.save()

    def to_editable_text(self) -> str:
        """Экспорт в компактный построчный текст «слово = произношение» для удобной правки с телефона."""
        lines = [f"{k} = {v}" for k, v in self._entries.items()]
        return "\n".join(lines)

    def update_from_editable_text(self, raw_text: str) -> int:
        """Парсит построчный список «слово = произношение» (или «слово -> произношение») и сохраняет на диск."""
        parsed: dict[str, str] = {}
        for idx, raw_line in enumerate(raw_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            sep = "=" if "=" in line else ("->" if "->" in line else None)
            if sep is None:
                raise ValueError(
                    f"Строка {idx}: ожидается формат «слово = произношение», получено: «{line}»"
                )
            left, right = line.split(sep, 1)
            key = left.strip()
            val = right.strip()
            if not key or not val:
                raise ValueError(f"Строка {idx}: пустое слово или произношение.")
            parsed[key] = val
        self._entries = parsed
        self.save()
        return len(self._entries)

    def apply(self, text: str) -> str:
        """Применяет замены словаря (сначала более длинные словосочетания, затем отдельные слова)."""
        if not self._entries or not text:
            return text

        # Сортируем по длине ключа по убыванию, чтобы фразы применялись раньше отдельных слов
        ordered = sorted(self._entries.items(), key=lambda kv: len(kv[0]), reverse=True)
        result = text
        for key, target in ordered:
            # Если ключ полностью в верхнем регистре (аббревиатура вроде США, ИИ, TTS) — ищем с учётом регистра
            is_acronym = key.isupper() and len(key) >= 2
            escaped = re.escape(key)
            pattern = rf"(?<![А-Яа-яЁёA-Za-z0-9]){escaped}(?![А-Яа-яЁёA-Za-z0-9])"
            flags = 0 if is_acronym else re.IGNORECASE

            def _repl(match: re.Match[str], repl_val: str = target, acr: bool = is_acronym) -> str:
                matched = match.group(0)
                # Если в слове в тексте автор УЖЕ сам поставил ударение — уважаем авторское ударение
                if ACUTE in matched or "+" in matched:
                    return matched
                out = repl_val if acr else match_case(matched, repl_val)
                return normalize_user_stress_markers(out)

            result = re.sub(pattern, _repl, result, flags=flags)
        return result
