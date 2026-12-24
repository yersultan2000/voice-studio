"""Подбор голоса: под содержание текста и под имя персонажа."""

from __future__ import annotations

import re

FEMALE = "f"
MALE = "m"

_STYLE_RULES: tuple[tuple[str, str], ...] = (
    (
        "trailer",
        r"монстр|чудовищ|демон|битв|войн|апокалипсис|кошмар|ужас|кров[ьи]|смерт|\bscp\b|легенд|проклят|зомби"
        r"|monster|demon|battle|apocalypse|nightmare|horror|curse|zombie",
    ),
    (
        "story",
        r"жил[иа]?-был|в некотором царстве|тридевят|сказк|царевн|богатыр|волшебн|дракон"
        r"|once upon a time|fairy ?tale|wizard|dragon",
    ),
    (
        "energetic",
        r"подпис(?:ывай|ка)|лайк|канал|скидк|акци[яи]|только сегодня|топ[- ]?\d|розыгрыш|всем привет|ребят"
        r"|subscribe|discount|giveaway|hey guys|what's up",
    ),
    (
        "warm",
        r"люб(?:лю|овь|имы)|сердц|мам[аыу]|колыбельн|рассказ|воспоминан|душ[аеи]"
        r"|\blove\b|heart|lullaby|memories",
    ),
)

_FEMALE_SPEECH = re.compile(
    r"\bя\s+(?:\w+\s+){0,2}?(?:\w{2,}(?:ла|лась)|рада|счастлива|уверена|готова|должна|одна|сама)\b", re.IGNORECASE
)
_MALE_SPEECH = re.compile(
    r"\bя\s+(?:\w+\s+){0,2}?(?:\w{2,}(?:ал|ял|ил|ел|ыл|шёл|шел|лся)|рад|счастлив|уверен|готов|должен|один|сам)\b",
    re.IGNORECASE,
)

_MALE_NAMES_ENDING_IN_A = {
    "никита", "илья", "кузьма", "фома", "лука", "савва", "данила", "гаврила", "миша", "паша", "дима", "лёша",
    "леша", "саша", "ваня", "коля", "петя", "вова", "серёжа", "сережа", "костя", "гоша", "толя", "витя", "юра",
    "слава", "лёва", "лева", "федя", "сеня", "боря", "гриша", "стёпа", "степа", "жора", "дядя", "дедушка",
    "папа", "мужчина", "старейшина", "судья", "воевода",
}
_FEMALE_NAMES = {
    "любовь", "нинель", "рашель", "дочь", "мать", "alice", "mary", "kate", "jane", "emily", "sarah", "woman", "girl",
    "mother", "narrator (f)",
}


def text_style(text: str) -> str:
    """Стиль голоса, который лучше всего подходит тексту: по числу характерных слов."""
    lowered = text.lower().replace("\u0301", "").replace("+", "")
    scores = {style: len(re.findall(pattern, lowered)) for style, pattern in _STYLE_RULES}
    best = max(scores, key=lambda name: scores[name])
    return best if scores[best] else "narrator"


def speaker_gender(text: str) -> str | None:
    """Пол рассказчика по глаголам первого лица: «я пошла» или «я пошёл»."""
    plain = text.replace("\u0301", "").replace("+", "")
    female, male = len(_FEMALE_SPEECH.findall(plain)), len(_MALE_SPEECH.findall(plain))
    if female == male:
        return None
    return FEMALE if female > male else MALE


def character_gender(name: str) -> str | None:
    """Пол персонажа по имени; None, если по имени не понять («Спикер 1»)."""
    words = re.findall(r"[a-zа-яё]+", name.lower())
    if not words or words[0] in {"спикер", "speaker", "голос", "диктор", "автор"}:
        return None
    first = words[0]
    if first in _MALE_NAMES_ENDING_IN_A:
        return MALE
    if first in _FEMALE_NAMES or first[-1] in "ая":
        return FEMALE
    if re.fullmatch(r"[а-яё]+", first) and first[-1] not in "оеиуыэюё":
        return MALE
    return None
