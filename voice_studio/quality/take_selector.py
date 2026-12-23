"""Режим «Максимум»: проверка 4 дублей через Whisper, отсев пропусков/лишних слов и выбор по сходству голоса."""

from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass
from typing import Any

from voice_studio.text.normalizer import TextNormalizer
from voice_studio.text.pronunciation import ACUTE

_WORD_TOKEN_RE = re.compile(r"[а-яa-z0-9]+", flags=re.IGNORECASE)


@dataclass
class WordCheckReport:
    expected_words: list[str]
    recognized_words: list[str]
    missing_words: int
    extra_words: int
    substituted_words: int
    wer: float
    passed: bool

    @property
    def total_errors(self) -> int:
        return self.missing_words + self.extra_words + self.substituted_words


@dataclass
class TakeCandidate:
    take_index: int  # 1..4
    wav_path: str
    duration_sec: float
    lufs: float
    seed: int
    transcript: str = ""
    missing_words: int = 0
    extra_words: int = 0
    substituted_words: int = 0
    wer: float = 0.0
    passed_word_check: bool = True
    voice_similarity: float = 0.0
    is_selected: bool = False
    selection_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TakeCandidate":
        return cls(**data)

    def format_badge(self) -> str:
        mark = "ВЫБРАН" if self.is_selected else ("ГОДЕН" if self.passed_word_check else "ОТБРОШЕН")
        err_note = (
            "слова 100%"
            if (self.missing_words == 0 and self.extra_words == 0 and self.substituted_words == 0)
            else f"пропуск: {self.missing_words}, лишних: {self.extra_words}, замен: {self.substituted_words}"
        )
        return (
            f"Дубль {self.take_index} [{mark}] | {err_note} | "
            f"сходство {self.voice_similarity:.2f} | {self.duration_sec:.1f} с"
        )


def canonicalize_words_for_comparison(
    text: str,
    *,
    language: str = "ru",
    normalizer: TextNormalizer | None = None,
) -> list[str]:
    """
    Приводит ожидаемый текст и расшифровку Whisper к единому словесному виду:
    - раскрывает цифры, которые Whisper записывает числами («15%» -> «пятнадцать процентов»),
    - снимает знаки ударений (U+0301, '+'),
    - приводит к нижнему регистру и отождествляет «ё» -> «е» (Whisper пишет «е» вместо «ё»).
    """
    norm = normalizer or TextNormalizer()
    clean = text.replace(ACUTE, "").replace("+", "")
    # Пропускаем через нормализатор без пользовательского фонетического словаря,
    # чтобы числа/проценты/валюты из вывода Whisper превратились в те же числительные.
    prepared = norm.prepare(
        clean,
        language=language,
        engine="qwen_custom",
        restore_yo_letters=False,
        apply_dictionary=False,
    )
    lowered = prepared.engine_text.lower().replace("ё", "е")
    return _WORD_TOKEN_RE.findall(lowered)


def _words_equivalent(exp_w: str, rec_w: str) -> bool:
    if exp_w == rec_w:
        return True
    # Допускаем минимальную орфографическую вариацию ASR (1 буква в длинном слове >= 7 символов,
    # например транскрипция имен собственных или безударного окончания), но НЕ пропуск/лишнее слово.
    if len(exp_w) >= 7 and len(rec_w) >= 7 and abs(len(exp_w) - len(rec_w)) <= 1:
        return difflib.SequenceMatcher(None, exp_w, rec_w).ratio() >= 0.86
    return False


def evaluate_transcript_accuracy(
    expected_text: str,
    recognized_text: str,
    *,
    language: str = "ru",
    normalizer: TextNormalizer | None = None,
) -> WordCheckReport:
    """
    Вычисляет пословное выравнивание Левенштейна между эталонным текстом реплики
    и расшифровкой Whisper: точно считает пропущенные (deletions) и лишние (insertions) слова.
    """
    exp_words = canonicalize_words_for_comparison(expected_text, language=language, normalizer=normalizer)
    rec_words = canonicalize_words_for_comparison(recognized_text, language=language, normalizer=normalizer)

    n, m = len(exp_words), len(rec_words)
    if n == 0:
        return WordCheckReport(
            expected_words=[],
            recognized_words=rec_words,
            missing_words=0,
            extra_words=m,
            substituted_words=0,
            wer=float(m),
            passed=(m == 0),
        )

    # DP матрица (cost, op): op in ('M'=match, 'S'=sub, 'D'=del/missing, 'I'=ins/extra)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "I"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            eq = _words_equivalent(exp_words[i - 1], rec_words[j - 1])
            sub_cost = dp[i - 1][j - 1] + (0 if eq else 1)
            del_cost = dp[i - 1][j] + 1
            ins_cost = dp[i][j - 1] + 1

            best = min(sub_cost, del_cost, ins_cost)
            dp[i][j] = best
            if best == sub_cost:
                back[i][j] = "M" if eq else "S"
            elif best == del_cost:
                back[i][j] = "D"
            else:
                back[i][j] = "I"

    missing = 0
    extra = 0
    substituted = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "M":
            i -= 1
            j -= 1
        elif op == "S":
            substituted += 1
            i -= 1
            j -= 1
        elif op == "D":
            missing += 1
            i -= 1
        else:
            extra += 1
            j -= 1

    total_err = missing + extra + substituted
    wer = round(total_err / float(max(1, n)), 4)
    # Строгий фильтр режима «Максимум»: ни одного пропущенного, лишнего или искажённого слова!
    passed = (missing == 0 and extra == 0 and substituted == 0)

    return WordCheckReport(
        expected_words=exp_words,
        recognized_words=rec_words,
        missing_words=missing,
        extra_words=extra,
        substituted_words=substituted,
        wer=wer,
        passed=passed,
    )


def select_best_take(takes: list[TakeCandidate]) -> int:
    """
    Отбирает лучший дубль среди 4 кандидатов:
    1) Отбрасывает все дубли с пропущенными, лишними или искажёнными словами (`passed_word_check == True`).
    2) Среди прошедших проверку выбирает дубль с максимальным сходством с образцом голоса (`voice_similarity`).
    3) Если ни один из 4 дублей не прошёл строгую проверку (например, редкое имя собственное),
       выбирает дубль с минимумом словесных расхождений и наибольшим сходством голоса, помечая причину.
    Возвращает индекс выбранного дубля в списке `takes` (0..len-1).
    """
    if not takes:
        raise ValueError("Список дублей пуст.")

    for t in takes:
        t.is_selected = False

    valid_indices = [idx for idx, t in enumerate(takes) if t.passed_word_check]
    if valid_indices:
        best_idx = max(
            valid_indices,
            key=lambda idx: (takes[idx].voice_similarity, -takes[idx].take_index),
        )
        for idx, t in enumerate(takes):
            if idx == best_idx:
                t.is_selected = True
                t.selection_reason = (
                    f"Выбран автоматически: без пропусков и лишних слов, "
                    f"лучшее сходство с образцом ({t.voice_similarity:.2f})"
                )
            elif not t.passed_word_check:
                t.selection_reason = (
                    f"Отброшен Whisper: пропущено слов — {t.missing_words}, "
                    f"лишних — {t.extra_words}, замен — {t.substituted_words}"
                )
            else:
                t.selection_reason = (
                    f"Резервный чистый дубль (сходство {t.voice_similarity:.2f})"
                )
        return best_idx

    # Резервный выбор, если во всех 4 дублях Whisper нашёл расхождение
    best_fallback = min(
        range(len(takes)),
        key=lambda idx: (
            takes[idx].missing_words + takes[idx].extra_words + takes[idx].substituted_words,
            -takes[idx].voice_similarity,
            takes[idx].take_index,
        ),
    )
    for idx, t in enumerate(takes):
        if idx == best_fallback:
            t.is_selected = True
            t.selection_reason = (
                f"Выбран наименее ошибочный дубль (расхождений с Whisper: "
                f"{t.missing_words + t.extra_words + t.substituted_words}, "
                f"сходство {t.voice_similarity:.2f}) — проверьте на слух"
            )
        else:
            t.selection_reason = (
                f"Отброшен: пропущено — {t.missing_words}, лишних — {t.extra_words}, "
                f"замен — {t.substituted_words}"
            )
    return best_fallback
