"""Тесты подготовки русского и английского текста, словаря произношения и форматов ударений."""

from __future__ import annotations

from pathlib import Path

import pytest

from voice_studio.text.chunker import split_text_to_chunks
from voice_studio.text.normalizer import TextNormalizer
from voice_studio.text.pronunciation import (
    ACUTE,
    PronunciationDictionary,
    format_stress_for_engine,
    normalize_user_stress_markers,
)


def test_user_stress_notations_and_engine_formats() -> None:
    raw = "Ручной з+амок, второй замОк и третий за\u0301мок у США."
    canonical = normalize_user_stress_markers(raw)
    assert f"за{ACUTE}мок" in canonical
    assert f"замо{ACUTE}к" in canonical
    assert "США" in canonical  # Аббревиатура не искажается

    for_chatterbox = format_stress_for_engine(raw, "acute")
    assert "+" not in for_chatterbox
    assert f"за{ACUTE}мок" in for_chatterbox
    assert f"замо{ACUTE}к" in for_chatterbox

    for_qwen = format_stress_for_engine(raw, "none")
    assert ACUTE not in for_qwen
    assert "+" not in for_qwen
    assert "замок" in for_qwen


def test_russian_numbers_dates_currencies_and_yo() -> None:
    norm = TextNormalizer()
    src = "В г. Москва 23.12.2026 в 14:30 еще +23°C, скидка 15% за 1 500 ₽ и 3,14 ГБ."
    prep_qwen = norm.prepare(src, language="ru", engine="qwen_custom")

    txt = prep_qwen.engine_text
    assert "город Москва" in txt
    assert "двадцать третье декабря две тысячи двадцать шестого года" in txt
    assert "четырнадцать часов тридцать минут" in txt
    assert "ещё" in txt
    assert "плюс двадцать три градуса Цельсия" in txt
    assert "пятнадцать процентов" in txt
    assert "одна тысяча пятьсот рублей" in txt
    assert "три целых четырнадцать сотых" in txt
    assert ACUTE not in txt
    assert "+" not in txt


def test_homograph_disambiguation_and_chatterbox_stress() -> None:
    norm = TextNormalizer()
    door = norm.prepare("Потеряли старый ключ от замка у двери.", language="ru", engine="chatterbox_v3")
    castle = norm.prepare("Древний рыцарь стоял у башни замка.", language="ru", engine="chatterbox_v3")

    assert f"замка{ACUTE}" in door.engine_text
    assert f"за{ACUTE}мка" in castle.engine_text


def test_emotion_and_pause_tags_never_read_aloud() -> None:
    norm = TextNormalizer()
    prep = norm.prepare("[злой] Немедленно остановись! [пауза 0.75с] Слышишь меня?", language="ru", engine="qwen_custom")
    assert prep.detected_emotion == "angry"
    assert "злой" not in prep.engine_text.lower()
    assert "пауза" not in prep.engine_text.lower()
    assert "PAUSE" not in prep.engine_text

    chunks = split_text_to_chunks(prep.normalized_canonical, engine="qwen_custom")
    assert len(chunks) == 2
    assert chunks[0].pause_after_ms == 750
    assert chunks[1].pause_after_ms == 0


def test_editable_pronunciation_dictionary_persistence(tmp_path: Path) -> None:
    dict_path = tmp_path / "pronunciation_ru.json"
    pdict = PronunciationDictionary(path=dict_path)
    pdict.set_entry("Антигравити", "антигр+авити")

    reloaded = PronunciationDictionary(path=dict_path)
    assert reloaded.entries["Антигравити"] == "антигр+авити"

    editable = reloaded.to_editable_text() + "\nКиберСинт = кибер-с+инт\n"
    count = reloaded.update_from_editable_text(editable)
    assert count >= 2

    norm = TextNormalizer(reloaded)
    cb_out = norm.prepare("Тестируем КиберСинт и Антигравити.", language="ru", engine="chatterbox_v3")
    assert f"кибер-си{ACUTE}нт" in cb_out.engine_text.lower()
    assert f"антигра{ACUTE}вити" in cb_out.engine_text.lower()

    with pytest.raises(ValueError):
        reloaded.update_from_editable_text("строка без знака равенства")


def test_english_normalization_and_long_text_chunking() -> None:
    norm = TextNormalizer()
    prep = norm.prepare("Dr. Adams spent $42.50 on the 1st test, i.e. 25% less.", language="en", engine="qwen_custom")
    assert prep.language == "en"
    assert "Doctor Adams" in prep.engine_text
    assert "forty-two dollars and fifty cents" in prep.engine_text
    assert "first" in prep.engine_text
    assert "that is" in prep.engine_text
    assert "twenty-five percent" in prep.engine_text

    long_paragraph = " ".join(
        [f"Предложение номер {i} проверяет устойчивую нарезку длинного сценария для озвучки." for i in range(1, 45)]
    )
    long_prep = norm.prepare(long_paragraph, language="ru", engine="qwen_custom")
    chunks = split_text_to_chunks(long_prep.normalized_canonical, engine="qwen_custom", max_chars=200)
    assert len(chunks) >= 12
    assert all(len(c.engine_text) <= 200 for c in chunks)
