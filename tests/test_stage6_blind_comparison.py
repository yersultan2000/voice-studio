"""Этап 6: слепое сравнение и сборка полного интерфейса."""

from __future__ import annotations

import inspect
import json
import random
from pathlib import Path

import pytest

from voice_studio.config import resolve_studio_config
from voice_studio.services.comparison_service import TIE, ComparisonService, Contender
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.verification import _SyntheticTestAdapter


@pytest.fixture
def svc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudioTTSService:
    monkeypatch.setenv("VOICE_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("VOICE_STUDIO_ENVS", str(tmp_path / "envs"))
    service = StudioTTSService(config=resolve_studio_config(custom_root=tmp_path / "home"))
    service.model_manager.register(_SyntheticTestAdapter("qwen_custom", "Qwen", 210.0))
    service.model_manager.register(_SyntheticTestAdapter("chatterbox_v3", "Chatterbox", 170.0))
    return service


def _pair(svc: StudioTTSService) -> tuple[Contender, Contender]:
    voice = svc.voices.list_voices("chatterbox_v3")[0].voice_id
    return Contender("qwen_custom", "builtin_ryan"), Contender("chatterbox_v3", voice)


def test_order_is_random_and_labels_match_audio(svc) -> None:
    seen = set()
    for seed in range(8):
        service = ComparisonService(svc, rng=random.Random(seed))
        pair = service.create("Одна фраза.", _pair(svc), language="ru")
        assert [s.label for s in pair.samples] == ["A", "B"]
        assert all(Path(s.wav_path).name == f"{s.label}.wav" for s in pair.samples)
        assert Path(pair.sample("A").wav_path).read_bytes() != Path(pair.sample("B").wav_path).read_bytes()
        seen.add(pair.sample("A").engine)
    assert len(seen) == 2


def test_progress_does_not_reveal_engines(svc) -> None:
    messages: list[str] = []
    ComparisonService(svc).create(
        "Одна фраза.", _pair(svc), progress_cb=lambda _, text: messages.append(text)
    )
    assert messages and not any("qwen" in m.lower() or "chatterbox" in m.lower() for m in messages)


def test_vote_once_scoreboard_and_default_engine(svc) -> None:
    service = ComparisonService(svc)
    assert service.scoreboard() == "Голосов пока нет."
    pair = service.create("Одна фраза.", _pair(svc))
    label = next(s.label for s in pair.samples if s.engine == "chatterbox_v3")
    with pytest.raises(ValueError):
        service.set_winner_as_default(pair.comparison_id)
    service.vote(pair.comparison_id, label)
    with pytest.raises(ValueError, match="уже принят"):
        service.vote(pair.comparison_id, TIE)
    board = ComparisonService(svc).scoreboard()
    assert "Chatterbox" in board.splitlines()[0] and "побед 1 из 1" in board.splitlines()[0]
    assert service.set_winner_as_default(pair.comparison_id) == "chatterbox_v3"
    assert svc.preferences.load()["default_engine"] == "chatterbox_v3"


def test_tie_is_counted_without_a_winner(svc) -> None:
    service = ComparisonService(svc)
    pair = service.create("Одна фраза.", _pair(svc))
    service.vote(pair.comparison_id, TIE)
    assert "ничьих: 1" in service.scoreboard()
    with pytest.raises(ValueError):
        service.set_winner_as_default(pair.comparison_id)


def test_bad_input_and_failed_generation_leave_nothing_behind(svc) -> None:
    service = ComparisonService(svc)
    first, second = _pair(svc)
    for text, contenders in (("  ", (first, second)), ("Фраза", (first, first))):
        with pytest.raises(ValueError):
            service.create(text, contenders)
    with pytest.raises(Exception):
        service.create("Фраза", (first, Contender("chatterbox_v3", "нет_такого")))
    assert list(svc.config.comparisons_dir.iterdir()) == []
    with pytest.raises(ValueError):
        service.vote("", "A")


def test_damaged_record_is_skipped(svc) -> None:
    service = ComparisonService(svc)
    pair = service.create("Одна фраза.", _pair(svc))
    broken = svc.config.comparisons_dir / "cmp_broken"
    broken.mkdir()
    (broken / "comparison.json").write_text(json.dumps({"samples": []}), encoding="utf-8")
    assert [c.comparison_id for c in service.store.list_all()] == [pair.comparison_id]


@pytest.mark.filterwarnings("error:The value passed into gr.Dropdown")
def test_full_ui_has_all_sections_and_uses_saved_engine(svc) -> None:
    pytest.importorskip("gradio")
    from voice_studio.ui.app import build_gradio_app

    svc.preferences.update(default_engine="chatterbox_v3")
    config = build_gradio_app(svc).get_config_file()
    components = config["components"]
    tabs = {c["props"].get("label") for c in components if c["type"] == "tabitem"}
    assert {"Звуковой эффект", "Музыка", "Сравнение", "История"} <= tabs
    values = {c["props"].get("label"): c["props"].get("value") for c in components}
    for label in ("Движок синтеза", "Движок синтеза диалога", "Движок синтеза дубляжа"):
        assert values[label] == "chatterbox_v3"
    source = inspect.getsource(build_gradio_app)
    assert "подключается на этапе" not in source
