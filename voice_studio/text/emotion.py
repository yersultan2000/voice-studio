"""Определение эмоции каждого предложения по смыслу, чтобы озвучка не была монотонной без ручных тегов."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

# Apache-2.0, обучена на русских текстах; работает на CPU и не занимает видеопамять
EMOTION_MODEL_ID = "MaxKazak/ruBert-base-russian-emotion-detection"
MIN_CONFIDENCE = 0.55

_MODEL_LABELS: dict[str, str] = {
    "joy": "happy",
    "surpise": "surprise",  # опечатка в самой модели
    "surprise": "surprise",
    "sadness": "sad",
    "guilt": "sad",
    "anger": "angry",
    "disgust": "angry",
    "fear": "fear",
    "neutral": "calm",
    "interest": "calm",
}

# Однозначные обороты. Модель ошибается именно на коротких возгласах, поэтому правила важнее её ответа.
_RULES: tuple[tuple[str, str], ...] = (
    (
        "whisper",
        r"\bтс-?с+\b|\bтише\b[,.!]|никому не (?:говори|рассказывай)|(?<!не )шёпотом|по секрету"
        r"|\bshh+\b|don't tell anyone|\bkeep it down\b",
    ),
    (
        "fear",
        r"\bбежим\b|\bспасите\b|\bпомогите\b|(?:мне|нам|так) страшно|(?<!не )\bбоюсь\b|там кто-то есть"
        r"|\bне открывай\b|\bоно (?:уже )?(?:близко|здесь|идёт)|в ужасе"
        r"|\bhelp me\b|\brun for\b|i'm (?:so )?scared|i am (?:so )?scared|\bterrified\b",
    ),
    (
        "angry",
        r"\bненавижу\b|\bбесит\b|\bбесишь\b|как ты (?:по)?смел|как вы (?:по)?смели|\bубирайся\b|\bпошёл вон\b"
        r"|\bзаткнись\b|\bзамолчи\b|\bпредатель\b|\bуничтожу\b|сколько можно|^хватит\b"
        r"|\bi hate\b|how dare you|\bshut up\b|get out of here|\btraitor\b|i will destroy",
    ),
    (
        "surprise",
        r"ничего себе|вот это да|не может быть|\bого\b|\bвау\b|\bофигеть\b|\bневероятно\b|ты серьёзно"
        r"|что\?!|как\?!|\?!|!\?"
        r"|\bno way\b|\bwow\b|unbelievable|are you serious|\boh my god\b",
    ),
    (
        "tender",
        r"люблю тебя|я тебя люблю|\bмо(?:й|я) (?:хорош|мил|родн|любим)|\bсолнышко\b|спи,? мо[йя]"
        r"|обними меня|я рядом"
        r"|\bi love you\b|\bsweetheart\b|\bmy dear\b|\bmy love\b",
    ),
    (
        "sad",
        r"\bумер(?:ла|ли)?\b|\bпогиб(?:ла|ли)?\b|\bпрощай\b|\bодиноко\b|\bплакал[аи]?\b|\bскучаю\b"
        r"|уже ничего не вернуть|как жаль|(?:мне|так|было) (?:очень |так )?грустно"
        r"|\bi miss\b|passed away|\bso lonely\b|\bfarewell\b|\bi'm (?:so )?sorry\b",
    ),
    (
        "happy",
        r"\bура\b|\bпоздравля|\bобожаю\b|как (?:же )?здорово|\bя так рада?\b|\bсчастлив[аы]?\b|\bмы победили\b"
        r"|у нас получилось|\bура-а"
        r"|\bhooray\b|\byay\b|congratulations|i'm so happy|we did it|\bwe won\b",
    ),
)
_COMPILED_RULES = tuple((emotion, re.compile(pattern, re.IGNORECASE)) for emotion, pattern in _RULES)


def _plain(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence.replace("\u0301", "")).strip()


def detect_by_rules(sentence: str) -> str | None:
    text = _plain(sentence)
    for emotion, pattern in _COMPILED_RULES:
        if pattern.search(text):
            return emotion
    return None


class EmotionDetector:
    """Правила плюс нейросеть. Если модель недоступна, работают одни правила: озвучка не прерывается."""

    def __init__(self, cache_dir: Path, *, use_model: bool = True) -> None:
        self.cache_dir = cache_dir
        self._use_model = use_model
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()

    def load(self) -> bool:
        """Загружает модель один раз; возвращает False, если её нет в этой среде."""
        with self._lock:
            if self._model is not None:
                return True
            if not self._use_model:
                return False
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                hub_dir = str(self.cache_dir / "huggingface" / "hub")
                self._tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL_ID, cache_dir=hub_dir)
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    EMOTION_MODEL_ID, cache_dir=hub_dir
                ).eval()
                return True
            except Exception as exc:
                print(f"Модель эмоций недоступна, работают правила: {exc}")
                self._use_model = False
                return False

    def detect(self, sentences: list[str], language: str = "ru") -> list[str]:
        found = [detect_by_rules(s) for s in sentences]
        unknown = [i for i, emotion in enumerate(found) if emotion is None]
        # Модель понимает только русский; для английского остаются правила
        if unknown and language.startswith("ru") and self.load():
            predicted = self._predict([_plain(sentences[i]) for i in unknown])
            for i, emotion in zip(unknown, predicted):
                found[i] = emotion
        return [emotion or "calm" for emotion in found]

    def _predict(self, texts: list[str]) -> list[str]:
        import torch

        id2label = self._model.config.id2label
        result: list[str] = []
        for start in range(0, len(texts), 16):
            batch = self._tokenizer(
                texts[start : start + 16], return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            with torch.no_grad():
                rows = self._model(**batch).logits.sigmoid().tolist()
            for row in rows:
                scores: dict[str, float] = {}
                for idx, value in enumerate(row):
                    emotion = _MODEL_LABELS.get(str(id2label[idx]).lower(), "calm")
                    scores[emotion] = max(scores.get(emotion, 0.0), float(value))
                best = max(scores, key=lambda name: scores[name])
                result.append(best if scores[best] >= MIN_CONFIDENCE else "calm")
        return result
