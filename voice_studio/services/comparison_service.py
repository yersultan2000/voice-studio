"""Сервис этапа 6: слепое сравнение двух движков или голосов на одном тексте."""

from __future__ import annotations

import random
import shutil
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from voice_studio.config import StudioConfig
from voice_studio.core.storage import _atomic_write_json, _read_json
from voice_studio.services.tts_service import StudioTTSService

ENGINE_TITLES: dict[str, str] = {
    "qwen_custom": "Qwen3-TTS",
    "qwen_base": "Qwen3-TTS",
    "chatterbox_v3": "Chatterbox Multilingual V3",
}
LABELS = ("A", "B")
TIE = "tie"


@dataclass(frozen=True)
class Contender:
    engine: str
    voice_id: str


@dataclass
class BlindSample:
    label: str
    engine: str
    voice_id: str
    voice_name: str
    wav_path: str

    @property
    def title(self) -> str:
        return f"{ENGINE_TITLES.get(self.engine, self.engine)}, голос «{self.voice_name}»"


@dataclass
class BlindComparison:
    comparison_id: str
    created_at: str
    text: str
    samples: list[BlindSample]
    winner: str = ""  # "" — голоса ещё нет, "A" | "B" | "tie"

    def sample(self, label: str) -> BlindSample:
        return next(s for s in self.samples if s.label == label)


class ComparisonStore:
    def __init__(self, config: StudioConfig) -> None:
        self.base_dir = config.comparisons_dir

    def directory(self, comparison_id: str) -> Path:
        return self.base_dir / comparison_id

    def save(self, comparison: BlindComparison) -> None:
        _atomic_write_json(
            self.directory(comparison.comparison_id) / "comparison.json", asdict(comparison)
        )

    @staticmethod
    def _parse(path: Path) -> BlindComparison | None:
        data = _read_json(path, None)
        try:
            return BlindComparison(**{**data, "samples": [BlindSample(**s) for s in data["samples"]]})
        except (TypeError, KeyError):
            return None

    def load(self, comparison_id: str) -> BlindComparison:
        found = self._parse(self.directory(comparison_id) / "comparison.json") if comparison_id else None
        if found is None:
            raise ValueError("Сначала создайте пару образцов для сравнения.")
        return found

    def list_all(self) -> list[BlindComparison]:
        parsed = (self._parse(p) for p in sorted(self.base_dir.glob("cmp_*/comparison.json")))
        return [c for c in parsed if c is not None]


class ComparisonService:
    """Готовит пару A/B в случайном порядке, принимает один голос и только потом раскрывает авторов."""

    def __init__(self, tts_service: StudioTTSService, *, rng: random.Random | None = None) -> None:
        self.tts = tts_service
        self.store = ComparisonStore(tts_service.config)
        self._rng = rng or random.SystemRandom()

    def create(
        self,
        text: str,
        contenders: tuple[Contender, Contender],
        *,
        language: str = "auto",
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> BlindComparison:
        if not text or not text.strip():
            raise ValueError("Введите фразу для сравнения.")
        if contenders[0] == contenders[1]:
            raise ValueError("Выберите два разных движка или голоса: сейчас участники одинаковы.")

        comparison_id = "cmp_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        out_dir = self.store.directory(comparison_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        labels = list(LABELS)
        self._rng.shuffle(labels)

        samples: list[BlindSample] = []
        try:
            for pos, (contender, label) in enumerate(zip(contenders, labels)):
                if progress_cb:
                    # Имя движка здесь не показываем: иначе сравнение перестаёт быть слепым
                    progress_cb(0.05 + 0.45 * pos, f"Готовим образец {pos + 1} из 2...")
                out = self.tts.synthesize_text(
                    text, voice_id=contender.voice_id, engine=contender.engine, language=language
                )
                wav_path = out_dir / f"{label}.wav"
                shutil.copy2(out.wav_path, wav_path)
                samples.append(
                    BlindSample(
                        label=label,
                        engine=out.engine_used,
                        voice_id=contender.voice_id,
                        voice_name=out.voice_used.name,
                        wav_path=str(wav_path),
                    )
                )
        except Exception:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        samples.sort(key=lambda s: s.label)
        comparison = BlindComparison(
            comparison_id=comparison_id,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            text=text.strip(),
            samples=samples,
        )
        self.store.save(comparison)
        return comparison

    def vote(self, comparison_id: str, winner: str) -> BlindComparison:
        if winner not in (*LABELS, TIE):
            raise ValueError("Выберите A, B или «Одинаково».")
        comparison = self.store.load(comparison_id)
        if comparison.winner:
            raise ValueError("Голос за эту пару уже принят. Создайте новую пару.")
        comparison.winner = winner
        self.store.save(comparison)
        return comparison

    def set_winner_as_default(self, comparison_id: str) -> str:
        """Делает движок-победитель движком по умолчанию и возвращает его id для интерфейса."""
        comparison = self.store.load(comparison_id)
        if comparison.winner not in LABELS:
            raise ValueError("Нет победителя: сначала выберите A или B.")
        engine = comparison.sample(comparison.winner).engine
        ui_engine = "qwen_custom" if engine.startswith("qwen") else engine
        self.tts.preferences.update(default_engine=ui_engine)
        return ui_engine

    def scoreboard(self) -> str:
        wins: dict[str, int] = {}
        rounds: dict[str, int] = {}
        voted = ties = 0
        for comparison in self.store.list_all():
            if not comparison.winner:
                continue
            voted += 1
            ties += comparison.winner == TIE
            for s in comparison.samples:
                rounds[s.title] = rounds.get(s.title, 0) + 1
                wins[s.title] = wins.get(s.title, 0) + (s.label == comparison.winner)
        if not voted:
            return "Голосов пока нет."
        lines = [
            f"{title}: побед {wins[title]} из {rounds[title]}"
            for title in sorted(rounds, key=lambda t: (-wins[t] / rounds[t], t))
        ]
        lines.append(f"Всего сравнений: {voted}, ничьих: {ties}")
        return "\n".join(lines)
