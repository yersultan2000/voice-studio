"""Адаптер перевода реплик для дубляжа видео с укладкой по длительности (`Qwen/Qwen3-4B-Instruct-2507`, Apache-2.0)."""

from __future__ import annotations

import gc
import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from voice_studio.core.env_manager import IsolatedEnvManager
from voice_studio.core.model_manager import SubprocessWorkerClient

LANG_NAMES_RU: dict[str, str] = {
    "ru": "русский язык",
    "en": "английский язык (English)",
}

# Средняя комфортная скорость закадровой речи/дубляжа (символов в секунду без пробелов на границах)
SPEECH_CHARS_PER_SEC: dict[str, float] = {
    "ru": 13.5,
    "en": 15.0,
}


@dataclass
class TranslationSegmentInput:
    index: int
    start_sec: float
    end_sec: float
    speaker: str
    text: str

    @property
    def duration_sec(self) -> float:
        return max(0.35, round(float(self.end_sec) - float(self.start_sec), 2))


def estimate_target_char_budget(duration_sec: float, target_lang: str) -> int:
    rate = SPEECH_CHARS_PER_SEC.get(target_lang.lower()[:2], 14.0)
    return max(8, int(round(max(0.4, duration_sec) * rate)))


def _clean_llm_json_lines(raw_output: str, expected_count: int) -> dict[int, str]:
    """Извлекает переводы по индексам из JSON или нумерованных строк ответа модели."""
    # Убираем блок размышлений <think>...</think>, если пользователь подключил reasoning-чекпоинт
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()

    # 1. Пробуем распарсить JSON-массив `[{"id": 0, "translation": "..."}, ...]`
    fence_match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(0))
            if isinstance(parsed, list):
                out: dict[int, str] = {}
                for pos, item in enumerate(parsed):
                    if isinstance(item, dict):
                        idx = int(item.get("id", pos))
                        tr = str(item.get("translation") or item.get("text") or "").strip()
                        if tr:
                            out[idx] = tr
                    elif isinstance(item, str) and item.strip():
                        out[pos] = item.strip()
                if out:
                    return out
        except Exception:
            pass

    # 2. Резервный построчный разбор `[0] Текст` или `0: Текст`
    out_lines: dict[int, str] = {}
    line_re = re.compile(r"^\s*[\[\(]?(\d+)[\]\)\.:]\s*(.+?)\s*$")
    plain_non_empty: list[str] = []
    for raw_ln in cleaned.splitlines():
        s = raw_ln.strip()
        if not s or s.startswith("```"):
            continue
        m = line_re.match(s)
        if m:
            out_lines[int(m.group(1))] = m.group(2).strip().strip('"')
        else:
            plain_non_empty.append(s.strip('"'))

    if out_lines:
        return out_lines
    if len(plain_non_empty) == expected_count:
        return {i: txt for i, txt in enumerate(plain_non_empty)}
    return {}


class BaseTranslatorAdapter(ABC):
    """Абстрактный адаптер перевода дубляжа (1 модель в VRAM)."""

    adapter_id: str
    display_name: str
    env_name: str | None
    estimated_vram_gb: float

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def load(self, progress_cb: Callable[[str], None] | None = None) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def translate_segments(
        self,
        segments: list[TranslationSegmentInput],
        *,
        source_lang: str,
        target_lang: str,
    ) -> list[str]: ...

    def translate_description(self, text: str, *, kind: str) -> str:
        """Переводит описание звука (`kind="sfx"`) или музыки (`kind="music"`) на английский."""
        del kind
        seg = TranslationSegmentInput(index=0, start_sec=0.0, end_sec=30.0, speaker="", text=text)
        return self.translate_segments([seg], source_lang="ru", target_lang="en")[0]


class Qwen3TranslatorWorkerBackend:
    """
    Бэкенд `Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`) в `float16` + `sdpa` для T4 (`sm_75`).
    Переводит реплики пачками по 10 строк с учётом длительности таймслота (укладка текста под дубляж).
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
        cache_dir: str = "",
    ) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        if self.cache_dir:
            hf_dir = Path(self.cache_dir) / "huggingface"
            hf_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(hf_dir))

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        has_cuda = torch.cuda.is_available()
        self._device = "cuda" if has_cuda else "cpu"
        dtype = torch.float16 if has_cuda else torch.bfloat16  # на CPU float32 занял бы 16 ГБ

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
        }
        if has_cuda:
            load_kwargs["device_map"] = "cuda:0"
            load_kwargs["attn_implementation"] = "sdpa"

        try:
            self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _translate_batch(
        self,
        batch: list[dict[str, Any]],
        *,
        source_lang: str,
        target_lang: str,
    ) -> list[str]:
        import torch

        tgt_title = LANG_NAMES_RU.get(target_lang.lower()[:2], target_lang)
        items_spec = []
        for local_i, item in enumerate(batch):
            dur = max(0.4, round(float(item["end_sec"]) - float(item["start_sec"]), 2))
            budget = estimate_target_char_budget(dur, target_lang)
            items_spec.append(
                {
                    "id": local_i,
                    "speaker": item["speaker"],
                    "duration_sec": dur,
                    "target_chars": budget,
                    "source": item["text"],
                }
            )

        sys_prompt = (
            "Ты — профессиональный редактор и укладчик текста для дубляжа видео. "
            f"Переведи каждую реплику на {tgt_title} живо, разговорно и естественно для произнесения вслух. "
            "Строго ориентируйся на длительность реплики `duration_sec` и ориентир длины `target_chars`, "
            "чтобы перевод уложился в тайминг оригинального видео без скороговорки. "
            "Числа и сокращения пиши естественно. Верни ТОЛЬКО JSON-массив объектов вида "
            '[{"id": 0, "translation": "..."}, ...] без пояснений.'
        )
        user_prompt = (
            f"Исходный язык: {source_lang or 'auto'} -> Целевой язык: {target_lang}.\n"
            f"Реплики:\n{json.dumps(items_spec, ensure_ascii=False, indent=2)}"
        )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self._tokenizer([prompt_text], return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            gen_ids = self._model.generate(
                **inputs,
                max_new_tokens=min(2048, 160 * len(batch) + 128),
                temperature=0.25,
                top_p=0.9,
                do_sample=True,
            )
        new_tokens = gen_ids[0][inputs.input_ids.shape[1] :]
        decoded = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        parsed_map = _clean_llm_json_lines(decoded, expected_count=len(batch))

        results: list[str] = []
        for local_i, item in enumerate(batch):
            tr = parsed_map.get(local_i, "").strip()
            results.append(tr if tr else str(item["text"]).strip())
        return results

    def translate_description_rpc(self, *, text: str, kind: str) -> dict[str, Any]:
        if self._model is None:
            self.load()
        import torch

        subject = (
            "a music generation model. Name genre, mood, instruments and tempo that the user mentions"
            if kind == "music"
            else "a sound effect generation model. Describe the audible source, action and space"
        )
        messages = [
            {
                "role": "system",
                "content": (
                    f"Translate the user's description into a concise English prompt for {subject}. "
                    "Keep every detail, do not invent new ones. Reply with the prompt only, no quotes."
                ),
            },
            {"role": "user", "content": text},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([prompt_text], return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            gen_ids = self._model.generate(**inputs, max_new_tokens=220, do_sample=False)
        decoded = self._tokenizer.decode(
            gen_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        return {"text": " ".join(decoded.split()).strip(' "')}

    def translate_batch_rpc(
        self,
        *,
        segments: list[dict[str, Any]],
        source_lang: str,
        target_lang: str,
    ) -> dict[str, Any]:
        if self._model is None:
            self.load()
        if not segments:
            return {"translations": []}
        if source_lang and target_lang and source_lang.lower()[:2] == target_lang.lower()[:2]:
            return {"translations": [str(s["text"]).strip() for s in segments]}

        all_translations: list[str] = []
        batch_size = 10
        for start in range(0, len(segments), batch_size):
            chunk = segments[start : start + batch_size]
            all_translations.extend(
                self._translate_batch(chunk, source_lang=source_lang, target_lang=target_lang)
            )
        return {"translations": all_translations, "device": self._device}


class Qwen3DubbingTranslatorAdapter(BaseTranslatorAdapter):
    """Адаптер перевода с укладкой для дубляжа (`Qwen/Qwen3-4B-Instruct-2507`, `Apache-2.0`)."""

    adapter_id = "qwen_translate"
    display_name = "Qwen3-4B-Instruct-2507 (перевод с укладкой, Apache-2.0)"
    env_name = "llm_translate"
    estimated_vram_gb = 8.0

    def __init__(
        self,
        env_manager: IsolatedEnvManager,
        cache_dir: Path,
        *,
        model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
        use_subprocess: bool = True,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.env_manager = env_manager
        self.cache_dir = cache_dir
        self.model_id = model_id
        self.use_subprocess = use_subprocess
        self._backend_factory = backend_factory
        self._worker: SubprocessWorkerClient | None = None
        self._inproc_backend: Any = None

    @property
    def is_loaded(self) -> bool:
        if self._inproc_backend is not None:
            return True
        return self._worker is not None and self._worker.is_running

    def load(self, progress_cb: Callable[[str], None] | None = None) -> None:
        if self.is_loaded:
            return
        if self._backend_factory is not None:
            self._inproc_backend = self._backend_factory()
            self._inproc_backend.load()
            return
        if not self.use_subprocess:
            backend = Qwen3TranslatorWorkerBackend(
                model_id=self.model_id,
                cache_dir=str(self.cache_dir),
            )
            backend.load()
            self._inproc_backend = backend
            return

        self._worker = SubprocessWorkerClient(
            env_manager=self.env_manager,
            env_name=self.env_name,
            adapter_module="voice_studio.adapters.translator",
            backend_class="Qwen3TranslatorWorkerBackend",
            init_kwargs={
                "model_id": self.model_id,
                "cache_dir": str(self.cache_dir),
            },
        )
        self._worker.start(progress_cb=progress_cb)

    def unload(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        if self._inproc_backend is not None:
            if hasattr(self._inproc_backend, "unload"):
                self._inproc_backend.unload()
            self._inproc_backend = None

    def translate_segments(
        self,
        segments: list[TranslationSegmentInput],
        *,
        source_lang: str,
        target_lang: str,
    ) -> list[str]:
        if not segments:
            return []
        if source_lang and target_lang and source_lang.lower()[:2] == target_lang.lower()[:2]:
            return [s.text.strip() for s in segments]

        if not self.is_loaded:
            self.load()
        payload = {
            "segments": [asdict(s) for s in segments],
            "source_lang": source_lang,
            "target_lang": target_lang,
        }
        if self._inproc_backend is not None:
            raw = self._inproc_backend.translate_batch_rpc(**payload)
        else:
            assert self._worker is not None
            raw = self._worker.call("translate_batch_rpc", **payload)
        return [str(t) for t in raw.get("translations", [])]

    def translate_description(self, text: str, *, kind: str) -> str:
        if not self.is_loaded:
            self.load()
        if self._inproc_backend is not None:
            raw = self._inproc_backend.translate_description_rpc(text=text, kind=kind)
        else:
            assert self._worker is not None
            raw = self._worker.call("translate_description_rpc", text=text, kind=kind)
        return str(raw["text"])
