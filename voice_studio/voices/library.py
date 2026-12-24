"""Управление библиотекой голосов в Google Drive, проверка согласия на клонирование и слоты эмоций."""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from voice_studio.audio.denoise import CloneSampleReport, prepare_clone_reference
from voice_studio.config import StudioConfig
from voice_studio.voices.casting import character_gender, speaker_gender, text_style


class ConsentRequiredError(PermissionError):
    """Выбрасывается при попытке клонировать голос без подтверждения прав."""


SUPPORTED_EMOTION_SLOTS = ("calm", "happy", "sad", "angry", "fear", "surprise", "tender", "whisper")

# Значение списка голосов «подобрать под текст»
AUTO_VOICE_ID = "auto"
STUDIO_VOICES_DIR = Path(__file__).resolve().parents[1] / "assets" / "voices"

EMOTION_LABELS_RU: dict[str, str] = {
    "calm": "Спокойный",
    "angry": "Злой",
    "sad": "Грустный",
    "happy": "Радостный",
    "fear": "Испуганный",
    "surprise": "Удивлённый",
    "tender": "Нежный",
    "whisper": "Шёпот",
}

EMOTION_PROSODY_RU: dict[str, tuple[str, float]] = {
    "calm": ("Говори спокойно, ровно и естественно.", 0.35),
    "angry": ("Говори резко, жёстко и сердито, с напряжённой злой интонацией.", 0.78),
    "sad": ("Говори негромко, печально и задумчиво, с грустью в голосе.", 0.45),
    "happy": ("Говори радостно, тепло и энергично, с улыбкой в голосе.", 0.75),
    "fear": ("Говори испуганно, сбивчиво и тревожно, с дрожью в голосе.", 0.70),
    "surprise": ("Говори изумлённо, с резким подъёмом тона, не веря услышанному.", 0.75),
    "tender": ("Говори нежно, ласково и негромко, с теплом в голосе.", 0.45),
    "whisper": ("Говори тихим отчётливым шёпотом близко к микрофону.", 0.25),
}

EMOTION_PROSODY_EN: dict[str, tuple[str, float]] = {
    "calm": ("Speak calmly, steadily, and naturally.", 0.35),
    "angry": ("Speak sharply, sternly, and angrily with tense intensity.", 0.78),
    "sad": ("Speak softly, sadly, and reflectively with a melancholic tone.", 0.45),
    "happy": ("Speak joyfully, warmly, and enthusiastically with a smile.", 0.75),
    "fear": ("Speak fearfully and anxiously, with a trembling voice.", 0.70),
    "surprise": ("Speak in amazement, with a sharply rising tone of disbelief.", 0.75),
    "tender": ("Speak tenderly, softly, and affectionately.", 0.45),
    "whisper": ("Speak in a quiet, clear, intimate close-mic whisper.", 0.25),
}


def resolve_emotion_prosody(
    emotion: str | None,
    language: str,
    base_style_instruct: str = "",
    base_expressiveness: float = 0.50,
) -> tuple[str, float]:
    """Возвращает (style_instruct, expressiveness) с учётом тега эмоции реплики."""
    if not emotion or emotion not in SUPPORTED_EMOTION_SLOTS:
        return base_style_instruct, base_expressiveness
    table = EMOTION_PROSODY_RU if language.lower().startswith("ru") else EMOTION_PROSODY_EN
    emo_inst, emo_expr = table[emotion]
    # Регулятор «Выразительность» усиливает или смягчает любую эмоцию, 0.5 оставляет её как есть
    emo_expr = round(max(0.05, min(1.0, emo_expr + 0.5 * (float(base_expressiveness) - 0.5))), 3)
    combined_inst = f"{emo_inst} {base_style_instruct}".strip() if base_style_instruct.strip() else emo_inst
    return combined_inst, emo_expr


@dataclass
class VoiceProfile:
    voice_id: str
    name: str
    source: str  # "builtin_studio" | "builtin_qwen" | "builtin_chatterbox" | "designed" | "cloned"
    description: str
    language_hint: str = "ru"
    qwen_speaker_id: str | None = None
    reference_wav: str | None = None
    reference_text: str = ""
    design_prompt: str = ""
    consent_confirmed: bool = False
    created_at: str = ""
    emotion_samples: dict[str, str] = field(default_factory=dict)
    emotion_texts: dict[str, str] = field(default_factory=dict)
    gender: str = ""  # "m" | "f"
    style: str = ""  # для чего голос подходит лучше всего, см. voices/casting.py

    @property
    def supports_qwen_custom(self) -> bool:
        return self.source == "builtin_qwen" and bool(self.qwen_speaker_id)

    @property
    def has_reference_audio(self) -> bool:
        return bool(self.reference_wav and Path(self.reference_wav).exists())

    def resolve_reference_for_emotion(self, emotion: str | None) -> str | None:
        if emotion and emotion in self.emotion_samples:
            emo_path = self.emotion_samples[emotion]
            if emo_path and Path(emo_path).exists():
                return emo_path
        if "calm" in self.emotion_samples and Path(self.emotion_samples["calm"]).exists():
            return self.emotion_samples["calm"]
        if self.has_reference_audio:
            return self.reference_wav
        return None

    def resolve_reference_text_for_emotion(self, emotion: str | None) -> str:
        if emotion and emotion in self.emotion_samples:
            emo_path = self.emotion_samples[emotion]
            if emo_path and Path(emo_path).exists():
                # Если для конкретного эмоционального образца задан свой текст — берём его;
                # если загружен отдельный файл без текста — возвращаем "", чтобы Qwen Base включил x_vector_only_mode
                return self.emotion_texts.get(emotion, "")
        return self.reference_text


# Собственные студийные профили поверх открытых тембров Qwen3-TTS CustomVoice и Chatterbox V3
# (без каких-либо названий, логотипов или голосов сторонних коммерческих сервисов).
BUILTIN_VOICES: tuple[VoiceProfile, ...] = (
    VoiceProfile(
        voice_id="builtin_ryan",
        name="Артём — Диктор (баритон)",
        source="builtin_qwen",
        description="Плотный ритмичный мужской голос для закадровой озвучки и обзоров.",
        language_hint="ru",
        qwen_speaker_id="Ryan",
        gender="m",
    ),
    VoiceProfile(
        voice_id="builtin_aiden",
        name="Максим — Ведущий (тенор)",
        source="builtin_qwen",
        description="Ясный открытый мужской тембр среднего регистра для подкастов и уроков.",
        language_hint="ru",
        qwen_speaker_id="Aiden",
        gender="m",
    ),
    VoiceProfile(
        voice_id="builtin_serena",
        name="Елена — Рассказчик (мягкий)",
        source="builtin_qwen",
        description="Тёплый спокойный женский голос для аудиокниг, документалистики и эссе.",
        language_hint="ru",
        qwen_speaker_id="Serena",
        gender="f",
    ),
    VoiceProfile(
        voice_id="builtin_vivian",
        name="Кира — Энергичный (женский)",
        source="builtin_qwen",
        description="Яркий выразительный молодой женский тембр для роликов и диалогов.",
        language_hint="ru",
        qwen_speaker_id="Vivian",
        gender="f",
    ),
    VoiceProfile(
        voice_id="builtin_uncle_fu",
        name="Виктор — Глубокий бас",
        source="builtin_qwen",
        description="Низкий выдержанный мужской тембр для трейлеров и характерных ролей.",
        language_hint="ru",
        qwen_speaker_id="Uncle_Fu",
        gender="m",
    ),
    VoiceProfile(
        voice_id="builtin_sohee",
        name="София — Лирический (женский)",
        source="builtin_qwen",
        description="Эмоционально пластичный женский голос для художественных сцен.",
        language_hint="ru",
        qwen_speaker_id="Sohee",
        gender="f",
    ),
    VoiceProfile(
        voice_id="builtin_chatterbox_default",
        name="Студийный базовый (Chatterbox V3)",
        source="builtin_chatterbox",
        description="Встроенный многоязычный референс Chatterbox Multilingual V3.",
        language_hint="ru",
    ),
)


def _load_studio_voices() -> tuple[VoiceProfile, ...]:
    """
    Русские голоса студии: у каждого персонажа записан образец на каждую эмоцию.
    Образцы лежат рядом с кодом; во встроенном в ноутбук резервном пакете их нет, тогда список пуст.
    """
    try:
        catalog = json.loads((STUDIO_VOICES_DIR / "voices.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    voices: list[VoiceProfile] = []
    for item in catalog:
        folder = STUDIO_VOICES_DIR / item["id"]
        samples = {e: str(folder / f"{e}.flac") for e in item["texts"] if (folder / f"{e}.flac").exists()}
        if "calm" not in samples:
            continue
        voices.append(
            VoiceProfile(
                voice_id=f"studio_{item['id']}",
                name=item["name"],
                source="builtin_studio",
                description=item["description"],
                language_hint="ru",
                reference_wav=samples["calm"],
                reference_text=item["texts"]["calm"],
                emotion_samples=samples,
                emotion_texts={e: item["texts"][e] for e in samples},
                gender=item["gender"],
                style=item["style"],
            )
        )
    return tuple(voices)


BUILTIN_VOICES = _load_studio_voices() + BUILTIN_VOICES


class VoiceLibrary:
    """Постоянная библиотека встроенных, созданных (Voice Design) и клонированных голосов."""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self.voices_dir = self.config.voices_dir
        self.voices_dir.mkdir(parents=True, exist_ok=True)

    def list_voices(self, engine: str | None = None) -> list[VoiceProfile]:
        voices: list[VoiceProfile] = list(BUILTIN_VOICES)
        custom: list[VoiceProfile] = []
        for meta_file in sorted(self.voices_dir.glob("*/profile.json")):
            profile = self._read_profile(meta_file)
            if profile is not None:
                custom.append(profile)
        custom.sort(key=lambda v: v.created_at, reverse=True)
        all_voices = custom + voices

        if engine is None:
            return all_voices
        if engine == "qwen_custom":
            return [v for v in all_voices if v.supports_qwen_custom]
        if engine == "qwen_base":
            return [v for v in all_voices if v.has_reference_audio]
        if engine == "chatterbox_v3":
            return [
                v for v in all_voices
                if v.has_reference_audio or v.source == "builtin_chatterbox"
            ]
        return all_voices

    def suggest_voice(self, text: str, *, engine: str | None = None) -> VoiceProfile:
        """Подбирает встроенный голос под содержание текста и пол рассказчика."""
        voices = [v for v in self.list_voices(engine) if v.source.startswith("builtin_")]
        voices = [v for v in voices if v.style] or voices
        if not voices:
            raise ValueError("Для этого движка нет встроенных голосов. Выберите голос из списка.")
        gender, style = speaker_gender(text), text_style(text)

        def score(voice: VoiceProfile) -> int:
            return 2 * (gender is not None and voice.gender == gender) + (voice.style == style)

        return max(voices, key=score)

    def cast_characters(
        self,
        characters: list[str],
        available: list[VoiceProfile],
        existing: dict[str, str] | None = None,
        genders: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Раздаёт персонажам разные голоса подходящего пола, сохраняя уже сделанный выбор."""
        valid_ids = {v.voice_id for v in available}
        cast = {c: v for c, v in (existing or {}).items() if c in characters and v in valid_ids}
        usage = {vid: list(cast.values()).count(vid) for vid in valid_ids}
        for name in characters:
            if name in cast:
                continue
            gender = (genders or {}).get(name) or character_gender(name)
            pool = [v for v in available if gender and v.gender == gender] or available
            chosen = min(pool, key=lambda v: usage[v.voice_id])
            cast[name] = chosen.voice_id
            usage[chosen.voice_id] += 1
        return {name: cast[name] for name in characters}

    def get_voice(self, voice_id: str) -> VoiceProfile:
        for b in BUILTIN_VOICES:
            if b.voice_id == voice_id:
                return b
        meta = self.voices_dir / voice_id / "profile.json"
        profile = self._read_profile(meta)
        if profile is None:
            raise KeyError(f"Голос «{voice_id}» не найден в библиотеке.")
        return profile

    def add_cloned_voice(
        self,
        *,
        name: str,
        sample_audio_path: str | Path,
        consent_confirmed: bool,
        reference_text: str = "",
        description: str = "",
        language_hint: str = "ru",
        denoise: bool = True,
        auto_trim_over_30s: bool = True,
    ) -> tuple[VoiceProfile, CloneSampleReport]:
        """
        Создаёт клонированный голос из образца 5–30 сек с обязательным подтверждением согласия
        и автоочисткой фонового шума.
        """
        if not consent_confirmed:
            raise ConsentRequiredError(
                "Клонирование заблокировано: необходимо отметить галочку "
                "«Это мой голос или есть разрешение»."
            )
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Укажите название голоса для сохранения в библиотеку.")

        self.config.require_disk_space()
        voice_id = "clone_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        v_dir = self.voices_dir / voice_id
        v_dir.mkdir(parents=True, exist_ok=True)
        ref_dst = v_dir / "reference.wav"

        try:
            report = prepare_clone_reference(
                sample_audio_path,
                ref_dst,
                target_sr=self.config.default_sample_rate,
                denoise=denoise,
                auto_trim_over_30s=auto_trim_over_30s,
            )
            profile = VoiceProfile(
                voice_id=voice_id,
                name=clean_name,
                source="cloned",
                description=description.strip() or f"Клонированный голос ({report.cleaned_duration_sec:.1f} сек)",
                language_hint=language_hint,
                reference_wav=str(report.cleaned_path),
                reference_text=reference_text.strip(),
                consent_confirmed=True,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                emotion_samples={"calm": str(report.cleaned_path)},
            )
            self._write_profile(profile)
            return profile, report
        except Exception:
            shutil.rmtree(v_dir, ignore_errors=True)
            raise

    def add_designed_voice(
        self,
        *,
        name: str,
        generated_wav_path: str | Path,
        reference_text: str,
        design_prompt: str,
        language_hint: str = "ru",
    ) -> VoiceProfile:
        """Сохраняет выбранный пользователем вариант из Voice Design в библиотеку на Google Drive."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Укажите название созданного голоса.")
        src = Path(generated_wav_path)
        if not src.exists():
            raise FileNotFoundError(f"Аудиофайл выбранного варианта не найден: {src}")

        self.config.require_disk_space()
        voice_id = "design_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        v_dir = self.voices_dir / voice_id
        v_dir.mkdir(parents=True, exist_ok=True)
        ref_dst = v_dir / "reference.wav"
        shutil.copy2(src, ref_dst)

        profile = VoiceProfile(
            voice_id=voice_id,
            name=clean_name,
            source="designed",
            description=design_prompt.strip()[:160],
            language_hint=language_hint,
            reference_wav=str(ref_dst),
            reference_text=reference_text.strip(),
            design_prompt=design_prompt.strip(),
            consent_confirmed=True,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            emotion_samples={"calm": str(ref_dst)},
        )
        self._write_profile(profile)
        return profile

    def set_emotion_sample(
        self,
        voice_id: str,
        emotion: str,
        sample_audio_path: str | Path,
        *,
        reference_text: str = "",
        consent_confirmed: bool = True,
        denoise: bool = True,
    ) -> VoiceProfile:
        """Привязывает эмоциональный образец (спокойный, злой, грустный, радостный, шёпот) к персонажу."""
        if not consent_confirmed:
            raise ConsentRequiredError(
                "Добавление голосового образца заблокировано: отметьте галочку "
                "«Это мой голос или есть разрешение»."
            )
        if emotion not in SUPPORTED_EMOTION_SLOTS:
            raise ValueError(
                f"Неизвестная эмоция «{emotion}». Допустимы: {', '.join(SUPPORTED_EMOTION_SLOTS)}"
            )
        profile = self.get_voice(voice_id)
        if profile.source.startswith("builtin_"):
            raise ValueError("Эмоциональные образцы добавляются к пользовательским или клонированным голосам.")

        v_dir = self.voices_dir / voice_id
        emo_dst = v_dir / f"emotion_{emotion}.wav"
        prepare_clone_reference(
            sample_audio_path,
            emo_dst,
            target_sr=self.config.default_sample_rate,
            denoise=denoise,
            auto_trim_over_30s=True,
            min_seconds=3.0,
        )
        profile.emotion_samples[emotion] = str(emo_dst)
        if reference_text.strip():
            profile.emotion_texts[emotion] = reference_text.strip()
        elif emotion == "calm" and profile.reference_text and "calm" not in profile.emotion_texts:
            profile.emotion_texts["calm"] = profile.reference_text
        self._write_profile(profile)
        return profile

    def delete_voice(self, voice_id: str) -> bool:
        if any(b.voice_id == voice_id for b in BUILTIN_VOICES):
            raise ValueError("Встроенные студийные голоса нельзя удалить.")
        v_dir = self.voices_dir / voice_id
        if not v_dir.exists():
            return False
        shutil.rmtree(v_dir)
        return True

    def _write_profile(self, profile: VoiceProfile) -> None:
        v_dir = self.voices_dir / profile.voice_id
        v_dir.mkdir(parents=True, exist_ok=True)
        meta = v_dir / "profile.json"
        tmp = meta.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(asdict(profile), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(meta)

    @staticmethod
    def _read_profile(meta_path: Path) -> VoiceProfile | None:
        if not meta_path.exists():
            return None
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            v_dir = meta_path.parent
            ref_wav = data.get("reference_wav")
            # Перепривязываем относительный путь, если папка Google Drive открыта в новой сессии
            if ref_wav and not Path(ref_wav).exists():
                candidate = v_dir / Path(ref_wav).name
                if candidate.exists():
                    data["reference_wav"] = str(candidate)
            emo_map = data.get("emotion_samples") or {}
            fixed_emo: dict[str, str] = {}
            for emo_k, emo_p in emo_map.items():
                if emo_p and not Path(emo_p).exists():
                    cand_e = v_dir / Path(emo_p).name
                    fixed_emo[emo_k] = str(cand_e) if cand_e.exists() else emo_p
                else:
                    fixed_emo[emo_k] = emo_p
            data["emotion_samples"] = fixed_emo
            return VoiceProfile(**data)
        except Exception:
            return None
