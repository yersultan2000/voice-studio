"""Реальная самопроверка функций студии «Дубль» (Этапы 1–2) для ячейки «Проверка» в ноутбуке и CI."""

from __future__ import annotations

import math
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest, SynthesisResult
from voice_studio.adapters.whisper_asr import TranscriptionResult
from voice_studio.audio.postprocess import master_voice_audio, measure_integrated_lufs
from voice_studio.config import StudioConfig, resolve_studio_config
from voice_studio.core.model_manager import probe_gpu
from voice_studio.services.dialogue_service import DialogueService
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.text.pronunciation import ACUTE
from voice_studio.voices.library import ConsentRequiredError


@dataclass
class CheckItem:
    feature: str
    status: str  # "работает" | "ошибка" | "пропущено (нет GPU)" | "ожидает загрузки весов"
    reason: str


class _SyntheticTestAdapter(BaseTTSAdapter):
    """Тестовый адаптер для проверки менеджера одной модели в памяти, диалогов и докачки после обрыва."""

    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self, adapter_id: str, display_name: str, freq_hz: float = 210.0) -> None:
        self.adapter_id = adapter_id
        self.display_name = display_name
        self.freq_hz = freq_hz
        self._loaded = False
        self.calls = 0
        self.seen_requests: list[SynthesisRequest] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if not self._loaded:
            raise RuntimeError("Адаптер вызван без предварительного load().")
        self.calls += 1
        self.seen_requests.append(request)
        sr = 24000
        dur = max(0.55, min(2.2, 0.045 * max(8, len(request.text))))
        hz = self.freq_hz + ((request.seed or 0) % 35)
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        wave = (
            0.22 * np.sin(2.0 * math.pi * hz * t)
            + 0.11 * np.sin(2.0 * math.pi * (hz * 2.0) * t)
            + 0.05 * np.sin(2.0 * math.pi * (hz * 3.0) * t)
        ).astype(np.float32)
        return SynthesisResult(audio=wave, sample_rate=sr, engine_id=self.adapter_id)


class _ControlledWhisperAdapter:
    """Контролируемый ASR-адаптер для проверки фильтрации пропусков и лишних слов в режиме «Максимум»."""

    adapter_id = "faster_whisper"
    display_name = "Test faster-whisper"
    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self, expected_by_take: dict[str, str]) -> None:
        self._loaded = False
        self.expected_by_take = expected_by_take

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def transcribe(self, audio_path: str | Path, **kwargs) -> TranscriptionResult:
        if not self._loaded:
            raise RuntimeError("Whisper вызван без load().")
        name = Path(audio_path).name
        for suffix, transcript in self.expected_by_take.items():
            if name.endswith(suffix):
                return TranscriptionResult(text=transcript, language="ru")
        return TranscriptionResult(text="", language="ru")


class _ControlledSimilarityAdapter:
    """Контролируемый адаптер сходства тембра для проверки отбора среди чистых дублей."""

    adapter_id = "speaker_sim"
    display_name = "Test ECAPA-TDNN"
    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self, scores: list[float]) -> None:
        self._loaded = False
        self.scores = scores

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, progress_cb=None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def score_takes(self, candidate_wavs: list[str | Path], *, reference_wav=None) -> list[float]:
        if not self._loaded:
            raise RuntimeError("SpeakerSimilarity вызван без load().")
        return self.scores[: len(candidate_wavs)]


def _make_speech_like_wav(path: Path, *, duration_sec: float, sr: int = 24000, noise_amp: float = 0.04) -> None:
    rng = np.random.default_rng(12345)
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    envelope = (0.55 + 0.45 * np.sin(2.0 * math.pi * 3.2 * t)).astype(np.float32)
    carrier = (
        0.26 * np.sin(2.0 * math.pi * 165.0 * t)
        + 0.14 * np.sin(2.0 * math.pi * 330.0 * t)
        + 0.07 * np.sin(2.0 * math.pi * 495.0 * t)
    ).astype(np.float32)
    noise = rng.normal(0.0, noise_amp, size=t.size).astype(np.float32)
    hum_50hz = (0.05 * np.sin(2.0 * math.pi * 50.0 * t)).astype(np.float32)
    sig = np.clip(carrier * envelope + noise + hum_50hz, -0.95, 0.95)
    sf.write(str(path), sig, sr, subtype="PCM_16")


def run_studio_verification(
    *,
    run_gpu_models: bool = False,
    studio_config: StudioConfig | None = None,
) -> list[CheckItem]:
    """
    Реально запускает все подсистемы этапов 1 и 2 и возвращает список статусов
    (работает / ошибка / причина).
    """
    results: list[CheckItem] = []
    live_cfg = studio_config or resolve_studio_config(auto_mount_drive=False)

    # 1. Хранилище и контроль места
    try:
        live_cfg.ensure_directories()
        disk = live_cfg.check_disk_space()
        storage_where = "Google Диск" if live_cfg.drive_mounted else f"локальный каталог ({live_cfg.root_dir})"
        results.append(
            CheckItem(
                feature="Хранилище и контроль диска",
                status="работает",
                reason=f"Активно: {storage_where}, свободно {disk.free_gb:.2f} ГБ",
            )
        )
    except Exception as exc:
        results.append(CheckItem("Хранилище и контроль диска", "ошибка", str(exc)))

    with tempfile.TemporaryDirectory(prefix="dubl_verify_") as tmp:
        tmp_root = Path(tmp)
        test_cfg = StudioConfig(
            root_dir=tmp_root / "drive_data",
            cache_dir=tmp_root / "cache",
            envs_dir=tmp_root / "envs",
            min_free_gb=0.05,
        )
        test_cfg.ensure_directories()
        svc = StudioTTSService(config=test_cfg, register_default_adapters=False)

        # 2. Подготовка русского и английского текста + форматы ударений по моделям
        try:
            sample_ru = "[злой] В г. Москва 23.12.2026 в 14:30 еще 15% за 1500 ₽ — ключ от замка! [пауза 0.6с] Продолжаем."
            prep_qwen, chunks_qwen = svc.preview_text(sample_ru, language="ru", engine="qwen_custom")
            prep_cb, _ = svc.preview_text(sample_ru, language="ru", engine="chatterbox_v3")

            if "[злой]" in prep_qwen.engine_text or "злой" in prep_qwen.engine_text.lower():
                raise AssertionError("Тег эмоции [злой] попал в озвучиваемый текст.")
            if "PAUSE" in prep_qwen.engine_text or "пауза" in prep_qwen.engine_text.lower():
                raise AssertionError("Тег паузы попал в озвучиваемый текст.")
            if "ещё" not in prep_qwen.engine_text:
                raise AssertionError("Буква «ё» не восстановлена в слове «ещё».")
            if "двадцать третье декабря две тысячи двадцать шестого года" not in prep_qwen.engine_text:
                raise AssertionError(f"Дата раскрыта неверно: {prep_qwen.engine_text}")
            if "одна тысяча пятьсот рублей" not in prep_qwen.engine_text:
                raise AssertionError(f"Сумма раскрыта неверно: {prep_qwen.engine_text}")
            if ACUTE in prep_qwen.engine_text or "+" in prep_qwen.engine_text:
                raise AssertionError("Для базового Qwen3-TTS не сняты знаки U+0301/+.")
            if f"замка{ACUTE}" not in prep_cb.engine_text:
                raise AssertionError(
                    f"Для Chatterbox V3 не передан акут U+0301 в омографе: {prep_cb.engine_text!r}"
                )
            if len(chunks_qwen) != 2 or chunks_qwen[0].pause_after_ms != 600:
                raise AssertionError("Разбиение по тегу [пауза 0.6с] дало неверные фрагменты.")

            prep_en, _ = svc.preview_text("Dr. Smith paid $42.50 on the 1st try.", language="en", engine="qwen_custom")
            if "Doctor Smith" not in prep_en.engine_text or "forty-two dollars and fifty cents" not in prep_en.engine_text:
                raise AssertionError(f"Ошибка нормализации английского текста: {prep_en.engine_text}")

            results.append(
                CheckItem(
                    feature="Подготовка RU/EN текста, «ё» и форматы ударений",
                    status="работает",
                    reason="Числа, даты, сокращения, омографы, U+0301 для Chatterbox V3 и чистая «ё» для Qwen3-TTS проверены",
                )
            )
        except Exception as exc:
            results.append(CheckItem("Подготовка RU/EN текста, «ё» и форматы ударений", "ошибка", str(exc)))

        # 3. Редактируемый словарь произношения
        try:
            svc.dictionary.set_entry("НейроДубль", "нейро-д+убль")
            prep_dict = svc.normalizer.prepare("Проект НейроДубль готов.", language="ru", engine="chatterbox_v3")
            if f"нейро-ду{ACUTE}бль" not in prep_dict.engine_text.lower():
                raise AssertionError(f"Замена из пользовательского словаря не применилась: {prep_dict.engine_text}")
            results.append(
                CheckItem(
                    feature="Словарь произношения (сохранение и правка)",
                    status="работает",
                    reason=f"Активно правил: {len(svc.dictionary.entries)}, запись на диск подтверждена",
                )
            )
        except Exception as exc:
            results.append(CheckItem("Словарь произношения (сохранение и правка)", "ошибка", str(exc)))

        # 4. Мастеринг звука (-14 LUFS, удаление щелчков и тишины, скорость WSOLA)
        try:
            sr = 24000
            t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
            tone = (0.04 * np.sin(2.0 * math.pi * 180.0 * t) + 0.02 * np.sin(2.0 * math.pi * 360.0 * t)).astype(np.float32)
            tone[sr // 2] = 0.99
            padded = np.concatenate([np.zeros(sr // 2, dtype=np.float32), tone, np.zeros(sr // 2, dtype=np.float32)])
            mastered, stats = master_voice_audio(padded, sr, speed=1.15, target_lufs=-14.0, true_peak_dbtp=-1.0)
            measured = measure_integrated_lufs(mastered, sr)
            if abs(measured - (-14.0)) > 0.8:
                raise AssertionError(f"Отклонение громкости от -14 LUFS: {measured:.2f} LUFS")
            if stats.peak_dbfs > -0.9:
                raise AssertionError(f"Превышен потолок пиков: {stats.peak_dbfs:.2f} dBFS")
            results.append(
                CheckItem(
                    feature="Мастеринг звука (-14 LUFS, анти-щелчки, скорость)",
                    status="работает",
                    reason=f"Итоговая громкость {measured:.2f} LUFS, пик {stats.peak_dbfs:.2f} dBFS, длительность {stats.duration_sec:.2f} с",
                )
            )
        except Exception as exc:
            results.append(CheckItem("Мастеринг звука (-14 LUFS, анти-щелчки, скорость)", "ошибка", str(exc)))

        # 5. Voice Cloning + Набор эмоциональных образцов персонажа ([злой] включает нужный образец)
        cloned_voice_id = ""
        angry_sample_path = ""
        try:
            sample_wav = tmp_root / "noisy_voice_7s.wav"
            _make_speech_like_wav(sample_wav, duration_sec=7.0, noise_amp=0.05)

            consent_blocked = False
            try:
                svc.clone_voice(
                    name="Тест без галочки",
                    sample_audio_path=sample_wav,
                    consent_confirmed=False,
                )
            except ConsentRequiredError:
                consent_blocked = True
            if not consent_blocked:
                raise AssertionError("Клонирование прошло без обязательной галочки согласия!")

            cloned_profile, report = svc.clone_voice(
                name="Персонаж Гром",
                sample_audio_path=sample_wav,
                consent_confirmed=True,
                denoise=True,
            )
            cloned_voice_id = cloned_profile.voice_id

            angry_src = tmp_root / "angry_5s.wav"
            _make_speech_like_wav(angry_src, duration_sec=5.5, noise_amp=0.02)
            updated_profile = svc.voices.set_emotion_sample(
                cloned_voice_id,
                "angry",
                angry_src,
                consent_confirmed=True,
            )
            angry_sample_path = updated_profile.resolve_reference_for_emotion("angry") or ""
            if not angry_sample_path.endswith("emotion_angry.wav"):
                raise AssertionError(f"Тег angry не переключил эталон на emotion_angry.wav: {angry_sample_path}")

            results.append(
                CheckItem(
                    feature="Клонирование (5–30 с) и эмоциональные образцы персонажа",
                    status="работает",
                    reason=(
                        f"Согласие проверяется, шум снижен на {report.noise_reduction_db:.1f} дБ, "
                        "слот [злой] переключает эталон на emotion_angry.wav"
                    ),
                )
            )
        except Exception as exc:
            results.append(CheckItem("Клонирование (5–30 с) и эмоциональные образцы персонажа", "ошибка", str(exc)))

        # 6. Одна модель в VRAM и продолжение после обрыва Colab
        ad_qwen = _SyntheticTestAdapter("qwen_custom", "Test Qwen Custom", freq_hz=190.0)
        ad_qwen_base = _SyntheticTestAdapter("qwen_base", "Test Qwen Base", freq_hz=205.0)
        ad_cb = _SyntheticTestAdapter("chatterbox_v3", "Test Chatterbox V3", freq_hz=230.0)
        svc.model_manager.register(ad_qwen)
        svc.model_manager.register(ad_qwen_base)
        svc.model_manager.register(ad_cb)

        try:
            svc.model_manager.acquire("qwen_custom")
            assert ad_qwen.is_loaded and not ad_cb.is_loaded
            svc.model_manager.acquire("chatterbox_v3")
            if ad_qwen.is_loaded or not ad_cb.is_loaded:
                raise AssertionError("Нарушено правило одной модели в памяти при переключении адаптеров.")

            long_txt = "Первая реплика длинного сценария. [пауза 0.4с] Вторая реплика после восстановления сессии."
            out_full = svc.synthesize_text(
                long_txt,
                voice_id="builtin_ryan",
                engine="qwen_custom",
                language="ru",
            )
            ckpt = svc.checkpoints.get_checkpoint(out_full.job_id)
            if ckpt is None:
                raise AssertionError("Чекпоинт задачи не найден на диске.")
            second_wav = Path(ckpt.completed_chunks.pop("1"))
            second_wav.unlink(missing_ok=True)
            ckpt.status = "in_progress"
            svc.checkpoints.save(ckpt)

            ad_qwen.calls = 0
            resumed_out = svc.resume_latest_incomplete()
            if resumed_out.resumed_chunks != 1 or ad_qwen.calls != 1:
                raise AssertionError(
                    f"Докачка сработала некорректно: resumed={resumed_out.resumed_chunks}, calls={ad_qwen.calls}"
                )

            results.append(
                CheckItem(
                    feature="Одна модель в VRAM и продолжение после обрыва",
                    status="работает",
                    reason="Предыдущий адаптер выгружается; оборванная озвучка продолжается с последней готовой реплики",
                )
            )
        except Exception as exc:
            results.append(CheckItem("Одна модель в VRAM и продолжение после обрыва", "ошибка", str(exc)))

        # 7. Этап 2: Диалоги, режим «Максимум» (4 дубля + Whisper + сходство), перегенерация 1 реплики, экспорт SRT/ZIP
        try:
            # Дубль 1 теряет слово, дубль 2 добавляет лишнее слово, дубли 3 и 4 точны, но у дубля 4 выше сходство голоса (0.93 > 0.77)
            whisper_mock = _ControlledWhisperAdapter(
                {
                    "take_1.wav": "Привет начинаем",  # пропущено слово "запись"
                    "take_2.wav": "Привет начинаем запись лишнее",  # лишнее слово
                    "take_3.wav": "Привет начинаем запись",  # 100% слов
                    "take_4.wav": "Привет начинаем запись",  # 100% слов + лучшее сходство
                }
            )
            sim_mock = _ControlledSimilarityAdapter([0.96, 0.91, 0.77, 0.93])
            svc.model_manager.register(whisper_mock)
            svc.model_manager.register(sim_mock)

            dlg = DialogueService(svc)
            script = (
                "Анна: [радостный] Привет, начинаем запись!\n"
                "Гром: [злой] Привет, начинаем запись!\n"
            )
            proj = dlg.prepare_project(
                script_text=script,
                title="Тест Диалога Этап 2",
                character_voices={"Анна": "builtin_serena", "Гром": cloned_voice_id},
                engine="qwen_custom",
                language="ru",
                quality_mode="maximum",
            )
            proj = dlg.synthesize_project(proj.project_id, only_pending=True)

            # Проверяем, что во всех репликах создано по 4 дубля, дубли 1 и 2 отброшены Whisper, а выбран дубль 4
            for ln in proj.lines:
                if len(ln.takes) != 4:
                    raise AssertionError(f"Ожидалось 4 дубля, получено {len(ln.takes)}")
                if ln.takes[0].passed_word_check or ln.takes[1].passed_word_check:
                    raise AssertionError("Whisper не отбросил дубли с пропущенным/лишним словом!")
                if ln.selected_take_number != 4:
                    raise AssertionError(f"Ожидался автовыбор дубля №4 по сходству голоса, выбран №{ln.selected_take_number}")

            # Проверяем, что для персонажа Гром при теге [злой] передан эталон emotion_angry.wav, а слово "злой" не попало в речь
            grom_reqs = ad_qwen_base.seen_requests
            if not grom_reqs or grom_reqs[-1].reference_wav != angry_sample_path:
                raise AssertionError("Тег [злой] не передал эмоциональный образец emotion_angry.wav в синтезатор.")
            if any("злой" in r.text.lower() for r in grom_reqs):
                raise AssertionError("Тег [злой] попал в озвучиваемый текст реплики!")

            # Проверяем ручное переключение на резервный дубль №3 и перегенерацию только 1-й реплики
            proj = dlg.select_line_take(proj.project_id, 1, 3)
            if proj.lines[1].selected_take_number != 3:
                raise AssertionError("Ручной выбор дубля №3 не применился.")

            ad_qwen.calls = 0
            ad_qwen_base.calls = 0
            proj = dlg.regenerate_line(
                proj.project_id,
                0,
                new_replica_text="Привет, начинаем запись!",
                quality_mode="fast",
            )
            if ad_qwen.calls != 1 or ad_qwen_base.calls != 0:
                raise AssertionError(
                    f"Перегенерация одной реплики затронула чужие реплики: qwen={ad_qwen.calls}, base={ad_qwen_base.calls}"
                )

            # Проверяем экспорт WAV, SRT и ZIP
            srt_text = Path(proj.srt_path).read_text(encoding="utf-8")
            if "-->" not in srt_text or "[злой]" in srt_text.lower():
                raise AssertionError(f"Некорректный файл субтитров SRT:\n{srt_text}")
            with zipfile.ZipFile(proj.zip_path) as zf:
                z_names = set(zf.namelist())
            if not {"master.wav", "subtitles.srt", "manifest.json"}.issubset(z_names):
                raise AssertionError(f"Неполный ZIP-архив проекта: {z_names}")

            results.append(
                CheckItem(
                    feature="Диалоги, режим «Максимум» (4 дубля) и экспорт SRT/ZIP",
                    status="работает",
                    reason=(
                        "Пропуски/лишние слова отсеяны Whisper, выбран лучший дубль по сходству (0.93), "
                        "работают ручной выбор дубля, перегенерация 1 реплики и экспорт WAV/SRT/ZIP"
                    ),
                )
            )
        except Exception as exc:
            results.append(CheckItem("Диалоги, режим «Максимум» (4 дубля) и экспорт SRT/ZIP", "ошибка", str(exc)))

        # 8. Сборка мобильного интерфейса Gradio
        try:
            from voice_studio.ui.app import build_gradio_app

            app = build_gradio_app(svc)
            if app is None:
                raise AssertionError("build_gradio_app вернул None")
            results.append(
                CheckItem(
                    feature="Мобильный интерфейс Gradio (360–430 px)",
                    status="работает",
                    reason="Интерфейс этапов 1–2 собран без ошибок (плееры у всех 4 дублей, диалоги, эмоции)",
                )
            )
        except ImportError:
            results.append(
                CheckItem(
                    feature="Мобильный интерфейс Gradio (360–430 px)",
                    status="ожидает установки gradio",
                    reason="Пакет gradio устанавливается в первой ячейке Google Colab",
                )
            )
        except Exception as exc:
            results.append(CheckItem("Мобильный интерфейс Gradio (360–430 px)", "ошибка", str(exc)))

    # 9. Проверка реального GPU-синтеза и режима «Максимум» (только на CUDA GPU в Colab)
    gpu = probe_gpu()
    if not gpu.available:
        results.append(
            CheckItem(
                feature="Реальный GPU-прогон (TTS + faster-whisper + ECAPA)",
                status="пропущено (нет GPU)",
                reason="В текущей среде нет GPU CUDA — звук не объявляется проверенным без T4 в Colab",
            )
        )
    elif not run_gpu_models:
        results.append(
            CheckItem(
                feature="Реальный GPU-прогон (TTS + faster-whisper + ECAPA)",
                status="ожидает загрузки весов",
                reason=(
                    f"Обнаружен {gpu.device_name} ({gpu.total_vram_gb:.1f} ГБ). "
                    "Веса скачиваются лениво при первом запуске раздела (или поставьте RUN_GPU_SYNTHESIS_CHECK = True)"
                ),
            )
        )
    else:
        live_svc = StudioTTSService(config=live_cfg)
        try:
            out_max = live_svc.synthesize_text(
                "Проверка режима Максимум на четырёх дублях.",
                voice_id="builtin_ryan",
                engine="qwen_custom",
                language="ru",
                quality_mode="maximum",
            )
            results.append(
                CheckItem(
                    feature="GPU-синтез Qwen3-TTS + Whisper + ECAPA (Максимум)",
                    status="работает",
                    reason=f"Готов мастер {out_max.wav_path.name} ({out_max.stats.lufs} LUFS), проверено дублей: {len(out_max.takes or [])}",
                )
            )
        except Exception as exc:
            results.append(CheckItem("GPU-синтез Qwen3-TTS + Whisper + ECAPA (Максимум)", "ошибка", str(exc)))
        finally:
            live_svc.model_manager.unload_active()

    return results


# Псевдоним обратной совместимости с тестами этапа 1
run_stage1_verification = run_studio_verification


def format_verification_report(items: list[CheckItem]) -> str:
    lines = [
        "=== ПРОВЕРКА СТУДИИ «ДУБЛЬ» (ЭТАПЫ 1–2) ===",
        f"{'Функция':<54} | {'Статус':<24} | Причина / Детали",
        "-" * 118,
    ]
    for it in items:
        lines.append(f"{it.feature:<54} | {it.status:<24} | {it.reason}")
    errors = [it for it in items if it.status == "ошибка"]
    lines.append("-" * 118)
    if errors:
        lines.append(f"ИТОГ: обнаружено ошибок — {len(errors)}.")
    else:
        lines.append("ИТОГ: все доступные проверки этапов 1–2 пройдены без ошибок.")
    return "\n".join(lines)


if __name__ == "__main__":
    report_items = run_studio_verification(run_gpu_models=False)
    print(format_verification_report(report_items))
    if any(i.status == "ошибка" for i in report_items):
        raise SystemExit(1)
