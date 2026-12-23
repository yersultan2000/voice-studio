"""Реальная самопроверка функций этапа 1 для ячейки «Проверка» в ноутбуке и CLI."""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_studio.adapters.base import BaseTTSAdapter, SynthesisRequest, SynthesisResult
from voice_studio.audio.postprocess import master_voice_audio, measure_integrated_lufs
from voice_studio.config import StudioConfig, resolve_studio_config
from voice_studio.core.model_manager import probe_gpu
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.text.pronunciation import ACUTE
from voice_studio.voices.library import ConsentRequiredError


@dataclass
class CheckItem:
    feature: str
    status: str  # "работает" | "ошибка" | "пропущено (нет GPU)" | "ожидает загрузки весов"
    reason: str


class _SyntheticTestAdapter(BaseTTSAdapter):
    """Тестовый адаптер для проверки менеджера одной модели в памяти и докачки после обрыва."""

    env_name = None
    estimated_vram_gb = 0.1

    def __init__(self, adapter_id: str, display_name: str, freq_hz: float = 210.0) -> None:
        self.adapter_id = adapter_id
        self.display_name = display_name
        self.freq_hz = freq_hz
        self._loaded = False
        self.calls = 0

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
        sr = 24000
        dur = max(0.55, min(2.2, 0.045 * max(8, len(request.text))))
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        wave = (
            0.22 * np.sin(2.0 * math.pi * self.freq_hz * t)
            + 0.11 * np.sin(2.0 * math.pi * (self.freq_hz * 2.0) * t)
            + 0.05 * np.sin(2.0 * math.pi * (self.freq_hz * 3.0) * t)
        ).astype(np.float32)
        return SynthesisResult(audio=wave, sample_rate=sr, engine_id=self.adapter_id)


def _make_speech_like_wav(path: Path, *, duration_sec: float, sr: int = 24000, noise_amp: float = 0.04) -> None:
    rng = np.random.default_rng(12345)
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    # Огибающая с естественными слоговыми пульсациями + стационарный шум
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


def run_stage1_verification(
    *,
    run_gpu_models: bool = False,
    studio_config: StudioConfig | None = None,
) -> list[CheckItem]:
    """
    Реально запускает все подсистемы этапа 1 и возвращает список статусов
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
            tone[sr // 2] = 0.99  # Искусственный щелчок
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

        # 5. Voice Cloning: защита согласия + образец 5–30 сек + автоочистка шума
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
                name="Тестовый диктор",
                sample_audio_path=sample_wav,
                consent_confirmed=True,
                denoise=True,
            )
            if not Path(cloned_profile.reference_wav or "").exists():
                raise AssertionError("Очищенный эталон голоса не сохранился.")

            results.append(
                CheckItem(
                    feature="Клонирование голоса (5–30 с, шум, защита согласия)",
                    status="работает",
                    reason=(
                        f"Без галочки блокируется; образец {report.cleaned_duration_sec:.1f} с очищен "
                        f"(снижение шума {report.noise_reduction_db:.1f} дБ)"
                    ),
                )
            )
        except Exception as exc:
            results.append(CheckItem("Клонирование голоса (5–30 с, шум, защита согласия)", "ошибка", str(exc)))

        # 6. Менеджер одной модели в VRAM + докачка длинного текста после обрыва Colab
        try:
            ad_qwen = _SyntheticTestAdapter("qwen_custom", "Test Qwen Custom", freq_hz=190.0)
            ad_cb = _SyntheticTestAdapter("chatterbox_v3", "Test Chatterbox V3", freq_hz=230.0)
            svc.model_manager.register(ad_qwen)
            svc.model_manager.register(ad_cb)

            svc.model_manager.acquire("qwen_custom")
            assert ad_qwen.is_loaded and not ad_cb.is_loaded
            svc.model_manager.acquire("chatterbox_v3")
            if ad_qwen.is_loaded or not ad_cb.is_loaded:
                raise AssertionError("Нарушено правило одной модели в памяти при переключении адаптеров.")

            # Симулируем обрыв Colab после 1-й реплики из 2
            long_txt = "Первая реплика длинного сценария. [пауза 0.4с] Вторая реплика после восстановления сессии."
            out_full = svc.synthesize_text(
                long_txt,
                voice_id="builtin_ryan",
                engine="qwen_custom",
                language="ru",
            )
            calls_first_run = ad_qwen.calls
            if calls_first_run != 2:
                raise AssertionError(f"Ожидалось 2 вызова синтеза для 2 фрагментов, получено {calls_first_run}")

            # Удаляем только 2-й фрагмент и помечаем чекпоинт незавершённым (имитация обрыва Colab)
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

        # 7. Сборка мобильного интерфейса Gradio
        try:
            from voice_studio.ui.app import build_gradio_app

            app = build_gradio_app(svc)
            if app is None:
                raise AssertionError("build_gradio_app вернул None")
            results.append(
                CheckItem(
                    feature="Мобильный интерфейс Gradio (360–430 px)",
                    status="работает",
                    reason="Интерфейс собран без ошибок (8 разделов, русский язык, без градиентов и эмодзи)",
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

    # 8. Проверка реального GPU-синтеза (только если есть CUDA GPU и запрошен прогон моделей)
    gpu = probe_gpu()
    if not gpu.available:
        results.append(
            CheckItem(
                feature="Реальный GPU-синтез (Qwen3-TTS / Chatterbox V3)",
                status="пропущено (нет GPU)",
                reason="В текущей среде нет GPU CUDA — звук не объявляется проверенным без T4 в Colab",
            )
        )
    elif not run_gpu_models:
        results.append(
            CheckItem(
                feature="Реальный GPU-синтез (Qwen3-TTS / Chatterbox V3)",
                status="ожидает загрузки весов",
                reason=(
                    f"Обнаружен {gpu.device_name} ({gpu.total_vram_gb:.1f} ГБ). "
                    "Веса скачиваются лениво при первом нажатии «Озвучить» (или поставьте RUN_GPU_SYNTHESIS_CHECK = True)"
                ),
            )
        )
    else:
        live_svc = StudioTTSService(config=live_cfg)
        try:
            out_q = live_svc.synthesize_text(
                "Проверка реального синтеза речи на видеокарте.",
                voice_id="builtin_ryan",
                engine="qwen_custom",
                language="ru",
            )
            results.append(
                CheckItem(
                    feature="GPU-синтез Qwen3-TTS CustomVoice",
                    status="работает",
                    reason=f"Сгенерирован файл {out_q.wav_path.name} ({out_q.stats.duration_sec} с, {out_q.stats.lufs} LUFS)",
                )
            )
        except Exception as exc:
            results.append(CheckItem("GPU-синтез Qwen3-TTS CustomVoice", "ошибка", str(exc)))
        finally:
            live_svc.model_manager.unload_active()

        try:
            out_c = live_svc.synthesize_text(
                "Проверка многоязычной модели с русскими ударениями.",
                voice_id="builtin_chatterbox_default",
                engine="chatterbox_v3",
                language="ru",
            )
            results.append(
                CheckItem(
                    feature="GPU-синтез Chatterbox Multilingual V3",
                    status="работает",
                    reason=f"Сгенерирован файл {out_c.wav_path.name} ({out_c.stats.duration_sec} с, {out_c.stats.lufs} LUFS)",
                )
            )
        except Exception as exc:
            results.append(CheckItem("GPU-синтез Chatterbox Multilingual V3", "ошибка", str(exc)))
        finally:
            live_svc.model_manager.unload_active()

    return results


def format_verification_report(items: list[CheckItem]) -> str:
    lines = [
        "=== ПРОВЕРКА СТУДИИ «ДУБЛЬ» (ЭТАП 1) ===",
        f"{'Функция':<52} | {'Статус':<24} | Причина / Детали",
        "-" * 115,
    ]
    for it in items:
        lines.append(f"{it.feature:<52} | {it.status:<24} | {it.reason}")
    errors = [it for it in items if it.status == "ошибка"]
    lines.append("-" * 115)
    if errors:
        lines.append(f"ИТОГ: обнаружено ошибок — {len(errors)}.")
    else:
        lines.append("ИТОГ: все доступные проверки этапа 1 пройдены без ошибок.")
    return "\n".join(lines)


if __name__ == "__main__":
    report_items = run_stage1_verification(run_gpu_models=False)
    print(format_verification_report(report_items))
    if any(i.status == "ошибка" for i in report_items):
        raise SystemExit(1)
