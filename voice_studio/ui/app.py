"""Одноколоночный мобильный интерфейс Gradio для работы в Google Colab с телефона (360–430 px)."""

from __future__ import annotations

import html
import inspect
from pathlib import Path
from typing import Any

from voice_studio.adapters.base import VoiceDesignCandidate
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.ui.theme import STUDIO_CSS
from voice_studio.voices.library import ConsentRequiredError

ENGINE_CHOICES: list[tuple[str, str]] = [
    ("Qwen3-TTS (Готовые голоса + Клон)", "qwen_custom"),
    ("Chatterbox Multilingual V3 (Экспрессия + Клон)", "chatterbox_v3"),
]

LANGUAGE_CHOICES: list[tuple[str, str]] = [
    ("Автоопределение (RU / EN)", "auto"),
    ("Русский", "ru"),
    ("Английский", "en"),
]


def _status_html(message: str, *, is_error: bool = False) -> str:
    cls = "dubl-status-err" if is_error else "dubl-status-ok"
    safe = html.escape(message).replace("\n", "<br>")
    return f'<div class="{cls}">{safe}</div>'


def _format_telemetry_html(service: StudioTTSService) -> str:
    summary = service.model_manager.status_summary()
    gpu = summary["gpu"]
    drive_disk = summary["drive_disk"]
    active_name = html.escape(str(summary["active_display_name"]))
    gpu_line = (
        f"GPU: {html.escape(gpu.device_name)} ({gpu.used_vram_gb:.1f}/{gpu.total_vram_gb:.1f} ГБ VRAM)"
        if gpu.available
        else "GPU: не обнаружен (режим проверки логики на CPU)"
    )
    storage_kind = "Google Диск" if service.config.drive_mounted else "Локальный диск"
    disk_line = f"{storage_kind}: свободно {drive_disk.free_gb:.1f} ГБ"
    incomplete = service.get_incomplete_checkpoint()
    resume_line = ""
    if incomplete is not None:
        resume_line = (
            f"<br>Незавершённая озвучка: готово {incomplete.completed_count} "
            f"из {incomplete.total_count} реплик (доступно продолжение)"
        )
    return (
        f'<div class="dubl-telemetry">'
        f"{gpu_line}<br>"
        f"Активная модель: {active_name}<br>"
        f"{disk_line}"
        f"{resume_line}"
        f"</div>"
    )


def _voice_choices(service: StudioTTSService, engine: str | None = None) -> list[tuple[str, str]]:
    # Для выбора "qwen_custom" показываем и встроенные тембры Qwen, и клонированные/созданные голоса
    # (сервис сам прозрачно переключает Qwen CustomVoice <-> Qwen Base).
    if engine == "chatterbox_v3":
        voices = service.voices.list_voices("chatterbox_v3")
    else:
        voices = [
            v
            for v in service.voices.list_voices(None)
            if v.supports_qwen_custom or v.has_reference_audio
        ]
    tag_map = {
        "builtin_qwen": "студия",
        "builtin_chatterbox": "база",
        "designed": "дизайн",
        "cloned": "клон",
    }
    return [(f"{v.name} [{tag_map.get(v.source, v.source)}]", v.voice_id) for v in voices]


def _format_history_options(service: StudioTTSService) -> list[tuple[str, str]]:
    entries = service.history.list_entries(limit=60)
    opts: list[tuple[str, str]] = []
    for e in entries:
        snippet = e.raw_text.replace("\n", " ").strip()[:34]
        label = f"{e.created_at[11:19]} | {e.voice_name[:16]} | {snippet}"
        opts.append((label, e.entry_id))
    return opts


def build_gradio_app(service: StudioTTSService | None = None) -> Any:
    """Создаёт одноколоночное приложение Gradio для мобильного экрана 360–430 px."""
    import os

    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    svc = service or StudioTTSService()

    blocks_kwargs: dict[str, Any] = {"title": "ДУБЛЬ — Студия речевого монтажа"}
    if "analytics_enabled" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["analytics_enabled"] = False
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = STUDIO_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        design_candidates_state = gr.State([])

        gr.HTML(
            '<div class="dubl-header">'
            '<h1 class="dubl-title">ДУБЛЬ / РЕЧЕВОЙ МОНТАЖ</h1>'
            '<p class="dubl-subtitle">Открытая студия озвучки | T4 16 ГБ | -14 LUFS</p>'
            "</div>"
        )
        telemetry_box = gr.HTML(_format_telemetry_html(svc))

        with gr.Tabs():
            # 1. ОЗВУЧКА
            with gr.Tab("Озвучка"):
                tts_engine = gr.Dropdown(
                    choices=ENGINE_CHOICES,
                    value="qwen_custom",
                    label="Движок синтеза",
                )
                initial_voices = _voice_choices(svc, "qwen_custom")
                default_voice_val = initial_voices[0][1] if initial_voices else None
                tts_voice = gr.Dropdown(
                    choices=initial_voices,
                    value=default_voice_val,
                    label="Голос",
                )
                tts_lang = gr.Dropdown(
                    choices=LANGUAGE_CHOICES,
                    value="auto",
                    label="Язык текста",
                )
                tts_text = gr.Textbox(
                    lines=6,
                    label="Текст для озвучки",
                    placeholder=(
                        "Введите текст на русском или английском. "
                        "Ударение можно ставить знаком + перед гласной (з+амок, зам+ок), "
                        "паузу — тегом [пауза 0.6с]."
                    ),
                )

                with gr.Accordion("Параметры подачи и звука", open=False):
                    tts_speed = gr.Slider(
                        minimum=0.6,
                        maximum=1.5,
                        value=1.0,
                        step=0.05,
                        label="Скорость речи (без сдвига тона)",
                    )
                    tts_pause = gr.Slider(
                        minimum=100,
                        maximum=900,
                        value=280,
                        step=20,
                        label="Пауза между предложениями (мс)",
                    )
                    tts_stability = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.65,
                        step=0.05,
                        label="Стабильность",
                    )
                    tts_expressiveness = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.50,
                        step=0.05,
                        label="Выразительность",
                    )
                    tts_style = gr.Textbox(
                        lines=2,
                        label="Режиссёрская задача (для Qwen3-TTS)",
                        placeholder="Например: спокойная документальная подача, негромко и уверенно",
                    )
                    tts_restore_yo = gr.Checkbox(
                        value=True,
                        label="Автоматически восстанавливать букву «ё»",
                    )
                    tts_use_dict = gr.Checkbox(
                        value=True,
                        label="Применять словарь произношения и ударений",
                    )
                    tts_export_mp3 = gr.Checkbox(
                        value=True,
                        label="Дополнительно подготовить MP3 (192 кбит/с)",
                    )

                btn_preview_text = gr.Button("Проверить подготовку текста и ударения", variant="secondary")
                tts_prepared_preview = gr.Textbox(
                    lines=3,
                    label="Подготовленный текст (предпросмотр ударений и чисел)",
                    interactive=False,
                )

                btn_synthesize = gr.Button("Озвучить текст (режим «Быстро»)", variant="primary")
                btn_resume = gr.Button("Продолжить незавершённую озвучку после обрыва", variant="secondary")

                tts_status = gr.HTML("")
                tts_audio_out = gr.Audio(
                    label="Готовая мастер-дорожка (WAV, -14 LUFS)",
                    type="filepath",
                )
                tts_mp3_file = gr.File(
                    label="Скачать MP3",
                    visible=False,
                )

            # 2. ДИАЛОГ (Этап 2)
            with gr.Tab("Диалог"):
                gr.HTML(
                    '<div class="dubl-stage-note">'
                    "<strong>Этап 2 — Многоголосые диалоги и режим «Максимум»</strong><br>"
                    "Разбор сценария «Имя: [эмоция] реплика», перегенерация отдельной реплики, "
                    "наборы эмоциональных образцов и автоотбор лучшего из 4 дублей через Whisper "
                    "подключаются на этапе 2 без заглушек."
                    "</div>"
                )

            # 3. ГОЛОСА (Voice Design, Voice Cloning, Библиотека)
            with gr.Tab("Голоса"):
                with gr.Tabs():
                    with gr.Tab("Клонирование"):
                        clone_name = gr.Textbox(
                            label="Название нового голоса",
                            placeholder="Например: Мой голос — студийный",
                        )
                        clone_lang = gr.Dropdown(
                            choices=[("Русский", "ru"), ("Английский", "en")],
                            value="ru",
                            label="Основной язык образца",
                        )
                        clone_audio_in = gr.Audio(
                            label="Образец голоса (5–30 секунд, микрофон или файл)",
                            type="filepath",
                        )
                        clone_ref_text = gr.Textbox(
                            lines=2,
                            label="Текст произнесённой фразы (повышает точность Qwen3-TTS Base)",
                            placeholder="Необязательно, но рекомендуется вписать точный текст записи",
                        )
                        clone_denoise = gr.Checkbox(
                            value=True,
                            label="Автоочистка фонового шума и гула (80 Гц + спектральный фильтр)",
                        )
                        clone_consent = gr.Checkbox(
                            value=False,
                            label="Это мой голос или есть разрешение",
                        )
                        btn_clone_save = gr.Button("Очистить образец и сохранить голос", variant="primary")
                        clone_status = gr.HTML("")
                        clone_cleaned_preview = gr.Audio(
                            label="Очищенный эталон (сохранён на Google Диск)",
                            type="filepath",
                        )

                    with gr.Tab("Дизайн голоса"):
                        design_lang = gr.Dropdown(
                            choices=[("Русский", "ru"), ("Английский", "en")],
                            value="ru",
                            label="Язык пробы",
                        )
                        design_prompt = gr.Textbox(
                            lines=3,
                            label="Описание тембра и характера",
                            placeholder=(
                                "Например: Мужской голос 35 лет, низкий мягкий баритон, "
                                "спокойная документальная манера без пафоса"
                            ),
                        )
                        design_sample_text = gr.Textbox(
                            lines=2,
                            label="Пробная реплика (можно оставить пустой)",
                        )
                        btn_design_run = gr.Button("Создать 3 варианта голоса", variant="primary")
                        design_status = gr.HTML("")

                        design_audio_1 = gr.Audio(label="Вариант 1 — Точный баланс", type="filepath")
                        design_audio_2 = gr.Audio(label="Вариант 2 — Мягкий ближний тембр", type="filepath")
                        design_audio_3 = gr.Audio(label="Вариант 3 — Выразительный плотный", type="filepath")

                        design_pick = gr.Radio(
                            choices=[
                                ("Вариант 1", 1),
                                ("Вариант 2", 2),
                                ("Вариант 3", 3),
                            ],
                            value=1,
                            label="Какой вариант сохранить в библиотеку",
                        )
                        design_save_name = gr.Textbox(
                            label="Имя для сохранения голоса",
                            placeholder="Например: Документальный баритон",
                        )
                        btn_design_save = gr.Button("Сохранить выбранный вариант", variant="secondary")

                    with gr.Tab("Библиотека"):
                        lib_dropdown = gr.Dropdown(
                            choices=_voice_choices(svc, None),
                            value=default_voice_val,
                            label="Голоса в библиотеке",
                        )
                        lib_info = gr.Textbox(
                            lines=3,
                            label="Сведения о профиле",
                            interactive=False,
                        )
                        lib_ref_player = gr.Audio(
                            label="Эталонный образец голоса",
                            type="filepath",
                        )
                        btn_lib_refresh = gr.Button("Обновить список голосов", variant="secondary")
                        btn_lib_delete = gr.Button("Удалить выбранный пользовательский голос", variant="stop")
                        lib_status = gr.HTML("")

            # 4. ИЗМЕНИТЬ ГОЛОС (Этап 3)
            with gr.Tab("Изменить голос"):
                gr.HTML(
                    '<div class="dubl-stage-note">'
                    "<strong>Этап 3 — Voice Changer, Voice Isolator и распознавание</strong><br>"
                    "Конверсия записи другим голосом с сохранением интонации (Chatterbox VC / OpenVoice V2), "
                    "отделение голоса от музыки (Mel-Band-RoFormer / Demucs) и расшифровка faster-whisper в SRT "
                    "подключаются на этапе 3."
                    "</div>"
                )

            # 5. ДУБЛЯЖ (Этап 4)
            with gr.Tab("Дубляж"):
                gr.HTML(
                    '<div class="dubl-stage-note">'
                    "<strong>Этап 4 — Полный конвейер дубляжа видео</strong><br>"
                    "Распознавание видео, редактируемый перевод с укладкой по времени и сборка готового видео "
                    "подключаются на этапе 4."
                    "</div>"
                )

            # 6. ЗВУКИ И МУЗЫКА (Этап 5)
            with gr.Tab("Звуки и музыка"):
                gr.HTML(
                    '<div class="dubl-stage-note">'
                    "<strong>Этап 5 — Звуковые эффекты и музыка по описанию</strong><br>"
                    "Генерация SFX (MOSS-SoundEffect v2.0, Apache-2.0) и музыки (ACE-Step, Apache-2.0) "
                    "подключается на этапе 5."
                    "</div>"
                )

            # 7. ИНСТРУМЕНТЫ (Словарь произношения + Память и Диск)
            with gr.Tab("Инструменты"):
                gr.Markdown("### Словарь произношения и ударений (Google Диск)")
                dict_editor = gr.Textbox(
                    lines=10,
                    value=svc.dictionary.to_editable_text(),
                    label="Правила в формате «слово = произношение / уд+арение»",
                )
                btn_dict_save = gr.Button("Сохранить словарь произношения", variant="primary")
                btn_dict_reset = gr.Button("Сбросить к базовому словарю студии", variant="secondary")
                dict_status = gr.HTML("")

                gr.Markdown("### Управление видеопамятью (VRAM) и диском")
                btn_unload_vram = gr.Button("Выгрузить активную модель из памяти GPU", variant="secondary")
                btn_refresh_sys = gr.Button("Обновить состояние памяти и Google Диска", variant="secondary")
                sys_status = gr.HTML("")

            # 8. ИСТОРИЯ
            with gr.Tab("История"):
                hist_dropdown = gr.Dropdown(
                    choices=_format_history_options(svc),
                    label="Последние записи на Google Диске",
                )
                btn_hist_refresh = gr.Button("Обновить историю", variant="secondary")
                hist_audio = gr.Audio(label="Прослушать запись из истории", type="filepath")
                hist_details = gr.Textbox(lines=4, label="Параметры генерации", interactive=False)

        # --- Обработчики событий ---

        def _on_engine_change(engine_val: str) -> Any:
            choices = _voice_choices(svc, engine_val)
            val = choices[0][1] if choices else None
            return gr.update(choices=choices, value=val)

        tts_engine.change(_on_engine_change, inputs=[tts_engine], outputs=[tts_voice])

        def _on_preview_text(
            raw_txt: str,
            lang_val: str,
            eng_val: str,
            yo_val: bool,
            dict_val: bool,
            pause_val: int,
        ) -> tuple[str, str]:
            try:
                prepared, chunks = svc.preview_text(
                    raw_txt,
                    language=lang_val,
                    engine=eng_val,
                    restore_yo=yo_val,
                    apply_dictionary=dict_val,
                    sentence_pause_ms=int(pause_val),
                )
                lines = [
                    f"[{c.index + 1}/{len(chunks)}] {c.inspector_text}"
                    + (f"  (пауза {c.pause_after_ms} мс)" if c.pause_after_ms else "")
                    for c in chunks
                ]
                return (
                    "\n".join(lines),
                    _status_html(
                        f"Текст подготовлен: язык {prepared.language.upper()}, фрагментов: {len(chunks)}."
                    ),
                )
            except Exception as exc:
                return "", _status_html(str(exc), is_error=True)

        btn_preview_text.click(
            _on_preview_text,
            inputs=[tts_text, tts_lang, tts_engine, tts_restore_yo, tts_use_dict, tts_pause],
            outputs=[tts_prepared_preview, tts_status],
        )

        def _on_synthesize(
            raw_txt: str,
            voice_val: str,
            eng_val: str,
            lang_val: str,
            speed_val: float,
            pause_val: int,
            stab_val: float,
            expr_val: float,
            style_val: str,
            yo_val: bool,
            dict_val: bool,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[str | None, Any, str, str, str, Any]:
            try:
                if not voice_val:
                    raise ValueError("Выберите голос из списка.")
                out = svc.synthesize_text(
                    raw_txt,
                    voice_id=voice_val,
                    engine=eng_val,
                    language=lang_val,
                    speed=float(speed_val),
                    sentence_pause_ms=int(pause_val),
                    stability=float(stab_val),
                    expressiveness=float(expr_val),
                    style_instruct=style_val,
                    restore_yo=bool(yo_val),
                    apply_dictionary=bool(dict_val),
                    export_mp3=bool(mp3_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                resume_note = (
                    f", восстановлено из чекпоинта: {out.resumed_chunks}/{out.total_chunks}"
                    if out.resumed_chunks
                    else ""
                )
                msg = (
                    f"Готово: {out.stats.duration_sec:.1f} сек | "
                    f"Громкость {out.stats.lufs:.1f} LUFS | Пик {out.stats.peak_dbfs:.1f} dBFS | "
                    f"Фрагментов: {out.total_chunks}{resume_note}"
                )
                mp3_upd = (
                    gr.update(value=str(out.mp3_path), visible=True)
                    if out.mp3_path and out.mp3_path.exists()
                    else gr.update(value=None, visible=False)
                )
                return (
                    str(out.wav_path),
                    mp3_upd,
                    out.prepared.inspector_text,
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return (
                    None,
                    gr.update(value=None, visible=False),
                    "",
                    _status_html(f"Ошибка озвучки: {exc}", is_error=True),
                    _format_telemetry_html(svc),
                    gr.update(),
                )

        btn_synthesize.click(
            _on_synthesize,
            inputs=[
                tts_text,
                tts_voice,
                tts_engine,
                tts_lang,
                tts_speed,
                tts_pause,
                tts_stability,
                tts_expressiveness,
                tts_style,
                tts_restore_yo,
                tts_use_dict,
                tts_export_mp3,
            ],
            outputs=[
                tts_audio_out,
                tts_mp3_file,
                tts_prepared_preview,
                tts_status,
                telemetry_box,
                hist_dropdown,
            ],
        )

        def _on_resume(
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[str | None, Any, str, str, Any]:
            try:
                out = svc.resume_latest_incomplete(
                    export_mp3=bool(mp3_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                mp3_upd = (
                    gr.update(value=str(out.mp3_path), visible=True)
                    if out.mp3_path and out.mp3_path.exists()
                    else gr.update(value=None, visible=False)
                )
                msg = (
                    f"Озвучка успешно продолжена и завершена: {out.stats.duration_sec:.1f} сек | "
                    f"Восстановлено готовых реплик: {out.resumed_chunks} из {out.total_chunks} | "
                    f"{out.stats.lufs:.1f} LUFS"
                )
                return (
                    str(out.wav_path),
                    mp3_upd,
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return (
                    None,
                    gr.update(value=None, visible=False),
                    _status_html(str(exc), is_error=True),
                    _format_telemetry_html(svc),
                    gr.update(),
                )

        btn_resume.click(
            _on_resume,
            inputs=[tts_export_mp3],
            outputs=[tts_audio_out, tts_mp3_file, tts_status, telemetry_box, hist_dropdown],
        )

        def _on_clone_save(
            name_val: str,
            lang_val: str,
            audio_path: str | None,
            ref_txt: str,
            denoise_val: bool,
            consent_val: bool,
            curr_engine: str,
        ) -> tuple[str, str | None, Any, Any, str]:
            try:
                if not audio_path:
                    raise ValueError("Загрузите или запишите образец голоса длительностью 5–30 секунд.")
                profile, report = svc.clone_voice(
                    name=name_val,
                    sample_audio_path=audio_path,
                    consent_confirmed=bool(consent_val),
                    reference_text=ref_txt,
                    language=lang_val,
                    denoise=bool(denoise_val),
                )
                trim_note = " (автоматически выбран лучший фрагмент 30 сек)" if report.was_trimmed_to_30s else ""
                msg = (
                    f"Голос «{profile.name}» сохранён на Google Диск. "
                    f"Длительность эталона: {report.cleaned_duration_sec:.1f} сек{trim_note}, "
                    f"снижение шума: {report.noise_reduction_db:.1f} дБ."
                )
                return (
                    _status_html(msg),
                    str(report.cleaned_path),
                    gr.update(choices=_voice_choices(svc, curr_engine), value=profile.voice_id),
                    gr.update(choices=_voice_choices(svc, None), value=profile.voice_id),
                    _format_telemetry_html(svc),
                )
            except ConsentRequiredError as exc:
                return (
                    _status_html(str(exc), is_error=True),
                    None,
                    gr.update(),
                    gr.update(),
                    _format_telemetry_html(svc),
                )
            except Exception as exc:
                return (
                    _status_html(f"Не удалось клонировать голос: {exc}", is_error=True),
                    None,
                    gr.update(),
                    gr.update(),
                    _format_telemetry_html(svc),
                )

        btn_clone_save.click(
            _on_clone_save,
            inputs=[
                clone_name,
                clone_lang,
                clone_audio_in,
                clone_ref_text,
                clone_denoise,
                clone_consent,
                tts_engine,
            ],
            outputs=[clone_status, clone_cleaned_preview, tts_voice, lib_dropdown, telemetry_box],
        )

        def _on_design_run(
            lang_val: str,
            prompt_val: str,
            sample_txt: str,
            progress: Any = gr.Progress(),
        ) -> tuple[list[VoiceDesignCandidate], str | None, str | None, str | None, str, str]:
            try:
                cands = svc.design_voice_variants(
                    prompt_val,
                    preview_text=sample_txt,
                    language=lang_val,
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                return (
                    cands,
                    str(cands[0].wav_path),
                    str(cands[1].wav_path),
                    str(cands[2].wav_path),
                    _status_html("Готовы 3 варианта голоса. Прослушайте и сохраните лучший."),
                    _format_telemetry_html(svc),
                )
            except Exception as exc:
                return (
                    [],
                    None,
                    None,
                    None,
                    _status_html(f"Ошибка Voice Design: {exc}", is_error=True),
                    _format_telemetry_html(svc),
                )

        btn_design_run.click(
            _on_design_run,
            inputs=[design_lang, design_prompt, design_sample_text],
            outputs=[
                design_candidates_state,
                design_audio_1,
                design_audio_2,
                design_audio_3,
                design_status,
                telemetry_box,
            ],
        )

        def _on_design_save(
            cands: list[VoiceDesignCandidate],
            picked_idx: int,
            save_name_val: str,
            lang_val: str,
            curr_engine: str,
        ) -> tuple[str, Any, Any, Any]:
            try:
                if not cands:
                    raise ValueError("Сначала сгенерируйте 3 варианта голоса.")
                idx = max(1, min(len(cands), int(picked_idx))) - 1
                chosen = cands[idx]
                profile = svc.save_designed_voice(
                    name=save_name_val,
                    candidate=chosen,
                    language=lang_val,
                )
                return (
                    _status_html(
                        f"Вариант {chosen.variant_index} сохранён в библиотеку как «{profile.name}»."
                    ),
                    gr.update(choices=_voice_choices(svc, curr_engine), value=profile.voice_id),
                    gr.update(choices=_voice_choices(svc, None), value=profile.voice_id),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return (
                    _status_html(f"Ошибка сохранения: {exc}", is_error=True),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        btn_design_save.click(
            _on_design_save,
            inputs=[design_candidates_state, design_pick, design_save_name, design_lang, tts_engine],
            outputs=[design_status, tts_voice, lib_dropdown, hist_dropdown],
        )

        def _on_lib_inspect(voice_val: str | None) -> tuple[str, str | None]:
            if not voice_val:
                return "", None
            try:
                v = svc.voices.get_voice(voice_val)
                info = (
                    f"Имя: {v.name}\n"
                    f"Источник: {v.source} | Язык: {v.language_hint}\n"
                    f"Описание: {v.description}"
                )
                ref = v.reference_wav if v.has_reference_audio else None
                return info, ref
            except Exception as exc:
                return f"Ошибка чтения профиля: {exc}", None

        lib_dropdown.change(_on_lib_inspect, inputs=[lib_dropdown], outputs=[lib_info, lib_ref_player])

        def _on_lib_refresh(curr_engine: str) -> tuple[Any, Any, str]:
            all_c = _voice_choices(svc, None)
            eng_c = _voice_choices(svc, curr_engine)
            return (
                gr.update(choices=all_c, value=all_c[0][1] if all_c else None),
                gr.update(choices=eng_c, value=eng_c[0][1] if eng_c else None),
                _status_html(f"Список обновлён: всего голосов {len(all_c)}."),
            )

        btn_lib_refresh.click(
            _on_lib_refresh,
            inputs=[tts_engine],
            outputs=[lib_dropdown, tts_voice, lib_status],
        )

        def _on_lib_delete(voice_val: str | None, curr_engine: str) -> tuple[Any, Any, str]:
            try:
                if not voice_val:
                    raise ValueError("Выберите голос для удаления.")
                svc.voices.delete_voice(voice_val)
                all_c = _voice_choices(svc, None)
                eng_c = _voice_choices(svc, curr_engine)
                return (
                    gr.update(choices=all_c, value=all_c[0][1] if all_c else None),
                    gr.update(choices=eng_c, value=eng_c[0][1] if eng_c else None),
                    _status_html("Пользовательский голос удалён с диска."),
                )
            except Exception as exc:
                return gr.update(), gr.update(), _status_html(str(exc), is_error=True)

        btn_lib_delete.click(
            _on_lib_delete,
            inputs=[lib_dropdown, tts_engine],
            outputs=[lib_dropdown, tts_voice, lib_status],
        )

        def _on_dict_save(raw_rules: str) -> str:
            try:
                count = svc.dictionary.update_from_editable_text(raw_rules)
                return _status_html(f"Словарь сохранён на Google Диск: правил {count}.")
            except Exception as exc:
                return _status_html(f"Ошибка в словаре: {exc}", is_error=True)

        btn_dict_save.click(_on_dict_save, inputs=[dict_editor], outputs=[dict_status])

        def _on_dict_reset() -> tuple[str, str]:
            svc.dictionary.reset_defaults()
            return (
                svc.dictionary.to_editable_text(),
                _status_html("Восстановлен базовый словарь студии."),
            )

        btn_dict_reset.click(_on_dict_reset, outputs=[dict_editor, dict_status])

        def _on_unload_vram() -> tuple[str, str]:
            prev = svc.model_manager.unload_active()
            note = f"Модель «{prev}» выгружена из видеопамяти." if prev else "Видеопамять уже свободна."
            return _status_html(note), _format_telemetry_html(svc)

        btn_unload_vram.click(_on_unload_vram, outputs=[sys_status, telemetry_box])

        def _on_refresh_sys() -> tuple[str, str]:
            return _status_html("Состояние системы обновлено."), _format_telemetry_html(svc)

        btn_refresh_sys.click(_on_refresh_sys, outputs=[sys_status, telemetry_box])

        def _on_hist_refresh() -> Any:
            opts = _format_history_options(svc)
            return gr.update(choices=opts, value=opts[0][1] if opts else None)

        btn_hist_refresh.click(_on_hist_refresh, outputs=[hist_dropdown])

        def _on_hist_select(entry_id: str | None) -> tuple[str | None, str]:
            if not entry_id:
                return None, ""
            for e in svc.history.list_entries(limit=100):
                if e.entry_id == entry_id:
                    audio_p = e.audio_path if Path(e.audio_path).exists() else None
                    details = (
                        f"Дата: {e.created_at} | Движок: {e.engine} | Голос: {e.voice_name}\n"
                        f"Длительность: {e.duration_sec} сек | Громкость: {e.lufs} LUFS\n"
                        f"Текст: {e.raw_text[:260]}"
                    )
                    return audio_p, details
            return None, "Запись не найдена."

        hist_dropdown.change(_on_hist_select, inputs=[hist_dropdown], outputs=[hist_audio, hist_details])

    return demo


def launch_studio(
    service: StudioTTSService | None = None,
    *,
    share: bool = True,
    inline: bool = True,
    server_port: int | None = None,
) -> Any:
    """Запускает Gradio внутри ноутбука Google Colab (плюс публичная ссылка для полноэкранного телефона)."""
    svc = service or StudioTTSService()
    demo = build_gradio_app(svc)
    launch_sig = inspect.signature(demo.launch).parameters
    launch_kwargs: dict[str, Any] = {
        "share": share,
        "inline": inline,
        "quiet": False,
    }
    if server_port is not None:
        launch_kwargs["server_port"] = server_port
    if "css" in launch_sig and "css" not in inspect.signature(type(demo).__init__).parameters:
        launch_kwargs["css"] = STUDIO_CSS
    if "allowed_paths" in launch_sig:
        launch_kwargs["allowed_paths"] = [
            str(svc.config.root_dir),
            str(svc.config.cache_dir),
        ]
    return demo.launch(**launch_kwargs)
