"""Одноколоночный мобильный интерфейс Gradio для работы в Google Colab с телефона (360–430 px)."""

from __future__ import annotations

import html
import inspect
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from voice_studio.adapters.base import VoiceDesignCandidate
from voice_studio.audio.postprocess import export_audio
from voice_studio.dialogue.parser import extract_characters, parse_dialogue_script
from voice_studio.dialogue.project import DialogueProject
from voice_studio.dubbing.project import DubbingProject
from voice_studio.quality.take_selector import TakeCandidate
from voice_studio.services.audio_tools_service import AudioToolsService
from voice_studio.services.comparison_service import TIE, ComparisonService, Contender
from voice_studio.services.dialogue_service import DialogueService
from voice_studio.services.dubbing_service import DubbingService
from voice_studio.services.sound_service import MAX_VARIANTS, SoundJobOutput, SoundService
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.ui.theme import STUDIO_CSS
from voice_studio.voices.library import (
    AUTO_VOICE_ID,
    EMOTION_LABELS_RU,
    STUDIO_VOICES_DIR,
    SUPPORTED_EMOTION_SLOTS,
    ConsentRequiredError,
)

ENGINE_CHOICES: list[tuple[str, str]] = [
    ("Chatterbox V3 (быстрее загружается)", "chatterbox_v3"),
    ("Qwen3-TTS (точнее следует описанию стиля)", "qwen_custom"),
]

# Легче и быстрее загружается, говорит по-русски без акцента и передаёт эмоцию образца
DEFAULT_ENGINE = "chatterbox_v3"

VC_ENGINE_CHOICES: list[tuple[str, str]] = [
    ("Chatterbox VC (S3Gen zero-shot, точная интонация)", "chatterbox_vc"),
    ("OpenVoice V2 (ToneColorConverter, быстрый перенос)", "openvoice_v2"),
]

ISOLATOR_ENGINE_CHOICES: list[tuple[str, str]] = [
    ("Mel-Band-RoFormer (максимальная чистота голоса)", "mel_band_roformer"),
    ("Demucs v4 htdemucs (быстрое разделение голос/фон)", "demucs_v4"),
]

SPEAKER_COUNT_CHOICES: list[tuple[str, int]] = [
    ("Автоопределение спикеров", 0),
    ("1 спикер (монолог)", 1),
    ("2 спикера (диалог)", 2),
    ("3 спикера", 3),
    ("4 спикера", 4),
    ("5 спикеров", 5),
    ("6 спикеров", 6),
]

LANGUAGE_CHOICES: list[tuple[str, str]] = [
    ("Автоопределение (RU / EN)", "auto"),
    ("Русский", "ru"),
    ("Английский", "en"),
]

VOCAL_LANGUAGE_CHOICES: list[tuple[str, str]] = [
    ("Русский", "ru"),
    ("Английский", "en"),
]

VOTE_CHOICES: list[tuple[str, str]] = [
    ("Лучше A", "A"),
    ("Лучше B", "B"),
    ("Одинаково", TIE),
]

QUALITY_MODE_CHOICES: list[tuple[str, str]] = [
    ("Быстро (1 дубль)", "fast"),
    ("Максимум (4 дубля + отбор Whisper и сходство)", "maximum"),
]

EMOTION_DROPDOWN_CHOICES: list[tuple[str, str]] = [
    (EMOTION_LABELS_RU[k], k) for k in SUPPORTED_EMOTION_SLOTS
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
    if engine == "chatterbox_v3":
        voices = service.voices.list_voices("chatterbox_v3")
    else:
        voices = [
            v
            for v in service.voices.list_voices(None)
            if v.supports_qwen_custom or v.has_reference_audio
        ]
    tag_map = {
        "builtin_studio": "8 эмоций",
        "builtin_qwen": "Qwen",
        "builtin_chatterbox": "база",
        "designed": "дизайн",
        "cloned": "клон",
    }
    return [(f"{v.name} [{tag_map.get(v.source, v.source)}]", v.voice_id) for v in voices]


def _with_auto_voice(choices: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [("Подобрать голос под текст", AUTO_VOICE_ID), *choices]


def _custom_voice_choices(service: StudioTTSService) -> list[tuple[str, str]]:
    voices = [v for v in service.voices.list_voices(None) if not v.source.startswith("builtin_")]
    return [(f"{v.name} ({len(v.emotion_samples)} эмоц.)", v.voice_id) for v in voices]


def _format_history_options(service: StudioTTSService) -> list[tuple[str, str]]:
    entries = service.history.list_entries(limit=60)
    opts: list[tuple[str, str]] = []
    for e in entries:
        snippet = e.raw_text.replace("\n", " ").strip()[:32]
        label = f"{e.created_at[11:19]} | {e.voice_name[:15]} | {snippet}"
        opts.append((label, e.entry_id))
    return opts


def _format_project_options(dlg_service: DialogueService) -> list[tuple[str, str]]:
    projects = dlg_service.projects.list_projects(limit=40)
    return [
        (
            f"{p.title[:24]} ({p.completed_lines_count}/{len(p.lines)} репл.)",
            p.project_id,
        )
        for p in projects
    ]


def _format_char_map_summary(service: StudioTTSService, char_map: dict[str, str]) -> str:
    if not char_map:
        return "Нажмите «Разобрать роли», чтобы сопоставить персонажам голоса."
    lines: list[str] = []
    for char_name, vid in char_map.items():
        try:
            v = service.voices.get_voice(vid)
            v_title = v.name
            emos = ", ".join(EMOTION_LABELS_RU.get(k, k) for k in v.emotion_samples)
            emo_note = f" [эмоции: {emos}]" if emos else ""
        except KeyError:
            v_title = vid
            emo_note = ""
        lines.append(f"{char_name} -> {v_title}{emo_note}")
    return "\n".join(lines)


def _format_dialogue_line_choices(project: DialogueProject) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for ln in project.lines:
        emo_ru = EMOTION_LABELS_RU.get(ln.emotion, ln.emotion)
        mark = "готово" if ln.is_ready else "ожидает"
        out.append(
            (
                f"#{ln.line_index + 1} [{mark}] {ln.speaker} ({emo_ru}): {ln.subtitle_text[:30]}",
                ln.line_index,
            )
        )
    return out


def _format_takes_diagnostics(takes: list[TakeCandidate] | None) -> str:
    if not takes:
        return "Дубли ещё не созданы."
    rows: list[str] = []
    for tk in takes:
        rows.append(tk.format_badge())
        if tk.transcript:
            rows.append(f"   Whisper: «{tk.transcript}»")
        if tk.selection_reason:
            rows.append(f"   Решение: {tk.selection_reason}")
    return "\n".join(rows)


def _format_dubbing_project_options(dub_service: DubbingService) -> list[tuple[str, str]]:
    projs = dub_service.store.list_projects(limit=30)
    return [
        (
            f"{p.title[:24]} ({p.completed_segments_count}/{len(p.segments)} сегм.)",
            p.project_id,
        )
        for p in projs
    ]


def _format_dubbing_segment_choices(project: DubbingProject) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for seg in project.segments:
        emo_ru = EMOTION_LABELS_RU.get(seg.emotion, seg.emotion)
        mark = f"готово x{seg.speed_ratio:.2f}" if seg.is_ready else "ожидает"
        out.append(
            (
                f"#{seg.segment_index + 1} [{mark}] {seg.speaker} ({emo_ru}): {seg.translated_text[:28]}",
                seg.segment_index,
            )
        )
    return out


def _default_engine(svc: StudioTTSService) -> str:
    saved = str(svc.preferences.load().get("default_engine", DEFAULT_ENGINE))
    return saved if saved in {value for _, value in ENGINE_CHOICES} else DEFAULT_ENGINE


def build_gradio_app(service: StudioTTSService | None = None) -> Any:
    """Создаёт одноколоночное приложение Gradio для мобильного экрана 360–430 px."""
    import os

    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    svc = service or StudioTTSService()
    dlg = DialogueService(svc)
    tools = AudioToolsService(svc)
    dub = DubbingService(svc)
    snd = SoundService(svc)
    cmp = ComparisonService(svc)
    saved_engine = _default_engine(svc)

    blocks_kwargs: dict[str, Any] = {"title": "ДУБЛЬ — Студия речевого монтажа"}
    if "analytics_enabled" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["analytics_enabled"] = False
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = STUDIO_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        design_candidates_state = gr.State([])
        tts_takes_state = gr.State([])
        tts_last_wav_state = gr.State("")
        dlg_project_id_state = gr.State("")
        dlg_char_map_state = gr.State({})
        stt_dialogue_script_state = gr.State("")
        dub_project_id_state = gr.State("")
        dub_spk_map_state = gr.State({})
        cmp_id_state = gr.State("")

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
                    value=saved_engine,
                    label="Движок синтеза",
                )
                initial_voices = _voice_choices(svc, saved_engine)
                default_voice_val = initial_voices[0][1] if initial_voices else None
                tts_voice = gr.Dropdown(
                    choices=_with_auto_voice(initial_voices),
                    value=AUTO_VOICE_ID,
                    label="Голос",
                )
                with gr.Accordion("Послушать голос до озвучки", open=False):
                    tts_sample_emotion = gr.Dropdown(
                        choices=EMOTION_DROPDOWN_CHOICES,
                        value="calm",
                        label="Эмоция образца",
                    )
                    tts_sample_audio = gr.Audio(label="Образец выбранного голоса", type="filepath", interactive=False)
                    tts_sample_note = gr.HTML(_status_html("Выберите голос в списке выше, и образец появится здесь."))
                tts_quality = gr.Radio(
                    choices=QUALITY_MODE_CHOICES,
                    value="fast",
                    label="Режим качества",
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
                        "Ударение: знак + перед гласной (з+амок), эмоция: [злой], пауза: [пауза 0.6с]."
                    ),
                )
                tts_auto_emotion = gr.Checkbox(
                    value=True,
                    label="Подбирать эмоцию каждой фразы по смыслу",
                    info=(
                        "Задать вручную: [радостный], [грустный], [злой], [испуганный], [удивлённый], [нежный], "
                        "[шёпот], [спокойный]. Тег действует до следующего, [авто] возвращает подбор."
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

                btn_synthesize = gr.Button("Озвучить текст", variant="primary")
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

                with gr.Accordion("Дубли режима «Максимум» (прослушивание и ручной выбор)", open=False):
                    tts_takes_report = gr.Textbox(
                        lines=5,
                        label="Отчёт Whisper и сходства голоса по 4 дублям",
                        interactive=False,
                    )
                    tts_take_p1 = gr.Audio(label="Дубль 1", type="filepath")
                    tts_take_p2 = gr.Audio(label="Дубль 2", type="filepath")
                    tts_take_p3 = gr.Audio(label="Дубль 3", type="filepath")
                    tts_take_p4 = gr.Audio(label="Дубль 4", type="filepath")
                    tts_take_pick = gr.Radio(
                        choices=[("Дубль 1", 1), ("Дубль 2", 2), ("Дубль 3", 3), ("Дубль 4", 4)],
                        value=1,
                        label="Ручной выбор дубля",
                    )
                    btn_tts_pick_take = gr.Button("Сделать выбранный дубль мастером", variant="secondary")

            # 2. ДИАЛОГ (Этап 2 — полная реализация)
            with gr.Tab("Диалог"):
                with gr.Accordion("Проекты на Google Диске", open=False):
                    dlg_saved_projects = gr.Dropdown(
                        choices=_format_project_options(dlg),
                        label="Сохранённые проекты диалогов",
                    )
                    btn_dlg_load_proj = gr.Button("Загрузить выбранный проект", variant="secondary")
                    btn_dlg_refresh_projs = gr.Button("Обновить список проектов", variant="secondary")

                dlg_title = gr.Textbox(
                    label="Название проекта диалога",
                    value="Сцена 1",
                )
                dlg_engine = gr.Dropdown(
                    choices=ENGINE_CHOICES,
                    value=saved_engine,
                    label="Движок синтеза диалога",
                )
                dlg_quality = gr.Radio(
                    choices=QUALITY_MODE_CHOICES,
                    value="fast",
                    label="Режим качества реплик",
                )
                dlg_script = gr.Textbox(
                    lines=7,
                    label="Сценарий («Имя: [эмоция] реплика»)",
                    value=(
                        "Анна: [радостный] Привет! Наконец-то запись готова.\n"
                        "Виктор: [спокойный] Проверим баланс голосов и паузы.\n"
                        "Анна: [шёпот] Только тише, сейчас начнётся эфир."
                    ),
                )
                btn_dlg_parse = gr.Button("Разобрать роли и назначить голоса", variant="secondary")

                dlg_char_select = gr.Dropdown(
                    choices=[],
                    label="Персонаж сценария",
                )
                dlg_char_voice = gr.Dropdown(
                    choices=initial_voices,
                    value=default_voice_val,
                    label="Голос выбранного персонажа",
                )
                btn_dlg_assign_voice = gr.Button("Закрепить голос за персонажем", variant="secondary")
                dlg_char_summary = gr.Textbox(
                    lines=3,
                    label="Таблица ролей и голосов",
                    interactive=False,
                )

                with gr.Accordion("Тайминг, скорость и формат экспорта", open=False):
                    dlg_lang = gr.Dropdown(
                        choices=LANGUAGE_CHOICES,
                        value="auto",
                        label="Язык диалога",
                    )
                    dlg_pause_ms = gr.Slider(
                        minimum=100,
                        maximum=1200,
                        value=360,
                        step=20,
                        label="Пауза между репликами (мс)",
                    )
                    dlg_speed = gr.Slider(
                        minimum=0.65,
                        maximum=1.45,
                        value=1.0,
                        step=0.05,
                        label="Скорость речи (WSOLA)",
                    )
                    dlg_stability = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.65,
                        step=0.05,
                        label="Стабильность",
                    )
                    dlg_expressiveness = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.50,
                        step=0.05,
                        label="Базовая выразительность",
                    )
                    dlg_export_mp3 = gr.Checkbox(
                        value=True,
                        label="Экспортировать также MP3 (к WAV, SRT и ZIP)",
                    )

                btn_dlg_synth = gr.Button("Озвучить диалог / Продолжить с готовой реплики", variant="primary")
                dlg_status = gr.HTML("")
                dlg_master_audio = gr.Audio(
                    label="Мастер-дорожка диалога (WAV, -14 LUFS)",
                    type="filepath",
                )

                with gr.Accordion("Экспорт проекта (WAV / MP3 / SRT / ZIP)", open=False):
                    dlg_file_wav = gr.File(label="Скачать WAV (-14 LUFS)")
                    dlg_file_mp3 = gr.File(label="Скачать MP3 (192 кбит/с)")
                    dlg_file_srt = gr.File(label="Скачать субтитры SRT (с таймкодами реплик)")
                    dlg_file_zip = gr.File(label="Скачать полный монтажный пакет ZIP (мастер + реплики + SRT)")

                gr.Markdown("### Построчный контроль дублей и перегенерация одной реплики")
                dlg_line_picker = gr.Dropdown(
                    choices=[],
                    label="Выберите реплику диалога",
                )
                dlg_line_text_edit = gr.Textbox(
                    lines=2,
                    label="Текст выбранной реплики",
                )
                dlg_line_emotion_edit = gr.Dropdown(
                    choices=EMOTION_DROPDOWN_CHOICES,
                    value="calm",
                    label="Эмоция реплики (тег не читается вслух)",
                )
                dlg_line_regen_mode = gr.Radio(
                    choices=QUALITY_MODE_CHOICES,
                    value="fast",
                    label="Режим перегенерации этой реплики",
                )
                btn_dlg_regen_one = gr.Button("Перегенерировать только эту реплику", variant="primary")

                dlg_line_takes_info = gr.Textbox(
                    lines=5,
                    label="Дубли выбранной реплики (проверка Whisper и сходство голоса)",
                    interactive=False,
                )
                dlg_take_p1 = gr.Audio(label="Реплика — Дубль 1", type="filepath")
                dlg_take_p2 = gr.Audio(label="Реплика — Дубль 2", type="filepath")
                dlg_take_p3 = gr.Audio(label="Реплика — Дубль 3", type="filepath")
                dlg_take_p4 = gr.Audio(label="Реплика — Дубль 4", type="filepath")

                dlg_take_pick_radio = gr.Radio(
                    choices=[("Дубль 1", 1), ("Дубль 2", 2), ("Дубль 3", 3), ("Дубль 4", 4)],
                    value=1,
                    label="Активный дубль для этой реплики",
                )
                btn_dlg_apply_take = gr.Button("Подставить выбранный дубль в мастер диалога", variant="secondary")

            # 3. ГОЛОСА (Клонирование, Дизайн, Эмоции персонажа, Библиотека)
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

                    with gr.Tab("Эмоции персонажа"):
                        emo_custom_voices = _custom_voice_choices(svc)
                        emo_voice_dropdown = gr.Dropdown(
                            choices=emo_custom_voices,
                            value=emo_custom_voices[0][1] if emo_custom_voices else None,
                            label="Персонаж (клонированный или созданный голос)",
                        )
                        emo_slot_dropdown = gr.Dropdown(
                            choices=EMOTION_DROPDOWN_CHOICES,
                            value="angry",
                            label="Эмоция образца",
                        )
                        emo_audio_in = gr.Audio(
                            label="Образец голоса в выбранной эмоции (3–30 сек)",
                            type="filepath",
                        )
                        emo_ref_text = gr.Textbox(
                            lines=2,
                            label="Текст эмоционального образца (необязательно)",
                        )
                        emo_consent = gr.Checkbox(
                            value=False,
                            label="Это мой голос или есть разрешение",
                        )
                        btn_emo_save = gr.Button("Очистить шум и сохранить образец эмоции", variant="primary")
                        emo_status = gr.HTML("")
                        emo_slots_summary = gr.Textbox(
                            lines=3,
                            label="Загруженные эмоции выбранного персонажа",
                            interactive=False,
                        )
                        emo_slot_preview = gr.Audio(
                            label="Прослушать сохранённый образец этой эмоции",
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
                        library_voices = _voice_choices(svc, None)
                        lib_dropdown = gr.Dropdown(
                            choices=library_voices,
                            value=library_voices[0][1] if library_voices else None,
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

            # 4. ИЗМЕНИТЬ ГОЛОС (Этап 3 — полная реализация)
            with gr.Tab("Изменить голос"):
                vc_source_audio = gr.Audio(
                    label="Моя запись (микрофон или аудиофайл)",
                    type="filepath",
                )
                vc_source_video = gr.File(
                    label="Или загрузите видео/медиафайл с вашей речью (MP4 / MOV / M4A / MP3 / WAV)",
                )
                vc_engine = gr.Dropdown(
                    choices=VC_ENGINE_CHOICES,
                    value="chatterbox_vc",
                    label="Движок переноса голоса",
                )
                vc_target_mode = gr.Radio(
                    choices=[
                        ("Голос из библиотеки студии", "library"),
                        ("Загрузить образец целевого голоса (5–30 сек)", "custom"),
                    ],
                    value="library",
                    label="Источник целевого голоса",
                )
                all_lib_voices = _voice_choices(svc, None)
                vc_target_voice = gr.Dropdown(
                    choices=all_lib_voices,
                    value=all_lib_voices[0][1] if all_lib_voices else None,
                    label="Целевой голос из библиотеки",
                    visible=True,
                )
                with gr.Group(visible=False) as vc_custom_group:
                    vc_custom_sample = gr.Audio(
                        label="Образец целевого голоса (5–30 сек)",
                        type="filepath",
                    )
                    vc_consent = gr.Checkbox(
                        value=False,
                        label="Это мой голос или есть разрешение",
                    )

                with gr.Accordion("Очистка входа и параметры переноса", open=False):
                    vc_pre_isolate = gr.Checkbox(
                        value=False,
                        label="Сначала очистить мою запись от фоновой музыки и шума (Mel-Band-RoFormer)",
                    )
                    vc_tau = gr.Slider(
                        minimum=0.10,
                        maximum=0.80,
                        value=0.30,
                        step=0.05,
                        label="Интенсивность переноса тембра (для OpenVoice V2)",
                    )
                    vc_export_mp3 = gr.Checkbox(
                        value=True,
                        label="Дополнительно сохранить результат в MP3 (192 кбит/с)",
                    )

                btn_vc_run = gr.Button("Заменить голос с сохранением интонации", variant="primary")
                vc_status = gr.HTML("")
                vc_audio_out = gr.Audio(
                    label="Готовая запись новым голосом (WAV, -14 LUFS)",
                    type="filepath",
                )
                vc_mp3_file = gr.File(
                    label="Скачать MP3",
                    visible=False,
                )

            # 5. ДУБЛЯЖ (Этап 4 — полная реализация)
            with gr.Tab("Дубляж"):
                with gr.Accordion("Проекты дубляжа на Google Диске", open=False):
                    dub_saved_projects = gr.Dropdown(
                        choices=_format_dubbing_project_options(dub),
                        label="Сохранённые проекты дубляжа",
                    )
                    btn_dub_load_proj = gr.Button("Загрузить проект дубляжа", variant="secondary")
                    btn_dub_refresh_projs = gr.Button("Обновить список проектов дубляжа", variant="secondary")

                dub_title = gr.Textbox(
                    label="Название проекта дубляжа",
                    value="Дубляж видео 1",
                )
                dub_video_in = gr.Video(
                    label="Исходное видео (MP4 / MOV / WEBM)",
                )
                dub_file_in = gr.File(
                    label="Или загрузите видео/аудиофайл из файлов телефона (MP4 / MKV / MOV / M4A / WAV)",
                )
                dub_src_lang = gr.Dropdown(
                    choices=LANGUAGE_CHOICES,
                    value="auto",
                    label="Язык оригинала",
                )
                dub_tgt_lang = gr.Dropdown(
                    choices=[("Русский", "ru"), ("Английский", "en")],
                    value="ru",
                    label="Целевой язык дубляжа",
                )
                dub_speakers_count = gr.Dropdown(
                    choices=SPEAKER_COUNT_CHOICES,
                    value=0,
                    label="Разделение по говорящим в видео",
                )
                dub_sep_bg = gr.Checkbox(
                    value=True,
                    label="Отделить оригинальную музыку и эффекты от речи (Mel-Band-RoFormer)",
                )
                btn_dub_analyze = gr.Button(
                    "Шаг 1. Распознать видео и подготовить перевод",
                    variant="primary",
                )
                dub_status = gr.HTML("")

                with gr.Accordion("Распознанный оригинал и длительность слотов (справка)", open=False):
                    dub_orig_ref = gr.Textbox(
                        lines=5,
                        label="Оригинальные фразы и таймкоды",
                        interactive=False,
                    )

                dub_script_editor = gr.Textbox(
                    lines=8,
                    label="Перевод для озвучки (исправьте любой текст, спикера или тег эмоции [злой])",
                    placeholder="[00:01.10 - 00:03.80] Спикер 1: [спокойный] Здесь появится перевод реплик для правки...",
                )

                dub_spk_select = gr.Dropdown(
                    choices=[],
                    label="Спикер видео",
                )
                dub_spk_voice = gr.Dropdown(
                    choices=initial_voices,
                    value=default_voice_val,
                    label="Голос выбранного спикера",
                )
                btn_dub_assign_voice = gr.Button("Закрепить голос за спикером", variant="secondary")
                dub_spk_summary = gr.Textbox(
                    lines=3,
                    label="Назначенные голоса спикеров",
                    interactive=False,
                )
                btn_dub_save_edits = gr.Button("Сохранить правки перевода и голоса", variant="secondary")

                dub_engine = gr.Dropdown(
                    choices=ENGINE_CHOICES,
                    value=saved_engine,
                    label="Движок синтеза дубляжа",
                )
                dub_quality = gr.Radio(
                    choices=QUALITY_MODE_CHOICES,
                    value="fast",
                    label="Режим качества озвучки",
                )

                with gr.Accordion("Сведение с оригинальным фоном и экспорт", open=False):
                    dub_bg_gain = gr.Slider(
                        minimum=-18.0,
                        maximum=3.0,
                        value=-2.0,
                        step=0.5,
                        label="Громкость фоновой музыки и интершума (дБ)",
                    )
                    dub_duck_db = gr.Slider(
                        minimum=0.0,
                        maximum=18.0,
                        value=6.5,
                        step=0.5,
                        label="Приглушение фона во время речи — ducking (дБ)",
                    )
                    dub_export_mp3 = gr.Checkbox(
                        value=True,
                        label="Экспортировать также MP3 звуковой дорожки",
                    )

                btn_dub_render = gr.Button(
                    "Шаг 2. Озвучить с подгонкой по времени и собрать видео MP4",
                    variant="primary",
                )
                dub_video_out = gr.Video(
                    label="Готовое дублированное видео (MP4)",
                )
                dub_audio_out = gr.Audio(
                    label="Сведённая дорожка дубляжа с фоном (WAV)",
                    type="filepath",
                )

                with gr.Accordion("Скачать файлы дубляжа (MP4 / WAV / MP3 / SRT / ZIP)", open=False):
                    dub_out_mp4 = gr.File(label="Скачать готовое видео (MP4)")
                    dub_out_wav = gr.File(label="Скачать сведённый звук (WAV)")
                    dub_out_mp3 = gr.File(label="Скачать сведённый звук (MP3)")
                    dub_out_srt = gr.File(label="Скачать переведённые субтитры (SRT)")
                    dub_out_orig_srt = gr.File(label="Скачать субтитры оригинала (SRT)")
                    dub_out_zip = gr.File(label="Скачать полный монтажный архив дубляжа (ZIP)")

                with gr.Accordion("Перегенерация одного сегмента и выбор дубля (1–4)", open=False):
                    dub_seg_picker = gr.Dropdown(
                        choices=[],
                        label="Выберите сегмент дубляжа",
                    )
                    dub_seg_tr_edit = gr.Textbox(
                        lines=2,
                        label="Перевод выбранного сегмента",
                    )
                    dub_seg_emo_edit = gr.Dropdown(
                        choices=EMOTION_DROPDOWN_CHOICES,
                        value="calm",
                        label="Эмоция сегмента",
                    )
                    dub_seg_regen_mode = gr.Radio(
                        choices=QUALITY_MODE_CHOICES,
                        value="fast",
                        label="Режим перегенерации этого сегмента",
                    )
                    btn_dub_regen_one = gr.Button(
                        "Перегенерировать только этот сегмент и обновить MP4",
                        variant="primary",
                    )
                    dub_seg_fitted_player = gr.Audio(
                        label="Уложенная по таймкоду реплика сегмента",
                        type="filepath",
                    )
                    dub_seg_takes_info = gr.Textbox(
                        lines=4,
                        label="Дубли сегмента (проверка Whisper и сходство)",
                        interactive=False,
                    )
                    dub_take_p1 = gr.Audio(label="Сегмент — Дубль 1", type="filepath")
                    dub_take_p2 = gr.Audio(label="Сегмент — Дубль 2", type="filepath")
                    dub_take_p3 = gr.Audio(label="Сегмент — Дубль 3", type="filepath")
                    dub_take_p4 = gr.Audio(label="Сегмент — Дубль 4", type="filepath")
                    dub_take_pick_radio = gr.Radio(
                        choices=[("Дубль 1", 1), ("Дубль 2", 2), ("Дубль 3", 3), ("Дубль 4", 4)],
                        value=1,
                        label="Активный дубль сегмента",
                    )
                    btn_dub_apply_take = gr.Button(
                        "Подставить выбранный дубль в видео MP4",
                        variant="secondary",
                    )

            # 6. ЗВУКИ И МУЗЫКА (Этап 5)
            with gr.Tab("Звуки и музыка"):
                with gr.Tabs():
                    with gr.Tab("Звуковой эффект"):
                        sfx_text = gr.Textbox(
                            lines=3,
                            label="Что должно звучать",
                            placeholder="Например: тяжёлая деревянная дверь скрипит и захлопывается в пустом коридоре",
                        )
                        sfx_duration = gr.Slider(
                            minimum=1,
                            maximum=30,
                            value=5,
                            step=0.5,
                            label="Длительность (сек)",
                        )
                        sfx_variants = gr.Slider(
                            minimum=1,
                            maximum=MAX_VARIANTS,
                            value=2,
                            step=1,
                            label="Сколько вариантов создать",
                        )
                        with gr.Accordion("Качество и повторяемость", open=False):
                            sfx_hq = gr.Checkbox(
                                value=False,
                                label="100 шагов вместо 50: чище, но вдвое дольше",
                            )
                            sfx_seed = gr.Number(
                                value=0,
                                precision=0,
                                label="Зерно (0 — случайное; то же число повторит результат)",
                            )
                            sfx_mp3 = gr.Checkbox(value=True, label="Подготовить MP3")
                        btn_sfx = gr.Button("Создать эффект", variant="primary")
                        sfx_status = gr.HTML("")
                        sfx_players = [
                            gr.Audio(label=f"Вариант {i}", type="filepath", visible=False)
                            for i in range(1, MAX_VARIANTS + 1)
                        ]
                        sfx_files = gr.File(label="Скачать MP3", file_count="multiple", visible=False)

                    with gr.Tab("Музыка"):
                        mus_text = gr.Textbox(
                            lines=3,
                            label="Какая нужна музыка",
                            placeholder="Например: спокойный лоу-фай, мягкое пианино и приглушённые барабаны, вечер",
                        )
                        mus_duration = gr.Slider(
                            minimum=10,
                            maximum=240,
                            value=60,
                            step=5,
                            label="Длительность (сек)",
                        )
                        mus_variants = gr.Slider(
                            minimum=1,
                            maximum=MAX_VARIANTS,
                            value=2,
                            step=1,
                            label="Сколько вариантов создать",
                        )
                        with gr.Accordion("Песня со словами", open=False):
                            mus_lyrics = gr.Textbox(
                                lines=6,
                                label="Текст песни (пусто — инструментал)",
                                placeholder="[Verse]\nПервый куплет\n\n[Chorus]\nПрипев",
                            )
                            mus_vocal_lang = gr.Dropdown(
                                choices=VOCAL_LANGUAGE_CHOICES,
                                value="ru",
                                label="Язык вокала",
                            )
                        with gr.Accordion("Темп и повторяемость", open=False):
                            mus_bpm = gr.Number(
                                value=0,
                                precision=0,
                                label="Темп, BPM (0 — выберет модель)",
                            )
                            mus_seed = gr.Number(
                                value=0,
                                precision=0,
                                label="Зерно (0 — случайное; то же число повторит результат)",
                            )
                            mus_mp3 = gr.Checkbox(value=True, label="Подготовить MP3")
                        btn_mus = gr.Button("Создать музыку", variant="primary")
                        mus_status = gr.HTML("")
                        mus_players = [
                            gr.Audio(label=f"Вариант {i}", type="filepath", visible=False)
                            for i in range(1, MAX_VARIANTS + 1)
                        ]
                        mus_files = gr.File(label="Скачать MP3", file_count="multiple", visible=False)

            # 7. СРАВНЕНИЕ (Этап 6)
            with gr.Tab("Сравнение"):
                gr.HTML(
                    '<div class="dubl-stage-note">'
                    "Одна фраза, два исполнителя в случайном порядке. "
                    "Кто из них A, а кто B, студия скажет после вашего голоса."
                    "</div>"
                )
                cmp_text = gr.Textbox(
                    lines=3,
                    value="Завтра в семь утра мы выезжаем. Ты точно ничего не забыл?",
                    label="Фраза для сравнения",
                )
                cmp_engine_1 = gr.Dropdown(
                    choices=ENGINE_CHOICES, value="qwen_custom", label="Первый участник: движок"
                )
                cmp_voices_1 = _voice_choices(svc, "qwen_custom")
                cmp_voice_1 = gr.Dropdown(
                    choices=cmp_voices_1,
                    value=cmp_voices_1[0][1] if cmp_voices_1 else None,
                    label="Первый участник: голос",
                )
                cmp_engine_2 = gr.Dropdown(
                    choices=ENGINE_CHOICES, value="chatterbox_v3", label="Второй участник: движок"
                )
                cmp_voices_2 = _voice_choices(svc, "chatterbox_v3")
                cmp_voice_2 = gr.Dropdown(
                    choices=cmp_voices_2,
                    value=cmp_voices_2[0][1] if cmp_voices_2 else None,
                    label="Второй участник: голос",
                )
                btn_cmp_run = gr.Button("Подготовить образцы A и B", variant="primary")
                cmp_status = gr.HTML("")
                cmp_player_a = gr.Audio(label="Образец A", type="filepath")
                cmp_player_b = gr.Audio(label="Образец B", type="filepath")
                cmp_vote = gr.Radio(choices=VOTE_CHOICES, value=None, label="Ваш выбор")
                btn_cmp_vote = gr.Button("Проголосовать и узнать, кто есть кто", variant="primary")
                cmp_reveal = gr.HTML("")
                btn_cmp_default = gr.Button(
                    "Сделать победителя движком по умолчанию", variant="secondary", visible=False
                )
                cmp_scores = gr.Textbox(
                    lines=4, value=cmp.scoreboard(), label="Счёт по всем голосованиям", interactive=False
                )

            # 8. ИНСТРУМЕНТЫ (Изоляция голоса, Распознавание и SRT, Словарь ударений, Память)
            with gr.Tab("Инструменты"):
                with gr.Tabs():
                    with gr.Tab("Изоляция голоса"):
                        iso_audio_in = gr.Audio(
                            label="Аудиозапись с шумом или музыкой",
                            type="filepath",
                        )
                        iso_video_in = gr.File(
                            label="Или видео/медиафайл (MP4 / MOV / MKV / M4A / MP3 / WAV)",
                        )
                        iso_engine = gr.Dropdown(
                            choices=ISOLATOR_ENGINE_CHOICES,
                            value="mel_band_roformer",
                            label="Модель разделения дорожек",
                        )
                        iso_norm_lufs = gr.Checkbox(
                            value=True,
                            label="Выровнять выделенный голос до -14 LUFS без перегруза",
                        )
                        iso_export_mp3 = gr.Checkbox(
                            value=True,
                            label="Сохранить также MP3 для обеих дорожек",
                        )
                        btn_iso_run = gr.Button("Отделить голос от шума и музыки", variant="primary")
                        iso_status = gr.HTML("")
                        iso_vocals_out = gr.Audio(
                            label="Чистый голос (WAV)",
                            type="filepath",
                        )
                        iso_bg_out = gr.Audio(
                            label="Фоновая дорожка — музыка и шум (WAV)",
                            type="filepath",
                        )
                        iso_vocals_mp3 = gr.File(
                            label="Скачать чистый голос (MP3)",
                            visible=False,
                        )
                        iso_bg_mp3 = gr.File(
                            label="Скачать фоновую дорожку (MP3)",
                            visible=False,
                        )

                    with gr.Tab("Распознавание и SRT"):
                        stt_audio_in = gr.Audio(
                            label="Аудиозапись для расшифровки",
                            type="filepath",
                        )
                        stt_video_in = gr.File(
                            label="Или видео/медиафайл (MP4 / MOV / MKV / M4A / MP3 / WAV)",
                        )
                        stt_lang = gr.Dropdown(
                            choices=LANGUAGE_CHOICES,
                            value="auto",
                            label="Язык речи",
                        )
                        stt_speakers = gr.Dropdown(
                            choices=SPEAKER_COUNT_CHOICES,
                            value=0,
                            label="Разделение по говорящим",
                        )
                        stt_pre_isolate = gr.Checkbox(
                            value=False,
                            label="Предварительно убрать громкую музыку (Mel-Band-RoFormer)",
                        )
                        stt_include_spk_srt = gr.Checkbox(
                            value=True,
                            label="Указывать спикера в субтитрах SRT",
                        )
                        btn_stt_run = gr.Button("Распознать речь, спикеров и собрать SRT", variant="primary")
                        stt_status = gr.HTML("")
                        stt_speaker_text = gr.Textbox(
                            lines=8,
                            label="Расшифровка по репликам и говорящим",
                        )
                        with gr.Accordion("Пословные таймкоды (каждое слово и спикер)", open=False):
                            stt_words_text = gr.Textbox(
                                lines=8,
                                label="Таймкоды по словам (faster-whisper + ECAPA-TDNN)",
                                interactive=False,
                            )
                        stt_srt_file = gr.File(label="Скачать субтитры SRT", visible=False)
                        stt_json_file = gr.File(label="Скачать пословные таймкоды JSON", visible=False)
                        stt_txt_file = gr.File(label="Скачать расшифровку TXT", visible=False)
                        btn_stt_to_dlg = gr.Button(
                            "Перенести расшифровку в сценарий вкладки «Диалог»",
                            variant="secondary",
                        )

                    with gr.Tab("Словарь ударений"):
                        dict_editor = gr.Textbox(
                            lines=10,
                            value=svc.dictionary.to_editable_text(),
                            label="Правила в формате «слово = произношение / уд+арение»",
                        )
                        btn_dict_save = gr.Button("Сохранить словарь произношения", variant="primary")
                        btn_dict_reset = gr.Button("Сбросить к базовому словарю студии", variant="secondary")
                        dict_status = gr.HTML("")

                    with gr.Tab("Память и Диск"):
                        btn_unload_vram = gr.Button("Выгрузить активную модель из памяти GPU", variant="secondary")
                        btn_refresh_sys = gr.Button("Обновить состояние памяти и Google Диска", variant="secondary")
                        sys_status = gr.HTML("")

            # 9. ИСТОРИЯ
            with gr.Tab("История"):
                hist_dropdown = gr.Dropdown(
                    choices=_format_history_options(svc),
                    label="Последние записи на Google Диске",
                )
                btn_hist_refresh = gr.Button("Обновить историю", variant="secondary")
                hist_audio = gr.Audio(label="Прослушать запись из истории", type="filepath")
                hist_details = gr.Textbox(lines=4, label="Параметры генерации", interactive=False)

        # --- Обработчики ОЗВУЧКИ ---

        def _on_engine_change(engine_val: str) -> Any:
            return gr.update(choices=_with_auto_voice(_voice_choices(svc, engine_val)), value=AUTO_VOICE_ID)

        tts_engine.change(_on_engine_change, inputs=[tts_engine], outputs=[tts_voice])

        def _on_voice_sample(voice_val: str, emotion_val: str) -> tuple[str | None, str]:
            if not voice_val or voice_val == AUTO_VOICE_ID:
                return None, _status_html("Студия сама выберет голос по тексту. Для образца выберите голос в списке.")
            voice = svc.voices.get_voice(voice_val)
            sample = voice.resolve_reference_for_emotion(emotion_val)
            if sample is None:
                return None, _status_html(f"{voice.description} Готового образца у этого голоса нет.")
            has_emotion = sample == voice.emotion_samples.get(emotion_val)
            note = "" if has_emotion else " Такой эмоции у голоса нет, звучит обычный образец."
            return sample, _status_html(voice.description + note)

        for sample_trigger in (tts_voice, tts_sample_emotion):
            sample_trigger.change(
                _on_voice_sample,
                inputs=[tts_voice, tts_sample_emotion],
                outputs=[tts_sample_audio, tts_sample_note],
            )

        def _on_preview_text(
            raw_txt: str,
            lang_val: str,
            eng_val: str,
            yo_val: bool,
            dict_val: bool,
            pause_val: int,
            auto_emo_val: bool,
        ) -> tuple[str, str]:
            try:
                prepared, chunks = svc.preview_text(
                    raw_txt,
                    language=lang_val,
                    engine=eng_val,
                    restore_yo=yo_val,
                    apply_dictionary=dict_val,
                    sentence_pause_ms=int(pause_val),
                    auto_emotion=bool(auto_emo_val),
                )
                lines = [
                    f"[{c.index + 1}/{len(chunks)}] {EMOTION_LABELS_RU.get(c.emotion or '', 'Обычный')}: {c.inspector_text}"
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
            inputs=[tts_text, tts_lang, tts_engine, tts_restore_yo, tts_use_dict, tts_pause, tts_auto_emotion],
            outputs=[tts_prepared_preview, tts_status],
        )

        def _unpack_take_players(takes: list[TakeCandidate] | None) -> tuple[str | None, str | None, str | None, str | None, int]:
            paths: list[str | None] = [None, None, None, None]
            selected_num = 1
            if takes:
                for idx in range(min(4, len(takes))):
                    tk = takes[idx]
                    if Path(tk.wav_path).exists():
                        paths[idx] = tk.wav_path
                    if tk.is_selected:
                        selected_num = tk.take_index
            return paths[0], paths[1], paths[2], paths[3], selected_num

        def _on_synthesize(
            raw_txt: str,
            voice_val: str,
            eng_val: str,
            qual_val: str,
            lang_val: str,
            speed_val: float,
            pause_val: int,
            stab_val: float,
            expr_val: float,
            style_val: str,
            auto_emo_val: bool,
            yo_val: bool,
            dict_val: bool,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                if not voice_val:
                    raise ValueError("Выберите голос из списка.")
                out = svc.synthesize_text(
                    raw_txt,
                    voice_id=voice_val,
                    engine=eng_val,
                    language=lang_val,
                    quality_mode=qual_val,
                    speed=float(speed_val),
                    sentence_pause_ms=int(pause_val),
                    stability=float(stab_val),
                    expressiveness=float(expr_val),
                    style_instruct=style_val,
                    auto_emotion=bool(auto_emo_val),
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
                mode_label = "Максимум (4 дубля)" if qual_val == "maximum" else "Быстро"
                msg = (
                    f"Готово [{mode_label}]: {out.stats.duration_sec:.1f} сек | Голос: {out.voice_used.name} | "
                    f"Громкость {out.stats.lufs:.1f} LUFS | Пик {out.stats.peak_dbfs:.1f} dBFS | "
                    f"Фрагментов: {out.total_chunks}{resume_note}"
                )
                mp3_upd = (
                    gr.update(value=str(out.mp3_path), visible=True)
                    if out.mp3_path and out.mp3_path.exists()
                    else gr.update(value=None, visible=False)
                )
                p1, p2, p3, p4, sel_num = _unpack_take_players(out.takes)
                return (
                    str(out.wav_path),
                    mp3_upd,
                    out.prepared.inspector_text,
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                    out.takes or [],
                    str(out.wav_path),
                    _format_takes_diagnostics(out.takes),
                    p1,
                    p2,
                    p3,
                    p4,
                    sel_num,
                )
            except Exception as exc:
                return (
                    None,
                    gr.update(value=None, visible=False),
                    "",
                    _status_html(f"Ошибка озвучки: {exc}", is_error=True),
                    _format_telemetry_html(svc),
                    gr.update(),
                    [],
                    "",
                    "",
                    None,
                    None,
                    None,
                    None,
                    1,
                )

        btn_synthesize.click(
            _on_synthesize,
            inputs=[
                tts_text,
                tts_voice,
                tts_engine,
                tts_quality,
                tts_lang,
                tts_speed,
                tts_pause,
                tts_stability,
                tts_expressiveness,
                tts_style,
                tts_auto_emotion,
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
                tts_takes_state,
                tts_last_wav_state,
                tts_takes_report,
                tts_take_p1,
                tts_take_p2,
                tts_take_p3,
                tts_take_p4,
                tts_take_pick,
            ],
        )

        def _on_tts_pick_take(
            takes: list[TakeCandidate],
            picked_num: int,
            last_wav_str: str,
            mp3_val: bool,
        ) -> tuple[str | None, Any, str, str]:
            try:
                if not takes:
                    raise ValueError("Сначала выполните озвучку в режиме «Максимум».")
                chosen: TakeCandidate | None = None
                for tk in takes:
                    tk.is_selected = tk.take_index == int(picked_num)
                    if tk.is_selected:
                        tk.selection_reason = "Выбран вручную пользователем"
                        chosen = tk
                if chosen is None or not Path(chosen.wav_path).exists():
                    raise ValueError(f"Дубль №{picked_num} не найден.")
                dst = Path(last_wav_str) if last_wav_str else Path(chosen.wav_path)
                if Path(chosen.wav_path).resolve() != dst.resolve():
                    shutil.copy2(chosen.wav_path, dst)
                mp3_upd = gr.update()
                if mp3_val:
                    import soundfile as sf

                    arr, sr = sf.read(str(dst), dtype="float32", always_2d=False)
                    mp3_p = export_audio(arr, int(sr), dst.with_suffix(""), fmt="mp3")
                    mp3_upd = gr.update(value=str(mp3_p), visible=True)
                return (
                    str(dst),
                    mp3_upd,
                    _format_takes_diagnostics(takes),
                    _status_html(f"Дубль №{picked_num} установлен как мастер-дорожка."),
                )
            except Exception as exc:
                return None, gr.update(), _format_takes_diagnostics(takes), _status_html(str(exc), is_error=True)

        btn_tts_pick_take.click(
            _on_tts_pick_take,
            inputs=[tts_takes_state, tts_take_pick, tts_last_wav_state, tts_export_mp3],
            outputs=[tts_audio_out, tts_mp3_file, tts_takes_report, tts_status],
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

        # --- Обработчики ДИАЛОГА ---

        def _on_dlg_engine_change(eng_val: str, curr_map: dict[str, str], script_txt: str) -> tuple[Any, dict[str, str], str]:
            v_choices = _voice_choices(svc, eng_val)
            try:
                chars = extract_characters(script_txt)
                new_map = dlg.default_character_voice_map(chars, engine=eng_val, existing_map=curr_map)
            except Exception:
                new_map = {}
            return (
                gr.update(choices=v_choices, value=v_choices[0][1] if v_choices else None),
                new_map,
                _format_char_map_summary(svc, new_map),
            )

        dlg_engine.change(
            _on_dlg_engine_change,
            inputs=[dlg_engine, dlg_char_map_state, dlg_script],
            outputs=[dlg_char_voice, dlg_char_map_state, dlg_char_summary],
        )

        def _on_dlg_parse(script_txt: str, eng_val: str, curr_map: dict[str, str]) -> tuple[dict[str, str], Any, Any, str, str]:
            try:
                parsed = parse_dialogue_script(script_txt)
                chars = extract_characters(parsed)
                updated_map = dlg.default_character_voice_map(chars, engine=eng_val, existing_map=curr_map)
                first_char = chars[0] if chars else None
                first_voice = updated_map.get(first_char, None) if first_char else None
                v_choices = _voice_choices(svc, eng_val)
                return (
                    updated_map,
                    gr.update(choices=[(c, c) for c in chars], value=first_char),
                    gr.update(choices=v_choices, value=first_voice),
                    _format_char_map_summary(svc, updated_map),
                    _status_html(f"Сценарий разобран: реплик {len(parsed)}, персонажей {len(chars)}."),
                )
            except Exception as exc:
                return curr_map, gr.update(), gr.update(), _format_char_map_summary(svc, curr_map), _status_html(str(exc), is_error=True)

        btn_dlg_parse.click(
            _on_dlg_parse,
            inputs=[dlg_script, dlg_engine, dlg_char_map_state],
            outputs=[dlg_char_map_state, dlg_char_select, dlg_char_voice, dlg_char_summary, dlg_status],
        )

        def _on_dlg_char_pick(char_name: str | None, curr_map: dict[str, str]) -> Any:
            if not char_name or char_name not in curr_map:
                return gr.update()
            return gr.update(value=curr_map[char_name])

        dlg_char_select.change(
            _on_dlg_char_pick,
            inputs=[dlg_char_select, dlg_char_map_state],
            outputs=[dlg_char_voice],
        )

        def _on_dlg_assign_voice(char_name: str | None, voice_id: str | None, curr_map: dict[str, str]) -> tuple[dict[str, str], str, str]:
            if not char_name or not voice_id:
                return curr_map, _format_char_map_summary(svc, curr_map), _status_html("Выберите персонажа и голос.", is_error=True)
            new_map = dict(curr_map)
            new_map[char_name] = voice_id
            return (
                new_map,
                _format_char_map_summary(svc, new_map),
                _status_html(f"Голос закреплён за персонажем «{char_name}»."),
            )

        btn_dlg_assign_voice.click(
            _on_dlg_assign_voice,
            inputs=[dlg_char_select, dlg_char_voice, dlg_char_map_state],
            outputs=[dlg_char_map_state, dlg_char_summary, dlg_status],
        )

        def _pack_project_ui_state(proj: DialogueProject, status_msg: str, line_idx: int = 0) -> tuple[Any, ...]:
            line_choices = _format_dialogue_line_choices(proj)
            safe_idx = min(max(0, line_idx), len(proj.lines) - 1) if proj.lines else 0
            ln = proj.lines[safe_idx] if proj.lines else None

            p1, p2, p3, p4, sel_take = _unpack_take_players(ln.takes if ln else None)
            wav_f = proj.master_wav_path if (proj.master_wav_path and Path(proj.master_wav_path).exists()) else None
            mp3_f = proj.master_mp3_path if (proj.master_mp3_path and Path(proj.master_mp3_path).exists()) else None
            srt_f = proj.srt_path if (proj.srt_path and Path(proj.srt_path).exists()) else None
            zip_f = proj.zip_path if (proj.zip_path and Path(proj.zip_path).exists()) else None

            return (
                proj.project_id,
                proj.character_voices,
                _format_char_map_summary(svc, proj.character_voices),
                _status_html(status_msg),
                wav_f,
                wav_f,
                mp3_f,
                srt_f,
                zip_f,
                gr.update(choices=line_choices, value=safe_idx if proj.lines else None),
                ln.raw_replica if ln else "",
                ln.emotion if ln else "calm",
                _format_takes_diagnostics(ln.takes if ln else None),
                p1,
                p2,
                p3,
                p4,
                sel_take,
                _format_telemetry_html(svc),
                gr.update(choices=_format_project_options(dlg), value=proj.project_id),
                gr.update(choices=_format_history_options(svc)),
            )

        def _on_dlg_synthesize(
            curr_proj_id: str,
            title_val: str,
            script_txt: str,
            eng_val: str,
            qual_val: str,
            char_map: dict[str, str],
            lang_val: str,
            pause_val: int,
            speed_val: float,
            stab_val: float,
            expr_val: float,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                proj = dlg.prepare_project(
                    script_text=script_txt,
                    title=title_val,
                    project_id=curr_proj_id or None,
                    character_voices=char_map,
                    engine=eng_val,
                    language=lang_val,
                    quality_mode=qual_val,
                    pause_between_lines_ms=int(pause_val),
                    speed=float(speed_val),
                    stability=float(stab_val),
                    expressiveness=float(expr_val),
                )
                proj = dlg.synthesize_project(
                    proj.project_id,
                    only_pending=True,
                    export_mp3=bool(mp3_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                msg = (
                    f"Диалог «{proj.title}» сведён: {proj.master_duration_sec:.1f} сек | "
                    f"{proj.master_lufs:.1f} LUFS | Реплик: {len(proj.lines)} | "
                    f"Экспорт WAV, SRT, ZIP готов."
                )
                return _pack_project_ui_state(proj, msg, line_idx=0)
            except Exception as exc:
                return (
                    curr_proj_id,
                    char_map,
                    _format_char_map_summary(svc, char_map),
                    _status_html(f"Ошибка синтеза диалога: {exc}", is_error=True),
                    None,
                    None,
                    None,
                    None,
                    None,
                    gr.update(),
                    "",
                    "calm",
                    "",
                    None,
                    None,
                    None,
                    None,
                    1,
                    _format_telemetry_html(svc),
                    gr.update(),
                    gr.update(),
                )

        _dlg_common_outputs = [
            dlg_project_id_state,
            dlg_char_map_state,
            dlg_char_summary,
            dlg_status,
            dlg_master_audio,
            dlg_file_wav,
            dlg_file_mp3,
            dlg_file_srt,
            dlg_file_zip,
            dlg_line_picker,
            dlg_line_text_edit,
            dlg_line_emotion_edit,
            dlg_line_takes_info,
            dlg_take_p1,
            dlg_take_p2,
            dlg_take_p3,
            dlg_take_p4,
            dlg_take_pick_radio,
            telemetry_box,
            dlg_saved_projects,
            hist_dropdown,
        ]

        btn_dlg_synth.click(
            _on_dlg_synthesize,
            inputs=[
                dlg_project_id_state,
                dlg_title,
                dlg_script,
                dlg_engine,
                dlg_quality,
                dlg_char_map_state,
                dlg_lang,
                dlg_pause_ms,
                dlg_speed,
                dlg_stability,
                dlg_expressiveness,
                dlg_export_mp3,
            ],
            outputs=_dlg_common_outputs,
        )

        def _on_dlg_line_select(proj_id: str, line_idx: int | None) -> tuple[str, str, str, str | None, str | None, str | None, str | None, int]:
            if not proj_id or line_idx is None:
                return "", "calm", "", None, None, None, None, 1
            try:
                proj = dlg.projects.load(proj_id)
                ln = proj.lines[int(line_idx)]
                p1, p2, p3, p4, sel_num = _unpack_take_players(ln.takes)
                return (
                    ln.raw_replica,
                    ln.emotion,
                    _format_takes_diagnostics(ln.takes),
                    p1,
                    p2,
                    p3,
                    p4,
                    sel_num,
                )
            except Exception as exc:
                return "", "calm", f"Ошибка чтения реплики: {exc}", None, None, None, None, 1

        dlg_line_picker.change(
            _on_dlg_line_select,
            inputs=[dlg_project_id_state, dlg_line_picker],
            outputs=[
                dlg_line_text_edit,
                dlg_line_emotion_edit,
                dlg_line_takes_info,
                dlg_take_p1,
                dlg_take_p2,
                dlg_take_p3,
                dlg_take_p4,
                dlg_take_pick_radio,
            ],
        )

        def _on_dlg_regen_one(
            proj_id: str,
            line_idx: int | None,
            new_txt: str,
            new_emo: str,
            regen_mode: str,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                if not proj_id or line_idx is None:
                    raise ValueError("Сначала создайте диалог и выберите реплику.")
                idx = int(line_idx)
                proj = dlg.regenerate_line(
                    proj_id,
                    idx,
                    new_replica_text=new_txt,
                    new_emotion=new_emo,
                    quality_mode=regen_mode,
                    export_mp3=bool(mp3_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                msg = f"Реплика №{idx + 1} ({proj.lines[idx].speaker}) перегенерирована, мастер и SRT обновлены."
                return _pack_project_ui_state(proj, msg, line_idx=idx)
            except Exception as exc:
                return (
                    proj_id,
                    {},
                    "",
                    _status_html(f"Ошибка перегенерации: {exc}", is_error=True),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    new_txt,
                    new_emo,
                    "",
                    None,
                    None,
                    None,
                    None,
                    1,
                    _format_telemetry_html(svc),
                    gr.update(),
                    gr.update(),
                )

        btn_dlg_regen_one.click(
            _on_dlg_regen_one,
            inputs=[
                dlg_project_id_state,
                dlg_line_picker,
                dlg_line_text_edit,
                dlg_line_emotion_edit,
                dlg_line_regen_mode,
                dlg_export_mp3,
            ],
            outputs=_dlg_common_outputs,
        )

        def _on_dlg_apply_take(
            proj_id: str,
            line_idx: int | None,
            take_num: int,
            mp3_val: bool,
        ) -> tuple[Any, ...]:
            try:
                if not proj_id or line_idx is None:
                    raise ValueError("Выберите проект и реплику.")
                idx = int(line_idx)
                proj = dlg.select_line_take(
                    proj_id,
                    idx,
                    int(take_num),
                    export_mp3=bool(mp3_val),
                )
                msg = f"Для реплики №{idx + 1} активирован дубль №{take_num}. Мастер, SRT и ZIP пересобраны."
                return _pack_project_ui_state(proj, msg, line_idx=idx)
            except Exception as exc:
                return (
                    proj_id,
                    {},
                    "",
                    _status_html(str(exc), is_error=True),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    take_num,
                    _format_telemetry_html(svc),
                    gr.update(),
                    gr.update(),
                )

        btn_dlg_apply_take.click(
            _on_dlg_apply_take,
            inputs=[dlg_project_id_state, dlg_line_picker, dlg_take_pick_radio, dlg_export_mp3],
            outputs=_dlg_common_outputs,
        )

        def _on_dlg_load_proj(picked_pid: str | None) -> tuple[Any, ...]:
            if not picked_pid:
                raise ValueError("Выберите проект из списка.")
            proj = dlg.projects.load(picked_pid)
            chars = list(proj.character_voices.keys())
            msg = f"Загружен проект «{proj.title}» ({proj.completed_lines_count}/{len(proj.lines)} реплик готово)."
            base = _pack_project_ui_state(proj, msg, line_idx=0)
            return (
                proj.title,
                proj.script_text,
                proj.engine,
                proj.quality_mode,
                gr.update(choices=[(c, c) for c in chars], value=chars[0] if chars else None),
                *base,
            )

        btn_dlg_load_proj.click(
            _on_dlg_load_proj,
            inputs=[dlg_saved_projects],
            outputs=[
                dlg_title,
                dlg_script,
                dlg_engine,
                dlg_quality,
                dlg_char_select,
                *_dlg_common_outputs,
            ],
        )

        btn_dlg_refresh_projs.click(
            lambda: gr.update(choices=_format_project_options(dlg)),
            outputs=[dlg_saved_projects],
        )

        # --- Обработчики ГОЛОСОВ и ЭМОЦИЙ ---

        def _describe_voice_emotions(voice_id: str | None, slot: str) -> tuple[str, str | None]:
            if not voice_id:
                return "Сначала клонируйте или создайте голос персонажа.", None
            try:
                v = svc.voices.get_voice(voice_id)
                filled = [
                    f"{EMOTION_LABELS_RU.get(s, s)}: {'загружен' if (s in v.emotion_samples and Path(v.emotion_samples[s]).exists()) else 'нет'}"
                    for s in SUPPORTED_EMOTION_SLOTS
                ]
                preview_p = v.emotion_samples.get(slot)
                if preview_p and not Path(preview_p).exists():
                    preview_p = None
                return " | ".join(filled), preview_p
            except Exception as exc:
                return str(exc), None

        emo_voice_dropdown.change(
            _describe_voice_emotions,
            inputs=[emo_voice_dropdown, emo_slot_dropdown],
            outputs=[emo_slots_summary, emo_slot_preview],
        )
        emo_slot_dropdown.change(
            _describe_voice_emotions,
            inputs=[emo_voice_dropdown, emo_slot_dropdown],
            outputs=[emo_slots_summary, emo_slot_preview],
        )

        def _on_emo_save(
            voice_val: str | None,
            slot_val: str,
            audio_p: str | None,
            ref_txt: str,
            consent_val: bool,
        ) -> tuple[str, str, str | None, Any]:
            try:
                if not voice_val:
                    raise ValueError("Выберите пользовательский голос персонажа.")
                if not audio_p:
                    raise ValueError("Загрузите или запишите образец выбранной эмоции (3–30 сек).")
                profile = svc.voices.set_emotion_sample(
                    voice_val,
                    slot_val,
                    audio_p,
                    reference_text=ref_txt,
                    consent_confirmed=bool(consent_val),
                    denoise=True,
                )
                summary, prev_p = _describe_voice_emotions(profile.voice_id, slot_val)
                emo_ru = EMOTION_LABELS_RU.get(slot_val, slot_val)
                return (
                    _status_html(
                        f"Эмоция «{emo_ru}» сохранена для «{profile.name}». "
                        f"Тег [{emo_ru.lower()}] автоматически включит этот образец и не будет прочитан вслух."
                    ),
                    summary,
                    prev_p,
                    gr.update(choices=_custom_voice_choices(svc), value=profile.voice_id),
                )
            except Exception as exc:
                summary, prev_p = _describe_voice_emotions(voice_val, slot_val)
                return _status_html(str(exc), is_error=True), summary, prev_p, gr.update()

        btn_emo_save.click(
            _on_emo_save,
            inputs=[emo_voice_dropdown, emo_slot_dropdown, emo_audio_in, emo_ref_text, emo_consent],
            outputs=[emo_status, emo_slots_summary, emo_slot_preview, emo_voice_dropdown],
        )

        def _on_clone_save(
            name_val: str,
            lang_val: str,
            audio_path: str | None,
            ref_txt: str,
            denoise_val: bool,
            consent_val: bool,
            curr_engine: str,
            curr_dub_engine: str,
        ) -> tuple[str, str | None, Any, Any, Any, Any, Any, Any, str]:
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
                eng_choices = _voice_choices(svc, curr_engine)
                dub_choices = _voice_choices(svc, curr_dub_engine)
                all_c = _voice_choices(svc, None)
                custom_c = _custom_voice_choices(svc)
                return (
                    _status_html(msg),
                    str(report.cleaned_path),
                    gr.update(choices=_with_auto_voice(eng_choices), value=profile.voice_id),
                    gr.update(choices=all_c, value=profile.voice_id),
                    gr.update(choices=custom_c, value=profile.voice_id),
                    gr.update(choices=eng_choices),
                    gr.update(choices=all_c, value=profile.voice_id),
                    gr.update(choices=dub_choices, value=profile.voice_id),
                    _format_telemetry_html(svc),
                )
            except ConsentRequiredError as exc:
                return (
                    _status_html(str(exc), is_error=True),
                    None,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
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
                    gr.update(),
                    gr.update(),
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
                dub_engine,
            ],
            outputs=[
                clone_status,
                clone_cleaned_preview,
                tts_voice,
                lib_dropdown,
                emo_voice_dropdown,
                dlg_char_voice,
                vc_target_voice,
                dub_spk_voice,
                telemetry_box,
            ],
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
            curr_dub_engine: str,
        ) -> tuple[str, Any, Any, Any, Any, Any, Any, Any]:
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
                eng_c = _voice_choices(svc, curr_engine)
                dub_c = _voice_choices(svc, curr_dub_engine)
                all_c = _voice_choices(svc, None)
                custom_c = _custom_voice_choices(svc)
                return (
                    _status_html(
                        f"Вариант {chosen.variant_index} сохранён в библиотеку как «{profile.name}»."
                    ),
                    gr.update(choices=_with_auto_voice(eng_c), value=profile.voice_id),
                    gr.update(choices=all_c, value=profile.voice_id),
                    gr.update(choices=custom_c, value=profile.voice_id),
                    gr.update(choices=eng_c),
                    gr.update(choices=all_c, value=profile.voice_id),
                    gr.update(choices=dub_c, value=profile.voice_id),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return (
                    _status_html(f"Ошибка сохранения: {exc}", is_error=True),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        btn_design_save.click(
            _on_design_save,
            inputs=[design_candidates_state, design_pick, design_save_name, design_lang, tts_engine, dub_engine],
            outputs=[
                design_status,
                tts_voice,
                lib_dropdown,
                emo_voice_dropdown,
                dlg_char_voice,
                vc_target_voice,
                dub_spk_voice,
                hist_dropdown,
            ],
        )

        def _on_lib_inspect(voice_val: str | None) -> tuple[str, str | None]:
            if not voice_val:
                return "", None
            try:
                v = svc.voices.get_voice(voice_val)
                emos = ", ".join(EMOTION_LABELS_RU.get(k, k) for k in v.emotion_samples) or "базовый"
                info = (
                    f"Имя: {v.name}\n"
                    f"Источник: {v.source} | Язык: {v.language_hint} | Эмоции: {emos}\n"
                    f"Описание: {v.description}"
                )
                ref = v.reference_wav if v.has_reference_audio else None
                return info, ref
            except Exception as exc:
                return f"Ошибка чтения профиля: {exc}", None

        lib_dropdown.change(_on_lib_inspect, inputs=[lib_dropdown], outputs=[lib_info, lib_ref_player])

        def _on_lib_refresh(curr_engine: str, curr_dub_engine: str) -> tuple[Any, Any, Any, Any, Any, Any, str]:
            all_c = _voice_choices(svc, None)
            eng_c = _voice_choices(svc, curr_engine)
            dub_c = _voice_choices(svc, curr_dub_engine)
            custom_c = _custom_voice_choices(svc)
            return (
                gr.update(choices=all_c, value=all_c[0][1] if all_c else None),
                gr.update(choices=_with_auto_voice(eng_c), value=AUTO_VOICE_ID),
                gr.update(choices=custom_c, value=custom_c[0][1] if custom_c else None),
                gr.update(choices=eng_c),
                gr.update(choices=all_c, value=all_c[0][1] if all_c else None),
                gr.update(choices=dub_c, value=dub_c[0][1] if dub_c else None),
                _status_html(f"Список обновлён: всего голосов {len(all_c)}."),
            )

        btn_lib_refresh.click(
            _on_lib_refresh,
            inputs=[tts_engine, dub_engine],
            outputs=[
                lib_dropdown,
                tts_voice,
                emo_voice_dropdown,
                dlg_char_voice,
                vc_target_voice,
                dub_spk_voice,
                lib_status,
            ],
        )

        def _on_lib_delete(
            voice_val: str | None,
            curr_engine: str,
            curr_dub_engine: str,
        ) -> tuple[Any, Any, Any, Any, Any, Any, str]:
            try:
                if not voice_val:
                    raise ValueError("Выберите голос для удаления.")
                svc.voices.delete_voice(voice_val)
                all_c = _voice_choices(svc, None)
                eng_c = _voice_choices(svc, curr_engine)
                dub_c = _voice_choices(svc, curr_dub_engine)
                custom_c = _custom_voice_choices(svc)
                return (
                    gr.update(choices=all_c, value=all_c[0][1] if all_c else None),
                    gr.update(choices=_with_auto_voice(eng_c), value=AUTO_VOICE_ID),
                    gr.update(choices=custom_c, value=custom_c[0][1] if custom_c else None),
                    gr.update(choices=eng_c),
                    gr.update(choices=all_c, value=all_c[0][1] if all_c else None),
                    gr.update(choices=dub_c, value=dub_c[0][1] if dub_c else None),
                    _status_html("Пользовательский голос удалён с диска."),
                )
            except Exception as exc:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    _status_html(str(exc), is_error=True),
                )

        btn_lib_delete.click(
            _on_lib_delete,
            inputs=[lib_dropdown, tts_engine, dub_engine],
            outputs=[
                lib_dropdown,
                tts_voice,
                emo_voice_dropdown,
                dlg_char_voice,
                vc_target_voice,
                dub_spk_voice,
                lib_status,
            ],
        )

        # --- Обработчики ЭТАПА 3 (VOICE CHANGER, VOICE ISOLATOR, SPEECH-TO-TEXT + SRT) ---

        def _resolve_uploaded_media(audio_p: str | None, video_f: Any) -> str:
            if video_f:
                v_str = str(video_f.name if hasattr(video_f, "name") else video_f)
                if v_str and Path(v_str).exists():
                    return v_str
            if audio_p and Path(audio_p).exists():
                return audio_p
            raise ValueError("Загрузите аудио- или видеофайл (либо запишите голос с микрофона).")

        def _on_vc_mode_change(mode_val: str) -> tuple[Any, Any]:
            is_custom = mode_val == "custom"
            return (
                gr.update(visible=not is_custom),
                gr.update(visible=is_custom),
            )

        vc_target_mode.change(
            _on_vc_mode_change,
            inputs=[vc_target_mode],
            outputs=[vc_target_voice, vc_custom_group],
        )

        def _on_vc_run(
            src_audio: str | None,
            src_video: Any,
            eng_val: str,
            mode_val: str,
            lib_voice_id: str | None,
            custom_sample: str | None,
            consent_val: bool,
            pre_iso_val: bool,
            tau_val: float,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[str | None, Any, str, str, Any]:
            try:
                src_media = _resolve_uploaded_media(src_audio, src_video)
                use_custom = mode_val == "custom"
                if use_custom and not custom_sample:
                    raise ValueError("Загрузите образец целевого голоса (5–30 секунд).")
                out = tools.change_voice(
                    src_media,
                    target_voice_id=None if use_custom else lib_voice_id,
                    custom_target_sample_path=custom_sample if use_custom else None,
                    consent_confirmed=bool(consent_val),
                    engine=eng_val,
                    tau=float(tau_val),
                    pre_isolate_input=bool(pre_iso_val),
                    export_mp3=bool(mp3_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                mp3_upd = (
                    gr.update(value=str(out.mp3_path), visible=True)
                    if out.mp3_path and out.mp3_path.exists()
                    else gr.update(value=None, visible=False)
                )
                msg = (
                    f"Готово: голос заменён на «{out.target_voice_name}» | "
                    f"{out.stats.duration_sec:.1f} сек | {out.stats.lufs:.1f} LUFS | "
                    f"Пик {out.stats.peak_dbfs:.1f} dBFS | Фрагментов: {out.chunks_converted}"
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
                    _status_html(f"Ошибка замены голоса: {exc}", is_error=True),
                    _format_telemetry_html(svc),
                    gr.update(),
                )

        btn_vc_run.click(
            _on_vc_run,
            inputs=[
                vc_source_audio,
                vc_source_video,
                vc_engine,
                vc_target_mode,
                vc_target_voice,
                vc_custom_sample,
                vc_consent,
                vc_pre_isolate,
                vc_tau,
                vc_export_mp3,
            ],
            outputs=[
                vc_audio_out,
                vc_mp3_file,
                vc_status,
                telemetry_box,
                hist_dropdown,
            ],
        )

        def _on_iso_run(
            src_audio: str | None,
            src_video: Any,
            eng_val: str,
            norm_val: bool,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[str | None, str | None, Any, Any, str, str, Any]:
            try:
                src_media = _resolve_uploaded_media(src_audio, src_video)
                out = tools.isolate_voice(
                    src_media,
                    engine=eng_val,
                    normalize_vocals=bool(norm_val),
                    export_mp3=bool(mp3_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                voc_mp3_upd = (
                    gr.update(value=str(out.vocals_mp3_path), visible=True)
                    if out.vocals_mp3_path and out.vocals_mp3_path.exists()
                    else gr.update(value=None, visible=False)
                )
                bg_mp3_upd = (
                    gr.update(value=str(out.background_mp3_path), visible=True)
                    if out.background_mp3_path and out.background_mp3_path.exists()
                    else gr.update(value=None, visible=False)
                )
                lufs_note = f" | Голос {out.vocals_lufs:.1f} LUFS" if out.vocals_lufs is not None else ""
                msg = f"Голос и фоновая дорожка разделены ({out.duration_sec:.1f} сек{lufs_note})."
                return (
                    str(out.vocals_wav_path),
                    str(out.background_wav_path),
                    voc_mp3_upd,
                    bg_mp3_upd,
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return (
                    None,
                    None,
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                    _status_html(f"Ошибка изоляции голоса: {exc}", is_error=True),
                    _format_telemetry_html(svc),
                    gr.update(),
                )

        btn_iso_run.click(
            _on_iso_run,
            inputs=[iso_audio_in, iso_video_in, iso_engine, iso_norm_lufs, iso_export_mp3],
            outputs=[
                iso_vocals_out,
                iso_bg_out,
                iso_vocals_mp3,
                iso_bg_mp3,
                iso_status,
                telemetry_box,
                hist_dropdown,
            ],
        )

        def _on_stt_run(
            src_audio: str | None,
            src_video: Any,
            lang_val: str,
            spk_count_val: int,
            pre_iso_val: bool,
            incl_spk_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[str, str, Any, Any, Any, str, str, str, Any]:
            try:
                src_media = _resolve_uploaded_media(src_audio, src_video)
                n_spk = int(spk_count_val) if int(spk_count_val) >= 1 else None
                out = tools.transcribe_and_diarize(
                    src_media,
                    language=lang_val,
                    num_speakers=n_spk,
                    pre_isolate=bool(pre_iso_val),
                    include_speaker_in_srt=bool(incl_spk_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                tr = out.transcript
                msg = (
                    f"Распознано: язык {tr.language.upper()} | Длительность {tr.duration_sec:.1f} сек | "
                    f"Спикеров: {len(tr.speakers)} | Слов с таймкодами: {len(tr.words)} | "
                    f"Фраз SRT: {len(tr.segments)}"
                )
                return (
                    tr.to_speaker_text(),
                    tr.to_word_timestamps_text(),
                    gr.update(value=str(out.srt_path), visible=True),
                    gr.update(value=str(out.json_path), visible=True),
                    gr.update(value=str(out.txt_path), visible=True),
                    tr.to_dialogue_script(),
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return (
                    "",
                    "",
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                    "",
                    _status_html(f"Ошибка распознавания: {exc}", is_error=True),
                    _format_telemetry_html(svc),
                    gr.update(),
                )

        btn_stt_run.click(
            _on_stt_run,
            inputs=[stt_audio_in, stt_video_in, stt_lang, stt_speakers, stt_pre_isolate, stt_include_spk_srt],
            outputs=[
                stt_speaker_text,
                stt_words_text,
                stt_srt_file,
                stt_json_file,
                stt_txt_file,
                stt_dialogue_script_state,
                stt_status,
                telemetry_box,
                hist_dropdown,
            ],
        )

        def _on_stt_to_dialogue(script_from_state: str) -> tuple[Any, str]:
            if not script_from_state or not script_from_state.strip():
                return gr.update(), _status_html("Сначала выполните распознавание файла.", is_error=True)
            return (
                gr.update(value=script_from_state),
                _status_html("Расшифровка перенесена в поле сценария вкладки «Диалог»."),
            )

        btn_stt_to_dlg.click(
            _on_stt_to_dialogue,
            inputs=[stt_dialogue_script_state],
            outputs=[dlg_script, stt_status],
        )

        # --- Обработчики ЭТАПА 4 (ДУБЛЯЖ ВИДЕО) ---

        def _on_dub_engine_change(eng_val: str) -> Any:
            choices = _voice_choices(svc, eng_val)
            return gr.update(choices=choices, value=choices[0][1] if choices else None)

        dub_engine.change(_on_dub_engine_change, inputs=[dub_engine], outputs=[dub_spk_voice])

        def _unpack_dubbing_project_ui(proj: DubbingProject) -> tuple[Any, ...]:
            speakers = list(dict.fromkeys(s.speaker for s in proj.segments))
            first_spk = speakers[0] if speakers else None
            first_voice = proj.speaker_voices.get(first_spk, default_voice_val) if first_spk else default_voice_val
            seg_choices = _format_dubbing_segment_choices(proj)
            first_seg = proj.segments[0] if proj.segments else None

            mp4_p = proj.dubbed_video_mp4_path if (proj.dubbed_video_mp4_path and Path(proj.dubbed_video_mp4_path).exists()) else None
            wav_p = proj.dubbed_audio_wav_path if (proj.dubbed_audio_wav_path and Path(proj.dubbed_audio_wav_path).exists()) else None
            mp3_p = proj.dubbed_audio_mp3_path if (proj.dubbed_audio_mp3_path and Path(proj.dubbed_audio_mp3_path).exists()) else None
            srt_p = proj.dubbed_srt_path if (proj.dubbed_srt_path and Path(proj.dubbed_srt_path).exists()) else None
            orig_srt_p = proj.original_srt_path if (proj.original_srt_path and Path(proj.original_srt_path).exists()) else None
            zip_p = proj.zip_bundle_path if (proj.zip_bundle_path and Path(proj.zip_bundle_path).exists()) else None

            fitted_p = (
                first_seg.fitted_wav_path
                if (first_seg and first_seg.fitted_wav_path and Path(first_seg.fitted_wav_path).exists())
                else None
            )
            p1, p2, p3, p4, sel_num = _unpack_take_players(first_seg.takes if first_seg else None)

            return (
                proj.project_id,
                dict(proj.speaker_voices),
                proj.title,
                proj.to_original_reference_text(),
                proj.to_editable_script(),
                gr.update(choices=[(sp, sp) for sp in speakers], value=first_spk),
                gr.update(value=first_voice),
                _format_char_map_summary(svc, proj.speaker_voices),
                proj.tts_engine,
                proj.quality_mode,
                mp4_p,
                wav_p,
                mp4_p,
                wav_p,
                mp3_p,
                srt_p,
                orig_srt_p,
                zip_p,
                gr.update(choices=seg_choices, value=0 if seg_choices else None),
                first_seg.translated_text if first_seg else "",
                first_seg.emotion if first_seg else "calm",
                fitted_p,
                _format_takes_diagnostics(first_seg.takes if first_seg else None),
                p1,
                p2,
                p3,
                p4,
                sel_num,
                gr.update(choices=_format_dubbing_project_options(dub), value=proj.project_id),
            )

        def _empty_dubbing_error_tuple(err_msg: str) -> tuple[Any, ...]:
            return (
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                gr.update(),
                gr.update(),
                gr.update(),
                None,
                "",
                None,
                None,
                None,
                None,
                1,
                gr.update(),
                _status_html(err_msg, is_error=True),
                _format_telemetry_html(svc),
                gr.update(),
            )

        def _on_dub_analyze(
            vid_path: str | None,
            alt_file: Any,
            title_val: str,
            src_lang_val: str,
            tgt_lang_val: str,
            spk_cnt_val: int,
            sep_bg_val: bool,
            eng_val: str,
            qual_val: str,
            bg_gain_val: float,
            duck_val: float,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                src_media = _resolve_uploaded_media(vid_path, alt_file)
                n_spk = int(spk_cnt_val) if int(spk_cnt_val) >= 1 else None
                proj = dub.analyze_and_translate_video(
                    src_media,
                    title=title_val,
                    source_lang=src_lang_val,
                    target_lang=tgt_lang_val,
                    num_speakers=n_spk,
                    tts_engine=eng_val,
                    quality_mode=qual_val,
                    separate_background=bool(sep_bg_val),
                    background_gain_db=float(bg_gain_val),
                    ducking_db=-abs(float(duck_val)),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                msg = (
                    f"Шаг 1 выполнен: распознано сегментов — {len(proj.segments)}, "
                    f"спикеров — {len(proj.speaker_voices)}, исходный язык — {proj.source_lang.upper()}. "
                    "Проверьте и при необходимости исправьте перевод ниже, затем нажмите «Шаг 2»."
                )
                return (
                    *_unpack_dubbing_project_ui(proj),
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return _empty_dubbing_error_tuple(f"Ошибка подготовки дубляжа: {exc}")

        _dub_full_outputs = [
            dub_project_id_state,
            dub_spk_map_state,
            dub_title,
            dub_orig_ref,
            dub_script_editor,
            dub_spk_select,
            dub_spk_voice,
            dub_spk_summary,
            dub_engine,
            dub_quality,
            dub_video_out,
            dub_audio_out,
            dub_out_mp4,
            dub_out_wav,
            dub_out_mp3,
            dub_out_srt,
            dub_out_orig_srt,
            dub_out_zip,
            dub_seg_picker,
            dub_seg_tr_edit,
            dub_seg_emo_edit,
            dub_seg_fitted_player,
            dub_seg_takes_info,
            dub_take_p1,
            dub_take_p2,
            dub_take_p3,
            dub_take_p4,
            dub_take_pick_radio,
            dub_saved_projects,
            dub_status,
            telemetry_box,
            hist_dropdown,
        ]

        btn_dub_analyze.click(
            _on_dub_analyze,
            inputs=[
                dub_video_in,
                dub_file_in,
                dub_title,
                dub_src_lang,
                dub_tgt_lang,
                dub_speakers_count,
                dub_sep_bg,
                dub_engine,
                dub_quality,
                dub_bg_gain,
                dub_duck_db,
            ],
            outputs=_dub_full_outputs,
        )

        def _on_dub_assign_voice(
            spk_name: str | None,
            voice_id_val: str | None,
            spk_map: dict[str, str],
        ) -> tuple[dict[str, str], str, str]:
            if not spk_name or not voice_id_val:
                return spk_map, _format_char_map_summary(svc, spk_map), _status_html(
                    "Выберите спикера и голос из списков.", is_error=True
                )
            updated = dict(spk_map or {})
            updated[spk_name] = voice_id_val
            return (
                updated,
                _format_char_map_summary(svc, updated),
                _status_html(f"За спикером «{spk_name}» закреплён выбранный голос."),
            )

        btn_dub_assign_voice.click(
            _on_dub_assign_voice,
            inputs=[dub_spk_select, dub_spk_voice, dub_spk_map_state],
            outputs=[dub_spk_map_state, dub_spk_summary, dub_status],
        )

        def _on_dub_save_edits(
            proj_id: str,
            edited_txt: str,
            spk_map: dict[str, str],
            eng_val: str,
            qual_val: str,
            bg_gain_val: float,
            duck_val: float,
        ) -> tuple[Any, ...]:
            try:
                if not proj_id:
                    raise ValueError("Сначала выполните «Шаг 1» или загрузите сохранённый проект дубляжа.")
                proj, pending_cnt = dub.save_user_edits(
                    proj_id,
                    edited_script=edited_txt,
                    speaker_voices=spk_map,
                    tts_engine=eng_val,
                    quality_mode=qual_val,
                    background_gain_db=float(bg_gain_val),
                    ducking_db=-abs(float(duck_val)),
                )
                msg = (
                    f"Правки перевода сохранены на Google Диск. "
                    f"Ожидают озвучки: {pending_cnt} из {len(proj.segments)} сегментов."
                )
                return (
                    *_unpack_dubbing_project_ui(proj),
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(),
                )
            except Exception as exc:
                return _empty_dubbing_error_tuple(f"Ошибка сохранения правок: {exc}")

        btn_dub_save_edits.click(
            _on_dub_save_edits,
            inputs=[
                dub_project_id_state,
                dub_script_editor,
                dub_spk_map_state,
                dub_engine,
                dub_quality,
                dub_bg_gain,
                dub_duck_db,
            ],
            outputs=_dub_full_outputs,
        )

        def _on_dub_render(
            proj_id: str,
            edited_txt: str,
            spk_map: dict[str, str],
            eng_val: str,
            qual_val: str,
            bg_gain_val: float,
            duck_val: float,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                if not proj_id:
                    raise ValueError("Сначала выполните «Шаг 1. Распознать видео и подготовить перевод».")
                dub.save_user_edits(
                    proj_id,
                    edited_script=edited_txt,
                    speaker_voices=spk_map,
                    tts_engine=eng_val,
                    quality_mode=qual_val,
                    background_gain_db=float(bg_gain_val),
                    ducking_db=-abs(float(duck_val)),
                )
                proj = dub.synthesize_and_mux(
                    proj_id,
                    only_pending=True,
                    export_mp3=bool(mp3_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                msg = (
                    f"Готово! Дублированное видео MP4 собрано ({proj.video_duration_sec:.1f} сек, "
                    f"сегментов: {len(proj.segments)}, все реплики подогнаны по таймкодам и сведены с фоном)."
                )
                return (
                    *_unpack_dubbing_project_ui(proj),
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return _empty_dubbing_error_tuple(f"Ошибка озвучки и сборки видео: {exc}")

        btn_dub_render.click(
            _on_dub_render,
            inputs=[
                dub_project_id_state,
                dub_script_editor,
                dub_spk_map_state,
                dub_engine,
                dub_quality,
                dub_bg_gain,
                dub_duck_db,
                dub_export_mp3,
            ],
            outputs=_dub_full_outputs,
        )

        def _on_dub_load_proj(saved_id: str | None) -> tuple[Any, ...]:
            try:
                if not saved_id:
                    raise ValueError("Выберите проект дубляжа из списка.")
                proj = dub.store.load(saved_id)
                msg = (
                    f"Загружен проект «{proj.title}»: готово {proj.completed_segments_count}/{len(proj.segments)} сегментов."
                )
                return (
                    *_unpack_dubbing_project_ui(proj),
                    _status_html(msg),
                    _format_telemetry_html(svc),
                    gr.update(),
                )
            except Exception as exc:
                return _empty_dubbing_error_tuple(f"Не удалось загрузить проект: {exc}")

        btn_dub_load_proj.click(
            _on_dub_load_proj,
            inputs=[dub_saved_projects],
            outputs=_dub_full_outputs,
        )

        def _on_dub_refresh_projs() -> Any:
            opts = _format_dubbing_project_options(dub)
            return gr.update(choices=opts, value=opts[0][1] if opts else None)

        btn_dub_refresh_projs.click(_on_dub_refresh_projs, outputs=[dub_saved_projects])

        def _on_dub_seg_select(
            proj_id: str,
            seg_idx: int | None,
        ) -> tuple[str, str, str | None, str, str | None, str | None, str | None, str | None, int]:
            if not proj_id or seg_idx is None:
                return "", "calm", None, "", None, None, None, None, 1
            try:
                proj = dub.store.load(proj_id)
                idx = int(seg_idx)
                if not (0 <= idx < len(proj.segments)):
                    return "", "calm", None, "", None, None, None, None, 1
                seg = proj.segments[idx]
                fitted_p = seg.fitted_wav_path if (seg.fitted_wav_path and Path(seg.fitted_wav_path).exists()) else None
                p1, p2, p3, p4, sel_num = _unpack_take_players(seg.takes)
                return (
                    seg.translated_text,
                    seg.emotion,
                    fitted_p,
                    _format_takes_diagnostics(seg.takes),
                    p1,
                    p2,
                    p3,
                    p4,
                    sel_num,
                )
            except Exception:
                return "", "calm", None, "", None, None, None, None, 1

        dub_seg_picker.change(
            _on_dub_seg_select,
            inputs=[dub_project_id_state, dub_seg_picker],
            outputs=[
                dub_seg_tr_edit,
                dub_seg_emo_edit,
                dub_seg_fitted_player,
                dub_seg_takes_info,
                dub_take_p1,
                dub_take_p2,
                dub_take_p3,
                dub_take_p4,
                dub_take_pick_radio,
            ],
        )

        def _on_dub_regen_one(
            proj_id: str,
            seg_idx: int | None,
            new_tr: str,
            new_emo: str,
            regen_mode: str,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                if not proj_id or seg_idx is None:
                    raise ValueError("Выберите сегмент дубляжа для перегенерации.")
                proj = dub.regenerate_segment(
                    proj_id,
                    int(seg_idx),
                    new_translation=new_tr,
                    new_emotion=new_emo,
                    quality_mode=regen_mode,
                    export_mp3=bool(mp3_val),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                return (
                    *_unpack_dubbing_project_ui(proj),
                    _status_html(f"Сегмент №{int(seg_idx) + 1} переозвучен, уложен по таймкоду и вшит в MP4."),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return _empty_dubbing_error_tuple(f"Ошибка перегенерации сегмента: {exc}")

        btn_dub_regen_one.click(
            _on_dub_regen_one,
            inputs=[
                dub_project_id_state,
                dub_seg_picker,
                dub_seg_tr_edit,
                dub_seg_emo_edit,
                dub_seg_regen_mode,
                dub_export_mp3,
            ],
            outputs=_dub_full_outputs,
        )

        def _on_dub_apply_take(
            proj_id: str,
            seg_idx: int | None,
            take_num: int,
            mp3_val: bool,
        ) -> tuple[Any, ...]:
            try:
                if not proj_id or seg_idx is None:
                    raise ValueError("Выберите сегмент и номер дубля.")
                proj = dub.select_segment_take(
                    proj_id,
                    int(seg_idx),
                    int(take_num),
                    export_mp3=bool(mp3_val),
                )
                return (
                    *_unpack_dubbing_project_ui(proj),
                    _status_html(f"Для сегмента №{int(seg_idx) + 1} выбран дубль №{int(take_num)} — видео MP4 обновлено."),
                    _format_telemetry_html(svc),
                    gr.update(),
                )
            except Exception as exc:
                return _empty_dubbing_error_tuple(f"Ошибка выбора дубля: {exc}")

        btn_dub_apply_take.click(
            _on_dub_apply_take,
            inputs=[dub_project_id_state, dub_seg_picker, dub_take_pick_radio, dub_export_mp3],
            outputs=_dub_full_outputs,
        )

        # --- Обработчики ИНСТРУМЕНТОВ (Словарь, VRAM) и ИСТОРИИ ---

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

        # --- Обработчики ЗВУКОВ И МУЗЫКИ ---

        def _sound_success(out: SoundJobOutput) -> tuple[Any, ...]:
            details = "\n".join(
                f"Вариант {v.number}: {v.stats.duration_sec:.1f} сек, "
                f"{v.stats.lufs:.1f} LUFS, зерно {v.seed}"
                for v in out.variants
            )
            players = [
                gr.update(value=str(out.variants[i].wav_path), visible=True)
                if i < len(out.variants)
                else gr.update(value=None, visible=False)
                for i in range(MAX_VARIANTS)
            ]
            mp3s = [str(v.mp3_path) for v in out.variants if v.mp3_path]
            return (
                _status_html(f"Готово.\nЗапрос к модели: {out.prompt_used}\n{details}"),
                *players,
                gr.update(value=mp3s or None, visible=bool(mp3s)),
                _format_telemetry_html(svc),
                gr.update(choices=_format_history_options(svc)),
            )

        def _sound_failure(exc: Exception) -> tuple[Any, ...]:
            # Готовые варианты до сбоя уже лежат в истории, поэтому обновляем и её
            return (
                _status_html(f"Не получилось: {exc}", is_error=True),
                *[gr.update(value=None, visible=False) for _ in range(MAX_VARIANTS)],
                gr.update(value=None, visible=False),
                _format_telemetry_html(svc),
                gr.update(choices=_format_history_options(svc)),
            )

        def _on_sfx(
            text_val: str,
            dur_val: float,
            var_val: float,
            hq_val: bool,
            seed_val: float | None,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                return _sound_success(
                    snd.generate_sfx(
                        text_val,
                        duration_sec=float(dur_val),
                        variants=int(var_val),
                        high_quality=bool(hq_val),
                        seed=int(seed_val) if seed_val else None,
                        export_mp3=bool(mp3_val),
                        progress_cb=lambda frac, desc: progress(frac, desc=desc),
                    )
                )
            except Exception as exc:
                return _sound_failure(exc)

        btn_sfx.click(
            _on_sfx,
            inputs=[sfx_text, sfx_duration, sfx_variants, sfx_hq, sfx_seed, sfx_mp3],
            outputs=[sfx_status, *sfx_players, sfx_files, telemetry_box, hist_dropdown],
        )

        def _on_music(
            text_val: str,
            dur_val: float,
            var_val: float,
            lyrics_val: str,
            vocal_val: str,
            bpm_val: float | None,
            seed_val: float | None,
            mp3_val: bool,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                return _sound_success(
                    snd.generate_music(
                        text_val,
                        duration_sec=float(dur_val),
                        variants=int(var_val),
                        lyrics=lyrics_val or "",
                        vocal_language=vocal_val,
                        bpm=int(bpm_val) if bpm_val else None,
                        seed=int(seed_val) if seed_val else None,
                        export_mp3=bool(mp3_val),
                        progress_cb=lambda frac, desc: progress(frac, desc=desc),
                    )
                )
            except Exception as exc:
                return _sound_failure(exc)

        btn_mus.click(
            _on_music,
            inputs=[
                mus_text,
                mus_duration,
                mus_variants,
                mus_lyrics,
                mus_vocal_lang,
                mus_bpm,
                mus_seed,
                mus_mp3,
            ],
            outputs=[mus_status, *mus_players, mus_files, telemetry_box, hist_dropdown],
        )

        # --- Обработчики СРАВНЕНИЯ ---

        cmp_engine_1.change(_on_engine_change, inputs=[cmp_engine_1], outputs=[cmp_voice_1])
        cmp_engine_2.change(_on_engine_change, inputs=[cmp_engine_2], outputs=[cmp_voice_2])

        def _on_cmp_run(
            text_val: str,
            eng_1: str,
            voice_1: str,
            eng_2: str,
            voice_2: str,
            progress: Any = gr.Progress(),
        ) -> tuple[Any, ...]:
            try:
                if not voice_1 or not voice_2:
                    raise ValueError("Выберите голос для каждого участника.")
                pair = cmp.create(
                    text_val,
                    (Contender(eng_1, voice_1), Contender(eng_2, voice_2)),
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                )
                # Панель состояния и историю не обновляем: они выдали бы порядок участников
                return (
                    pair.comparison_id,
                    _status_html("Образцы готовы. Прослушайте оба и проголосуйте."),
                    pair.sample("A").wav_path,
                    pair.sample("B").wav_path,
                    None,
                    "",
                    gr.update(visible=False),
                )
            except Exception as exc:
                return (
                    "",
                    _status_html(f"Не получилось: {exc}", is_error=True),
                    None,
                    None,
                    None,
                    "",
                    gr.update(visible=False),
                )

        btn_cmp_run.click(
            _on_cmp_run,
            inputs=[cmp_text, cmp_engine_1, cmp_voice_1, cmp_engine_2, cmp_voice_2],
            outputs=[
                cmp_id_state,
                cmp_status,
                cmp_player_a,
                cmp_player_b,
                cmp_vote,
                cmp_reveal,
                btn_cmp_default,
            ],
        )

        def _on_cmp_vote(comparison_id: str, winner: str | None) -> tuple[Any, ...]:
            try:
                pair = cmp.vote(comparison_id, winner or "")
                verdict = "Ничья." if pair.winner == TIE else f"Ваш выбор: {pair.winner}."
                return (
                    _status_html(
                        f"{verdict}\nA: {pair.sample('A').title}\nB: {pair.sample('B').title}"
                    ),
                    gr.update(visible=pair.winner != TIE),
                    cmp.scoreboard(),
                    _format_telemetry_html(svc),
                    gr.update(choices=_format_history_options(svc)),
                )
            except Exception as exc:
                return (
                    _status_html(str(exc), is_error=True),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        btn_cmp_vote.click(
            _on_cmp_vote,
            inputs=[cmp_id_state, cmp_vote],
            outputs=[cmp_reveal, btn_cmp_default, cmp_scores, telemetry_box, hist_dropdown],
        )

        def _on_cmp_default(comparison_id: str) -> tuple[str, Any]:
            try:
                engine_id = cmp.set_winner_as_default(comparison_id)
                title = next(label for label, value in ENGINE_CHOICES if value == engine_id)
                return _status_html(f"Движок по умолчанию: {title}."), engine_id
            except Exception as exc:
                return _status_html(str(exc), is_error=True), gr.update()

        btn_cmp_default.click(_on_cmp_default, inputs=[cmp_id_state], outputs=[cmp_status, tts_engine])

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


def _warm_up(svc: StudioTTSService) -> None:
    started = time.monotonic()
    try:
        svc.warm_up(_default_engine(svc))
        print(f"Модель озвучки готова к работе ({time.monotonic() - started:.0f} с).")
    except Exception as exc:
        # Та же ошибка с пояснением появится в интерфейсе, когда пользователь нажмёт «Озвучить»
        print(f"Не удалось подготовить модель заранее: {exc}")


def launch_studio(
    service: StudioTTSService | None = None,
    *,
    share: bool = True,
    inline: bool = True,
    server_port: int | None = None,
    warm_up: bool = True,
) -> Any:
    """Запускает Gradio внутри ноутбука Google Colab (плюс публичная ссылка для полноэкранного телефона)."""
    svc = service or StudioTTSService()
    demo = build_gradio_app(svc)
    if warm_up:
        # Пока открывается страница, модель уже скачивается и загружается
        threading.Thread(target=_warm_up, args=(svc,), daemon=True).start()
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
            str(STUDIO_VOICES_DIR),
        ]
    return demo.launch(**launch_kwargs)
