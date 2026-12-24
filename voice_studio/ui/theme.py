"""Строгий матовый стиль рабочего инструмента монтажёра (экран 360–430 px, одна колонка, без градиентов и эмодзи)."""

from __future__ import annotations

STUDIO_CSS = """
/* Студия речевого монтажа «ДУБЛЬ» — мобильная консоль 360–430 px */
:root, .dark, body, .gradio-container {
    --bg-console: #121417;
    --bg-panel: #181b20;
    --bg-input: #101215;
    --border-line: #282d35;
    --border-focus: #d9822b;
    --accent-amber: #d9822b;
    --accent-amber-hover: #e5943f;
    --text-main: #e6e9ef;
    --text-muted: #9aa2b1;
    --danger-bg: #2b1618;
    --danger-border: #8c333a;
    --ok-bg: #14241b;
    --ok-border: #2e6b47;
    background: #121417 !important;
    background-image: none !important;
    color: #e6e9ef !important;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}

/* Переменные Gradio: одинаковый тёмный вид независимо от светлой или тёмной темы телефона */
.gradio-container, .gradio-container.dark, .dark .gradio-container {
    color-scheme: dark;
    --body-background-fill: #121417;
    --body-text-color: #e6e9ef;
    --body-text-color-subdued: #9aa2b1;
    --background-fill-primary: #181b20;
    --background-fill-secondary: #16191e;
    --block-background-fill: #181b20;
    --block-border-color: #282d35;
    --block-label-background-fill: #16191e;
    --block-label-text-color: #9aa2b1;
    --block-label-border-color: #282d35;
    --block-title-text-color: #b5bcc9;
    --block-info-text-color: #9aa2b1;
    --panel-background-fill: #181b20;
    --border-color-primary: #282d35;
    --border-color-accent: #d9822b;
    --color-accent: #d9822b;
    --color-accent-soft: #222730;
    --slider-color: #d9822b;
    --link-text-color: #e5943f;
    --link-text-color-hover: #e5943f;
    --link-text-color-visited: #e5943f;
    --link-text-color-active: #e5943f;
    --input-background-fill: #101215;
    --input-background-fill-focus: #101215;
    --input-border-color: #2b313a;
    --input-border-color-focus: #d9822b;
    --input-placeholder-color: #7d8696;
    --button-secondary-background-fill: #1e2229;
    --button-secondary-text-color: #e6e9ef;
    --checkbox-background-color: #101215;
    --checkbox-background-color-selected: #d9822b;
    --checkbox-border-color: #3a424e;
    --checkbox-border-color-selected: #d9822b;
    --checkbox-label-background-fill: #1e2229;
    --checkbox-label-background-fill-hover: #252a32;
    --checkbox-label-background-fill-selected: #252a32;
    --checkbox-label-border-color: #323842;
    --checkbox-label-text-color: #e6e9ef;
    --checkbox-label-text-color-selected: #e6e9ef;
    --table-even-background-fill: #181b20;
    --table-odd-background-fill: #16191e;
    --table-row-focus: #222730;
    --neutral-200: #323842;
}

/* Строгая одноколоночная верстка под телефон 360–430 px */
.gradio-container {
    max-width: 430px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 8px 10px 28px 10px !important;
    box-sizing: border-box !important;
    background-image: none !important;
}

/* Запрет любых градиентов и лишних декоративных рамок */
*, *::before, *::after {
    background-image: none !important;
}

.dubl-header {
    border-bottom: 1px solid #282d35;
    padding: 8px 2px 10px 2px;
    margin-bottom: 8px;
}

.dubl-title {
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #e6e9ef;
    margin: 0;
}

.dubl-subtitle {
    font-size: 12px;
    color: #9aa2b1;
    margin: 3px 0 0 0;
    font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}

.dubl-telemetry {
    background-color: #181b20;
    border: 1px solid #282d35;
    border-radius: 4px;
    padding: 7px 9px;
    font-size: 12px;
    line-height: 1.45;
    color: #c5ccd8;
    font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    margin-bottom: 8px;
}

/* Крупные кнопки действий под палец (>= 48 px); служебные кнопки плееров и списков не трогаем */
button.primary, button.secondary, button.stop, .gr-button {
    min-height: 48px !important;
    border-radius: 4px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    box-shadow: none !important;
    width: 100% !important;
}

button.primary, .gr-button-primary {
    background-color: #d9822b !important;
    color: #111316 !important;
    border: 1px solid #d9822b !important;
}

button.primary:hover, .gr-button-primary:hover {
    background-color: #e5943f !important;
    border-color: #e5943f !important;
}

button.secondary, .gr-button-secondary {
    background-color: #1e2229 !important;
    color: #e6e9ef !important;
    border: 1px solid #323842 !important;
}

button.stop, .gr-button-stop {
    background-color: #2b1618 !important;
    color: #f2b8bc !important;
    border: 1px solid #8c333a !important;
}

/* Вкладки разделов — горизонтальная прокрутка пальцем без сжатия текста */
.tab-nav, [role="tablist"] {
    display: flex !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
    gap: 4px !important;
    border-bottom: 1px solid #282d35 !important;
    padding-bottom: 4px !important;
    scrollbar-width: none;
    height: auto !important;
}

[role="tablist"]::after {
    display: none !important;
}

.tab-wrapper {
    height: auto !important;
}

/* Gradio прячет не поместившиеся вкладки в меню «…», измеряя невидимую копию кнопок.
   Копию сжимаем: все разделы остаются в одной полосе, которую листают пальцем. */
.tab-container.visually-hidden button {
    width: 1px !important;
    min-width: 0 !important;
    flex: 0 0 1px !important;
    padding: 0 !important;
    border: 0 !important;
    overflow: hidden !important;
}

.tab-nav button, [role="tab"] {
    min-height: 42px !important;
    width: auto !important;
    flex: 0 0 auto !important;
    padding: 8px 12px !important;
    font-size: 13px !important;
    background-color: #16191e !important;
    color: #9aa2b1 !important;
    border: 1px solid #252a32 !important;
    border-radius: 3px !important;
}

.tab-nav button.selected, [role="tab"][aria-selected="true"] {
    background-color: #222730 !important;
    color: #e6e9ef !important;
    border-color: #d9822b !important;
}

/* Заголовки раскрывающихся блоков */
button.label-wrap, button.label-wrap span {
    color: #e6e9ef !important;
}

/* Список выбора: длинное название не заезжает под стрелку */
input[role="listbox"], input[role="combobox"] {
    padding-right: 34px !important;
    text-overflow: ellipsis;
}

/* Поля ввода и панели */
textarea, input[type="text"], input[type="number"], select {
    background-color: #101215 !important;
    color: #e6e9ef !important;
    border: 1px solid #2b313a !important;
    border-radius: 4px !important;
    font-size: 15px !important;
}

textarea:focus, input[type="text"]:focus {
    border-color: #d9822b !important;
    outline: none !important;
}

.dubl-status-ok {
    background-color: #14241b;
    border-left: 3px solid #2e6b47;
    padding: 8px 10px;
    font-size: 13px;
    color: #d7efe0;
}

.dubl-status-err {
    background-color: #2b1618;
    border-left: 3px solid #c94a53;
    padding: 8px 10px;
    font-size: 13px;
    color: #ffd7da;
}

.dubl-stage-note {
    background-color: #181b20;
    border: 1px solid #282d35;
    padding: 12px;
    font-size: 13px;
    line-height: 1.5;
    color: #b5bcc9;
}
"""
