# Модели и лицензии (MODELS.md)

Документ фиксирует выбор открытых моделей для студии речевого монтажа **«Дубль» (`voice-studio`)** под **Google Colab GPU NVIDIA T4 (16 ГБ VRAM, архитектура Turing `sm_75`)**, их реальные зависимости, формат русских ударений и правовой статус весов для **монетизируемых видео** (YouTube, реклама, коммерческие игры, подкасты, клиентские проекты).

Главное правило проекта:
- **По умолчанию включены только модели, чьи веса явно разрешают коммерческое использование и монетизацию аудио/видео** (`Apache-2.0`, `MIT`, `CC-BY-4.0`).
- **В видеопамяти (VRAM) единовременно находится строго одна тяжёлая модель**: менеджер памяти выгружает предыдущий адаптер и завершает его изолированный рабочий процесс перед загрузкой следующего.
- **Конфликтующие Python-зависимости изолированы** по отдельным overlay-окружениям (`PYTHONPATH` + отдельный worker-процесс), переиспользуя системный CUDA `torch`/`torchaudio` в Colab без повторного скачивания гигабайтных пакетов.

---

## Сводная таблица включённых моделей (по умолчанию)

| Назначение | Этап | Модель / чекпоинт | Репозиторий и README | Лицензия весов | Монетизируемые видео | VRAM на T4 (fp16) | Группа изоляции |
|---|---|---|---|---|---|---|---|
| TTS (готовые тембры + инструкции стиля) | 1 | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (и быстрый `0.6B-CustomVoice`) | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [HF Card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | `Apache-2.0` | **Да** (без ограничений) | ~4.6 ГБ (`1.7B`) / ~2.2 ГБ (`0.6B`) | `qwen_tts` (`transformers==4.57.3`) |
| Voice Design (голос по текстовому описанию) | 1 | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | [HF Card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) | `Apache-2.0` | **Да** (без ограничений) | ~4.6 ГБ | `qwen_tts` (`transformers==4.57.3`) |
| Voice Cloning (клонирование по образцу 5–30 сек) | 1 | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (и `0.6B-Base`) + `Qwen3-TTS-Tokenizer-12Hz` | [HF Card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | `Apache-2.0` | **Да** (при наличии прав на исходный голос) | ~4.6 ГБ | `qwen_tts` (`transformers==4.57.3`) |
| TTS + Voice Cloning + контроль экспрессии | 1 | **Chatterbox Multilingual V3** (`ResembleAI/chatterbox`, `t3_model="v3"`, 23 языка вкл. `ru`/`en`) | [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox), [HF Card](https://huggingface.co/ResembleAI/chatterbox) | `MIT` | **Да** (встроен неслышимый водяной знак PerTh) | ~3.2 ГБ | `chatterbox` (`transformers==5.2.0`, `diffusers==0.29.0`) |
| Эмоция фразы по смыслу текста | 1, 2, 4 | `MaxKazak/ruBert-base-russian-emotion-detection` | [HF Card](https://huggingface.co/MaxKazak/ruBert-base-russian-emotion-detection) | `Apache-2.0` | **Да** | 0 (CPU) | системный `transformers` |
| Оценка сходства голоса (режим «Максимум») и эмбеддинги дикторов | 2, 3 | `speechbrain/spkrec-ecapa-voxceleb` (ECAPA-TDNN) | [HF Card](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | `Apache-2.0` | **Да** | ~0.5 ГБ (или CPU) | `core_audio` |
| Speech-to-Text (таймкоды слов, проверка дублей в «Максимум», SRT) | 2, 3, 4 | `Systran/faster-whisper-large-v3-turbo` (опц. `large-v3`) | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper), [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | `MIT` | **Да** | ~2.2 ГБ (`float16`) | `whisper` (`ctranslate2`) |
| Voice Changer (замена тембра с сохранением интонации) | 3 | **Chatterbox VC** (`chatterbox.vc.ChatterboxVC`, S3Gen zero-shot) + альтернатива **OpenVoice V2** (`myshell-ai/OpenVoice_v2`) | [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox), [myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice) | `MIT` (обе модели) | **Да** (при наличии прав на целевой голос) | ~2.8 ГБ (`ChatterboxVC`) / ~1.6 ГБ (`OpenVoice V2`) | `chatterbox` / `openvoice` |
| Voice Isolator (отделение голоса от музыки и сложного шума) | 3, 4 | **Mel-Band-RoFormer** (`KimberleyJSN/melbandroformer` через `audio-separator`) + альтернатива **Demucs v4** (`htdemucs_ft`) | [KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer), [facebookresearch/demucs](https://github.com/facebookresearch/demucs) | `MIT` (обе модели и веса) | **Да** | ~3.8 ГБ (`Mel-Band-RoFormer`) / ~2.4 ГБ (`htdemucs`) | `separator` |
| Разделение по говорящим (Diarization) | 3, 4 | **Silero VAD** (`snakers4/silero-vad`) + **ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`) + спектральная кластеризация (опц. `pyannote/speaker-diarization-community-1`) | [snakers4/silero-vad](https://github.com/snakers4/silero-vad), [pyannote-audio](https://github.com/pyannote/pyannote-audio) | `MIT` + `Apache-2.0` (опц. `CC-BY-4.0` для pyannote Community-1) | **Да** (не требует HF-токена по умолчанию) | ~0.8 ГБ | `core_audio` |
| Перевод для дубляжа с укладкой по длительности | 4 | `Qwen/Qwen3-4B-Instruct-2507` (4-bit / fp16) | [HF Card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | `Apache-2.0` | **Да** | ~5.2 ГБ (`4-bit` / `fp8`) — ~8.0 ГБ (`fp16`) | `llm_translate` |
| Звуковые эффекты по описанию (SFX) | 5 | **MOSS-SoundEffect v2.0** (`OpenMOSS-Team/MOSS-SoundEffect-v2.0`, Flow-Matching DiT, 48 кГц моно до 30 сек, описания EN / ZH) | [HF Card](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0), [OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) | `Apache-2.0` | **Да** (без ограничений) | ~11.5 ГБ (оценка по размеру весов; скачивается ~11.2 ГБ) | `moss_sfx` |
| Музыка по описанию | 5 | **ACE-Step 1.5 turbo** (`ACE-Step/Ace-Step1.5`, `acestep-v15-turbo`, 48 кГц стерео, 8 шагов) | [ace-step/ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5), [HF Card](https://huggingface.co/ACE-Step/Ace-Step1.5) | `MIT` | **Да** | ~7.5 ГБ (оценка) | `ace_step` |

---

## Подробное сравнение и обоснование выбора по категориям

### 1. Синтез речи, дизайн и клонирование голоса (Этап 1)

1. **Семейство `Qwen3-TTS` (`1.7B-VoiceDesign`, `1.7B-CustomVoice`, `1.7B-Base`)**
   - **Лицензия**: `Apache-2.0` (код и веса). Разрешена любая коммерческая эксплуатация и монетизация контента.
   - **Особенности на T4**: T4 имеет архитектуру Turing (`sm_75`), где `FlashAttention-2` аппаратно не поддерживается (требуется `sm_80+`), а `bfloat16` эмулируется медленнее `float16`. Поэтому адаптер на T4 автоматически загружает веса в `torch.float16` с `attn_implementation="sdpa"`.
   - **Формат русских ударений**:
     - Базовые официальные чекпоинты `Qwen3-TTS` обучены на обычной русской орфографии: они **отлично учитывают букву `ё`** и фонетическое написание из словаря произношения, но знак комбинируемого акута `U+0301` (`а́`) против словаря выполняют лишь в ~17% случаев, а при сплошной расстановке `U+0301` речь становится механической. Символ `+` (`з+амок`) базовый Qwen3-TTS читать не умеет (может произнести «плюс» или исказить слог).
     - Поэтому конвейер подготовки текста для `Qwen3-TTS` по умолчанию: восстанавливает `ё`, применяет замены из пользовательского словаря, раскрывает числа/даты/сокращения и **снимает служебные метки `+` и `U+0301`** перед подачей в токенизатор (с опцией сохранить `U+0301`, если пользователь вручную подключил сторонний стресс-адаптер).

2. **Chatterbox Multilingual V3 (`ResembleAI/chatterbox`, `chatterbox-tts==0.1.7`)**
   - **Лицензия**: `MIT` (код и веса). Полностью разрешено использование в монетизируемых видео. В аудио по умолчанию встраивается неслышимая нейросетевая метка `resemble-perth`.
   - **Параметры выразительности и стабильности**: поддерживает тонкую настройку `exaggeration` (интенсивность эмоций, по умолчанию `0.5`), `cfg_weight` (следование тембру/темпу референса, `0.0–1.0`, для кросс-языкового клонирования без иностранного акцента рекомендуется снижать `cfg_weight` к `0.2–0.3`) и `temperature` (стабильность генерации).
   - **Формат русских ударений**:
     - В исходном коде `chatterbox/models/tokenizers/tokenizer.py` (`MTLTokenizer`) русский текст проходит `lowercase -> unicodedata.normalize("NFKD") -> add_russian_stress()`, где штатный `RussianTextStresser` ставит **комбинируемый акут `U+0301` (`\u0301`) после ударной гласной** (`за́мок` -> `з` + `а` + `\u0301` + `м` + `о` + `к`), а буква `ё` раскладывается в `е` + `\u0308`. Штатная зависимость `russian-text-stresser` не ставится на Python 3.12 (Issues `#304`, `#340`), поэтому студия выполняет расстановку ударений собственным нормализатором (пользовательский словарь + встроенный словарь омографов/сложных слов + опционально `RUAccent` `MIT`) и передаёт в `Chatterbox Multilingual V3` **именно формат `U+0301` после ударной гласной** с сохранённой `ё`.
   - **Изоляция конфликта с `qwen-tts`**: на PyPI `qwen-tts==0.1.1` жёстко требует `transformers==4.57.3`, тогда как `chatterbox-tts==0.1.7` требует `transformers==5.2.0` и пинит `torch==2.6.0`, `numpy<2.0.0`. Наш менеджер окружений ставит `chatterbox-tts` с `--no-deps` в отдельное overlay-окружение со своим `transformers==5.2.0`, не ломая `qwen-tts` и системный CUDA PyTorch в Colab.

---

### 2. Voice Changer — проверка Chatterbox VC и альтернатив (Этап 3)

Сравнены 4 актуальных решения для T4 (16 ГБ):
1. **`ChatterboxVC` (`chatterbox.vc`, S3Gen zero-shot)** — **основной выбор**: `MIT`, ~2.8 ГБ VRAM, не требует обучения под диктора (хватает образца 5–30 сек), точно переносит интонацию, паузы и тайминг исходной записи.
2. **`OpenVoice V2` (`myshell-ai/OpenVoice_v2`, `ToneColorConverter`)** — **включённая лёгкая альтернатива**: `MIT` («Free for both commercial and research use»), ~1.6 ГБ VRAM, быстрый перенос тембра при сохранении ритмики и акцента исходной дорожки.
3. **`Seed-VC` (`Plachtaa/seed-vc`)** — высокое качество zero-shot конверсии, но репозиторий заархивирован автором в ноябре 2025 г., а лицензия `GPL-3.0` накладывает copyleft-требования на распространение производного кода. Оставлен как справочная альтернатива, не требуется при наличии `ChatterboxVC` + `OpenVoice V2` под `MIT`.
4. **`RVC v2`** — `MIT`, но требует отдельного обучения весов на датасете диктора (10+ минут) вместо мгновенного образца 5–30 сек.

---

### 3. Распознавание речи, разделение говорящих и изоляция голоса (Этапы 2–4)

- **Распознавание (`faster-whisper`)**: чекпоинт `large-v3-turbo` (`MIT`) даёт точность уровня `large-v3` на русском и английском при вчетверо большей скорости на T4 (~2.2 ГБ VRAM в `float16`), выдаёт пословные таймкоды (`word_timestamps=True`) для подгонки дубляжа и верификации дублей в режиме «Максимум».
- **Изоляция голоса (`Mel-Band-RoFormer` vs `Demucs v4`)**:
  - Сравнение показало, что `Mel-Band-RoFormer` (`KimberleyJSN/melbandroformer`, веса под `MIT`, запуск через `audio-separator` `MIT`) достигает ~12.6+ дБ SDR на вокале против ~9.0–9.2 дБ у `Demucs v4` (`htdemucs`, `MIT`) и заметно чище убирает фоновую музыку и реверберацию перед дубляжом или клонированием. `Demucs v4` сохранён как быстрый 4-stem режим.
  - Для мгновенной автоочистки стационарного шума микрофона при клонировании голоса (Этап 1) используется спектральный шумоподавитель (`noisereduce`, `MIT`) + фильтр ВЧ 80 Гц без выгрузки TTS-модели из GPU.
- **Разделение говорящих (Diarization)**:
  - Сравнены `pyannote.audio`, `NVIDIA NeMo Sortformer` и связка `Silero VAD + SpeechBrain ECAPA-TDNN`. `Sortformer` ограничен 4 спикерами и тянет тяжёлый стек NeMo; классический `pyannote/speaker-diarization-3.1` требует ручного принятия условий на Hugging Face и ввода токена (неудобно с телефона). Поэтому по умолчанию работает связка `Silero VAD` (`MIT`) + `ECAPA-TDNN` (`Apache-2.0`), не требующая токенов, с опциональным подключением `pyannote` (`CC-BY-4.0`).

---

### 4. Перевод, звуковые эффекты и музыка (Этапы 4–5)

- **Перевод для дубляжа**: выбран `Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`, ~5.2 ГБ VRAM в 4-bit/fp8). В отличие от `NLLB-200` (`CC-BY-NC-4.0` — запрет коммерции!) и буквальных `OPUS-MT`, инструктивная модель умеет адаптировать длину русской/английской фразы под тайминг исходной реплики (`укладка текста`), после чего пользователь может отредактировать любую строку вручную.
- **Звуковые эффекты (SFX)**: выбран **`OpenMOSS-Team/MOSS-SoundEffect-v2.0`** (`Apache-2.0`, DiT + Flow Matching, 48 кГц моно, до 30 сек, оценка ~11.5 ГБ VRAM — на T4 помещается только потому, что остальные модели выгружены). Это редкая современная SFX-модель с чистой лицензией `Apache-2.0` без некоммерческих оговорок.
- **Музыка по описанию**: выбран **`ACE-Step 1.5 turbo`** (`MIT`, оценка ~7.5 ГБ VRAM): композиции до 4 минут, песни со словами и лицензия, разрешающая коммерческое использование, в отличие от весов `MusicGen`. Языковая модель-планировщик (3.7 ГБ) не скачивается: студия работает в режиме «только DiT».
- **Язык описаний**: обе модели студия получает на английском. Русское описание переводит `Qwen3-4B`, готовый запрос показывается в интерфейсе.

---

## Модели с запретом или ограничениями на коммерцию (НЕ включены по умолчанию)

В соответствии с правилами проекта следующие модели **исключены из конфигурации по умолчанию**:

| Модель | Категория | Лицензия весов | Причина отключения по умолчанию |
|---|---|---|---|
| `Mistral Voxtral TTS` (4B) | TTS | `CC-BY-NC-4.0` | Прямой запрет коммерческого использования и монетизации без платной лицензии. |
| `k2-fsa/OmniVoice` (0.6B) | TTS | `CC-BY-NC-4.0` | Веса некоммерческие из-за лицензий обучающих корпусов. |
| `Microsoft VibeVoice` | TTS | Research-only notice | Карточка ограничивает использование исследованиями и принудительно вставляет голосовую оговорку. |
| `siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf` | LoRA ударений для Qwen3-TTS | Код `Apache-2.0`, но данные с NC-следом | Разметка обучалась детектором с некоммерческими корпусами; автор предупреждает о проверке перед коммерцией. По умолчанию выключен. |
| `facebook/nllb-200-*` | Перевод | `CC-BY-NC-4.0` | Запрещено использование в коммерческих/монетизируемых проектах. |
| `facebook/audiogen-medium` | SFX | `CC-BY-NC-4.0` | Веса AudioCraft запрещены для коммерческой монетизации. |
| `cvssp/audioldm2` | SFX / Музыка | `CC-BY-NC-SA-4.0` | Запрещено коммерческое использование. |
| `declare-lab/TangoFlux` | SFX | Research & Non-Commercial | В карточке модели прямо указано: *«for non-commercial research use only»*. |
| `hkchengrex/MMAudio` | Video-to-SFX | `CC-BY-NC-4.0` (веса) | Код `MIT`, но чекпоинты строго `CC-BY-NC-4.0`. |
| `FunAudioLLM/ThinkSound` | Foley / SFX | Non-Commercial | В README явно запрещено коммерческое использование. |
| `stabilityai/stable-audio-open-1.0` / `small` | SFX | Stability AI Community License | Требует регистрации, gated-доступа и ограничивает выручку порогом \$1M/год. Заменён на `MOSS-SoundEffect-v2.0` (`Apache-2.0`). |
| `facebook/musicgen-*` | Музыка | `CC-BY-NC-4.0` | Веса Meta AudioCraft закрыты для коммерческого использования; заменён на `ACE-Step 1.5` (`MIT`). |

---

## Встроенные русские голоса

Файлы в `voice_studio/assets/voices` полностью синтетические, голосов реальных людей в них нет. Каждая эмоция разыграна моделью `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (`Apache-2.0`) по текстовому описанию, затем почти все записи `Chatterbox VC` (`MIT`) перенёс на один тембр персонажа, чтобы голос не менялся от фразы к фразе. Шёпот получен из тихой речи заменой тона голосовых связок на шум. Записи после Chatterbox содержат неслышимый водяной знак Perth.
