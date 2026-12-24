"""Пословные таймкоды, разделение по говорящим (ECAPA-TDNN + косинусная кластеризация) и сборка SRT."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from voice_studio.adapters.speaker_sim import compute_acoustic_voice_embedding
from voice_studio.adapters.whisper_asr import TranscriptionResult, TranscriptWord
from voice_studio.audio.postprocess import to_mono_float32
from voice_studio.export.exporter import SubtitleCue, build_srt_content, write_srt_file


@dataclass
class DiarizedWord:
    word: str
    start: float
    end: float
    speaker: str
    probability: float = 1.0


@dataclass
class DiarizedSegment:
    index: int
    start: float
    end: float
    speaker: str
    text: str
    words: list[DiarizedWord] = field(default_factory=list)


@dataclass
class DiarizedTranscript:
    language: str
    duration_sec: float
    speakers: list[str]
    segments: list[DiarizedSegment]
    words: list[DiarizedWord]

    @property
    def full_text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip()).strip()

    def to_cues(self) -> list[SubtitleCue]:
        return [
            SubtitleCue(
                index=seg.index + 1,
                start_sec=seg.start,
                end_sec=seg.end,
                text=seg.text,
                speaker=seg.speaker,
            )
            for seg in self.segments
            if seg.text.strip()
        ]

    def to_srt(self, *, include_speaker: bool = True) -> str:
        return build_srt_content(self.to_cues(), include_speaker=include_speaker)

    def write_srt(self, output_path: str | Path, *, include_speaker: bool = True) -> Path:
        return write_srt_file(self.to_cues(), output_path, include_speaker=include_speaker)

    def to_speaker_text(self) -> str:
        """Читаемая расшифровка по репликам с таймкодами и спикерами."""
        lines: list[str] = []
        for seg in self.segments:
            if not seg.text.strip():
                continue
            ts_a = _fmt_mmss(seg.start)
            ts_b = _fmt_mmss(seg.end)
            lines.append(f"[{ts_a} - {ts_b}] {seg.speaker}: {seg.text.strip()}")
        return "\n".join(lines)

    def to_word_timestamps_text(self, *, limit: int = 1200) -> str:
        """Таблица таймкодов каждого слова со спикером и уверенностью Whisper."""
        rows: list[str] = []
        for w in self.words[:limit]:
            rows.append(
                f"{_fmt_mmss(w.start)} -> {_fmt_mmss(w.end)} | {w.speaker} | {w.word} ({w.probability:.2f})"
            )
        if len(self.words) > limit:
            rows.append(f"... ещё слов: {len(self.words) - limit} (полный список в JSON)")
        return "\n".join(rows)

    def to_dialogue_script(self, *, default_emotion: str = "спокойный") -> str:
        """Форматирует распознанную речь прямо в формат сценария вкладки «Диалог»."""
        lines: list[str] = []
        # Склеиваем подряд идущие сегменты одного и того же спикера в одну реплику сценария
        merged: list[tuple[str, list[str]]] = []
        for seg in self.segments:
            txt = seg.text.strip()
            if not txt:
                continue
            if merged and merged[-1][0] == seg.speaker:
                merged[-1][1].append(txt)
            else:
                merged.append((seg.speaker, [txt]))
        for spk, parts in merged:
            lines.append(f"{spk}: [{default_emotion}] {' '.join(parts)}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "duration_sec": self.duration_sec,
            "speakers": list(self.speakers),
            "full_text": self.full_text,
            "segments": [asdict(s) for s in self.segments],
            "words": [asdict(w) for w in self.words],
        }

    def write_json(self, output_path: str | Path) -> Path:
        dst = Path(output_path).with_suffix(".json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return dst

    def write_txt(self, output_path: str | Path) -> Path:
        dst = Path(output_path).with_suffix(".txt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(self.to_speaker_text() + "\n", encoding="utf-8")
        return dst


def _fmt_mmss(sec: float) -> str:
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


@dataclass
class _WordWindow:
    words: list[TranscriptWord]
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _extract_ordered_words(transcription: TranscriptionResult) -> list[TranscriptWord]:
    """Извлекает упорядоченный список слов; если в сегменте нет word_timestamps, распределяет равномерно."""
    words: list[TranscriptWord] = []
    for seg in transcription.segments:
        if seg.words:
            for w in seg.words:
                clean = w.word.strip()
                if clean:
                    words.append(
                        TranscriptWord(
                            word=clean,
                            start=float(w.start),
                            end=max(float(w.start) + 0.02, float(w.end)),
                            probability=float(w.probability),
                        )
                    )
        else:
            tokens = [tok for tok in seg.text.strip().split() if tok]
            if not tokens:
                continue
            seg_dur = max(0.08, float(seg.end) - float(seg.start))
            step = seg_dur / len(tokens)
            for idx, tok in enumerate(tokens):
                ws = round(float(seg.start) + idx * step, 3)
                we = round(float(seg.start) + (idx + 1) * step, 3)
                words.append(TranscriptWord(word=tok, start=ws, end=max(ws + 0.02, we), probability=1.0))
    return words


def _build_diarization_windows(words: list[TranscriptWord]) -> list[_WordWindow]:
    """
    Группирует слова в короткие речевые окна (0.8..4.5 сек) с разрывом по паузам >= 0.32 сек
    или знакам конца реплики, чтобы точно ловить смену диктора внутри длинной расшифровки.
    """
    if not words:
        return []
    windows: list[_WordWindow] = []
    cur: list[TranscriptWord] = [words[0]]

    for nxt in words[1:]:
        prev = cur[-1]
        gap = float(nxt.start) - float(prev.end)
        cur_dur = float(prev.end) - float(cur[0].start)
        ends_sentence = prev.word.endswith((".", "!", "?", "…"))

        should_break = (
            gap >= 0.32
            or cur_dur >= 4.5
            or (ends_sentence and cur_dur >= 0.85 and gap >= 0.08)
        )
        if should_break:
            windows.append(_WordWindow(words=cur, start=cur[0].start, end=cur[-1].end))
            cur = [nxt]
        else:
            cur.append(nxt)

    if cur:
        windows.append(_WordWindow(words=cur, start=cur[0].start, end=cur[-1].end))
    return windows


def _cosine_silhouette_score(dist_matrix: np.ndarray, labels: np.ndarray) -> float:
    """Косинусный коэффициент силуэта для автовыбора числа говорящих (без зависимости от scikit-learn)."""
    unique = np.unique(labels)
    n = labels.size
    if unique.size < 2 or unique.size >= n:
        return -1.0

    scores: list[float] = []
    for i in range(n):
        own = labels[i]
        same_mask = (labels == own)
        same_mask[i] = False
        if not np.any(same_mask):
            scores.append(0.0)
            continue
        a_i = float(np.mean(dist_matrix[i, same_mask]))
        b_i = float("inf")
        for other in unique:
            if other == own:
                continue
            other_mask = (labels == other)
            if np.any(other_mask):
                b_i = min(b_i, float(np.mean(dist_matrix[i, other_mask])))
        denom = max(a_i, b_i, 1e-8)
        scores.append((b_i - a_i) / denom)
    return float(np.mean(scores)) if scores else -1.0


# Нейросетевые эмбеддинги ECAPA на коротких фразах (1–3,5 с) дают для одного голоса сходство 0,3–0,75,
# для разных 0,0–0,4. Порог подобран на настоящих весах; для спектрального дескриптора он не подходит.
NEURAL_ONE_SPEAKER_LINK_SIM = 0.30


def cluster_speaker_embeddings(
    embeddings: np.ndarray,
    *,
    num_speakers: int | None = None,
    max_speakers: int = 6,
    single_speaker_sim_threshold: float = 0.78,
    one_speaker_link_sim: float | None = None,
) -> list[int]:
    """
    Кластеризует L2-нормированные голосовые эмбеддинги (N, D) по косинусному расстоянию.
    Возвращает индексы дикторов `0 .. K-1`, перенумерованные в хронологическом порядке первого появления.
    `one_speaker_link_sim`: для нейросетевых эмбеддингов запись считается монологом, если две самые
    далёкие группы фраз в среднем похожи не меньше этого значения.
    """
    embs = np.asarray(embeddings, dtype=np.float32)
    if embs.ndim != 2 or embs.shape[0] == 0:
        return []
    n = embs.shape[0]
    if n == 1 or num_speakers == 1:
        return [0] * n

    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    normed = embs / norms
    sim_mat = np.clip(normed @ normed.T, -1.0, 1.0)
    dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)

    condensed = squareform(dist_mat, checks=False)
    if np.allclose(condensed, 0.0):
        return [0] * n
    z_mat = linkage(condensed, method="average")

    if num_speakers is not None and num_speakers >= 2:
        k_target = min(int(num_speakers), n)
        raw_labels = fcluster(z_mat, t=k_target, criterion="maxclust")
    else:
        # Автоопределение числа говорящих: сначала проверяем гипотезу одного диктора (монолог)
        tri_u = sim_mat[np.triu_indices(n, k=1)]
        p15_sim = float(np.percentile(tri_u, 15)) if tri_u.size > 0 else 1.0
        if one_speaker_link_sim is not None:
            if 1.0 - float(z_mat[-1, 2]) >= one_speaker_link_sim:
                return [0] * n
            single_speaker_sim_threshold = one_speaker_link_sim
        elif p15_sim >= single_speaker_sim_threshold:
            return [0] * n

        best_k = 1
        best_score = 0.13  # Минимальный порог силуэта для разделения на 2+ спикеров
        best_labels = np.ones(n, dtype=int)
        upper_k = min(max_speakers, n - 1)
        if upper_k < 2 and n == 2:
            # Для ровно 2 реплик сравниваем их сходство напрямую
            if float(sim_mat[0, 1]) < single_speaker_sim_threshold:
                raw_labels = np.array([1, 2], dtype=int)
            else:
                return [0, 0]
        else:
            for k in range(2, upper_k + 1):
                cand_labels = fcluster(z_mat, t=k, criterion="maxclust")
                if np.unique(cand_labels).size < 2:
                    continue
                score = _cosine_silhouette_score(dist_mat, cand_labels)
                if score > best_score:
                    best_score = score
                    best_k = k
                    best_labels = cand_labels
            if best_k == 1:
                return [0] * n
            raw_labels = best_labels

    # Перенумеровываем кластеры в порядке первого появления в аудиодорожке (0, 1, 2, ...)
    order_map: dict[int, int] = {}
    ordered: list[int] = []
    for lbl in raw_labels.tolist():
        if lbl not in order_map:
            order_map[lbl] = len(order_map)
        ordered.append(order_map[lbl])
    return ordered


def _smooth_short_flips(
    labels: list[int],
    windows: list[_WordWindow],
) -> list[int]:
    """Убирает одиночные сверхкороткие (< 0.45 с) ложные переключения между репликами одного диктора."""
    if len(labels) < 3:
        return labels
    out = list(labels)
    for i in range(1, len(out) - 1):
        if out[i - 1] == out[i + 1] and out[i] != out[i - 1]:
            if windows[i].duration < 0.45:
                out[i] = out[i - 1]
    return out


def _group_words_to_segments(
    diarized_words: list[DiarizedWord],
    *,
    max_cue_duration_sec: float = 6.5,
    max_cue_chars: int = 84,
    pause_split_sec: float = 0.65,
) -> list[DiarizedSegment]:
    """Формирует монтажные сегменты субтитров с разбиением при смене спикера, паузах и длине строки."""
    if not diarized_words:
        return []

    segments: list[DiarizedSegment] = []
    buf: list[DiarizedWord] = [diarized_words[0]]

    def _flush(items: list[DiarizedWord]) -> None:
        text = " ".join(w.word for w in items).strip()
        # Убираем пробелы перед знаками препинания, если токенизатор вернул их отдельно
        for punct in (" ,", " .", " !", " ?", " :", " ;"):
            text = text.replace(punct, punct[1:])
        segments.append(
            DiarizedSegment(
                index=len(segments),
                start=round(items[0].start, 3),
                end=round(items[-1].end, 3),
                speaker=items[0].speaker,
                text=text,
                words=list(items),
            )
        )

    for nxt in diarized_words[1:]:
        prev = buf[-1]
        cur_dur = nxt.end - buf[0].start
        cur_chars = sum(len(w.word) + 1 for w in buf) + len(nxt.word)
        gap = nxt.start - prev.end
        ends_sent = prev.word.endswith((".", "!", "?", "…"))

        must_split = (
            nxt.speaker != prev.speaker
            or gap >= pause_split_sec
            or cur_dur > max_cue_duration_sec
            or cur_chars > max_cue_chars
            or (ends_sent and (prev.end - buf[0].start) >= 2.2)
        )
        if must_split:
            _flush(buf)
            buf = [nxt]
        else:
            buf.append(nxt)

    if buf:
        _flush(buf)
    return segments


def diarize_transcription(
    transcription: TranscriptionResult,
    audio_path: str | Path,
    *,
    num_speakers: int | None = None,
    max_speakers: int = 6,
    speaker_prefix: str = "Спикер",
    embed_fn: Callable[[list[Path]], np.ndarray] | None = None,
) -> DiarizedTranscript:
    """
    Объединяет пословную расшифровку Whisper с разделением по говорящим.
    `embed_fn` может использовать нейросетевой `SpeakerSimilarityAdapter.embed_segments` (ECAPA-TDNN),
    а при отсутствии весов на CPU автоматически использует спектрально-формантный дескриптор.
    """
    words = _extract_ordered_words(transcription)
    raw, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    mono = to_mono_float32(raw)
    total_dur = round(max(float(transcription.duration_sec), mono.size / float(sr)), 3)

    if not words:
        return DiarizedTranscript(
            language=transcription.language,
            duration_sec=total_dur,
            speakers=[],
            segments=[],
            words=[],
        )

    windows = _build_diarization_windows(words)

    if len(windows) == 1 or num_speakers == 1:
        win_labels = [0] * len(windows)
    else:
        embs: np.ndarray | None = None
        if embed_fn is not None:
            with tempfile.TemporaryDirectory(prefix="dubl_diar_slices_") as tmp:
                tmp_dir = Path(tmp)
                slice_paths: list[Path] = []
                for idx, win in enumerate(windows):
                    center = 0.5 * (win.start + win.end)
                    half = max(0.4, 0.5 * (win.end - win.start))
                    s_idx = max(0, int((center - half) * sr))
                    e_idx = min(mono.size, max(s_idx + int(0.25 * sr), int((center + half) * sr)))
                    clip = mono[s_idx:e_idx]
                    if clip.size < 400:
                        clip = np.zeros(int(0.4 * sr), dtype=np.float32)
                    p = tmp_dir / f"win_{idx:04d}.wav"
                    sf.write(str(p), np.clip(clip, -1.0, 1.0), int(sr), subtype="PCM_16")
                    slice_paths.append(p)
                embs = embed_fn(slice_paths)

        neural = embs is not None and embs.size > 0 and embs.shape[0] == len(windows)
        if not neural:
            vecs: list[np.ndarray] = []
            for win in windows:
                center = 0.5 * (win.start + win.end)
                half = max(0.4, 0.5 * (win.end - win.start))
                s_idx = max(0, int((center - half) * sr))
                e_idx = min(mono.size, max(s_idx + 400, int((center + half) * sr)))
                vecs.append(compute_acoustic_voice_embedding(mono[s_idx:e_idx], int(sr)))
            embs = np.stack(vecs, axis=0)

        win_labels = cluster_speaker_embeddings(
            embs,
            num_speakers=num_speakers,
            max_speakers=max_speakers,
            one_speaker_link_sim=NEURAL_ONE_SPEAKER_LINK_SIM if neural else None,
        )
        win_labels = _smooth_short_flips(win_labels, windows)

    # Перенумерация после сглаживания, чтобы не было пропусков номеров спикеров
    remap: dict[int, int] = {}
    diarized_words: list[DiarizedWord] = []
    for win, raw_spk_idx in zip(windows, win_labels):
        if raw_spk_idx not in remap:
            remap[raw_spk_idx] = len(remap) + 1
        spk_name = f"{speaker_prefix} {remap[raw_spk_idx]}"
        for w in win.words:
            diarized_words.append(
                DiarizedWord(
                    word=w.word,
                    start=w.start,
                    end=w.end,
                    speaker=spk_name,
                    probability=w.probability,
                )
            )

    speakers = [f"{speaker_prefix} {i}" for i in range(1, len(remap) + 1)]
    segments = _group_words_to_segments(diarized_words)
    return DiarizedTranscript(
        language=transcription.language,
        duration_sec=total_dur,
        speakers=speakers,
        segments=segments,
        words=diarized_words,
    )
