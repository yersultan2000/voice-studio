"""Этап 5: звуковые эффекты и музыка, а также надёжность изолированных окружений и воркера."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_studio.adapters.sound_generator import (
    AceStepMusicAdapter,
    MossSoundEffectAdapter,
    SoundRequest,
    SoundResult,
)
from voice_studio.audio.postprocess import master_sound, measure_multichannel_lufs
from voice_studio.config import resolve_studio_config
from voice_studio.core import env_manager as env_module
from voice_studio.core.env_manager import (
    ENV_SPECS,
    IsolatedEnvManager,
    pinned_requirements_without_cuda_stack,
)
from voice_studio.core.model_manager import SubprocessWorkerClient
from voice_studio.services.sound_service import SoundService
from voice_studio.services.tts_service import StudioTTSService
from voice_studio.verification import (
    _ControlledSoundVerifyAdapter,
    _ControlledTranslatorVerifyAdapter,
)


@pytest.fixture
def svc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudioTTSService:
    monkeypatch.setenv("VOICE_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("VOICE_STUDIO_ENVS", str(tmp_path / "envs"))
    return StudioTTSService(config=resolve_studio_config(custom_root=tmp_path / "home"))


def _install(svc: StudioTTSService):
    fakes = (
        _ControlledTranslatorVerifyAdapter(),
        _ControlledSoundVerifyAdapter("moss_sfx"),
        _ControlledSoundVerifyAdapter("ace_step"),
    )
    for fake in fakes:
        svc.model_manager.register(fake)
    return fakes


def test_russian_description_is_translated_once_and_english_goes_as_is(svc) -> None:
    translator, sfx, _ = _install(svc)
    sound = SoundService(svc)
    out = sound.generate_sfx("скрип двери", duration_sec=1.0, variants=1, export_mp3=False)
    assert out.prompt_used == "english sfx prompt"
    assert not translator.is_loaded and sfx.is_loaded

    calls: list[str] = []
    translator.translate_description = lambda text, *, kind: calls.append(text) or "never"  # type: ignore[method-assign]
    sound.generate_sfx("скрип двери", duration_sec=1.0, variants=1, export_mp3=False)
    english = sound.generate_sfx("door creak", duration_sec=1.0, variants=1, export_mp3=False)
    assert english.prompt_used == "door creak"
    assert calls == []


def test_untranslated_description_is_rejected(svc) -> None:
    translator, sfx, _ = _install(svc)
    translator.translate_description = lambda text, *, kind: text  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="на английском"):
        SoundService(svc).generate_sfx("скрип двери", duration_sec=1.0)
    assert sfx.seen_requests == []


def test_variants_files_history_and_seeds(svc) -> None:
    _, sfx, _ = _install(svc)
    out = SoundService(svc).generate_sfx("rain", duration_sec=1.5, variants=3, high_quality=True, seed=40)
    assert [v.seed for v in out.variants] == [40, 41, 42]
    assert {r.steps for r in sfx.seen_requests} == {100}
    for v in out.variants:
        data, sr = sf.read(str(v.wav_path), always_2d=True)
        assert (sr, data.shape[1]) == (48000, 2)
        assert v.mp3_path is not None and v.mp3_path.stat().st_size > 500
        assert Path(v.history_entry.audio_path).exists()
    assert len([e for e in svc.history.list_entries(limit=50) if e.kind == "sfx"]) == 3


def test_ready_variants_survive_a_crash_in_the_next_one(svc) -> None:
    _, sfx, _ = _install(svc)
    original = sfx.generate

    def flaky(request: SoundRequest) -> SoundResult:
        if len(sfx.seen_requests) == 1:
            raise RuntimeError("CUDA out of memory")
        return original(request)

    sfx.generate = flaky  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="out of memory"):
        SoundService(svc).generate_sfx("rain", duration_sec=1.0, variants=2)
    entries = [e for e in svc.history.list_entries(limit=10) if e.kind == "sfx"]
    assert len(entries) == 1 and Path(entries[0].audio_path).exists()
    assert not list((svc.config.cache_dir / "sound_jobs").glob("*"))


def test_music_passes_lyrics_language_and_tempo(svc) -> None:
    _, _, music = _install(svc)
    SoundService(svc).generate_music(
        "synth pop", duration_sec=10, variants=1, lyrics="[Verse]\nПривет", vocal_language="ru", bpm=120
    )
    request = music.seen_requests[0]
    assert (request.lyrics, request.vocal_language, request.bpm) == ("[Verse]\nПривет", "ru", 120)


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.generate_sfx("   "),
        lambda s: s.generate_sfx("rain", duration_sec=31),
        lambda s: s.generate_music("jazz", duration_sec=5),
        lambda s: s.generate_music("jazz", duration_sec=241),
        lambda s: s.generate_music("jazz", bpm=1000),
    ],
)
def test_invalid_input_is_rejected_before_loading_a_model(svc, call) -> None:
    fakes = _install(svc)
    with pytest.raises(ValueError):
        call(SoundService(svc))
    assert not any(f.is_loaded for f in fakes)


def test_silence_from_model_is_reported() -> None:
    with pytest.raises(ValueError, match="тишину"):
        master_sound(np.zeros((48000, 2), dtype=np.float32), 48000, target_lufs=-14.0)


def test_adapters_use_backend_factory_and_unload(tmp_path: Path) -> None:
    class Backend:
        unloaded = False

        def load(self) -> None: ...

        def unload(self) -> None:
            self.unloaded = True

        def generate_file(self, *, output_path: str, **_) -> dict:
            return {"wav_path": output_path, "sample_rate": 48000, "duration_sec": 1.0, "model": "m"}

    for cls in (MossSoundEffectAdapter, AceStepMusicAdapter):
        backend = Backend()
        adapter = cls(None, tmp_path, backend_factory=lambda b=backend: b)  # type: ignore[arg-type]
        result = adapter.generate(SoundRequest("p", str(tmp_path / "x.wav"), 1.0, 1, 8))
        assert result.engine_id == cls.adapter_id and adapter.is_loaded
        adapter.unload()
        assert backend.unloaded and not adapter.is_loaded


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="нужен ffmpeg")
def test_stereo_loudness_matches_ffmpeg_ebur128(tmp_path: Path) -> None:
    sr = 48000
    rng = np.random.default_rng(7)
    envelope = np.repeat(rng.uniform(0.05, 0.6, 16), sr // 2)[:, None]
    audio = (rng.normal(0, 0.12, (8 * sr, 2)) * envelope * [1.0, 0.45]).astype(np.float32)
    path = tmp_path / "noise.wav"
    sf.write(str(path), audio, sr, subtype="FLOAT")
    log = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    reference = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", log)[-1])
    assert measure_multichannel_lufs(audio, sr) == pytest.approx(reference, abs=0.2)


def test_cuda_stack_is_dropped_but_lookalikes_are_kept() -> None:
    names = ["torch", "torchaudio", "nvidia-cublas-cu13", "nvidia_nccl", "cuda-bindings", "triton",
             "torch-stoi", "torch_einops_utils", "transformers"]
    report = {"install": [{"metadata": {"name": n, "version": "1.0"}} for n in names]}
    assert pinned_requirements_without_cuda_stack(report) == [
        "torch-stoi==1.0", "torch_einops_utils==1.0", "transformers==1.0"
    ]


def test_dependencies_are_installed_without_second_torch(svc, tmp_path, monkeypatch) -> None:
    installs: list[tuple[list[str], bool]] = []
    constraints: list[str] = []

    def fake_run(cmd, **_):
        constraints.append(Path(cmd[cmd.index("--constraint") + 1]).read_text())
        Path(cmd[cmd.index("--report") + 1]).write_text(
            '{"install":[{"metadata":{"name":"torch","version":"2.10.0"}},'
            '{"metadata":{"name":"accelerate","version":"1.12.0"}}]}'
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(env_module, "host_torch_versions", lambda: {"torch": "2.10.0"})
    monkeypatch.setattr(env_module.shutil, "which", lambda name: None)  # без uv работает pip
    monkeypatch.setattr(env_module.subprocess, "run", fake_run)
    monkeypatch.setattr(
        IsolatedEnvManager,
        "_pip_install_target",
        staticmethod(lambda target, packages, *, no_deps: installs.append((packages, no_deps))),
    )
    IsolatedEnvManager(svc.config)._install_with_dependencies(tmp_path, ["accelerate"])
    assert constraints == ["torch==2.10.0\n"]
    assert installs == [(["accelerate==1.12.0"], True)]


def test_stage5_sources_are_pinned_to_commits() -> None:
    for name in ("moss_sfx", "ace_step"):
        assert re.search(r"\.git@[0-9a-f]{40}", ENV_SPECS[name].no_deps_packages[0])


def test_worker_survives_a_flood_of_stderr(svc, tmp_path, monkeypatch) -> None:
    """Прогресс-бары пишут в stderr больше буфера канала: раньше воркер зависал навсегда."""
    (tmp_path / "noisy_backend.py").write_text(
        "import sys\n"
        "class Noisy:\n"
        "    def load(self): sys.stderr.write('x' * 300_000); sys.stderr.flush()\n"
        "    def unload(self): pass\n"
        "    def ping(self): return {'ok': True}\n"
        "    def die(self): sys.stderr.write('GPU упал'); sys.stderr.flush(); import os; os._exit(3)\n",
        encoding="utf-8",
    )
    manager = IsolatedEnvManager(svc.config)
    base_env = manager.build_subprocess_env("whisper")
    monkeypatch.setattr(manager, "ensure_installed", lambda *_, **__: tmp_path)
    monkeypatch.setattr(
        manager,
        "build_subprocess_env",
        lambda _: {**base_env, "PYTHONPATH": f"{tmp_path}:{base_env.get('PYTHONPATH', '')}"},
    )
    client = SubprocessWorkerClient(
        env_manager=manager, env_name="whisper", adapter_module="noisy_backend", backend_class="Noisy", init_kwargs={}
    )
    client.start()
    try:
        assert client.call("ping") == {"ok": True}
        with pytest.raises(RuntimeError, match="GPU упал"):
            client.call("die")
    finally:
        client.stop()


def test_music_limiter_raises_loudness_and_keeps_stereo_and_peak() -> None:
    from scipy import signal

    sr = 48000
    t = np.arange(4 * sr) / sr
    tone = 0.05 * np.sin(2 * np.pi * 220 * t)
    audio = np.stack([tone, 0.5 * tone], axis=1).astype(np.float32)
    for sec in (1, 2, 3):
        audio[sec * sr : sec * sr + 200] *= 16
    plain, before = master_sound(audio, sr, target_lufs=-14.0)
    limited, after = master_sound(audio, sr, target_lufs=-14.0, max_limiting_db=6.0)
    assert before.lufs + 4.0 < after.lufs <= -13.9
    assert np.max(np.abs(signal.resample_poly(limited, 4, 1, axis=0))) <= 10 ** (-1 / 20) + 1e-4
    middle = slice(sr // 2, 3 * sr)
    np.testing.assert_allclose(limited[middle, 1], 0.5 * limited[middle, 0], atol=1e-6)


@pytest.mark.parametrize(
    ("env_name", "requirement"),
    [
        ("chatterbox", "setuptools<81"),
        ("ace_step", "setuptools<81"),
        ("openvoice", "setuptools<81"),
        ("whisper", "av>=12.0.0,<19"),
    ],
)
def test_versions_that_broke_real_models_stay_pinned(env_name: str, requirement: str) -> None:
    """Найдено прогоном с настоящими весами: пакеты импортировались, но модель падала при работе."""
    assert requirement in ENV_SPECS[env_name].deps_packages


def test_windowed_decode_matches_whole_decode_and_stops_at_needed_length() -> None:
    torch = pytest.importorskip("torch")
    from voice_studio.adapters.sound_generator import decode_latents_in_windows

    hop, seen = 4, []

    def decode(z):
        seen.append(z.shape[-1])
        smooth = torch.nn.functional.avg_pool1d(z, 3, stride=1, padding=1, count_include_pad=True)
        return smooth.repeat_interleave(hop, dim=-1)

    latents = torch.arange(100, dtype=torch.float32).sin().reshape(1, 1, 100)
    whole = decode(latents)[..., : 30 * hop]
    seen.clear()
    windowed = decode_latents_in_windows(
        decode, latents, hop_length=hop, needed_samples=30 * hop - 1, window_frames=8, margin_frames=2
    )
    assert torch.allclose(windowed, whole)
    assert max(seen) <= 12
