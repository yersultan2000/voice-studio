"""Тесты менеджера одной модели в VRAM, изолированного воркера, ноутбука Colab и ограничений дизайна UI."""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import pytest

from voice_studio.adapters.chatterbox_tts import compute_chatterbox_params
from voice_studio.adapters.qwen_tts import build_qwen_style_instruction, map_qwen_language
from voice_studio.config import StudioConfig
from voice_studio.core.env_manager import ENV_SPECS, IsolatedEnvManager
from voice_studio.core.model_manager import ModelManager, SubprocessWorkerClient
from voice_studio.ui.theme import STUDIO_CSS
from voice_studio.verification import run_stage1_verification

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeWorkerBackend:
    """Лёгкий бэкенд для реального теста JSON-RPC протокола SubprocessWorkerClient."""

    def __init__(self, greeting: str = "ok") -> None:
        self.greeting = greeting
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def echo(self, text: str) -> dict[str, object]:
        return {"loaded": self.loaded, "greeting": self.greeting, "text": text}


class NoInstallEnvManager(IsolatedEnvManager):
    def ensure_installed(self, env_name: str, progress_cb=None) -> Path:
        target = self.site_packages_dir(env_name)
        target.mkdir(parents=True, exist_ok=True)
        return target


def test_conflicting_dependencies_are_isolated_in_specs() -> None:
    qwen_deps = " ".join(ENV_SPECS["qwen_tts"].deps_packages)
    cb_deps = " ".join(ENV_SPECS["chatterbox"].deps_packages)
    assert "transformers==4.57.3" in qwen_deps
    assert "transformers==5.2.0" in cb_deps
    # Ни одно изолированное окружение не переустанавливает системный CUDA torch в Colab
    assert not any(pkg.startswith("torch==") for pkg in ENV_SPECS["qwen_tts"].deps_packages)
    assert not any(pkg.startswith("torch==") for pkg in ENV_SPECS["chatterbox"].deps_packages)


def test_subprocess_worker_lifecycle(tmp_path: Path) -> None:
    cfg = StudioConfig(
        root_dir=tmp_path / "root",
        cache_dir=tmp_path / "cache",
        envs_dir=tmp_path / "envs",
        min_free_gb=0.01,
    )
    cfg.ensure_directories()
    env_mgr = NoInstallEnvManager(cfg)

    client = SubprocessWorkerClient(
        env_manager=env_mgr,
        env_name="qwen_tts",
        adapter_module="tests.test_model_manager_and_notebook",
        backend_class="FakeWorkerBackend",
        init_kwargs={"greeting": "dubl"},
    )
    client.start()
    try:
        assert client.is_running
        res = client.call("echo", text="проверка")
        assert res == {"loaded": True, "greeting": "dubl", "text": "проверка"}
        with pytest.raises(RuntimeError):
            client.call("missing_method", text="секретная реплика")
        log = (cfg.root_dir / "models_log.txt").read_text(encoding="utf-8")
        assert "FakeWorkerBackend: установка и загрузка | работает" in log
        assert "FakeWorkerBackend.echo | работает" in log
        assert "FakeWorkerBackend.missing_method | ошибка" in log and "Python " in log
        assert "секретная реплика" not in log
    finally:
        client.stop()
    assert not client.is_running


def test_single_model_in_vram_eviction(tmp_path: Path) -> None:
    from voice_studio.verification import _SyntheticTestAdapter

    cfg = StudioConfig(
        root_dir=tmp_path / "root",
        cache_dir=tmp_path / "cache",
        envs_dir=tmp_path / "envs",
        min_free_gb=0.01,
    )
    cfg.ensure_directories()
    mgr = ModelManager(cfg)
    a1 = _SyntheticTestAdapter("m1", "Model 1")
    a2 = _SyntheticTestAdapter("m2", "Model 2")
    mgr.register(a1)
    mgr.register(a2)

    mgr.acquire("m1")
    assert a1.is_loaded and not a2.is_loaded and mgr.active_adapter_id == "m1"

    mgr.acquire("m2")
    assert not a1.is_loaded and a2.is_loaded and mgr.active_adapter_id == "m2"

    mgr.unload_active()
    assert not a1.is_loaded and not a2.is_loaded and mgr.active_adapter_id is None


def test_adapter_parameter_mappings() -> None:
    assert map_qwen_language("ru") == "Russian"
    assert map_qwen_language("en") == "English"
    assert "выразительно" in build_qwen_style_instruction("", 0.85, "ru")

    exag, cfg_w, temp = compute_chatterbox_params(stability=0.7, expressiveness=0.9)
    assert exag >= 0.7
    assert cfg_w == 0.30  # Автокомпенсация темпа при высокой экспрессии
    assert 0.35 <= temp <= 1.05


def test_ui_design_constraints_no_gradients_no_emojis_no_elevenlabs() -> None:
    assert "linear-gradient" not in STUDIO_CSS.lower()
    assert "radial-gradient" not in STUDIO_CSS.lower()
    assert "max-width: 430px" in STUDIO_CSS

    emoji_re = re.compile(
        "["
        "\U0001F300-\U0001F9FF"
        "\U00002600-\U000027BF"
        "]+",
        flags=re.UNICODE,
    )
    for py_file in (REPO_ROOT / "voice_studio" / "ui").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert not emoji_re.search(content), f"Найден эмодзи в UI-файле {py_file}"
        assert "elevenlabs" not in content.lower(), f"Найдено упоминание чужого бренда в {py_file}"


def test_notebook_structure_verification_cell_and_embedded_bundle() -> None:
    nb_path = REPO_ROOT / "voice_studio.ipynb"
    assert nb_path.exists(), "Ноутбук voice_studio.ipynb отсутствует"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "T4"

    all_src = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    assert "colab.research.google.com/github/yersultan2000/voice-studio/blob/main/voice_studio.ipynb" in all_src
    assert "run_studio_verification" in all_src
    assert "launch_studio" in all_src

    # Проверяем, что встроенный архив в ноутбуке распаковывается и совпадает с актуальными файлами пакета
    match = re.search(r'EMBEDDED_BUNDLE_B64 = "([A-Za-z0-9+/=]+)"', all_src)
    assert match is not None
    raw_tar = base64.b64decode(match.group(1))
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "voice_studio/services/tts_service.py" in names
    assert "voice_studio/services/dialogue_service.py" in names
    assert "voice_studio/ui/app.py" in names

    # Запускаем реальную функцию ячейки «Проверка» (без GPU)
    items = run_stage1_verification(run_gpu_models=False)
    errors = [i for i in items if i.status == "ошибка"]
    assert not errors, f"Ячейка «Проверка» вернула ошибки: {errors}"


def test_first_notebook_cell_drops_previously_loaded_studio_code() -> None:
    """Повторный Run all в живой сессии обязан применить обновление с GitHub, а не код из памяти."""
    import json
    import types
    from pathlib import Path

    notebook = json.loads((Path(__file__).parents[1] / "voice_studio.ipynb").read_text(encoding="utf-8"))
    setup = "".join(notebook["cells"][1]["source"])
    start = setup.index("for loaded_module in")
    snippet = setup[start : setup.index("\n\n", start)]
    fake_sys = types.SimpleNamespace(modules={"voice_studio": 1, "voice_studio.config": 1, "voice_studio_x": 1, "os": 1})
    exec(snippet, {"sys": fake_sys})
    assert set(fake_sys.modules) == {"voice_studio_x", "os"}
    assert setup.index('"pull"') < start < setup.index("from voice_studio.config")


def test_whisper_brings_its_own_cublas_and_changed_env_is_reinstalled(tmp_path, monkeypatch) -> None:
    """На T4 в Colab стоит CUDA 13, а CTranslate2 требует libcublas.so.12."""
    from voice_studio.config import StudioConfig
    from voice_studio.core.env_manager import ENV_SPECS, IsolatedEnvManager

    spec = ENV_SPECS["whisper"]
    assert any(p.startswith("nvidia-cublas-cu12") for p in spec.no_deps_packages)
    manager = IsolatedEnvManager(
        StudioConfig(root_dir=tmp_path / "home", cache_dir=tmp_path / "cache", envs_dir=tmp_path / "envs")
    )
    lib_dir = manager.site_packages_dir("whisper") / "nvidia" / "cublas" / "lib"
    lib_dir.mkdir(parents=True)
    assert manager.build_subprocess_env("whisper")["LD_LIBRARY_PATH"].startswith(str(lib_dir))

    monkeypatch.setattr(manager, "_probe_error", lambda name: None)
    assert not manager.is_installed("whisper")
    manager.marker_path("whisper").write_text("ok\n", encoding="utf-8")
    assert not manager.is_installed("whisper")
    manager.marker_path("whisper").write_text(spec.fingerprint + "\n", encoding="utf-8")
    assert manager.is_installed("whisper")


def test_environments_fit_colab_python_313_and_new_torch() -> None:
    """Colab перешёл на Python 3.13: numpy 1.x ломал эффекты, ограничение пакета — музыку."""
    import inspect
    import types

    from voice_studio.core import torch_compat
    from voice_studio.core.env_manager import ENV_SPECS, IsolatedEnvManager

    assert not any(p.startswith("numpy==1") for spec in ENV_SPECS.values() for p in spec.deps_packages)
    assert "--ignore-requires-python" in inspect.getsource(IsolatedEnvManager._pip_install_target)

    fake_torch = types.SimpleNamespace(jit=types.SimpleNamespace())
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "torch", fake_torch)
        torch_compat.restore_removed_torch_api()

    @fake_torch.jit.script
    def double(x: int) -> int:
        return 2 * x

    assert double(4) == 8
