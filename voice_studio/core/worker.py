"""Изолированный subprocess-воркер для запуска ровно одной модели в VRAM."""

from __future__ import annotations

import importlib
import json
import sys
import traceback
from typing import Any

from voice_studio.core.torch_compat import hide_host_kernels


def _load_backend(adapter_module: str, backend_class: str, init_kwargs: dict[str, Any]) -> Any:
    mod = importlib.import_module(adapter_module)
    cls = getattr(mod, backend_class)
    backend = cls(**init_kwargs)
    backend.load()
    return backend


def main() -> int:
    """Простой построчный JSON-RPC цикл поверх stdin/stdout."""
    # Перенаправляем случайные print сторонних библиотек в stderr,
    # чтобы stdout оставался чистым каналом для JSON-ответов.
    proto_out = sys.stdout
    sys.stdout = sys.stderr
    hide_host_kernels()

    backend: Any = None
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            action = req.get("action")
            if action == "ping":
                resp = {"ok": True, "result": "pong"}
            elif action == "init":
                backend = _load_backend(
                    req["adapter_module"],
                    req["backend_class"],
                    req.get("init_kwargs", {}),
                )
                resp = {"ok": True, "result": "loaded"}
            elif action == "call":
                if backend is None:
                    raise RuntimeError("Модель в воркере ещё не инициализирована.")
                method_name = req["method"]
                kwargs = req.get("kwargs", {})
                fn = getattr(backend, method_name)
                result = fn(**kwargs)
                resp = {"ok": True, "result": result}
            elif action == "shutdown":
                if backend is not None and hasattr(backend, "unload"):
                    backend.unload()
                resp = {"ok": True, "result": "bye"}
                proto_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                proto_out.flush()
                return 0
            else:
                raise ValueError(f"Неизвестная команда воркера: {action}")
        except Exception as exc:
            resp = {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc()[-1600:],
            }
        proto_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
        proto_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
