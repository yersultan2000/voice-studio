"""Разовый запуск «Диалога» студии на процессоре GitHub Actions (режим «Максимум», 4 дубля)."""
import json, shutil, sys, time, traceback
from pathlib import Path

from voice_studio.services.tts_service import StudioTTSService
from voice_studio.services.dialogue_service import DialogueService

out = Path("run/out"); out.mkdir(parents=True, exist_ok=True)
svc = DialogueService(StudioTTSService())
proj = svc.prepare_project(
    script_text=Path("run/script.txt").read_text(encoding="utf-8"),
    title="Фонарщица", engine="qwen_custom", language="ru", quality_mode="maximum",
    character_voices={"Мика": "builtin_vivian", "Рен": "builtin_aiden",
                      "Дед": "builtin_uncle_fu", "Тьма": "builtin_ryan"},
)
t0 = time.time()
err = None
try:
    svc.synthesize_project(proj.project_id, progress_cb=lambda f, m: print(f"{time.time()-t0:6.0f}s {f:.2f} {m}", flush=True))
except Exception:
    err = traceback.format_exc(); print(err, flush=True)
proj = svc.projects.load(proj.project_id)
for w in svc.projects.lines_dir(proj.project_id).glob("*.wav"):
    shutil.copy2(w, out / w.name)
(out / "project.json").write_text(json.dumps(proj.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
if err: (out / "error.txt").write_text(err, encoding="utf-8")
sys.exit(0 if any(out.glob("*.wav")) else 1)
