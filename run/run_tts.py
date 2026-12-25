"""Разовая озвучка фразы встроенными голосами студии (режим «Максимум», 4 дубля)."""
import json, shutil, sys, traceback
from pathlib import Path
from voice_studio.services.tts_service import StudioTTSService

out = Path("run/out"); out.mkdir(parents=True, exist_ok=True)
svc = StudioTTSService()
ids = {v.name.split()[0]: v.voice_id for v in svc.voices.list_voices()}
print(ids, flush=True)
report = {}
for tag, text in {"radostno": "[радостный] Арлан, как дела?", "spokojno": "[спокойный] Арлан, как дела?"}.items():
    try:
        r = svc.synthesize_text(text, voice_id=ids["Илья"], language="ru", quality_mode="maximum",
                                progress_cb=lambda f, m: print(f"{f:.2f} {m}", flush=True))
        shutil.copy2(r.wav_path, out / f"{tag}.wav")
        for t in r.takes or []:
            shutil.copy2(t.wav_path, out / f"{tag}_take_{t.take_index}.wav")
        report[tag] = {"engine": r.engine_used, "voice": r.voice_used.name, "takes": [vars(t) for t in r.takes or []]}
    except Exception:
        report[tag] = {"error": traceback.format_exc()}; print(report[tag]["error"], flush=True)
(out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
sys.exit(0 if any(out.glob("*.wav")) else 1)
