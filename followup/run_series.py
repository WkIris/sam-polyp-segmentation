"""Run six independent experiments sequentially, preserving each log and checkpoint."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
ORDER = ("mixed", "boxes", "mask", "dual", "linear", "conv")


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / ".sam-work/followup_1212/full")
    p.add_argument("--arms", choices=ORDER, nargs="+", default=ORDER)
    p.add_argument("--project", type=Path)
    p.add_argument("--vendor", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--after-run", type=int, help="Wait for the existing queue with this PID to finish")
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    status = out / "queue.json"
    if a.after_run:
        flag = out / "waiting.json"
        flag.write_text(json.dumps(dict(waiting_for=a.after_run, pid=os.getpid())), encoding="utf-8")
        while True:
            current = json.loads(status.read_text(encoding="utf-8"))
            if current["pid"] != a.after_run:
                raise RuntimeError("Previous queue has changed")
            if current.get("finished"):
                os.replace(status, out / f"queue-{a.after_run}.json")
                flag.unlink()
                break
            time.sleep(20)
    def save():
        temp = status.with_suffix(".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, status)
    def now():
        return datetime.now().astimezone().isoformat(timespec="seconds")
    report = dict(pid=os.getpid(), started=now(), arms=list(a.arms), results={})
    env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    for arm in a.arms:
        conv = arm in {"linear", "conv"}
        script = ROOT / ("followup/conv/train.py" if conv else "followup/train_replay.py")
        dest = out / arm
        log = out / (arm + ".log")
        cmd = [sys.executable, "-B", "-u", str(script), "--arm", arm, "--out", str(dest)]
        for key in ("project", "base", "vendor"):
            if getattr(a, key) is not None:
                cmd += ["--"+key, str(getattr(a, key).resolve())]
        if (dest / "completed.json").is_file():
            rec = json.loads((dest / "completed.json").read_text(encoding="utf-8"))
            if rec.get("smoke") or rec.get("pilot"):
                raise ValueError("A pilot cannot stand in for a full experiment")
            report["results"][arm] = {"status":"already_done"}
            save()
            continue
        if (dest / ("last.pt" if conv else "resume.pt")).is_file():
            cmd.append("--resume")
        item = report["results"][arm] = dict(status="started", started=now())
        save()
        with log.open("a", encoding="utf-8") as out_file:
            print(item["started"], arm, "resume" if "--resume" in cmd else "new", file=out_file, flush=True)
            code = subprocess.call(cmd, cwd=ROOT, stdout=out_file, stderr=subprocess.STDOUT, env=env)
        ok = code == 0 and (dest / "completed.json").is_file()
        item.update(status="done" if ok else "failed", ended=now(), exit_code=code)
        save()
    report["finished"] = now()
    save()
    return int(any(job["status"] == "failed" for job in report["results"].values()))


if __name__ == "__main__":
    sys.exit(run())
