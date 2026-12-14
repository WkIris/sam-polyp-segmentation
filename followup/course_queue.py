"""Train the four paired variants. Reuse only verified, matching 42/boxes and 42/mixed."""
from datetime import datetime
from pathlib import Path
from time import sleep
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / ".sam-work/course_runs"
OLD = ROOT / ".sam-work/followup_1212/full"
SEEDS = (42, 2026, 3407)
ARMS = ("normal", "boxes", "mixed", "joint")
QUEUE = [(42, arm) for arm in ("boxes","mixed","joint","normal")] + [
    (sd, arm) for sd in SEEDS[1:] for arm in ARMS]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locate(seed, arm, out=RUNS, old=OLD):
    if seed == 42 and arm in ("boxes","mixed") and (old/arm/"completed.json").exists():
        return old/arm
    return out/str(seed)/arm


def verify(folder, seed, arm):
    meta = load(folder / "completed.json")
    cfg = load(folder / "config.json")
    if (cfg['arm'],cfg['seed'],cfg['steps'],meta['epochs'],meta['smoke'],meta['arm']) != (arm,seed,1000,3,False,arm):
        raise ValueError(f"Unexpected run at {folder}")
    if not meta["final"]["frozen_ok"] or meta["final"]["weight_hash"] != fingerprint(folder/"epoch_3.pt"):
        raise ValueError(f"Invalid weights at {folder}")
    for i in range(1,4):
        if not (folder/f"train_{i}.csv").exists() or not (folder/f"val_epoch_{i}_per_sample.csv").exists():
            raise ValueError("Missing log")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RUNS)
    p.add_argument("--old",type=Path,default=OLD)
    p.add_argument("--project",type=Path)
    p.add_argument("--base",type=Path)
    p.add_argument("--vendor",type=Path)
    args = p.parse_args()
    run = args.out.resolve()
    run.mkdir(exist_ok=True,parents=True)
    def now():
        return datetime.now().astimezone().isoformat(timespec="seconds")
    progress = dict(pid=os.getpid(),started=now(),jobs={})
    def write():
        tmp=run/"queue.tmp"
        tmp.write_text(json.dumps(progress,indent=2)+"\n",encoding="utf-8")
        os.replace(tmp,run/"queue.json")
    env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONUTF8="1",NVIDIA_TF32_OVERRIDE="0")
    for seed, arm in QUEUE:
        job=f"{seed}_{arm}"
        folder=locate(seed,arm,run,args.old.resolve())
        log=run/f"{job}.log"
        info=progress["jobs"][job]=dict(start=now(),status="starting")
        if (folder/"completed.json").exists():
            verify(folder, seed, arm)
            info.update(status="verified",end=now())
            write()
            continue
        cmd=[sys.executable,"-B","-u",str(ROOT/"followup/course_train.py"),"--seed",str(seed),
             "--arm",arm,"--out",str(folder)]
        for name in ("project","base","vendor"):
            path=getattr(args,name)
            if path is not None:
                cmd.extend(["--"+name,str(path.resolve())])
        for retry in range(2):
            restart=(folder/"resume.pt").exists()
            args1=cmd+(["--resume"] if restart else [])
            with log.open("a",encoding="utf-8") as f:
                proc=subprocess.Popen(args1,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,env=env)
                info.update(status="running",pid=proc.pid,restart=restart)
                print(now(),job,proc.pid,flush=True)
                write()
                code=proc.wait()
            if code==0:
                verify(folder,seed,arm)
                info.update(status="done",end=now())
                write()
                break
            info.update(status="failed",end=now(),code=code)
            write()
            if not (folder/"resume.pt").exists() or retry:
                raise RuntimeError(f"{job} failed, see {log}")
            sleep(20)
    progress["finished"]=now()
    write()


if __name__ == "__main__":
    main()
