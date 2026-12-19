"""A small restartable job scheduler for the CPU campaign.

usage: python3 scheduler.py RUNDIR
RUNDIR/jobs.jsonl  one job per line: {"id", "cmd", "deps": [...], "prio": int}; re-read every pass, so jobs can be
                   appended while it runs.
RUNDIR/slots.txt   how many jobs run at once (default 4); re-read every pass.
RUNDIR/state/<id>.done | .failed | .running   status markers; RUNDIR/logs/<id>.log   each job's output.
A job whose .done marker exists is never run again; delete the marker to rerun it. A job left .running by a scheduler
that died is started again. Jobs run with one thread each (OMP/MKL/OpenBLAS) unless they set their own.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

run = Path(sys.argv[1])
state, logs = run / "state", run / "logs"
state.mkdir(parents=True, exist_ok=True)
logs.mkdir(parents=True, exist_ok=True)
for stale in state.glob("*.running"):
    stale.unlink()
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
running = {}


def jobs():
    out = []
    path = run / "jobs.jsonl"
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(json.loads(line))
    return out


def status(job_id):
    for s in ("done", "failed", "running"):
        if (state / f"{job_id}.{s}").exists():
            return s
    return "waiting"


def slots():
    try:
        return max(0, int((run / "slots.txt").read_text().strip()))
    except (OSError, ValueError):
        return 4


while True:
    for job_id, (proc, started) in list(running.items()):
        code = proc.poll()
        if code is None:
            continue
        (state / f"{job_id}.running").unlink(missing_ok=True)
        marker = "done" if code == 0 else "failed"
        (state / f"{job_id}.{marker}").write_text(f"exit {code}, {time.time() - started:.0f} s\n")
        del running[job_id]
    listed = jobs()
    if (run / "STOP").exists():
        if not running:
            break
        time.sleep(10)
        continue
    known = {j["id"]: status(j["id"]) for j in listed}
    free = slots() - len(running)
    if free > 0:
        ready = [j for j in listed if known[j["id"]] == "waiting"
                 and all(known.get(d) == "done" for d in j.get("deps", []))]
        ready.sort(key=lambda j: (j.get("prio", 50), listed.index(j)))
        for job in ready[:free]:
            log = open(logs / f"{job['id']}.log", "w")
            log.write(f"$ {job['cmd']}\n")
            log.flush()
            proc = subprocess.Popen(job["cmd"], shell=True, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    cwd=job.get("cwd") or None, start_new_session=True)
            (state / f"{job['id']}.running").write_text(f"pid {proc.pid}\n")
            running[job["id"]] = (proc, time.time())
    waiting = [j for j in listed if known[j["id"]] == "waiting"]
    blocked = all(any(known.get(d) == "failed" for d in j.get("deps", [])) for j in waiting)
    if not running and (not waiting or blocked):
        (run / "IDLE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    else:
        (run / "IDLE").unlink(missing_ok=True)
    time.sleep(15)
