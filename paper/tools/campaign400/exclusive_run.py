"""Run campaign jobs one at a time with nothing else running, for jobs whose memory peak needs the whole machine
(a scan left at full resolution by its preparation). The scheduler is held (slots 0) while they run and given back
its slots afterwards; each job's .done or .failed marker is written as the scheduler would.
usage: exclusive_run.py CAMPAIGN SLOTS_AFTER JOB_ID...   (run in the scheduler's environment, env.sh)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

camp, after, ids = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
state, logs = camp / "state", camp / "logs"
jobs = {j["id"]: j for j in (json.loads(l) for l in (camp / "jobs.jsonl").read_text().splitlines() if l.strip())}
(camp / "slots.txt").write_text("0\n")
while list(state.glob("*.running")):                 # the scheduler starts nothing new; wait for what runs
    time.sleep(10)
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
try:
    for job_id in ids:
        job = jobs[job_id]
        for s in ("failed", "done"):
            (state / f"{job_id}.{s}").unlink(missing_ok=True)
        started = time.time()
        with open(logs / f"{job_id}.log", "w") as log:
            log.write(f"$ {job['cmd']}\n(run alone by exclusive_run.py)\n")
            log.flush()
            proc = subprocess.Popen(job["cmd"], shell=True, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    cwd=job.get("cwd") or None, start_new_session=True)
            (state / f"{job_id}.running").write_text(f"pid {proc.pid}\n")
            code = proc.wait()
        (state / f"{job_id}.running").unlink(missing_ok=True)
        marker = "done" if code == 0 else "failed"
        (state / f"{job_id}.{marker}").write_text(f"exit {code}, {time.time() - started:.0f} s (alone)\n")
        print(f"{time.strftime('%H:%M')} {job_id}: {marker} (exit {code}, {time.time() - started:.0f} s)", flush=True)
finally:
    (camp / "slots.txt").write_text(after + "\n")
