"""Watch the campaign between check-ins and return when there is something to act on.

Exits (printing one line) when a job fails, when a group of jobs completes, or after LIMIT minutes. While it waits it
relaunches the scheduler if it is not running. Only one waiter runs at a time (pid file).
usage: waiter.py CAMPAIGN [LIMIT_MINUTES]   (in the scheduler's environment, which its jobs inherit)
"""
import json
import os
import subprocess
import sys
import time

CAMPAIGN = sys.argv[1]
LIMIT = float(sys.argv[2]) if len(sys.argv) > 2 else 110.0
HERE = os.path.dirname(os.path.abspath(__file__))
PIDFILE = os.path.join(CAMPAIGN, "waiter.pid")
GROUPS = [("best.pt held-out set in full", ("best_bb_full_",)),
          ("best.pt other tests", ("best_bbfull_",)),
          ("best.pt volume-constrained and missing/extra tests", ("best_vcval_full_", "best_robust_full")),
          ("last.pt scan tests", ("last_",))]


def alive(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            return b"waiter.py" in handle.read()
    except OSError:
        return False


if os.path.isfile(PIDFILE):
    other = open(PIDFILE).read().strip()
    if other.isdigit() and int(other) != os.getpid() and alive(int(other)):
        print(f"a waiter is already running (pid {other})")
        sys.exit(0)
open(PIDFILE, "w").write(str(os.getpid()))


def group_of(job_id):
    for name, prefixes in GROUPS:
        if job_id.startswith(prefixes):
            return name
    return "best.pt scan tests"


def snapshot():
    jobs = [json.loads(line)["id"] for line in open(os.path.join(CAMPAIGN, "jobs.jsonl")) if line.strip()]
    state = set(os.listdir(os.path.join(CAMPAIGN, "state")))
    total, done = {}, {}
    for job in jobs:
        g = group_of(job)
        total[g] = total.get(g, 0) + 1
        done[g] = done.get(g, 0) + (job + ".done" in state)
    complete = {g for g in total if done[g] == total[g]}
    failed = {s[:-7] for s in state if s.endswith(".failed")}
    return complete, failed, sum(done.values()), len(jobs)


def scheduler_running():
    return subprocess.run(["pgrep", "-f", f"scheduler.py {CAMPAIGN}"], capture_output=True).returncode == 0


start = time.time()
complete0, failed0, _, _ = snapshot()
while True:
    time.sleep(60)
    if not scheduler_running():
        subprocess.Popen([sys.executable, os.path.join(HERE, "scheduler.py"), CAMPAIGN], start_new_session=True,
                         stdout=open(os.path.join(CAMPAIGN, "scheduler.log"), "a"), stderr=subprocess.STDOUT)
    complete, failed, done, total = snapshot()
    stamp = time.strftime("%H:%M")
    if failed - failed0:
        print(f"{stamp} job failed: {', '.join(sorted(failed - failed0))} ({done}/{total} done)")
        break
    if complete - complete0:
        print(f"{stamp} group complete: {'; '.join(sorted(complete - complete0))} ({done}/{total} done)")
        break
    if time.time() - start > LIMIT * 60:
        print(f"{stamp} no event in {LIMIT:.0f} min ({done}/{total} done)")
        break
os.remove(PIDFILE)
