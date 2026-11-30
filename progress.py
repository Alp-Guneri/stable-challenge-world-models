import csv
import time
import json
import subprocess as sp
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

root = Path("corpus/experiments/breakthrough_campaign/training")
jobs = ["245508", "245510", "245511", "245609", "247779", "local"]
models = [f"L{i}" for i in range(1, 5)] + [f"X{i}" for i in range(1, 9)]

def progress():
    result = {}
    for m in models:
        files = list((root / m).glob("**/spt/runs/**/metrics.csv"))
        if not files:
            continue
        try:
            f = max(files, key=lambda p: p.stat().st_mtime)
            with f.open() as h:
                header = next(csv.reader(h))
            idx = header.index("step") if "step" in header else 3
            for row in reversed(list(csv.reader(
                    sp.check_output(["tail", "-n", "10", str(f)], text=True).splitlines()))):
                try:
                    result[m] = int(float(row[idx]))
                    break
                except (ValueError, IndexError):
                    pass
        except (OSError, ValueError, StopIteration):
            pass
    return result

remote = r'''
import os, json, socket, subprocess as sp

def query(fields, kind):
    return [
        [x.strip() for x in line.split(",")]
        for line in sp.check_output([
            "nvidia-smi", f"--query-{kind}={fields}",
            "--format=csv,noheader,nounits"
        ], text=True).splitlines()
    ]

gpus = {
    uuid: [idx, util, used, total]
    for idx, uuid, util, used, total in query(
        "index,uuid,utilization.gpu,memory.used,memory.total", "gpu")
}

rows = []
for uuid, pid in query("gpu_uuid,pid", "compute-apps"):
    try:
        args = open(f"/proc/{pid}/cmdline", "rb").read().decode().split("\0")
        if "breakthrough_campaign" not in " ".join(args):
            continue
        name = args[args.index("--name") + 1]
        rows.append([socket.gethostname(), *gpus[uuid], name])
    except (OSError, ValueError, KeyError, IndexError):
        pass

print(json.dumps(rows))
'''

def inspect(job):
    cmd = ["python3", "-c", remote]
    if job != "local":
        cmd = ["srun", "--overlap", f"--jobid={job}",
               "-N1", "-n1", "-c1", "--mem=128M"] + cmd
    try:
        return json.loads(sp.check_output(cmd, text=True, timeout=30))
    except Exception as e:
        print(f"Could not inspect {job}: {e}")
        return []

print("Measuring optimizer throughput over 20 seconds...", flush=True)
a = progress()
start = time.monotonic()
time.sleep(20)
b = progress()
elapsed = time.monotonic() - start

with ThreadPoolExecutor(max_workers=6) as pool:
    rows = [r for group in pool.map(inspect, jobs) for r in group]

print()
print(f"{'NODE':<12} {'GPU':>3} {'UTIL':>5} {'VRAM GiB':>12} "
      f"{'EXP':<4} {'PROGRESS':>14} {'DONE':>6} {'STEP/S':>7} {'ETA':>9}")
print("-" * 87)

for node, gpu, util, used, total, m in sorted(rows):
    target = 100000 if m.startswith("L") else 24576
    step = b.get(m, 0)
    rate = (step - a.get(m, step)) / elapsed
    eta = max(0, target - step) / rate if rate > 0 else None
    eta_str = f"{int(eta//3600)}h {int(eta%3600//60):02d}m" if eta is not None else "N/A"
    vram = f"{int(used)/1024:.1f}/{int(total)/1024:.1f}"
    print(f"{node:<12} {gpu:>3} {util+'%':>5} {vram:>12} "
          f"{m:<4} {step:>6}/{target:<7} {step/target:>6.1%} "
          f"{rate:>7.2f} {eta_str:>9}")

missing = set(models) - {r[-1] for r in rows}
if missing:
    print("\nNot detected on GPU:", ", ".join(sorted(missing)))
