"""Record sustained throughput, process CPU and GPU use during live training."""
import argparse
import collections
import json
import os
import subprocess
import time

from breakthrough_campaign import ROUND_Y, ROUND_Z, folder
from breakthrough_supervisor import NODES, command_on

LOGS = ROUND_Y/"logs"
REMOTE = r"""
import json, os, subprocess, sys
leaders = [int(s) for s in sys.argv[1:]]
cpu = {}
for pid in leaders:
    try:
        children = open(f'/proc/{pid}/task/{pid}/children').read().split()
        values = [int(pid)] + [int(c) for c in children]
        samples = [open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split() for p in values]
        cpu[pid] = sum(int(s[11])+int(s[12]) for s in samples)/os.sysconf('SC_CLK_TCK')
    except FileNotFoundError:
        continue
apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                               '--format=csv,noheader,nounits'],text=True).splitlines()
assigned = {row.split(', ')[0] for row in apps if ', ' in row and row.split(', ')[-1] in sys.argv[1:]}
devices = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True).splitlines()
matches = [row.split(', ') for row in devices if row.split(', ')[0] in assigned]
gpu = matches[0] if len(matches) == 1 else None
print(json.dumps({'gpu':gpu[1:] if gpu else None,'uuid':gpu[0] if gpu else None,'cpu_seconds':cpu}))
"""


def sample_node(node, pids):
    command = command_on(node, ["python3", "-c", REMOTE, *map(str, pids)])
    return json.loads(subprocess.check_output(command, text=True, timeout=8))


def training_samples(name, since):
    path = folder(name)/"live-throughput.jsonl"
    if not path.exists():
        return []
    with path.open("rb") as src:
        src.seek(max(0, path.stat().st_size-64000))
        lines = src.read().splitlines()
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row["epoch_seconds"] >= since:
            rows.append(row)
    return rows


def main(logs):
    history = collections.defaultdict(list)
    while True:
        try:
            manifest = json.loads((logs/"manifest.json").read_text())
        except FileNotFoundError:
            time.sleep(10)
            continue
        groups = collections.defaultdict(dict)
        for name, record in manifest["runs"].items():
            if record["status"] == "running" and record["pid"]:
                groups[record["node"]][name] = record["pid"]
        for node, peers in groups.items():
            try:
                values = sample_node(node, peers.values())
            except (subprocess.SubprocessError, ValueError):
                continue
            if not values["gpu"]:
                continue
            key = (node, tuple(peers.items()))
            now = time.time()
            samples = history[key]
            samples.append((now, values))
            samples[:] = [(t,v) for t,v in samples if now-t <= 240]
            candidates = [(t,v) for t,v in samples if 100 <= now-t <= 220]
            if not candidates:
                continue
            start, old = min(candidates, key=lambda pair: abs(now-pair[0]-120))
            gpu_samples = [value["gpu"] for t,value in samples if start <= t]
            report = {"time": now, "duration": now-start, "node": node, "gpu": gpu_samples[-1][0],
                      "gpu_uuid": values["uuid"], "leaders": len(peers), "vram_total_mib": int(gpu_samples[-1][1]),
                      "vram_peak_sample_mib": max(int(gpu[2]) for gpu in gpu_samples),
                      "mean_gpu_utilization_percent": sum(int(gpu[3]) for gpu in gpu_samples)/len(gpu_samples),
                      "gpu_samples": len(gpu_samples), "runs": {}}
            for name, pid in peers.items():
                updates = [row for row in training_samples(name, start) if row["pid"] == pid]
                if len(updates) < 3:
                    break
                dt = updates[-1]["epoch_seconds"]-updates[0]["epoch_seconds"]
                cpu_start = old["cpu_seconds"].get(str(pid))
                cpu_end = values["cpu_seconds"].get(str(pid))
                report["runs"][name] = {
                    "updates_per_second": (updates[-1]["updates"]-updates[0]["updates"])/dt,
                    "peak_allocated_mib": max(row["peak_allocated_mib"] for row in updates),
                    "interbatch_fraction": sum(row["interbatch_seconds"] for row in updates) /
                        sum(row["interbatch_seconds"]+row["batch_seconds"] for row in updates),
                    "cpu_cores": (cpu_end-cpu_start)/(now-start) if cpu_end is not None and cpu_start is not None else None,
                }
            if len(report["runs"]) == len(peers):
                report["aggregate_updates_per_second"] = sum(row["updates_per_second"] for row in report["runs"].values())
                with (logs/"concurrency.jsonl").open("a") as stream:
                    stream.write(json.dumps(report)+"\n")
        if all(entry["status"] == "complete" for entry in manifest["runs"].values()):
            return
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=("y","z"), default="y")
    args = parser.parse_args()
    main((ROUND_Z if args.round == "z" else ROUND_Y)/"logs")
