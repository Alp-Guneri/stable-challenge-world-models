"""Measure concurrent trainer and GPU activity without changing allocations."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "corpus/experiments"
RUN = BASE / "campaign-stage6-final"
TELEMETRY = RUN / "utilization"
NODES = {
    "gpu1902": ("245508_3", "geforce_gtx_2080_ti", ("F1",)),
    "gpu1904": ("245609", "geforce_gtx_2080_ti", ("F2",)),
    "braves": (None, None, ("F3",)),
    "gpu2301": ("245607", "nvidia_l40", ("F4", "F5", "nce8_s0")),
    "gpu1901": ("245511", "geforce_gtx_2080_ti", ("nce8_s1",)),
    "gpu2002": ("245611", "geforce_gtx_2080_ti", ("ref_s1",)),
    "gpu2003": ("245510", "geforce_gtx_2080_ti", ("reference_s0",)),
}
SEEDS = dict.fromkeys(("F1", "F2", "F3", "F4", "F5"), 0)
CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
STEP = re.compile(rb"\[Epoch .*?\] step (\d+)/(\d+)")


def directory(name):
    return RUN / "training" / name / "cnn-mlp-ref_nce8x" / f"seed{SEEDS[name]}"


def read_tail(path, size=24000):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - size))
            return stream.read()
    except FileNotFoundError:
        return b""


def progress(name):
    if name in SEEDS:
        data = read_tail(directory(name) / "live-throughput.jsonl")
        records = []
        for line in data.splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return records[-1] if records else {}
    if name == "reference_s0":
        log = BASE / "campaign-stage1/reference-resume-16384.log"
    else:
        log = BASE / "campaign-stage6/logs" / f"{name}-direct.log"
    hits = STEP.findall(read_tail(log))
    return {"updates": int(hits[-1][0]), "budget": int(hits[-1][1])} if hits else {}


def smi(gpu, kind, fields):
    result = subprocess.check_output(["nvidia-smi", "-i", gpu, f"--query-{kind}={fields}",
                                      "--format=csv,noheader,nounits"], text=True)
    return [[part.strip() for part in line] for line in csv.reader(result.splitlines()) if line]


def cpu_tree(roots):
    nodes = {}
    proc = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid="], text=True)
    for line in proc.splitlines():
        pid, parent = map(int, line.split())
        nodes.setdefault(parent, []).append(pid)

    def counters(root):
        pending = [root]
        ticks = {}
        while pending:
            pid = pending.pop()
            pending.extend(nodes.get(pid, ()))
            try:
                stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                ticks[pid] = int(stat[11]) + int(stat[12])
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                pass
        return ticks

    return {name: counters(pid) for name, pid in roots.items()}


def core_stats(mask):
    rows = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields and fields[0].startswith("cpu") and fields[0][3:].isdigit() and int(fields[0][3:]) in mask:
            rows[fields[0]] = list(map(int, fields[1:9]))
    return rows


def sample(node, start, seconds):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    names = NODES[node][2]
    affinity = os.sched_getaffinity(0)
    target_file = TELEMETRY / f"{node}.jsonl"
    with target_file.open("w") as output:
        for offset in range(0, seconds + 1, 2):
            time.sleep(max(0, start + offset - time.time()))
            sampled = time.time()
            card, utilization, used, total = smi(gpu, "gpu", "name,utilization.gpu,memory.used,memory.total")[0]
            processes = {int(pid): int(memory) for pid, memory in smi(gpu, "compute-apps", "pid,used_memory")
                         if pid.isdigit() and memory.isdigit()}
            steps = {name: progress(name) for name in names}
            roots = {name: row["pid"] for name, row in steps.items() if "pid" in row}
            unassigned = set(processes) - set(roots.values())
            controls = set(names) - SEEDS.keys()
            if len(unassigned) == len(controls) == 1:
                roots[next(iter(controls))] = next(iter(unassigned))
            measured = cpu_tree(roots)
            for name, pid in roots.items():
                steps[name]["pid"] = pid
                steps[name]["cpu_ticks"] = measured[name]
                steps[name]["vram_mib"] = processes.get(pid)
                try:
                    steps[name]["affinity"] = sorted(os.sched_getaffinity(pid))
                except ProcessLookupError:
                    pass
            record = dict(timestamp=sampled, gpu=card, gpu_utilization=int(utilization), vram_mib=int(used),
                          capacity_mib=int(total), cores=core_stats(affinity), steps=steps)
            output.write(json.dumps(record) + "\n")
            output.flush()


def stats(values):
    return {"mean": round(statistics.mean(values), 2), "peak": round(max(values), 2)} if values else {}


def core_times(first, last):
    deltas = [b - a for first_cpu, last_cpu in zip(first.values(), last.values())
              for a, b in zip(first_cpu, last_cpu)]
    if not deltas or not sum(deltas):
        return {}
    return {"busy": round(100 * (1 - sum(deltas[3::8]) / sum(deltas)), 2),
            "iowait": round(100 * sum(deltas[4::8]) / sum(deltas), 2)}


def summarize():
    results = {}
    for node, (_, _, names) in NODES.items():
        file = TELEMETRY / f"{node}.jsonl"
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        first, last = rows[0], rows[-1]
        span = last["timestamp"] - first["timestamp"]
        if span < 119:
            raise RuntimeError(f"Only {span:.1f}s sampled on {node}")
        process_results = {}
        for name in names:
            points = [row["steps"][name] for row in rows if "updates" in row["steps"][name]]
            if len(points) < 2:
                continue
            start, end = points[0], points[-1]
            duration = end.get("epoch_seconds", last["timestamp"]) - start.get("epoch_seconds", first["timestamp"])
            rate = (end["updates"] - start["updates"]) / duration if duration > 0 else 0
            budget = end.get("budget", 24576)
            seconds_left = (budget - end["updates"]) / rate if rate else None
            cpu_delta = 0
            worker_delta = 0
            for earlier, later in zip(points, points[1:]):
                old, new = earlier.get("cpu_ticks", {}), later.get("cpu_ticks", {})
                root = str(later["pid"]) if "pid" in later else next(iter(new), None)
                for pid in old.keys() & new.keys():
                    ticks = new[pid] - old[pid]
                    cpu_delta += ticks
                    if pid != root:
                        worker_delta += ticks
            batch_times = {point["epoch_seconds"]: point for point in points[1:]
                           if "batch_seconds" in point and point["epoch_seconds"] > start["epoch_seconds"]}
            in_batch = sum(row["batch_seconds"] for row in batch_times.values())
            between = sum(row["interbatch_seconds"] for row in batch_times.values())
            process_results[name] = {
                "start_update": start["updates"], "last_update": end["updates"],
                "updates_per_s": round(rate, 3), "progress_span_s": round(duration, 2),
                "seconds_left": round(seconds_left) if seconds_left is not None else None,
                "estimated_end_local": datetime.fromtimestamp(last["timestamp"] + seconds_left).astimezone().isoformat()
                if seconds_left is not None else None,
                "cpu_cores_active": round(cpu_delta / CLOCK_TICKS / span, 2),
                "worker_cpu_cores_active": round(worker_delta / CLOCK_TICKS / span, 2),
                "cpu_affinity": end.get("affinity", []),
                "gpu_vram_mib": stats([point["vram_mib"] for point in points if point.get("vram_mib") is not None]),
                "between_batches_pct": round(100 * between / (between + in_batch), 2) if between + in_batch else None,
            }
        training_cores = sum(item["cpu_cores_active"] for item in process_results.values())
        available_cores = len(set().union(*(item["cpu_affinity"] for item in process_results.values())))
        results[node] = {
            "gpu": first["gpu"], "samples": len(rows), "duration_s": round(span, 2),
            "gpu_utilization_pct": stats([entry["gpu_utilization"] for entry in rows]),
            "gpu_vram_mib": stats([entry["vram_mib"] for entry in rows]), "capacity_mib": first["capacity_mib"],
            "training_cpu_cores_active": round(training_cores, 2), "training_cpu_cores_available": available_cores,
            "training_cpu_utilization_pct": round(100 * training_cores / available_cores, 2) if available_cores else None,
            "monitor_cpu_utilization_pct": core_times(first["cores"], last["cores"]),
            "aggregate_updates_per_s": round(sum(item["updates_per_s"] for item in process_results.values()), 3),
            "processes": process_results,
        }
    target = RUN / "utilization.json"
    target.write_text(json.dumps(results, indent=2) + "\n")
    print(target)


def measure(seconds, stage7=False):
    TELEMETRY.mkdir(parents=True, exist_ok=True)
    start = time.time() + 18
    processes = {}
    for node, (job, card, _) in NODES.items():
        command = [sys.executable, str(Path(__file__).resolve()), "--node", node, "--start", str(start),
                   "--seconds", str(seconds)]
        if stage7:
            command.append("--stage7")
        if job:
            command[:0] = ["srun", f"--jobid={job}", "--overlap", "--exact", "--immediate=8", "-N1", "-n1",
                           "-c1", "--mem=512M", f"--gres=gpu:{card}:1", "--cpu-bind=none"]
        with (TELEMETRY / f"{node}.log").open("w") as log:
            processes[node] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    failures = {node: status for node, process in processes.items() if (status := process.wait()) != 0}
    if failures:
        sys.exit(f"Telemetry failed on {failures}. See {TELEMETRY}")
    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--node")
    parser.add_argument("--stage7", action="store_true")
    parser.add_argument("--start", type=float)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.stage7:
        from stage7_config import NODES, RUN, SEEDS
        TELEMETRY = RUN / "utilization"
    if args.node:
        if args.node not in NODES:
            parser.error(f"unrecognized node {args.node}")
        sample(args.node, args.start, args.seconds)
    elif args.summarize:
        summarize()
    else:
        measure(args.seconds, args.stage7)
