"""Freeze a verified training leader immediately after it publishes a recovery file."""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def signature(path):
    try:
        info = path.stat()
        return info.st_ino, info.st_mtime_ns, info.st_size
    except FileNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("pid", type=int)
    parser.add_argument("run", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    cmd = Path(f"/proc/{args.pid}/cmdline")
    if f"\0--name\0{args.name}\0".encode() not in cmd.read_bytes():
        raise RuntimeError("Training leader identity does not match")
    final = args.run/"step_100000/training.ckpt"
    source = args.run/"recovery.ckpt"
    initial = signature(source)
    print(f"Watching {args.name} PID {args.pid} with recovery signature {initial}", flush=True)
    while cmd.exists() and not final.exists():
        observed = signature(source)
        if observed is not None and observed != initial:
            os.kill(args.pid, signal.SIGSTOP)
            record = {"run": args.name, "pid": args.pid, "node": os.uname().nodename,
                      "source": str(source), "signature": observed, "observed_at": time.time()}
            tmp = args.receipt.with_suffix(".partial")
            tmp.write_text(json.dumps(record, indent=2)+"\n")
            tmp.replace(args.receipt)
            print(json.dumps(record), flush=True)
            return
        time.sleep(.045)


if __name__ == "__main__":
    main()
