"""Prepare an optimizer-preserving F2 continuation with a fresh cosine schedule.

The output checkpoint is only a launch artifact. The source checkpoint is never changed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(source: Path, output: Path, lr: float, duration: int):
    if output.exists():
        raise FileExistsError(output)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if checkpoint["global_step"] != 24576 or len(checkpoint["optimizer_states"]) != 2:
        raise ValueError("expected the complete 24,576-step F2 checkpoint")
    if len(checkpoint["lr_schedulers"]) != 2 or any(
        s["T_max"] != 24576 or s["last_epoch"] != 24576 for s in checkpoint["lr_schedulers"]
    ):
        raise ValueError("source cosine schedule is not exhausted at 24,576 steps")
    if not any("velocity" in k for k in checkpoint["state_dict"]):
        raise ValueError("F2 velocity head is missing")
    original_lrs = []
    state_counts = []
    for optimizer in checkpoint["optimizer_states"]:
        if len(optimizer["param_groups"]) != 1 or not optimizer["state"]:
            raise ValueError("expected a populated single-group AdamW optimizer")
        group = optimizer["param_groups"][0]
        if group.get("initial_lr") != 0.001:
            raise ValueError("saved peak learning rate does not match 0.001")
        original_lrs.append(group["lr"])
        state_counts.append(len(optimizer["state"]))
        group["lr"] = lr
        group["initial_lr"] = lr
    for schedule in checkpoint["lr_schedulers"]:
        schedule.update(T_max=duration, base_lrs=[lr], last_epoch=0,
                        _step_count=1, _last_lr=[lr], _is_initial=False,
                        _get_lr_called_within_step=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    manifest = {"source_checkpoint": str(source.resolve()), "source_sha256": sha256(source),
                "prepared_checkpoint": str(output.resolve()), "prepared_sha256": sha256(output),
                "source_step": 24576, "target_step": 24576 + duration,
                "additional_updates": duration, "restart_lr": lr,
                "original_optimizer_lrs": original_lrs,
                "optimizer_state_counts": state_counts,
                "schedule": "CosineAnnealingLR restarted at source step; T_max=15424; eta_min=0",
                "optimizer_policy": "AdamW moments and step counters preserved; only group lr and schedule reset"}
    (output.parent / "continuation-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--duration", type=int, default=15424)
    args = parser.parse_args()
    prepare(args.source, args.output, args.lr, args.duration)
