"""Cache reference embeddings for every valid observation time of development episodes."""
import argparse
import hashlib
import socket
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnx import numpy_helper

from shared import BOOTSTRAP_MODEL, CORPUS, HOLDOUT_START, STAGE, load, write_json
from data import KIN, track
from evaluate import BATCH, to_input
from example_train import Encoder


def load_encoder(path):
    graph = onnx.load(path).graph
    weights = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    nodes = {n.name: n for n in graph.node}
    encoder = Encoder()
    tensors = {}
    for parameter, template in encoder.state_dict().items():
        key = f"encoder.{parameter}"
        if key not in weights:
            key = f"encoder.net.{parameter}"
        if key not in weights:
            prefix, kind = parameter.rsplit(".", 1)
            op = "Mul" if kind == "weight" else "Add"
            suffix = f"/conv/{prefix}/{op}"
            node, = [n for name, n in nodes.items() if name.endswith(suffix) and n.input[1] in weights]
            key = node.input[1]
        tensors[parameter] = torch.from_numpy(weights[key].copy().reshape(template.shape))
    encoder.load_state_dict(tensors)
    return encoder.eval().requires_grad_(False)


def run(path, output, start, end, device):
    assert 0 <= start < end <= HOLDOUT_START
    start_time = time.monotonic()
    c = load(CORPUS)
    ranges = [(ep, np.arange(c.offsets[ep] + 10, c.offsets[ep+1])) for ep in range(start, end)]
    indices = np.concatenate([rows for _, rows in ranges])
    ids = np.repeat(np.arange(start, end), c.lengths[start:end] - 10)
    steps = indices - c.offsets[ids]
    scenes = (c.lengths[ids] == 100).astype(np.int8)
    if (KIN / "positions.csv.gz").exists():
        df = pd.read_csv(KIN / "positions.csv.gz").sort_values(["episode", "step"])
        assert np.array_equal(df.episode, np.repeat(np.arange(len(c)), c.lengths))
        assert np.array_equal(df.step, np.arange(len(df)) - np.repeat(c.offsets[:-1], c.lengths))
        p = df[["x_pixels","y_pixels"]].to_numpy(np.float32)
        position, velocity = p[indices], p[indices] - p[indices - 1]
    else:
        position, velocity = [], []
        for ep, _ in ranges:
            frames, _ = c.episode(ep)
            pos = track(frames, int(len(frames) == 100))
            position.append(pos[10:])
            velocity.append(pos[10:] - pos[9:-1])
        position = np.concatenate(position).astype(np.float32)
        velocity = np.concatenate(velocity).astype(np.float32)
    encoder = load_encoder(path).to(device)
    torch.set_num_threads(2)
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    z = np.empty((len(indices), 256), dtype=np.float32)
    compute_start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(indices), 128):
            rows = indices[offset:offset+128]
            clips = to_input(c.frames[rows[:, None] + [-10, -5, 0]])
            z[offset:offset+len(rows)] = encoder(torch.from_numpy(clips).to(device)).cpu().numpy()
    encoding_seconds = time.monotonic() - compute_start
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(948 + start)
    selected = np.sort(rng.choice(len(indices), size=BATCH, replace=False))
    inputs = {"frames": to_input(c.frames[indices[selected, None] + [-10,-5,0]]),
              "actions": rng.normal(size=(BATCH,5,10)).astype(np.float32)}
    expected = session.run(None, inputs)[0][:, 0]
    inputs["actions"] *= -1
    np.testing.assert_array_equal(expected, session.run(None, inputs)[0][:, 0])
    np.testing.assert_allclose(z[selected], expected, rtol=2e-4, atol=2e-4)
    assert np.isfinite(z).all() and np.isfinite(position).all() and np.isfinite(velocity).all()
    output.mkdir(parents=True, exist_ok=True)
    name = f"ep{start:04d}-{end-1:04d}"
    remaining = c.lengths[ids] - 1 - steps
    temporary = output / (name + ".partial.npz")
    np.savez(temporary, latent=z, episode=ids, step=steps, absolute_index=indices, scene=scenes,
             position_px=position, velocity_px_per_step=velocity, action=c.actions[indices],
             previous_action_target=c.actions[indices-1], steps_remaining=remaining)
    temporary.replace(output / (name + ".npz"))
    stats = {"checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "episode_range": [start,end-1], "rows":len(z), "dimension":z.shape[1], "host":socket.gethostname(),
             "device":torch.cuda.get_device_name() if gpu else "CPU", "verification_samples":BATCH,
             "max_absolute_export_error":float(np.max(np.abs(expected-z[selected]))),
             "encoding_seconds":encoding_seconds, "rows_per_second":len(z)/encoding_seconds,
             "total_seconds":time.monotonic()-start_time,
             "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20 if gpu else None,
             "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20 if gpu else None}
    write_json(output / (name + ".json"),stats)
    print(stats,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=type(BOOTSTRAP_MODEL),default=BOOTSTRAP_MODEL)
    parser.add_argument("--output",type=type(STAGE),default=STAGE/"frozen/bootstrap_reference_s0")
    parser.add_argument("--episodes",type=int,nargs=2,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args = parser.parse_args()
    run(args.checkpoint.resolve(), args.output.resolve(), *args.episodes, args.device)
