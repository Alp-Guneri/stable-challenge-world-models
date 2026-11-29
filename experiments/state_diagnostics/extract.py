"""Cache exact exported z0, held-out rollouts and true future encodings. No optimization."""
import argparse
import hashlib
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from data import CACHE, CFG, ROOT, RESULT, load
from evaluate import to_input


def encoder_graph(model, context):
    # Trace just the first branch of the final temporal concat backwards. For LeWM also retain its three tokens.
    g = model.graph
    producer = {o:n for n in g.node for o in n.output}
    end = producer[g.output[0].name]
    assert end.op_type == "Concat"
    outputs = [end.input[0]]
    if context:
        outputs.append(producer[outputs[0]].input[0])
    needed = set(outputs)
    nodes = []
    for n in reversed(g.node):
        if needed.intersection(n.output):
            nodes.append(n)
            needed.update(n.input)
    inputs = [x for x in g.input if x.name in needed]
    assert [x.name for x in inputs] == ["frames"]
    d = g.output[0].type.tensor_type.shape.dim[-1].dim_value
    graph = helper.make_graph(nodes[::-1], "frozen_encoder", inputs,
                              [helper.make_tensor_value_info(name,TensorProto.FLOAT,[64,k,d])
                               for name,k in zip(outputs,[1,3])], [x for x in g.initializer if x.name in needed])
    return helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version).SerializeToString()


def infer_clips(session, frames, times, controls=None):
    parts = []
    for start in range(0, len(times), 64):
        batch = times[start:start + 64]
        n = len(batch)
        padded = np.pad(batch, (0, 64 - n), mode="edge")
        inputs = {"frames": to_input(frames[padded[:, None] + [-10, -5, 0]])}
        if controls is not None:
            inputs["actions"] = np.pad(controls[start:start + n], ((0, 64 - n), (0, 0), (0, 0)), mode="edge")
        parts.append([x[:n] for x in session.run(None, inputs)])
    return [np.concatenate(p) for p in zip(*parts)]


def run(name, device):
    path = ROOT / CFG["models"][name]
    data = np.load(CACHE/"windows.npz")
    tags, actions = data["tags"], data["actions"]
    test = tags[:,3] == 2
    frames = load(ROOT/"corpus").frames
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = min(8,len(os.sched_getaffinity(0)))
    opt.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if device == "gpu":
        import torch
        ort.preload_dlls()
        providers = ["CUDAExecutionProvider"] + providers
    full = ort.InferenceSession(str(path),opt,providers=providers)
    separate = name == "perframe"
    encoder = ort.InferenceSession(encoder_graph(onnx.load(path),separate),opt,providers=providers)

    def infer(times, controls=None):
        session = encoder if controls is None else full
        return infer_clips(session, frames, times, controls)

    t = tags[:,-1]
    # Several windows in an episode share future observation times. Encode each distinct triplet once.
    future = t[test,None] + np.arange(1,6)*5
    unique, inverse = np.unique(np.r_[t,future.ravel()],return_inverse=True)
    encoded = infer(unique)
    all_z = encoded[0][:,0]
    current = all_z[inverse[:len(t)]]
    truth = all_z[inverse[len(t):]].reshape(test.sum(),5,-1)
    rollout = infer(t[test],actions[test])[0]
    np.testing.assert_allclose(rollout[:,0],current[test],atol=1e-4,rtol=2e-4)
    arrays = dict(current=current,truth=truth,rollout=rollout[:,1:])
    if separate:
        context = encoded[1][inverse[:len(t)]]
        np.testing.assert_allclose(context[:,-1],current)
        arrays["context"] = context.reshape(len(t),-1)
    assert all(np.isfinite(x).all() for x in arrays.values())
    np.savez(CACHE/f"{name}.npz",**arrays)
    meta = dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                provider=encoder.get_providers()[0],dimension=current.shape[1],unique_clips=len(unique))
    (RESULT/f"{name}_checkpoint.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(name,meta,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=CFG["models"])
    parser.add_argument("--device",choices=["cpu","gpu"],default="cpu")
    args=parser.parse_args()
    run(args.model,args.device)
