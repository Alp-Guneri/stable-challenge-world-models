"""Validate exact shortlist exports on CPU, without submitting artifacts."""
import contextlib
import re
import socket
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from checkpoint_evaluate import Evaluation, score
from checkpoint_inventory import WORK
from master_inventory import sha
from shared import write_json
from evaluate import MAX_INFERENCE_SECONDS, SUITE_SAMPLES, to_input
from test_submission import check


def verify(row, output=None):
    key=row["checkpoint_id"]
    ready=(output if output is not None else WORK/"raw"/key)/"submission.json"
    if ready.exists():
        import json
        saved=json.loads(ready.read_text())
        assert saved["sha256"]==row["onnx_sha256"]
        return saved
    artifact=Path(row["onnx_path"])
    result=dict(sha256=sha(artifact),node=socket.gethostname(),checked=False)
    assert result["sha256"]==row["onnx_sha256"]
    log=ready.with_suffix(".log")
    torch.set_num_threads(1)
    provider=ort.get_available_providers
    ort.get_available_providers=lambda:["CPUExecutionProvider"]
    try:
        with log.open("w") as f,contextlib.redirect_stdout(f):
            onnx.checker.check_model(str(artifact))
            result["checker_pass"]=bool(check(str(artifact)))
    except Exception as error:
        result["checker_pass"]=False
        result["error"]=str(error)
    finally:
        ort.get_available_providers=provider
    if not result["checker_pass"]:
        write_json(ready,result)
        return result
    e=Evaluation("cpu")
    s=e.session(str(artifact))
    assert s.get_providers()==["CPUExecutionProvider"]
    ids=e.splits["screen"][:64]
    frames=to_input(e.frames[e.t[ids,None]+[-10,-5,0]])
    actions=e.actions[ids]
    inputs=dict(frames=frames,actions=actions)
    p=s.run(None,inputs)[0]
    altered_frames=frames.copy()
    altered_actions=actions.copy()
    altered_frames[1:]=frames[1]
    altered_actions[1:]=actions[1]
    altered=s.run(None,dict(frames=altered_frames,actions=altered_actions))[0]
    result["batch_independent_different_neighbors"]=bool(np.allclose(altered[0],p[0],atol=1e-4,rtol=1e-3))
    result["native_export_status"]="ONNX-only archive"
    if row["native_path"]:
        try:
            from checkpoint_recovery import load_model
            model=load_model(row)
            with torch.inference_mode():
                v=model(torch.from_numpy(frames),torch.from_numpy(actions)).numpy()
            np.testing.assert_allclose(v,p,rtol=.004,atol=.001)
            result["native_export_status"]="matched native and CPU ONNX on the same 64 real windows"
        except Exception as error:
            result["native_export_status"]=f"native parity unavailable: {type(error).__name__}: {str(error)[:220]}"
    elif row["basis"]=="recovered_onnx_native_parity":
        result["native_export_status"]="verified during recovery export"

    encoder_cache=Path(row["encoder_cache"])
    with np.load(encoder_cache) as f:
        cached=f["current"][ids]
    error=float(np.max(np.abs(p[:,0]-cached)))
    result["cpu_cached_embedding_max_absolute_error"]=error
    result["cpu_cache_parity"]=bool(np.allclose(p[:,0],cached,atol=2e-4,rtol=5e-4))
    from extract import encoder_graph, infer_clips
    from master_compute import temporal_geometry
    from master_extract import H
    all_future=e.t[e.held,None]+H
    times,inverse=np.unique(all_future,return_inverse=True)
    try:
        encoder=e.session(encoder_graph(onnx.load(artifact),False))
    except (AssertionError,KeyError,ort.capi.onnxruntime_pybind11_state.InvalidGraph):
        encoder=None
    zeros=np.zeros((len(times),5,10),np.float32) if encoder is None else None
    enc=infer_clips(encoder or s,e.frames,times,zeros)[0][:,0]
    cpu_targets=enc[inverse].reshape(len(e.held),5,-1)
    ratios={part:float(temporal_geometry(cpu_targets[np.isin(e.held,part_ids)])[1])
            for part,part_ids in e.splits.items()}
    result["cpu_encoded_temporal_variance_ratio"]=ratios
    result["cpu_estimated_official_score"]=score(sum(ratios.values())/len(ratios))
    result["cpu_calibration_parity"]=all(abs(value-row[f"{part}_encoded_temporal_variance_ratio"])<1e-5
                                       for part,value in ratios.items())
    samples=[]
    for _ in range(16):
        start=time.perf_counter()
        s.run(None,inputs)
        samples.append(time.perf_counter()-start)
    timing=float(np.median(samples))
    log_rate=re.search(r"([\d,]+) samples/s on CPUExecutionProvider",log.read_text())
    rate=int(log_rate[1].replace(",","")) if log_rate else 0
    result.update(cpu_batch64_ms=timing*1000,cpu_estimated_full_suite_seconds_single_thread=SUITE_SAMPLES/rate if rate else None,
                  cpu_timing_within_limit=bool(rate and SUITE_SAMPLES/rate<=MAX_INFERENCE_SECONDS),checked=True)
    result["eligible"]=bool(result["checker_pass"] and result["batch_independent_different_neighbors"]
                            and result["cpu_timing_within_limit"] and result["cpu_cache_parity"]
                            and result["cpu_calibration_parity"]
                            and not result["native_export_status"].startswith("native parity unavailable")
                            and int(row["onnx_bytes"])<=20*2**20)
    write_json(ready,result)
    return result
