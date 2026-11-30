"""Validate W1's dense alignment, gradient isolation, causality and FP32 runtime."""
import argparse
import json
import time
from unittest.mock import patch

import numpy as np
import torch

from final_candidates import build_candidate, reference, training_forward
from shared import CORPUS, windows_path
from w1_model import HISTORY, STEPS


def validate():
    from pathlib import Path
    import onnx
    import onnxruntime as ort
    from example_train import export
    from shared import ROOT

    torch.set_num_threads(2)
    torch.manual_seed(0)
    model=build_candidate("W1").eval()
    f1=build_candidate("F1").eval()
    p=model.predictor
    f1.encoder.load_state_dict(model.encoder.state_dict())
    frames=torch.rand(3,36,3,64,64)
    actions=torch.randn(3,5,10)
    with torch.no_grad():
        expected=f1.encode_training(frames)
        actual=model.encode_training(frames)
        torch.testing.assert_close(expected,actual,rtol=0,atol=0)
        assert actual.shape==(3,26,256)
        torch.testing.assert_close(actual[:,7],model.encoder.embed(frames[:,[7,12,17]])[:,0])
        control=actions.reshape(3,25,2)
        history=p.histories(control)
        assert history.shape==(3,STEPS,3,HISTORY)
        for j in range(STEPS):
            used=min(j+1,HISTORY)
            first=HISTORY-used
            assert torch.count_nonzero(history[:,j,:,:first])==0
            assert (history[:,j,2,first:]==1).all()
            torch.testing.assert_close(history[:,j,:2,first:].transpose(1,2),control[:,j+1-used:j+1])
        _, affine=p.conditioning(actions)
        assert torch.count_nonzero(affine)==0
        z=actual[:,0]
        expected=z+p.cell(torch.cat((z,control[:,0]),-1))/5
        torch.testing.assert_close(expected,p.step(z,control[:,0],affine[:,0]))

    with torch.no_grad():
        p.action_encoder[-1].weight.normal_(0,0.02)
    precise,affine=p.conditioning(actions)
    unchanged=model.encoder.embed(frames[:,[0,5,10]])[:,0]
    prediction=p.rollout(unchanged,precise,affine)
    for boundary in range(STEPS):
        alternative=precise.clone()
        alternative[:,boundary:]=torch.randn_like(alternative[:,boundary:])
        changed=p(unchanged,alternative)
        torch.testing.assert_close(prediction[:,:boundary],changed[:,:boundary],rtol=0,atol=0)

    encoded=actual.clone().requires_grad_()
    original=prediction.detach().clone().requires_grad_()
    steps=torch.tensor([1,11,24])
    strength=torch.tensor([[0.0],[0.45],[1.0]])
    rows=torch.arange(len(steps))
    with patch("w1_model.torch.randint",return_value=steps),patch("w1_model.torch.rand",return_value=strength):
        recovery,target=p.recovery(encoded,original,precise,affine)
    manual=p.step(encoded[rows,steps]+strength*(original[rows,steps-1]-encoded[rows,steps]).detach(),
                  precise[rows,steps],affine[rows,steps])
    torch.testing.assert_close(recovery,manual,rtol=0,atol=0)
    torch.testing.assert_close(target,encoded[rows,steps+1],rtol=0,atol=0)
    signal=(recovery-target).square().mean()
    prediction_grad,encoded_grad=torch.autograd.grad(signal,(original,encoded),allow_unused=True)
    assert prediction_grad is None and torch.count_nonzero(encoded_grad)>0

    out=ROOT/"corpus/experiments/w1/validation/model.onnx"
    out.parent.mkdir(parents=True,exist_ok=True)
    export(model,out)
    onnx.checker.check_model(str(out))
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    session=ort.InferenceSession(str(out),options,providers=["CPUExecutionProvider"])
    observations=torch.rand(64,3,3,64,64)
    actions=torch.rand(64,5,10)
    with torch.no_grad():
        native=model(observations,actions).numpy()
    settings={"frames":observations.numpy(),"actions":actions.numpy()}
    exported=session.run(None,settings)[0]
    np.testing.assert_allclose(native,exported,rtol=5e-4,atol=2e-5)
    for boundary in range(5):
        modify=actions.clone()
        modify[:,boundary:]=torch.rand_like(modify[:,boundary:])
        changed=session.run(None,settings|{"actions":modify.numpy()})[0]
        np.testing.assert_allclose(exported[:,:boundary+1],changed[:,:boundary+1],rtol=0,atol=0)
    print("W1 dense alignment, causal masks, detached recovery, native and ONNX parity passed.",flush=True)


def benchmark():
    import torch.nn as nn
    from stable_pretraining.losses.utils import VCRegLoss
    import lewm

    device=torch.device("cuda")
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

    class BenchmarkModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=build_candidate("W1")
            self.vcreg=VCRegLoss(std_coeff=25,cov_coeff=1)
            self.sigreg=lewm.SIGReg()

        def log_dict(self, *args, **kwargs):
            pass

    module=BenchmarkModule().to(device)
    # These synthetic batches and temporary weights measure the exact full-batch objective.
    batch={"frames":torch.randint(0,256,(128,36,64,64,3),device=device,dtype=torch.uint8),
           "actions":torch.randn(128,5,10,device=device)}
    optim=torch.optim.AdamW(module.backbone.parameters(),lr=.001,weight_decay=.0001)
    times=[]
    for step in range(11):
        start=time.perf_counter()
        optim.zero_grad(set_to_none=True)
        loss=training_forward(module,batch,"train","ref_nce8x")["loss"]
        loss.backward()
        optim.step()
        torch.cuda.synchronize()
        if step>=3:
            times.append(time.perf_counter()-start)
        assert torch.isfinite(loss)
    print(json.dumps({"gpu":torch.cuda.get_device_name(),"steps_per_second":len(times)/sum(times),
                      "peak_mib":torch.cuda.max_memory_allocated()/2**20}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",action="store_true")
    if parser.parse_args().benchmark:
        benchmark()
    else:
        validate()
