"""CPU export, contract checks and Stage 1 screening for each completed ablation."""
import argparse
import json
import subprocess
import sys
import time

import torch

from shared import BOOTSTRAP_MODEL, HERE, REF, ROOT, write_json
from ablation_train import RUNS, WARM_RUNS
from cache_reference import load_encoder
from variants import FrozenSubmission,encoder_model,predictor,reference
from warm_variants import IDS as WARM_IDS, create_model

def run(variant,step,seed):
    torch.set_num_threads(2)
    name=f"{variant}_{step:05d}" if seed==0 else f"{variant}_{step:05d}_seed{seed}"
    start=time.monotonic()
    metadata={}
    root=WARM_RUNS if variant in WARM_IDS else RUNS
    evaluation=root/"evaluation"
    if variant=="R24":
        name,artifact="R24",BOOTSTRAP_MODEL
    elif variant=="E0":
        directory=REF/f"step_{step:05d}"
        artifact=directory/"model.onnx"
        metadata={"parameters":1486880,"seed":0,"reference_checkpoint":str(directory/"training.ckpt")}
        history=[json.loads(row) for row in (REF/"throughput.jsonl").read_text().splitlines() if row.strip()]
        entry=next((x for x in history if x["step"]==step),None)
        if entry:
            metadata.update(seconds=entry["wall_seconds"],steps_per_second=entry["steps_per_second"],
                            peak_allocated_mib=entry["peak_allocated_mib"])
    else:
        directory=root/"training"/variant/f"seed{seed}"/f"step_{step:05d}"
        artifact=directory/"model.onnx"
        metadata=json.loads((directory/"training.json").read_text())
        if not artifact.exists():
            ckpt=torch.load(directory/"training.pt",map_location="cpu",weights_only=False)
            assert ckpt["step"]==step and ckpt["variant"]==variant
            model=(create_model(variant) if variant in WARM_IDS else
                   (predictor(variant) if variant.startswith("P") else encoder_model(variant)))
            model.load_state_dict(ckpt["model"])
            if variant.startswith("P"):
                model=FrozenSubmission(variant,model,load_encoder(BOOTSTRAP_MODEL))
            temporary=directory/"model.partial.onnx"
            reference.export(model,temporary)
            temporary.replace(artifact)
        if variant in WARM_IDS and variant.startswith("A"):
            import onnx
            graph=onnx.load(artifact).graph
            assert not any("velocity" in weight.name for weight in graph.initializer)
    result=evaluation/"screen"/name
    result.mkdir(parents=True,exist_ok=True)
    guard=[sys.executable,str(ROOT/"experiments/ablations/run_ort.py"),str(ROOT/"test_submission.py"),str(artifact)]
    with (result/"test_submission.log").open("w") as log:
        subprocess.run(guard,stdout=log,stderr=subprocess.STDOUT,check=True)
    write_json(result/"export.json",{**metadata,"onnx_mib":artifact.stat().st_size/2**20,"checkpoint":str(artifact),
                                     "contract_passed":True,"export_and_check_seconds":time.monotonic()-start})
    cmd=[sys.executable,str(HERE/"evaluate_stage.py"),name,str(artifact),"--output-root",str(evaluation)]
    if variant.startswith("P"):
        cmd.extend(["--frozen-source",str(BOOTSTRAP_MODEL)])
    subprocess.run(cmd,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant")
    parser.add_argument("--steps",type=int,default=4096)
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    run(args.variant,args.steps,args.seed)
