"""CPU graph composition and shared constituent inference for frozen ensembles."""
import argparse
import hashlib
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import compose, helper, numpy_helper

from evaluate_stage import assess
from extract import encoder_graph, infer_clips
from hybrid_campaign import CONFIG, WORK, check
from proxy_eval import normalize, retrieval_hits
from proxy_runs import REPORT as PROXY, sha
from shared import CORPUS, ROOT, SCENES, create_split, load, windows_path, write_json


class Constituent:
    def __init__(self, model, path, expected, frames, options):
        if sha(path) != expected:
            raise ValueError(f"{model} artifact differs from the screened file")
        self.hash = expected
        self.name, self.path, self.frames = model,path,frames
        self.full = ort.InferenceSession(str(path),options,providers=["CPUExecutionProvider"])
        self.encoder = ort.InferenceSession(encoder_graph(onnx.load(path),False),options,
                                            providers=["CPUExecutionProvider"])
        self.memo = {}

    def __call__(self,times,actions=None):
        digest = hashlib.sha256(times.tobytes()).digest()
        key = digest if actions is None else (digest,hashlib.sha256(actions.tobytes()).digest())
        if key not in self.memo:
            if actions is None:
                values = infer_clips(self.encoder,self.frames,times)[0][:,0]
            else:
                values = infer_clips(self.full,self.frames,times,actions)[0]
            self.memo[key] = values
        return self.memo[key]


def export(parts,scales,target):
    nodes, tensors, opsets, outputs = [],[],{},[]
    ir = 0
    for i,(constituent,scale) in enumerate(zip(parts,scales)):
        source = onnx.load(constituent.path)
        if source.functions or source.graph.sparse_initializer:
            raise ValueError("ensemble composer expects plain constituent inference graphs")
        for op in source.opset_import:
            if opsets.setdefault(op.domain,op.version)!=op.version:
                raise ValueError("incompatible constituent ONNX opsets")
        ir = max(ir,source.ir_version)
        prefix=f"m{i}/"
        branch=compose.add_prefix(source,prefix)
        inputs={prefix+spec.name:spec.name for spec in source.graph.input}
        for node in branch.graph.node:
            for j,key in enumerate(node.input):
                node.input[j]=inputs.get(key,key)
        nodes.extend(branch.graph.node)
        tensors.extend(branch.graph.initializer)
        z=branch.graph.output[0].name
        if scale!=1:
            scalar=f"s{i}"
            tensors.append(numpy_helper.from_array(np.array(scale,dtype=np.float32),scalar))
            nodes.append(helper.make_node("Mul",[z,scalar],[f"scaled{i}"]))
            z=f"scaled{i}"
        outputs.append(z)
    nodes.append(helper.make_node("Concat",outputs,["z"],axis=-1))
    graph=helper.make_graph(nodes,"frozen_ensemble",
                            list(source.graph.input),
                            [helper.make_tensor_value_info("z",onnx.TensorProto.FLOAT,[64,6,256*len(outputs)])],
                            initializer=tensors)
    model=helper.make_model(graph,ir_version=ir,opset_imports=[helper.make_opsetid(k,v) for k,v in opsets.items()])
    onnx.checker.check_model(model,full_check=True)
    onnx.save(model,target)


def run(ids, confirmation=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("ensemble job must hide CUDA")
    options=ort.SessionOptions()
    options.intra_op_num_threads=min(6,len(os.sched_getaffinity(0)))
    options.inter_op_num_threads=1
    frames=load(CORPUS).frames
    with np.load(windows_path()) as windows:
        tags,actions=windows["tags"],windows["actions"]
    development=np.sort(np.unique(tags[tags[:,3]==0,-1]))
    split=create_split()
    split_name="confirm" if confirmation else "screen"
    split_episodes=[e for group in split["episodes_by_scene"].values() for e in group[split_name]]
    parity=np.flatnonzero(np.isin(tags[:,0],split_episodes))[::8]
    inventory=pd.read_csv(PROXY/"inventory.csv").set_index("id")
    used=sorted(set(c for ensemble in ids for c in CONFIG["ensemble"][ensemble]))
    models={}
    for name in used:
        row=inventory.loc[f"{name}_24576"]
        models[name]=Constituent(name,ROOT/row.artifact,row.sha256,frames,options)
    norm={name:float(np.sqrt((model(development).astype(float)**2).sum(-1).mean())) for name, model in models.items()}
    result=[]
    for id_ in ids:
        names=CONFIG["ensemble"][id_]
        parts=[models[name] for name in names]
        equalization=np.exp(np.log([norm[name] for name in names]).mean())
        modes=[("direct",[1.]*len(names))]
        if not confirmation:
            modes.append(("equalized",[equalization/norm[name] for name in names]))
        for mode,scales in modes:
            name=f"{id_}_{mode}"
            out=WORK/"ensembles"/name
            out.mkdir(parents=True,exist_ok=True)
            artifact=out/"model.onnx"
            if not confirmation:
                export(parts,scales,artifact)
            def inference(times,actions=None):
                return np.concatenate([model(times,actions)*np.float32(scale) for model,scale in zip(parts,scales)],-1)
            joint=ort.InferenceSession(str(artifact),options,providers=["CPUExecutionProvider"])
            z=infer_clips(joint,frames,tags[parity,-1],actions[parity])[0]
            expected=inference(tags[parity,-1],actions[parity])
            np.testing.assert_allclose(z,expected,atol=2e-4,rtol=2e-4)
            if not confirmation:
                metadata=check(artifact,out)
                write_json(out/"submission_passed.json",{**metadata,"dimension":256*len(parts),"constituents":names,
                                                          "sha256":[m.hash for m in parts],"scales":scales,
                                                          "development_norm":{n:norm[n] for n in names},
                                                          "development_windows":len(development),
                                                          "parity_max_abs_error":float(np.max(np.abs(z-expected)))})
            else:
                metadata=json.loads((out/"submission_passed.json").read_text())
                assert metadata["constituents"]==names and metadata["sha256"]==[m.hash for m in parts]
            target=WORK/"evaluation"/split_name/name
            assess(artifact,name,split_name,target,inference=inference)
            if not confirmation:
                assess(artifact,name,split_name,target,proxy_diagnostics_only=True,inference=inference)
            result.append(name)
            print(name,metadata,flush=True)
    suffix="confirmation_completed.json" if confirmation else "completed.json"
    write_json(WORK/"ensembles"/suffix,{"models":result,"inference_requests_by_constituent":{k:len(v.memo) for k,v in models.items()}})


def complementarity():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("ensemble job must hide CUDA")
    options=ort.SessionOptions()
    options.intra_op_num_threads=min(6,len(os.sched_getaffinity(0)))
    options.inter_op_num_threads=1
    corpus=load(CORPUS)
    with np.load(windows_path()) as source:
        tags,actions=source["tags"],source["actions"]
    split=create_split()["episodes_by_scene"]
    screen=np.flatnonzero(np.isin(tags[:,0],[episode for value in split.values() for episode in value["screen"]]))
    ep,_,scene,_,times=tags[screen].T
    target_times, inverse=np.unique((times[:,None]+np.arange(1,6)*5).ravel(),return_inverse=True)
    inventory=pd.read_csv(PROXY/"inventory.csv").set_index("id")
    hits={}
    for name in sorted({n for c in CONFIG["ensemble"].values() for n in c}):
        row=inventory.loc[f"{name}_24576"]
        model=Constituent(name,ROOT/row.artifact,row.sha256,corpus.frames,options)
        target=normalize(model(target_times)[inverse].reshape(len(screen),5,256))
        pred=normalize(model(times,actions[screen])[:,1:])
        hits[name]=np.stack([retrieval_hits(pred[:,k],target[:,k],ep) for k in range(5)],axis=1)
    output=[]
    for ensemble,components in CONFIG["ensemble"].items():
        union=np.logical_or.reduce([hits[m] for m in components])
        intersection=np.logical_and.reduce([hits[m] for m in components])
        for mode in ("direct","equalized"):
            with np.load(WORK/"evaluation/screen"/f"{ensemble}_{mode}"/"details.npz") as source:
                np.testing.assert_array_equal(ep,source["episode"])
                scores=source["retrieval_hits"]
            for group,mask in [("pooled",np.ones(len(scene),bool)),*((s,scene==i) for i,s in enumerate(SCENES))]:
                one=union[mask]
                all_=intersection[mask]
                pred=scores[mask]
                for k in range(5):
                    output.append(dict(model=f"{ensemble}_{mode}",scene=group,horizon=(k+1)*5,windows=len(pred),
                                       any_constituent_correct=one[:,k].mean(),all_constituents_correct=all_[:,k].mean(),
                                       constituent_disagreement=(one[:,k]&~all_[:,k]).mean(),
                                       recovered_when_all_constituents_miss=(pred[:,k]&~one[:,k]).mean(),
                                       missed_when_some_constituent_correct=(~pred[:,k]&one[:,k]).mean(),
                                       best_constituent=max(hits[m][mask,k].mean() for m in components),
                                       ensemble_top1=pred[:,k].mean()))
    pd.DataFrame(output).to_csv(WORK/"ensembles/complementarity.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids",nargs="+",choices=tuple(CONFIG["ensemble"]),default=list(CONFIG["ensemble"]))
    parser.add_argument("--confirmation",action="store_true",help="Recheck already screened direct ensembles on inspected episodes")
    parser.add_argument("--complementarity",action="store_true")
    args=parser.parse_args()
    if args.complementarity:
        complementarity()
    else:
        run(args.ids,args.confirmation)
