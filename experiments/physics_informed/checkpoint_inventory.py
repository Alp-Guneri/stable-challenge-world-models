"""Discover challenge checkpoint artifacts and fingerprint live inference graphs."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import onnx
from onnx import numpy_helper

from master_inventory import BASE, REPORT as MASTER, ROOT, sha
from shared import create_split, windows_path, write_json

WORK = BASE / "checkpoint_reevaluation"
REPORT = ROOT / "experiments/physics_informed/results/checkpoint_reevaluation/report"
CACHE = Path.home() / ".cache/stable-pretraining/runs"
LEGACY = ROOT / "experiments/ablations/historical"
LONG = {"L1":"F5", "L2":"T5", "L3":"T4", "L4":"T1", "Y1":"X4", "F2_continuation":"F2"}
LEGACY_STEPS = dict(reference=24000, **{"reference-s1":24000,"actions":24000,"motion":24000,"motion-s1":24000,
    "combined":24000,"strong-motion":40000,"ref_holdout":6000,"ref_wide":24000,
    "lewm_a":10000,"lewm_b":10000,"lewm_c3":10000,"lewm_long":40000,"lewm-b128":8000,"lewm-b256":4000,
    "lewm-b512":2000,"lewm_batch128_probe":40,"lewm_batch256_probe":40,"lewm_2080_batch512_probe":40})
SPATIAL = set("X1 X2 X3 Y2 Y7 Z1 Z2 Z3 Z4".split())
STRUCTURED = set("S1 S2 S3 T1 T2 T3 T4 T5 T6 X4 X6 X7 X8 Y1 Y3 Y4 Y5 Y6 Y8 L2 L3 L4".split())
FORMATS = {".onnx", ".ckpt", ".pt", ".pth", ".safetensors"}


def digest(*pieces):
    h = hashlib.sha256()
    for p in pieces:
        h.update(len(p).to_bytes(8, "big"))
        h.update(p)
    return h.digest()


def tensor_signature(tensor):
    array = numpy_helper.to_array(tensor)
    content = array.tobytes() if array.dtype.kind != "O" else repr(array.tolist()).encode()
    return digest(str(array.dtype).encode(), str(array.shape).encode(), content)


def graph_signature(model):
    """Use dependency and tensor content, ignoring generated value names and dead nodes."""
    graph = model.graph
    values = {"": b""}
    for i, inp in enumerate(graph.input):
        values[inp.name] = digest(str(i).encode(), inp.type.SerializeToString())
    values.update({t.name:tensor_signature(t) for t in graph.initializer})
    encoder = ""
    for node in graph.node:
        attrs = []
        for a in sorted(node.attribute, key=lambda x:x.name):
            raw = tensor_signature(a.t) if a.type == onnx.AttributeProto.TENSOR else a.SerializeToString()
            attrs.append(digest(a.name.encode(), raw))
        if (node.op_type == "Concat" and graph.output[0].name in node.output
                and len(node.input) == 6):
            encoder = values[node.input[0]].hex()
        fingerprint = digest(node.domain.encode(), node.op_type.encode(), *attrs,
                             *(values[i] for i in node.input))
        for i, output in enumerate(node.output):
            values[output] = digest(fingerprint, str(i).encode())
    opsets = sorted(f"{i.domain}:{i.version}".encode() for i in model.opset_import)
    return digest(*opsets, *(values[o.name] for o in graph.output)).hex(), encoder


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write_csv(path, rows, fields=None):
    keys = fields or list(dict.fromkeys(k for r in rows for k in r))
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def legacy_fit(name):
    # Explicit evidence only. Unknown coverage stays out of the eligible ranking.
    if name in LEGACY_STEPS.keys() - {"ref_wide"} or name=="strong":
        return "0–2998"
    return ""


def excluded(path):
    parts = path.parts
    if "ensembles" in parts:
        return "ensemble"
    if any(p in {"validation","smoke","milestone_smoke","publish-smoke"} or p.startswith("smoke_")
           for p in parts):
        return "validation smoke artifact"
    if path == ROOT/"floor.onnx":
        return "untrained floor"
    if path.is_relative_to(CACHE):
        sidecar = read(path.parent.parent/"sidecar.json")
        origin = sidecar.get("hparams",{}).get("system.working_dir")
        if origin and Path(origin) != ROOT:
            return "stable-pretraining archive from an unrelated working directory"
    return ""


def discover(extra):
    paths = list(ROOT.glob("*.onnx")) + list((ROOT/"example_submission").glob("*.onnx"))
    for directory in (ROOT/"corpus", ROOT/"experiments", ROOT/"runs", CACHE, *extra):
        if directory.is_dir():
            paths.extend(p for p in directory.rglob("*") if p.suffix in FORMATS and p.is_file() and WORK not in p.parents)
    return sorted(set(p.absolute() for p in paths))


def locate_run(path):
    return next((p for p in path.parents if (p/"candidate-config.json").exists() or (p/"config.json").exists()),
                path.parent)


def describe(path, official):
    location = str(path)
    group = path.relative_to(BASE).parts[0] if path.is_relative_to(BASE) else "historical_exports"
    run = locate_run(path)
    if group in {"campaign-stages23","campaign-stages45"}:
        run = path.parent.parent
    config = read(run/"config.json")
    candidate_cfg = read(run/"candidate-config.json")
    step_config = read(path.parent/"training.json")
    suspension = read(BASE/"round_z/logs/suspensions.json")
    name = candidate_cfg.get("experiment") or step_config.get("variant")
    candidate = candidate_cfg.get("candidate") or config.get("candidate")
    if not isinstance(name,str) or not name:
        if "training" in path.parts:
            name = path.parts[path.parts.index("training")+1]
        elif group == "campaign-stage1":
            name = "reference_campaign"
        else:
            name = path.stem if path.stem != "last" else path.parent.parent.name
    if group.startswith("20261120"):
        name = re.sub(r"_s\d+$", "", path.stem)
        if "strong-motion-snapshots" in path.parts:
            name = "strong-motion"
    if path.is_relative_to(CACHE):
        name = "archive_"+path.parent.parent.name
        group = "historical_training_cache"
    actual = LONG.get(name, candidate or name)
    if actual in SPATIAL:
        family = "persistent_spatial_cnn"
    elif actual in STRUCTURED:
        family = "structured_vector"
    else:
        family = "conventional_vector"
    step = re.search(r"/step_(\d+)/|_s(\d+)\.",location)
    num = next((int(n) for n in step.groups() if n), None) if step else None
    if num is None and path.name == "model.onnx":
        num = read(run/"done.json").get("steps") or config.get("steps")
    if num is None:
        num = LEGACY_STEPS.get(name)
        snap = re.search(r"(\d{5})", path.stem)
        if group=="20261120-motion-lewm" and "strong-motion-snapshots" in path.parts and snap:
            num=int(snap[1])
    seed = config.get("seed",step_config.get("seed",candidate_cfg.get("seed")))
    if seed is None and name in LEGACY_STEPS:
        seed = int(name.endswith("-s1"))
    count = config.get("train_episodes",candidate_cfg.get("train_episodes"))
    coverage = "held_out_both" if count==2999 else "full_corpus" if count==3332 else "unknown"
    fit = step_config.get("fit_episodes", count)
    if fit == [0,2998] or legacy_fit(name):
        coverage = "held_out_both"
    if path in {ROOT/"model.onnx",ROOT/"ref_long.onnx",ROOT/"ref_wide.onnx"}:
        coverage = "full_corpus"
        if path.name=="model.onnx":
            num,seed=6000,0
    row = dict(model=name, campaign=group, architecture_id=actual, architecture_family=family, run=str(run),
               seed=seed, updates=num, coverage=coverage, coverage_evidence="",
               config_path=str(run/"config.json") if config else str(path.parent/"training.json") if step_config else "",
               candidate_config_path=str(run/"candidate-config.json") if candidate_cfg else "",
               official_model="", official_score=None, onnx_path="", onnx_sha256="", native_path="",
               native_sha256="", inference_signature="", encoder_signature="", latent_dim=None, onnx_bytes=None,
               basis="", aliases=[], suspension=name in suspension and num==suspension[name]["update"]
               and suspension[name]["status"]=="suspended")
    if coverage!="unknown":
        row["coverage_evidence"]=row["config_path"] or row["candidate_config_path"] or "Historical challenge run recipe"
    if official:
        row.update(model=official["model"], official_model=official["model"],official_score=float(official["official_score"]),
                   updates=int(official["optimizer_updates"]), seed=int(official["seed"]),
                   coverage="full_corpus" if int(official["screen_overlap_episodes"]) else "held_out_both",
                   coverage_evidence="Master checkpoint manifest")
    return row


def inventory(extra=()):
    WORK.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    with (MASTER/"checkpoint_manifest.csv").open() as f:
        master = list(csv.DictReader(f))
    official_paths = {(ROOT/r["onnx_path"]).absolute():r for r in master}
    official_hash = {r["onnx_sha256"]:r for r in master}
    files = discover(extra)
    omissions, failures, by_graph, by_hash = [], [], {}, {}
    exports, native = [], []
    for p in files:
        why=excluded(p)
        if why:
            omissions.append(dict(path=str(p),reason=why))
        elif p.suffix==".onnx":
            exports.append(p)
        else:
            native.append(p)

    def inspect(p):
        try:
            file_hash = sha(p)
            model = onnx.load(p)
            graph, encoder = graph_signature(model)
            shape = model.graph.output[0].type.tensor_type.shape
            return p,file_hash,graph,encoder,shape.dim[-1].dim_value,None
        except Exception as exc:
            return p,None,None,None,None,str(exc)

    exports.sort(key=lambda p:(p not in official_paths, "submission_exports" in p.parts,
                              "prepared" in p.parts, p.parent.name.startswith("step_") is False,str(p)))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for p,h,g,e,d,err in pool.map(inspect,exports):
            if err:
                failures.append(dict(path=str(p),stage="inventory",error=err))
                continue
            previous=by_graph.get(g)
            if previous:
                previous["aliases"].append(str(p))
            else:
                row=describe(p,official_hash.get(h))
                row.update(onnx_path=str(p),onnx_sha256=h,inference_signature=g,encoder_signature=e,latent_dim=d,
                           onnx_bytes=p.stat().st_size,basis="archived_onnx")
                by_graph[g]=row
                previous=row
            by_hash[h]=previous
            # Link the native and export at their archived milestone.
            for filename in ("training.ckpt","training.pt"):
                cp=p.with_name(filename)
                if cp.is_file() and not previous["native_path"]:
                    previous["native_path"]=str(cp)
    rows=list(by_graph.values())

    import torch
    torch.set_num_threads(1)
    def native_record(path):
        try:
            try:
                payload=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
            except RuntimeError as exc:
                if "mmap" not in str(exc): raise
                payload=torch.load(path,map_location="cpu",weights_only=False)
            state=payload.get("state_dict",payload.get("model",payload))
            if not isinstance(state,dict):
                raise ValueError("No recoverable state dictionary")
            if any(k.startswith("backbone.") for k in state):
                state={k.removeprefix("backbone."):v for k,v in state.items() if k.startswith("backbone.")}
            h=hashlib.sha256()
            for k,v in sorted(state.items()):
                if torch.is_tensor(v):
                    h.update(digest(k.encode(),str(tuple(v.shape)).encode(),str(v.dtype).encode(),
                                    v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()))
            return path,payload.get("global_step",payload.get("step")),h.hexdigest(),None
        except Exception as exc:
            return path,None,None,str(exc)

    # Native copies can share weights even when optimizer buffers or archive metadata differ.
    native.sort(key=lambda p:(p.name!="training.ckpt", p.name!="training.pt",str(p)))
    native_index={r["native_path"]:r for r in rows if r["native_path"]}
    state_seen={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for p,step,weight_hash,err in pool.map(native_record,native):
            if err:
                failures.append(dict(path=str(p),stage="native_inventory",error=err))
                continue
            linked=native_index.get(str(p))
            if linked:
                unmatched=state_seen.get(weight_hash)
                if unmatched and not unmatched["onnx_path"] and unmatched["architecture_id"] in (linked["architecture_id"],"training"):
                    linked["aliases"].extend([unmatched["native_path"],*unmatched["aliases"]])
                    rows.remove(unmatched)
                state_seen[weight_hash]=linked
                linked["native_weight_signature"]=weight_hash
                linked["native_sha256"]=sha(p)
            elif weight_hash in state_seen:
                state_seen[weight_hash]["aliases"].append(str(p))
            else:
                row=describe(p,None)
                if step is not None:
                    row["updates"]=int(step)
                row.update(native_path=str(p),native_sha256=sha(p),native_weight_signature=weight_hash,basis="native_pending_export")
                rows.append(row)
                state_seen[weight_hash]=row
    for row in rows:
        key=row["inference_signature"] or row["native_weight_signature"]
        row["checkpoint_id"]=key[:20]
        row["aliases"]=json.dumps(row["aliases"])
    rows.sort(key=lambda r:(r["campaign"],r["model"],r["seed"] if r["seed"] is not None else -1,r["updates"] or -1))
    write_csv(REPORT/"checkpoint_inventory_initial.csv",rows)
    write_csv(REPORT/"inventory_exclusions.csv",omissions,["path","reason"])
    write_csv(REPORT/"inventory_failures.csv",failures,["path","stage","error"])
    split=create_split()
    write_json(REPORT/"evaluation_manifest.json",dict(
        discovered_files=len(files),inventory_rows=len(rows),excluded_files=len(omissions),inventory_failures=len(failures),
        roots=[str(ROOT),str(CACHE),*(str(p) for p in extra)],window_sha256=sha(windows_path()),episode_split=split,
        campaigns=dict(Counter(r["campaign"] for r in rows)),coverage=dict(Counter(r["coverage"] for r in rows)),
        officially_scored=sum(bool(r["official_model"]) for r in rows),native_pending=sum(not r["onnx_path"] for r in rows)))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-root",action="append",type=Path,default=[])
    args=parser.parse_args()
    rows=inventory(args.extra_root)
    print(f"{len(rows)} provisional unique records across {len(set(r['campaign'] for r in rows))} campaigns")
