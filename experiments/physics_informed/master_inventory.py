"""Resolve official score records to the exact available local ONNX exports."""
import csv
import hashlib
import json
from pathlib import Path

import onnx
from shared import ROOT, SCENES, create_split, windows_path

WORK = ROOT/"corpus/experiments/master_metrics"
REPORT = Path(__file__).resolve().parent/"results/master_metrics/report"
BASE = WORK.parent
OLD = REPORT.parents[1]/"proxy_calibration/report/official_mapping.csv"
HISTORICAL = {
    "ref_long":"1.091212","strong":"0.982441","reference_nce8":"1.122923",
    "F2":"1.108800","F3":"1.128840","F5":"1.139752","G1":"1.070181",
    "G5":"1.134159","G6":"1.131183"
}
LATEST = {
    "X1": ("0.778523","breakthrough_campaign"), "X3": ("0.820606","breakthrough_campaign"),
    "X4": ("1.014592","breakthrough_campaign"), "X6": ("0.966400","breakthrough_campaign"),
    "X8": ("1.140348","breakthrough_campaign"), "Y2": ("0.750919","round_y"),
    "Y5": ("0.999177","round_y"), "Y7": ("0.918290","round_y"),
    "Y8": ("0.988016","round_y"), "T1": ("1.030353","structured_dynamics_improvement"),
    "T4": ("0.991006","structured_dynamics_improvement"), "T5": ("1.086174","structured_dynamics_improvement"),
    "Z1": ("0.893708","round_z"), "Z2": ("0.906408","round_z"),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def local(path):
    return str(path.relative_to(ROOT))


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def metadata(name, source):
    spatial = name in ("X1","X3","Y2","Y7","Z1","Z2")
    structured = name in ("X4","X6","X8","Y5","Y8","T1","T4","T5")
    family = "spatial_cnn" if spatial else "structured_vector" if structured else source.get("family","")
    correction = name in ("X6","Y8","Z1")
    encoder = ("stacked-frame spatial CNN" if spatial else "structured CNN branches" if structured else
               "residual CNN with frame differences and coordinates" if name=="strong" else "stacked-frame CNN")
    predictor = ("action-conditioned residual CNN" if spatial else "structured residual MLP" if structured else
                 "reference residual MLP" if family=="reference" else
                 "residual MLP with temporal action encoding" if family=="action" else
                 "FiLM-conditioned residual MLP" if family=="film" else "residual MLP")
    return {"architecture_family":family,"encoder_family":encoder,
            "predictor_family":predictor+(" + causal readout correction" if correction else ""),
            "internal_state": "16x8x8 static + 16x8x8 dynamic" if name=="Z2" else
                "32x8x8 spatial state" if spatial else "16+16+32+192 structured state" if structured else "exported vector",
            "structured":structured or name=="Z2", "spatial":spatial,
            "position_supervision": "25x encoded position latent MSE" if name in ("X4","X6","X8","Y5","Y8","T1") else
                "structured branch balancing" if structured else "none",
            "motion_supervision": "spatial and embedding image motion heads" if name in ("Y7","Z1","Z2") else
                "signed mean velocity auxiliary" if name in ("F2","F3","G1") else "none",
            "state_corruption":name=="X8","causal_correction":correction,
            "hard_negatives":32 if name=="Y5" else 16 if name in ("X4","Y2","Y8") else 0,
            "hard_negative_relative_weight":4 if name in ("X4","Y2","Y5","Y8") else "",
            "local_spatial_mse":7.1619625717800846 if name in ("X3","Y2","Y7","Z1","Z2") else "",
            "component_balanced_mse":name=="T4","mixed_teacher_forcing": .5 if name=="T4" else "",
            "direct_position_update":name=="T5"}


def build():
    WORK.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    sources=[]
    names={"nce8_s0":"reference_nce8","ref_long":"ref_long","strong":"strong"}
    with OLD.open() as f:
        for row in csv.DictReader(f):
            label = row["id"].removesuffix("_24576")
            name = names.get(label,label)
            assert f'{float(row["official"]):.6f}'==HISTORICAL[name]
            sources.append((name,label,HISTORICAL[name],ROOT/row["artifact"],row,"historical"))
    for name,(score,campaign) in LATEST.items():
        p=BASE/campaign/"training"/name/"cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx"
        sources.append((name,name,score,p,{},"latest"))
    split = create_split()
    sizes = {s:sum(len(split["episodes_by_scene"][env][s]) for env in SCENES) for s in ("screen","confirm")}
    assert sizes == {"screen":167,"confirm":166}
    window_hash = sha(windows_path())
    rows=[]
    for name,candidate,official,asset,legacy,period in sources:
        digest=sha(asset)
        old_evaluation = ROOT/legacy["evaluation"] if legacy else asset.parents[5]/"evaluation/screen"/f"{name}_24576"
        eval_meta=read(old_evaluation/"evaluation.json")
        assert eval_meta.get("sha256")==digest,(name,old_evaluation,eval_meta)
        if legacy:
            assert legacy["sha256"]==digest
        copies = list((BASE/"submission_exports").glob(f"*/{name}_*24576.onnx")) if not legacy else []
        if not legacy:
            assert copies and all(sha(p)==digest for p in copies),name
        run=asset.parent.parent
        cfg = run/"config.json" if not legacy.get("legacy")=="True" else None
        extra=run/"candidate-config.json" if cfg else None
        config=read(cfg) if cfg else {}
        campaign_cfg=read(extra) if extra else {}
        export=read(asset.parent/"export.json") if cfg else {}
        training=asset.with_name("training.ckpt")
        steps=int(legacy.get("updates",24576))
        seed=int(legacy.get("seed",0))
        if cfg:
            assert (config["steps"],config["seed"],config["train_episodes"],export["global_step"])==(steps,seed,2999,steps),name
        training_hash=sha(training) if training.is_file() else ""
        if legacy.get("training_checkpoint_sha256"):
            assert training_hash==legacy["training_checkpoint_sha256"]
        graph=onnx.load(asset).graph
        dim=graph.output[0].type.tensor_type.shape.dim[-1].dim_value
        parameters=sum(__import__("math").prod(p.dims) for p in graph.initializer if p.data_type in (1,10,11,16))
        full=name=="ref_long"
        history_loss = dict(mse=25,infonce=1,tau=.1,vcreg=1,vcreg_t=1)
        if name=="strong":
            history_loss["relative_horizon_weights"]=[1.,1.15,1.35,1.6,1.9]
        row={"model":name,"official_score":f"{float(official):.6f}","score_record":period,
             "architecture_id":candidate,**metadata(name,legacy),"seed":seed,"optimizer_updates":steps,
             "exported_latent_dimension":dim,"onnx_initializer_float_elements":parameters,
             "training_parameter_count":export.get("training_parameters",""),
             "onnx_bytes":asset.stat().st_size,"onnx_path":local(asset),"onnx_sha256":digest,
             "training_checkpoint":local(training) if training.is_file() else "",
             "training_checkpoint_sha256":training_hash,
             "training_config_path":local(cfg) if cfg and cfg.is_file() else "",
             "candidate_config_path":local(extra) if extra and extra.is_file() else "",
             "batch_size":config.get("batch_size",""),
             "precision":config.get("precision","bf16-mixed" if name=="ref_long" else ""),
             "training_doc":("README.md; experiments/ablations/README.md" if name=="ref_long" else
                              "README.md; train_strong.py; experiments/state_diagnostics/README.md" if name=="strong" else ""),
             "training_config_status":"Archived per-run record" if config else
                                      "Historical documentation only; undocumented runtime fields blank",
             "train_episodes":3332 if full else config.get("train_episodes",2999),
             "training_coverage":"all 3332 public episodes" if full else "training episodes 0–2998",
             "screen_overlap_episodes":sizes["screen"] if full else 0,"confirm_overlap_episodes":sizes["confirm"] if full else 0,
             "probe_fit_overlaps_world_model_training":True,
             "training_loss":json.dumps(config.get("loss_weights",history_loss),sort_keys=True),
             "regularization": ("VCReg and temporal VCReg with structured branch terms" if metadata(name,legacy)["structured"] and name!="Z2" else
                "VCReg and temporal VCReg"),
             "training_settings_json":json.dumps(config,sort_keys=True),
             "candidate_settings_json":json.dumps(campaign_cfg,sort_keys=True),
             "archived_screen":local(old_evaluation),"identity_evidence":
                 "Score label and historical mapping; local ONNX hash matches archived screening" if legacy else
                 "Score label and requested download copy; ONNX hash matches archived screening and download copy",
             "official_upload_digest_available":False,"verified_download_copies":"; ".join(local(p) for p in copies),
             "window_file_sha256":window_hash}
        rows.append(row)
    rows.sort(key=lambda r:-float(r["official_score"]))
    assert len(rows)==23 and len({r["onnx_sha256"] for r in rows})==23
    with (REPORT/"checkpoint_manifest.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    return rows


if __name__=="__main__":
    for row in build():
        print(row["model"],row["official_score"],row["onnx_sha256"])
