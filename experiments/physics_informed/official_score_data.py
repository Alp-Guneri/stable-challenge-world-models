"""Load and audit the official-score experiment's predeclared inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shared import ROOT
from master_inventory import sha

HERE=Path(__file__).resolve().parent
INPUT=HERE/"results/master_metrics/report"
OUT=HERE/"results/official_score_prediction/report"
CONFIG_PATH=HERE/"configs/official_score_prediction.json"
CONFIG=json.loads(CONFIG_PATH.read_text())
FAMILY_EVIDENCE={
 "conventional_vector":"final_candidates.CandidateModel or legacy residual MLP, recurrent state is a vector",
 "structured_vector":"transition_models.build_transition and structured_models.StructuredPredictor, recurrent state is p/v/e/r",
 "persistent_spatial_cnn":"breakthrough_models.SpatialModel or round_z_models.RoundZSpatial, recurrent state is a feature grid",
}
KEYS=["environment","horizon","metric","representation","probe_fit","probe"]


def key(row):
    return "__".join(str(f) for f in (row.environment,"mean" if row.horizon==0 else f"h{row.horizon:02d}",
                                      row.metric,row.representation,row.probe_fit,row.probe) if f)


def load():
    meta=pd.read_csv(INPUT/"checkpoint_manifest.csv").set_index("model")
    wide=pd.read_csv(INPUT/"master_metrics.csv",low_memory=False).set_index("model")
    detail=pd.read_csv(INPUT/"detailed_metrics.csv",keep_default_na=False,na_values={"value":[""]})
    assert len(meta)==len(wide)==23 and meta.index.is_unique and wide.index.is_unique
    assert len(detail)==111780 and set(meta.index)==set(detail.model)==set(wide.index)
    np.testing.assert_array_equal(meta.official_score,wide.loc[meta.index,"official_score"])
    for _,r in meta.iterrows():
        artifact=ROOT/r.onnx_path
        # Regression reproduces from the frozen metric tables. Check any mounted exports too.
        if artifact.is_file():
            assert sha(artifact)==r.onnx_sha256
    family,lineage=({n:g for g,ns in CONFIG[k].items() for n in ns} for k in ("families","lineages"))
    assert all(set(a)==set(meta.index) for a in (family,lineage))
    assert all(sum(len(a) for a in CONFIG[k].values())==len(meta) for k in ("families","lineages"))
    meta["family"]=[family[n] for n in meta.index]
    meta["lineage"]=[lineage[n] for n in meta.index]
    fp=meta.family=="persistent_spatial_cnn"
    assert np.array_equal(fp,meta.spatial) and np.array_equal(meta.family=="structured_vector",meta.structured&~meta.spatial)
    overlap=(meta.screen_overlap_episodes>0)|(meta.confirm_overlap_episodes>0)
    assert set(meta.index[overlap])==set(CONFIG["exclude_primary"])
    assert (detail.groupby(["model","split"]).size()==2430).all()
    schema=detail.query("model=='F5' and split=='screen'")[KEYS+["category"]].copy()
    schema["key"]=[key(r) for r in schema.itertuples()]
    assert schema.key.is_unique
    schema=schema[~schema.metric.str.endswith("_candidate_count")].reset_index(drop=True)
    schema=schema.set_index("key")
    metrics={}
    for split in ("screen","confirm"):
        metrics[split]=wide.loc[meta.index,[split+"__"+k for k in schema.index]].set_axis(schema.index,axis=1)
        sampled=detail[(detail.model=="F5") & (detail.split==split)].copy()
        for r in sampled.itertuples():
            if key(r) in schema.index:
                np.testing.assert_allclose(metrics[split].loc["F5",key(r)],r.value)
    metrics["mean"]=(metrics["screen"]+metrics["confirm"])/2
    assert set(CONFIG["focal"].values())<=set(schema.index)
    meta["architecture_evidence"]=meta.family.map(FAMILY_EVIDENCE)
    return meta,metrics,schema


def archived_screen(meta,screen):
    """Replace only matching definitions and hash-verified screening records."""
    mapping={"top1":"cross_episode_top1","top1_within":"within_environment_top1",
             "nmse":"historical_rolled_target_nmse","motion_r2":"historical_motion_r2",
             "action_top1":"action_ranking_top1","action_mrr":"action_ranking_mrr",
             "predicted_displacement_mlp_rmse":"displacement_rmse__predicted__encoded_fit__mlp"}
    updated=screen.copy()
    if not all((ROOT/r.archived_screen/"metrics.csv").is_file()
               and (ROOT/r.archived_screen/"evaluation.json").is_file()
               for r in meta.itertuples()):
        # These exact replacements were extracted after definition and ONNX-hash checks.
        entries=pd.read_csv(OUT/"archived_screen_replacements.csv",float_precision="round_trip")
        assert not entries.duplicated(["model","metric"]).any()
        for r in entries.itertuples():
            assert r.source==meta.loc[r.model,"archived_screen"]
            np.testing.assert_allclose(screen.loc[r.model,r.metric],r.recomputed,rtol=1e-12,atol=1e-12)
            updated.loc[r.model,r.metric]=r.archived
        return updated,entries
    entries=[]
    for name,r in meta.iterrows():
        path=ROOT/r.archived_screen
        info=json.loads((path/"evaluation.json").read_text())
        assert info["sha256"]==r.onnx_sha256 and info["split"]=="screen"
        table=pd.read_csv(path/"metrics.csv").query("paths=='all'")
        for env,rows in table.groupby("scene"):
            assert sorted(rows.horizon)==[5,10,15,20,25]
            for old,new in mapping.items():
                if old not in rows or rows[old].isna().any(): continue
                feature=f"{env}__mean__{new}"
                if feature not in updated.columns: continue
                val=rows[old].mean()
                entries.append((name,feature,updated.loc[name,feature],val,str(path.relative_to(ROOT))))
                updated.loc[name,feature]=val
    return updated,pd.DataFrame(entries,columns=["model","metric","recomputed","archived","source"])
