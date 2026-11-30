"""Render the W1 milestone ledger, controlled comparisons and Markdown report."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from checkpoint_evaluate import score, speed_score
from checkpoint_inventory import REPORT as INVENTORY
from checkpoint_report import markdown_table
from w1_campaign import ARCHIVE, FINAL, REPORT, RUN, SETTINGS, STEPS, result

METRICS = ("encoded_temporal_variance_ratio","estimated_official_score","speed_rmse","speed_based_score",
           "velocity_rmse","teacher_nmse","autoregressive_nmse","displacement_rmse","retrieval")
COLLAPSE = ("encoded_effective_rank","encoded_feature_variance","encoded_top1_variance","encoded_collapse_fraction")
PRETTY = dict(encoded_temporal_variance_ratio="Encoded temporal ratio",estimated_official_score="Frozen estimate",
              speed_rmse="Speed RMSE",speed_based_score="Speed diagnostic",velocity_rmse="Velocity RMSE",
              teacher_nmse="Teacher NMSE",autoregressive_nmse="Rollout NMSE",displacement_rmse="Displacement RMSE",
              retrieval="Retrieval",encoded_effective_rank="Effective rank",encoded_feature_variance="Feature variance",
              encoded_top1_variance="Leading PC share",encoded_collapse_fraction="Collapsed fraction")


def load_rows():
    controls=pd.read_csv(INVENTORY/"checkpoint_metrics.csv")
    baseline=[]
    for model,step in SETTINGS["controls"].items():
        matched=controls[controls.model.eq(model)&controls.updates.eq(step)&controls.seed.eq(0)]
        assert len(matched)==1, (model,step)
        baseline.append(matched.iloc[0].to_dict())
    rows=[]
    for step in STEPS:
        path=result(step)/"result.json"
        if not path.exists():
            continue
        values=json.loads(path.read_text())
        check=values.pop("checks")
        values.update(checker_eligible=check["eligible"],cpu_seconds=check["cpu_estimated_full_suite_seconds_single_thread"],
                      onnx_mib=values["onnx_bytes"]/2**20)
        rows.append(values)
    return pd.DataFrame(rows),pd.DataFrame(baseline)


def formatted(table, metrics, prefix=""):
    columns={f"{prefix}{m}":PRETTY[m] for m in metrics}
    frame=table.reindex(columns=["model","updates",*columns]).rename(columns={"model":"Model","updates":"Updates",**columns})
    if "Retrieval" in frame:
        frame["Retrieval"]=frame.Retrieval.map(lambda x:f"{x:.2%}" if np.isfinite(x) else "—")
    return frame


def publish(frame,name):
    partial=REPORT/(name+".partial")
    frame.to_csv(partial,index=False)
    partial.replace(REPORT/name)


def training_curves():
    snapshots=sorted(RUN.glob("step_*/metrics.csv"))
    inputs=[pd.read_csv(f) for f in snapshots]+[pd.read_csv(f) for f in sorted(RUN.glob("logs_resume_*/metrics.csv"))]
    if not inputs:
        return None
    table=pd.concat(inputs,ignore_index=True).drop_duplicates("step",keep="last").sort_values("step")
    table["updates"]=table.step+1
    desired=["updates","train/loss","train/ref/infonce","train/ref/vcreg","train/ref/vcreg_t",
             "train/recovery_mse","train/recovery_infonce","train/recovery_weighted",
             "lr-AdamW","train/step_seconds"]
    reduced=table.reindex(columns=desired).copy()
    # Both optimizers use this exact cosine with zero minimum.
    reduced["schedule_lr"]=.001*(1+np.cos(np.pi*reduced.updates/FINAL))/2
    publish(reduced,"training_curve.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for key,label in (("train/loss","Total"),("train/recovery_weighted","Weighted recovery")):
        series=reduced[key].rolling(25,min_periods=1).mean()
        axes[0].plot(reduced.updates,series,label=label)
    axes[0].legend()
    axes[0].set_ylabel("Training loss, rolling 25 log entries")
    axes[1].plot(reduced.updates,reduced.schedule_lr)
    axes[1].set_ylabel("Learning rate")
    for ax in axes:
        ax.set_xlabel("Optimizer updates")
        ax.grid(alpha=.2)
    fig.savefig(REPORT/"training.png",dpi=160)
    plt.close(fig)
    return reduced


def plot(new,baseline):
    metrics=(("retrieval","Retrieval Top-1"),("velocity_rmse","Velocity RMSE"),
             ("speed_rmse","Speed RMSE"),("displacement_rmse","Displacement RMSE"),
             ("teacher_nmse","Teacher-forced target-variance NMSE"),("autoregressive_nmse","Rollout target-variance NMSE"))
    fig,axes=plt.subplots(3,2,figsize=(10.5,10),layout="constrained")
    for ax,(m,label) in zip(axes.ravel(),metrics):
        for split,style in (("screen","-"),("confirm","--")):
            ax.plot(new.updates,new[f"{split}_{m}"],style,marker="o",color="#20568c",label=split)
        for r,color in zip(baseline.itertuples(),("#ba652f","#418668","#6775aa","#a0466a")):
            ax.axhline(getattr(r,m),color=color,alpha=.75,linewidth=1,label=r.model)
        ax.set(xlabel="Optimizer updates",ylabel=label)
        ax.grid(alpha=.2)
    axes[0,0].legend(ncol=3,fontsize=8)
    fig.savefig(REPORT/"milestones.png",dpi=160)
    plt.close(fig)


def selection(new):
    if new.empty:
        return new
    leaders={}
    for key,measure,minimize in (("Best split-floor retrieval","retrieval",False),
                                 ("Lowest worst-split velocity RMSE","velocity_rmse",True),
                                 ("Lowest worst-split speed RMSE","speed_rmse",True)):
        both=new[[f"screen_{measure}",f"confirm_{measure}"]]
        conservative=both.max(axis=1) if minimize else both.min(axis=1)
        index=conservative.idxmin() if minimize else conservative.idxmax()
        leaders.setdefault(index,[]).append(key)
    for i in new.index[new.updates.eq(FINAL)]:
        leaders.setdefault(i,[]).append("Final training checkpoint")
    chosen=new.loc[list(leaders),["updates","native_path","onnx_path","onnx_sha256","onnx_mib","cpu_seconds",
                                  "checker_eligible","screen_retrieval","confirm_retrieval","speed_rmse","velocity_rmse",
                                  "estimated_official_score","extrapolation"]].copy()
    chosen.insert(1,"selection_basis",["; ".join(leaders[i]) for i in chosen.index])
    return chosen.sort_values("updates")


def render():
    REPORT.mkdir(parents=True,exist_ok=True)
    new,baseline=load_rows()
    if new.empty:
        return
    all_rows=pd.concat((baseline,new),ignore_index=True)
    for split in ("screen","confirm"):
        all_rows[f"{split}_estimated_official_score"]=all_rows[f"{split}_encoded_temporal_variance_ratio"].map(score)
        all_rows[f"{split}_speed_based_score"]=all_rows[f"{split}_speed_rmse"].map(speed_score)
    chosen=selection(new)
    publish(new,"milestone_metrics.csv")
    publish(all_rows,"control_comparison.csv")
    publish(chosen,"verified_candidates.csv")
    artifacts=new[["updates","native_path","native_sha256","onnx_path","onnx_sha256","onnx_mib","cpu_seconds","checker_eligible"]]
    publish(artifacts,"checkpoint_manifest.csv")
    losses=training_curves()
    plot(new,baseline)
    validation=ARCHIVE/"validation/resume.json"
    resume=json.loads(validation.read_text()) if validation.exists() else {}
    GPU="RTX 5060 Ti on braves"
    throughput=RUN/"throughput.jsonl"
    progress=[json.loads(line) for line in throughput.read_text().splitlines() if line] if throughput.exists() else []
    status=f"{len(new)} of {len(STEPS)} requested milestones have complete, CPU-checked evaluations."
    if progress:
        last=progress[-1]
        status+=f" The latest saved telemetry reports {last['step']:,} updates at {last['steps_per_second']:.2f} updates/s."
        status+=f" Peak allocated VRAM reached {max(r['peak_allocated_mib'] for r in progress):,.0f} MiB."
    if (RUN/"config.json").exists():
        cfg=json.loads((RUN/"config.json").read_text())
        status+=f" The trainer recorded {cfg['train_seconds']/60:.1f} minutes on {cfg['gpu']}."
    sentences=[
        "# W1 corruption-robust single-step world model",
        status,
        "## Architecture and objective",
        "The F1/reference stacked-frame CNN encodes each input triplet to 256 dimensions. A shared 258→512→512→256 residual MLP "
        "takes 25 single-action steps. At each step, two causal Conv1d layers process the current action and the preceding four available "
        "actions. A validity channel separates padding from a real zero action. A zero-initialized 160→512 projection produces the "
        "FiLM scale and shift. The residual is added to the original latent with scale 1/5. The ONNX output contains horizon zero "
        "and the five fifth-step latents.",
        "The dense objective uses 25 × MSE and 8 × InfoNCE with temperature 0.1 over all 25 future times. The existing global and temporal VCReg "
        "terms use encoded steps 0, 5, 10, 15, 20 and 25. For the recovery loss, draw an incoming index from 1–24 and a uniform strength per "
        "window. The detached prediction-minus-encoding error perturbs the actual incoming encoding. The auxiliary transition uses the "
        "same causal history and predicts the next encoded target. Its MSE and InfoNCE contribute at weight 0.5. Auxiliary InfoNCE uses "
        "one sampled next target per batch item, so negative candidates may come from different sampled horizons. World-model weights and "
        "encoder outputs remain differentiable through the ordinary rollout and the recovery source and target.",
        "## Training and protocol",
        f"Seed 0, 128 examples per update and FP32 with TF32 disabled. The two reference AdamW optimizers use 0.001 peak learning rate, "
        f"0.0001 weight decay and a 24,576-update cosine schedule. {GPU} won the synthetic full-batch FP32 benchmark "
        "at 6.26 updates/s, compared with 5.77 on gpu1904. Training used the original 2,999 episodes. The same fixed 668 screening "
        "and 664 confirmation windows and existing probe fits were used for each milestone and control.",
        "Teacher forcing restarts at each five-action boundary from the encoded incoming observation, preserving the causal action history "
        "within the original rollout. The five internal single-action updates then run autoregressively from that boundary.",
        "The live encoder computed every metric on the exact checkpoint ONNX artifact. Speed and velocity are prediction-trained MLP "
        "probe errors in pixels per environment step. Displacement uses the encoded-trained probe and is measured in pixels. "
        "RMSE averages the five horizon RMSEs, with equal weights across the two splits in the pooled table. Effective rank, leading "
        "component share and the fraction of features below 0.01 standard deviation describe encoded future latents.",
        "The frozen score and speed relationships retain their original coefficients. The official score calibration range is 0.6921–0.7789 "
        "for the encoded temporal variance ratio. Its retrospective family-balanced error was 0.0496 RMSE. An extrapolated estimate "
        "provides no independent evidence of improvement over an official control.",
    ]
    if resume:
        sentences.append(f"The four-update resume test recovered update 2 and matched model tensors at update 4 to maximum absolute difference "
                         f"{resume['max_model_delta']:.3g}, with matching optimizer moments, scheduler state and CUDA RNG.")
    sentences+=["## Milestone and control comparisons","### Equal-weight split means",
                markdown_table(formatted(all_rows,METRICS).assign(Extrapolation=all_rows.extrapolation.to_numpy())),
                "### Screening",markdown_table(formatted(all_rows,METRICS,"screen_")),
                "### Confirmation",markdown_table(formatted(all_rows,METRICS,"confirm_")),
                "### Representation geometry"]
    for split in ("screen","confirm"):
        sentences.extend((f"#### {split.capitalize()}",markdown_table(formatted(all_rows,COLLAPSE,f"{split}_"))))
    sentences+=["![W1 held-out milestone comparisons](milestones.png)"]
    if losses is not None:
        sentences+=["![W1 ordinary and recovery losses with learning rate](training.png)"]
    if len(new):
        best=chosen.set_index("updates")
        additions=[]
        for r in new.itertuples():
            if r.updates in best.index:
                additions.append(f"- **{r.updates:,} updates**. {best.loc[r.updates,'selection_basis'].replace('; ', '. ')}. "
                                 f"Retrieval {r.screen_retrieval:.2%} screening and {r.confirm_retrieval:.2%} confirmation. "
                                 f"Speed RMSE {r.speed_rmse:.4f}, velocity RMSE {r.velocity_rmse:.4f}, "
                                 f"displacement RMSE {r.displacement_rmse:.3f}.")
        sentences+=["## Verified candidates","Candidate selection uses the worst split for retrieval, velocity and speed. The final checkpoint is "
                    "included as the training endpoint. Temporal-variance score does not enter selection.",
                    "\n".join(additions),markdown_table(artifacts),
                    "Each saved milestone export passed deterministic replay, batch-neighbor independence, native parity, action-prefix "
                    "causality, CPU inference and ONNX size validation. Estimated CPU seconds are local single-thread measurements scaled "
                    "to the full challenge workload. Official results for F5 and X8 remain 1.139752 and 1.140348."]
    sentences+=["## Reproduction and artifacts",
                "[Configuration](../../../configs/w1.json) · [Commands](../README.md) · "
                "[Milestone metrics](milestone_metrics.csv) · [Control comparison](control_comparison.csv) · "
                "[Verified candidates](verified_candidates.csv) · [Checkpoint hashes](checkpoint_manifest.csv)"]
    (REPORT/"w1_findings.md").write_text("\n\n".join(sentences)+"\n")
    print(f"W1 report updated with {len(new)} evaluated milestones",flush=True)
