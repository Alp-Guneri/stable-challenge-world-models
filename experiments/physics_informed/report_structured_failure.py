"""Build the Markdown and graphical report from immutable diagnostic results."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from markdown_it import MarkdownIt

from diagnose_structured import RAW, REPORT, COMPONENTS, HORIZONS, paths, screen_data
from paired import paired_intervals
from shared import ROOT, SCENES, write_json
from structured_diagnostics import readout

MODELS=("F5","S1","S2","S3")
LABELS={"A0":"Ordinary","A1":"Oracle future v in head only","A2":"Oracle future v in head and output",
        "A3":"Oracle incoming v","A4":"Current v in head only","B1":"Teacher forced",
        "B2_p":"Oracle incoming p","B2_e":"Oracle incoming e","B2_r":"Oracle incoming r","B2_pv":"Oracle incoming p+v"}


def table(headers,rows):
    def f(x):
        if isinstance(x,(float,np.floating)):
            return f"{x:.4g}"
        return str(x)
    return "\n".join(["| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]*len(headers))+" |",
                      *["| "+" | ".join(map(f,row))+" |" for row in rows]])


def collect():
    mapping=[]
    for name in MODELS:
        a=json.loads((RAW/name/"provenance.json").read_text())
        a.update(model=name,**json.loads((RAW/name/"replay.json").read_text()))
        if name!="F5":
            a["gradients"]=json.loads((RAW/name/"gradient_provenance.json").read_text())
        mapping.append(a)
    write_json(REPORT/"checkpoint_mapping.json",mapping)
    reports={}
    keys=("interventions","paired_intervals","component_probes","component_scales","contrastive_geometry",
          "position_sensitivity","intervention_component_error","gradient_norms","gradient_cosines","development_losses")
    for key in keys:
        frames=[]
        for name in MODELS:
            path=RAW/name/f"{key}.csv"
            if path.is_file() and path.stat().st_size>1:
                frames.append(pd.read_csv(path).assign(model=name))
        result=pd.concat(frames,ignore_index=True)
        result.to_csv(REPORT/f"{key}.csv",index=False)
        reports[key]=result
    for name in ("S1","S2","S3"):
        intervals=paired_intervals(paths(name)[1],paths("F5")[1],include_pooled=True)
        reports[f"{name}_vs_F5"]=pd.DataFrame(intervals)
        reports[f"{name}_vs_F5"].to_csv(REPORT/f"{name}_vs_F5.csv",index=False)
    return reports,mapping


def variance():
    tag,_,_,_,test,_=screen_data()
    ep=tag[test,0]
    scene=tag[test,2]
    rows=[]
    for model in MODELS[1:]:
        with np.load(RAW/model/"latent.npz") as f:
            for phase,key in [("encoded","truth"),("predicted","A0")]:
                z=f[key]
                for i,s in enumerate(SCENES):
                    loc=scene==i
                    _,inv=np.unique(ep[loc],return_inverse=True)
                    n=np.bincount(inv)*5
                    for part,dims in COMPONENTS.items():
                        values=z[loc,:,dims].astype(float)
                        means=np.stack([np.bincount(inv,weights=q.sum(1))/n
                                        for q in values.transpose(2,0,1)],axis=1)
                        groupmean=np.average(means,weights=n,axis=0)
                        rows.append(dict(model=model,component=part,scene=s,phase=phase,
                            between_episode_variance=np.average(((means-groupmean)**2).mean(1),weights=n),
                            within_episode_variance=((values-means[inv,None])**2).mean(),
                            within_window_temporal_variance=values.var(1).mean()))
    pd.DataFrame(rows).to_csv(REPORT/"temporal_episode_variance.csv",index=False)


def plots(data):
    r=data["interventions"].query("model=='S3' and paths=='all'")
    for title,names in [("oracle",["A0","A1","A2","A3","A4"]),("teacher_forcing",["A0","B1","B2_p","B2_v","B2_e","B2_r","B2_pv"])]:
        fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
        for i,scene in enumerate(SCENES):
            for j,(metric,label) in enumerate((("position_position_only_ridge_rmse","Position-only position RMSE (px)"),
                                         ("velocity_mlp_rmse","Full-latent velocity RMSE (px/step)"))):
                ax=axes[i,j]
                for n in names:
                    q=r[(r.scene==scene)&(r.intervention==n)].sort_values("horizon")
                    ax.plot(q.horizon,q[metric],marker="o",label=LABELS.get(n,"Oracle incoming v"))
                ax.set_title(scene.replace("_"," "))
                ax.set_ylabel(label)
                ax.set_xticks(HORIZONS)
                ax.set_xlabel("Forecast horizon")
                ax.grid(alpha=.15)
        axes[0,0].legend(fontsize=8)
        fig.savefig(REPORT/f"{title}.png",dpi=145)
        plt.close(fig)
    scales=data["component_scales"].query("scene=='pooled'")
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True,layout="constrained")
    for model,ax in zip(MODELS[1:],axes):
        q=scales[scales.model==model].pivot(index="horizon",columns="component",values="mse_share")
        ax.stackplot(q.index,*[q[c] for c in COMPONENTS],labels=list(COMPONENTS))
        ax.set_title(model)
        ax.set_xticks(HORIZONS)
        ax.set_xlabel("Forecast horizon")
    axes[0].set_ylabel("Share of the exact flat latent MSE")
    axes[-1].legend(loc="center right")
    fig.savefig(REPORT/"loss_allocation.png",dpi=145)
    plt.close(fig)


def original_position_probe():
    tags,state,_,_,test,dev=screen_data()
    y=state[dev,0][:,[0,3]].reshape(len(dev),4)
    error=np.zeros((2,len(test),5))
    rows=[]
    with np.load(RAW/"S3/latent.npz") as f:
        for i,scene in enumerate(SCENES):
            train=(tags[dev,2]==i)&(tags[dev,3]==0)
            val=(tags[dev,2]==i)&(tags[dev,3]==1)
            keep=tags[test,2]==i
            alpha,predict=readout(f["x_dev"][:,:16],y,train,val)
            for j,key in enumerate(("truth","A0")):
                z=f[key][keep,:,:16]
                pos=predict(z.reshape(-1,16))[:,:2].reshape(-1,5,2)
                error[j,keep]=((pos-state[test[keep],1:,0])**2).sum(-1)
            for j,horizon in enumerate(HORIZONS):
                rows.append(dict(scene=scene,horizon=horizon,ridge_alpha=alpha,
                    encoded_rmse=np.sqrt(error[0,keep,j].mean()),predicted_rmse=np.sqrt(error[1,keep,j].mean())))
    pd.DataFrame(rows).to_csv(REPORT/"same_position_probe.csv",index=False)
    return np.sqrt(error[0,:,-1].mean())


def render():
    REPORT.mkdir(parents=True,exist_ok=True)
    d,mapping=collect()
    variance()
    plots(d)
    encoded_position=original_position_probe()
    a=d["interventions"].query("model=='S3' and paths=='all'")
    c=d["paired_intervals"].query("model=='S3' and probe=='position_ridge' and metric=='position'")
    pmetric="position_position_only_ridge_rmse"
    head=[]
    for scene in SCENES:
        for mode in LABELS:
            r=a[(a.scene==scene)&(a.intervention==mode)].sort_values("horizon")
            j=c[(c.scene==scene)&(c.intervention==mode)&(c.horizon==25)]
            ci="—" if j.empty else f"[{j.iloc[0].ci_low:+.2f}, {j.iloc[0].ci_high:+.2f}]"
            head.append((scene,mode,*r[pmetric].to_numpy(),ci))
    whole=d["interventions"].query("paths=='all' and intervention in ['A0','B1'] and scene!='pooled'")
    tab=whole[whole.horizon.isin([5,25])]
    control_rows=[tuple(row) for row in tab[["model","scene","intervention","horizon","top1","position_mlp_rmse",
                   "velocity_mlp_rmse","displacement_mlp_rmse"]].itertuples(index=False,name=None)]
    q=d["component_scales"].query("model=='S3' and scene=='pooled'")
    scales=q.groupby("component",sort=False).mean(numeric_only=True)
    cc=d["contrastive_geometry"].query("model=='S3' and scene=='pooled'").groupby("component").mean(numeric_only=True)
    gr=d["gradient_norms"].query("model=='S3'").groupby(["group","term"]).grad_rms.mean().unstack()
    selected=["position_heatmap_projection","motion_encoder","environment_encoder","residual_encoder","trunk",
              "position_head","motion_head","residual_head","action_encoder","state_film"]
    gt=["mse_p","mse_v","mse_r","infonce","branch_balance","total"]
    s=d["position_sensitivity"].query("model=='S3' and scene=='pooled'").mean(numeric_only=True)
    all25=a.query("horizon==25 and scene=='pooled'").set_index("intervention")
    compare=lambda name: all25.loc[name,pmetric]
    component_rows=[(k,scales.loc[k,"mse_share"],scales.loc[k,"predicted_norm_share"],scales.loc[k,"mse_per_feature"],
                     scales.loc[k,"other_episode_target_normalized_mse"],cc.loc[k,"hard_margin"]) for k in COMPONENTS]
    ps=d["component_probes"].query("model=='S3' and scene=='pooled'").groupby("readout").top1.mean()
    recommendation=[
        ("1","Isolate position updates from the global latent objective. Compare the current head with a direct position-transition head trained on encoded p targets.",
         "An accurate position code can still have a poorly learned transition.",
         f"S3 position-only +25 RMSE is {compare('A0'):.2f} px. Residual MSE sends {gr.loc['position_head','mse_r']/gr.loc['position_head','mse_p']:.1f}× the position-MSE gradient RMS into the position head through the recurrent graph."),
        ("2","Compare standard autoregression with scheduled mixtures of encoded and predicted current states, retaining the full rollout loss.",
         "Reduce drift from errors in the state supplied to later transitions.",
         f"Whole-state teacher forcing changes +25 position-only RMSE from {compare('A0'):.2f} to {compare('B1'):.2f} px."),
        ("3","Use dimension- and scale-balanced prediction terms with a dedicated position loss. Evaluate p and v with physical probes alongside retrieval.",
         "Increase forecasting pressure on small physical subspaces.",
         f"The residual contributes {100*scales.loc['r','mse_share']:.1f}% of flat MSE and {100*scales.loc['r','predicted_norm_share']:.1f}% of the squared predicted norm."),
        ("4","Keep explicit predicted-motion conditioning as a controlled ablation. Compare it with current-motion and hidden-only conditioning.",
         "Test whether the motion pathway is useful once the position dynamics are better supervised.",
         f"Head-only oracle motion moves +25 RMSE from {compare('A0'):.2f} to {compare('A1'):.2f} px. Current-motion substitution gives {compare('A4'):.2f} px.")]
    md=f"""# Why S3 encodes position better than it forecasts it

## Findings

The position code is highly decodable in actual future observations. At +25, the **same position-only ridge** reads encoded targets at **{encoded_position:.2f} px** pooled RMSE and model predictions at **{compare('A0'):.2f} px**. It uses only development episodes for fitting and validation. The earlier ~0.33 px versus 7.74 px figures average the two environment RMSEs. See the [identical-probe replay](same_position_probe.csv).

Replacing future motion at the position head alone changes +25 pooled position RMSE from **{compare('A0'):.2f}** to **{compare('A1'):.2f} px**. Allowing the corrected motion and its positional consequences to propagate gives **{compare('A2'):.2f} px**. Correcting only incoming motion gives **{compare('A3'):.2f} px**. Feeding current motion to the position head gives **{compare('A4'):.2f} px**. The environment-specific intervals below show which changes are distinguishable on these episodes. The edits change the head's input distribution and do not prove how a retrained position head would behave.

The explicit motion input has a nonzero local Jacobian. Mean raw Jacobian norms are **{s.motion_jacobian_norm:.3f}** for its 16 inputs and **{s.hidden_jacobian_norm:.3f}** for the 512 trunk features. The corresponding response norms for independent one-SD perturbations by feature are **{s.motion_scaled_norm:.3f}** and **{s.hidden_scaled_norm:.3f}**. These are aggregate local sensitivities and depend on feature correlations and the choice of perturbation scale.

Teacher forcing gives **{compare('B1'):.2f} px** at +25, compared with **{compare('A0'):.2f} px** autoregressively. The first transition is the same in both runs. Its error is the short-horizon modeling floor for this experiment. The later difference estimates the benefit of restoring the encoded state at each boundary. It does not decompose RMSE additively or describe achievable deployment performance.

**Green maze:** Incoming motion repair lowers +25 position RMSE from 8.74 to 6.02 px. Repairing the future motion in the head and stored state lowers it to 5.11 px. The head-only edit gives a smaller gain, 8.74 to 8.34 px, consistent with a larger effect through repeated transitions than through the explicit head input alone. Repairing incoming position also gives 5.11 px. Repairing p and v together gives 4.64 px, close to whole-state teacher forcing at 4.68 px.

**Red wall:** Incoming motion repair changes +25 RMSE from 6.74 to 6.69 px, with an interval crossing zero. Repairing incoming position lowers it to 3.03 px, close to whole-state teacher forcing at 2.81 px. The residual and environment input repairs give little improvement with this readout in either environment. Current-motion substitution worsens predictions, especially in green. The head uses the input, but it is neither the only route for motion effects nor the dominant source of red-wall drift.

The position block has low absolute MSE but its scaled error is more consequential than that number suggests. For S3 the position-update cosine is about 0.63, compared with about 0.86 for both motion and residual updates. The mean position update norm is about 1.11× the target norm. Direction error and rollout drift are better supported explanations than simply too-small updates. Interpreting the learned motion vector as physical velocity would be unwarranted.

## Oracle and teacher-forced results

S3 position-only ridge RMSE in pixels. The last column is the paired 95% interval for the change from A0 at +25. Negative deltas favor the intervention. All five horizons are in environment steps.

{table(["Environment","Intervention","+5","+10","+15","+20","+25","Δ +25 interval"],head)}

A1 and A4 are local edits at every horizon on the *ordinary* history. They hold h, p, the emitted motion, environment and residual fixed. A2 propagates edited p and v. A3 and B2-v are exactly the same incoming-motion intervention. B1 replaces all four incoming blocks, whereas the other B2 modes replace only the named inputs. A2’s stored-motion error partly measures an encoded target readout rather than a motion forecast.

![Oracle comparisons](oracle.png)

![Teacher-forced comparisons](teacher_forcing.png)

### Full-latent control readout

{table(["Model","Environment","Mode","Horizon","Top-1","Position","Velocity","Displacement"],control_rows)}

The [intervention table](interventions.csv) also includes ridge and MLP errors for all horizons and valid wall strata. Wall-clear uses the archived path mask. The last-block near-wall proxy uses observed centroids and geometry from the existing clearance pipeline. It does not identify individual physical collisions. Rows with fewer than 20 windows or 10 episodes are suppressed. [Paired intervals](paired_intervals.csv) resample whole episodes on all paths and hold candidate pools fixed. Horizon 0 denotes the mean of the five horizon-specific RMSE differences. These intervals are exploratory across multiple interventions.

The early green oracle effect is also present on the available wall-clear paths: at +5, A1 changes 4.73 to 3.80 px on 29 windows, versus 4.94 to 4.05 px on 339 last-block near-wall windows. This comparison is descriptive. The small wall-clear sample limits claims about how contact changes the effect, and the two path definitions are different.

## Representation and objective

{table(["Block","Flat MSE share","Predicted norm share","MSE per feature","Other-episode NMSE","Hard-negative cosine margin"],component_rows)}

The residual has the largest pooled per-feature, normalized, and aggregate MSE. Among the dynamic blocks, motion has the largest per-feature error in green, while the residual leads there by other-episode NMSE. These latent measures differ from the position probe's physical error. The normalization uses target pairs offset by four windows (one episode); within-scene rows pair within each scene, and pooled rows include both environments. Near-constant environment blocks can make within-scene normalized errors unstable. Raw errors and variance are included for interpretation.

S3 retrieval using only the residual is **{ps.loc['r']:.2%}**, versus **{ps.loc['full']:.2%}** for all features and **{ps.loc['without_r']:.2%}** with the residual removed. These are readout edits on fixed predictions. They differ from B2-r, which changes the actual predictor input. Position, velocity, recent five-step displacement and environment identity probes are applied identically to each actual and predicted latent. Trajectory displacement uses the difference between decoded future and current position. Folder outputs retain per-environment, per-horizon raw errors, cosine and update magnitude, covariance rank, variance and classification accuracy.

![MSE share](loss_allocation.png)

The contrastive table decomposes the **cosine logits** using the original full-vector norms. Positive, average other-episode negative and strongest other-episode negative are reported separately. The pieces sum to the original cosine score. InfoNCE itself is a coupled log-softmax with temperature 0.1 and has no additive component decomposition. The archived screening negatives characterize geometry; the gradient diagnostics use the actual batch-128 training objective.

### Weighted loss gradients on S3

{table(["Parameter group",*gt],[(k,*gr.loc[k,gt]) for k in selected])}

Values are mean L2 divided by the square root of parameter count, measured on four seeded development batches. The full [gradient table](gradient_norms.csv) gives raw L2, and [gradient cosine](gradient_cosines.csv) reports within-batch agreement and conflict. Zero entries can mean the term is disconnected or inactive. The physical branches receive gradients, including through InfoNCE and other branches through the rollout. The smaller dedicated position signal is different from a vanishing total position-head gradient.

On the position head, mean gradient RMS from residual MSE is about 21× that of position MSE. Position-versus-residual MSE gradient cosine on the position head averages about +0.24 across the sampled batches. The evidence points to unequal signal magnitude and imperfect alignment, with no clear systematic opposition in that example.

The checkpoint objective uses 25× flat latent MSE and 8× InfoNCE. Reference global and centered temporal VCReg operate only on v and r. Position uses bounded-coordinate standard deviation floors of 0.10 globally and 0.025 temporally. The environment uses mean consistency and an across-window spread floor, with no temporal VCReg. The additional position/motion loss is their mean per-feature MSE. Position and environment hinges were inactive on these four S3 batches. The nearly static environment code is low rank and retains scene identity; low variation there is expected. The probe results and update metrics give no reason to increase the variance floors merely to increase feature magnitude. Some float32 ridge-only component removal fits reported ill-conditioning for small alpha candidates. Treat those ablation readouts as secondary to the canonical probe and the matched position-only intervention comparisons.

## Prioritized follow-up experiments

{table(["Priority","Modification","Hypothesis","Evidence"],recommendation)}

These are proposed training experiments. The frozen diagnostic campaign performed no world-model updates or submissions.

## Reproducibility and data

The same 167 screening episodes, 668 windows and 665 pooled retrieval candidates per query were used. The archived ordinary Top-1 and physical probe baselines were verified before interpreting edits. Frozen estimates appear only for ordinary predictions in [checkpoint mapping and replay](checkpoint_mapping.json). Training and ONNX SHA-256 digests and configurations are recorded there. All forward variants were cached once per checkpoint, and the gradient jobs checked every parameter and buffer against its pre-diagnostic value.

{chr(10).join(f'- [{k.replace("_"," ")}]({k}.csv)' for k in [*d,"temporal_episode_variance"])}

[Reproduction commands](README.md)
"""
    (REPORT/"findings.md").write_text(md)
    html=MarkdownIt("commonmark").enable("table").render(md)
    (REPORT/"findings.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>S3 dynamics diagnosis</title>
<style>body{max-width:1100px;margin:2rem auto;padding:0 1.2rem;font:16px/1.55 system-ui;color:#23362e}
img{max-width:100%} table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{padding:.35rem .55rem;border-bottom:1px solid #d5e1dd;text-align:left}
thead{background:#dbece5}a{color:#175941}h1,h2{color:#153e32}code{overflow-wrap:anywhere}</style>
"""+html+"</html>")
    print(f"Wrote {REPORT/'findings.md'}")


if __name__=="__main__":
    render()
