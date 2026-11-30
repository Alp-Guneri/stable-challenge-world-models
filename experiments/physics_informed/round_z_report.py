"""Publish Round Z curves, paired metrics and checkpoint retention records."""
import html
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from breakthrough_campaign import ROOT, ROUND_Z, Z_RUNS, archive, folder, milestones
from breakthrough_report import days_minutes, markdown_table
from proxy_runs import REPORT as PROXY
from hybrid_report import FIELDS, meta, uncertainty
from round_y_report import directory, comparison

OUT = ROOT/"experiments/physics_informed/results/round_z"
CONTROLS = ("Y7","X3","X4","Y8","F5")
LOGS = ROUND_Z/"logs"


def collect():
    scores, horizons, diagnostics, paired = [], [], [], []
    estimate = uncertainty()
    anchors = meta(PROXY/"frozen_selection.json")["normalizers"]
    for model in (*Z_RUNS,*CONTROLS):
        for split in ("screen","confirm"):
            for step in milestones(model):
                path = directory(model,step,split)
                if not (path/"evaluation.json").exists():
                    continue
                if model in Z_RUNS and not (path/"assessment_complete.json").exists():
                    continue
                payload = meta(path/"evaluation.json")
                table = pd.read_csv(path/"metrics.csv")
                horizons.append(table.assign(model=model,split=split,updates=step))
                all_rows = table.query("scene == 'pooled' and paths == 'all'")
                row = all_rows[FIELDS].mean().to_dict()
                row["blend_50_50"] = np.mean([(row[k]-anchors[k][0])/(anchors[k][1]-anchors[k][0])
                                              for k in ("top1","motion_r2")])
                row["late_top1"] = all_rows.query("horizon >= 20").top1.mean()
                if split == "screen":
                    row.update(estimate(row["top1"], path/"details.npz"))
                for env in ("red_wall","green_maze"):
                    sub = table.query("scene == @env and paths == 'all'")
                    for probe in ("mlp","ridge"):
                        row[f"{env}_{probe}_disp"] = sub[f"predicted_displacement_{probe}_rmse"].mean()
                artifact = folder(model)/f"step_{step:05d}" if model in Z_RUNS else None
                onnx = Path(payload["checkpoint"])
                contract = meta(onnx.parent/"submission_passed.json")
                row.update(model=model,split=split,updates=step,
                           onnx_mib=onnx.stat().st_size/2**20,
                           train_minutes=days_minutes(model, step) if model in Z_RUNS else None,
                           training_parameters=meta(onnx.parent/"export.json").get("training_parameters"),
                           inference_parameters=inference_parameters(onnx),
                           cpu_seconds=contract.get("cpu_estimated_seconds"),
                           extractions_seconds=payload.get("extraction_seconds"),
                           transfer_uncertainty=True)
                if artifact is not None:
                    with (folder(model)/"throughput.jsonl").open() as f:
                        records = [json.loads(line) for line in f]
                    selected = [x for x in records if x["step"] <= step]
                    row["peak_allocated_vram_mib"] = max(x["peak_allocated_mib"] for x in selected)
                    row["average_updates_per_second"] = step/(60*row["train_minutes"])
                scores.append(row)
                for prefix in ("architecture_diagnostics","architecture_retrieval","architecture_branch_probes",
                               "architecture_action_sensitivity","motion_heads","motion_representation_probes"):
                    if (path/f"{prefix}.csv").exists():
                        diagnostics.append((prefix,pd.read_csv(path/f"{prefix}.csv").assign(model=model,split=split,updates=step)))
                for file in ("motion_targets_predictions.png","architecture_offsets.png"):
                    if model in Z_RUNS and (path/file).exists():
                        shutil.copyfile(path/file,OUT/f"{model}_{split}_{file}")
                if model in Z_RUNS and step == 24576:
                    for control in CONTROLS:
                        other = directory(control,step,split)
                        if (other/"details.npz").exists():
                            paired.extend(dict(model=model,control=control,split=split,**x) for x in comparison(path,other))
    return pd.DataFrame(scores),pd.concat(horizons,ignore_index=True),diagnostics,pd.DataFrame(paired)


def inference_parameters(path):
    import onnx
    graph = onnx.load(path).graph
    return sum(int(np.prod(param.dims)) for param in graph.initializer if param.data_type == onnx.TensorProto.FLOAT)


def plots(data,horizons):
    screen = data.query("split == 'screen'")
    fig, ax = plt.subplots(figsize=(8.5,4.5),layout="constrained")
    for model in (*Z_RUNS,"Y7","X3"):
        rows = screen[screen.model==model].sort_values("updates")
        if len(rows):
            ax.plot(rows.updates,100*rows.top1,"o--" if model in CONTROLS else "o-",label=model)
    ax.set(xlabel="Optimizer updates",ylabel="Screening Top-1 retrieval (%)")
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(OUT/"learning_curves.png",dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    final = horizons.query("updates==24576 and split=='screen' and paths=='all'")
    for col,scene in enumerate(("green_maze","red_wall")):
        for model, rows in final[final.scene==scene].groupby("model"):
            if model not in (*Z_RUNS,"Y7"):
                continue
            ax[0,col].plot(rows.horizon,100*rows.top1,"o-",label=model)
            ax[1,col].plot(rows.horizon,rows.predicted_displacement_mlp_rmse,"o-",label=model)
        ax[0,col].set(title=scene.replace("_"," "),ylabel="Retrieval Top-1 (%)")
        ax[1,col].set(xlabel="Forecast horizon",ylabel="Displacement MLP RMSE (px)")
        ax[0,col].legend()
    fig.savefig(OUT/"horizons.png",dpi=150)
    plt.close(fig)


def suspension_report():
    p = LOGS/"suspensions.json"
    if not p.exists():
        return
    records = json.loads(p.read_text())
    out = []
    for name,item in records.items():
        step = item["update"]
        path = archive(name)/"evaluation/screen"/f"{name}_{step:05d}"/"metrics.csv"
        score = pd.read_csv(path).query("scene=='pooled' and paths=='all'").top1.mean()*100 if path.exists() else np.nan
        out.append({"Model":name,"Status":item["status"],"Update":step,
                    "Screening %":f"{score:.2f}" if np.isfinite(score) else "Pending",
                    "Scheduler LR":f"{item['scheduler'][0]['lr']:.8g}",
                    "GPU":item["gpu"],"Slurm step":item["job_step"],
                    "RNG":", ".join(item["rng"]) or "Absent in archived trainer"})
    shutil.copyfile(p,OUT/"suspensions.json")
    detail = ["# Extended training suspension\n",markdown_table(pd.DataFrame(out)),
              "\nThe legacy trainers had no on-demand save hook. Each unfinished process was frozen at the next atomic "
              "recovery publication and its training step was released after checkpoint verification. The manifest records "
              "the exact committed optimizer update, scheduler, SHA-256 and resume command. The sampler regenerates "
              "the stream from its seed and skips recorded consumed windows. The DataLoader prefetch queue is unavailable. "
              "L1–L4 were launched before global RNG capture was added, so exact stochastic replay cannot be guaranteed."]
    for name,item in records.items():
        detail.append(f"\n## {name}\n\nCheckpoint `{item['checkpoint']}`.")
        if item["resume"]:
            detail.append(f"\nFrom the repository root inside a suitable GPU allocation:\n\n```bash\n{item['resume']}\n```")
    (OUT/"suspension_report.md").write_text("\n".join(detail)+"\n")



def architecture_table(data, diagnostics):
    rows = []
    for name, mechanism in zip(Z_RUNS, ("Causal correction","Copied static map","Backward spatial transport","16×16 map")):
        row = {"Variant": name, "Mechanism": mechanism, "Measured at final screening": "Pending"}
        records = [table for key,table in diagnostics if key == "architecture_diagnostics"]
        if records:
            values = pd.concat(records).query("model==@name and split=='screen' and paths=='all'")
            if not values.empty:
                if name == "Z1":
                    late = values.query("horizon>=20")
                    correction = late.correction_rms.mean()
                    mse = (late.corrected_latent_mse-late.uncorrected_latent_mse).mean()
                    row["Measured at final screening"] = f"Late correction RMS {correction:.3g}; latent MSE change {mse:+.3g}"
                elif name == "Z2":
                    static = values.static_encoded_temporal_mse.mean()
                    dynamic = values.dynamic_encoded_temporal_mse.mean()
                    row["Measured at final screening"] = f"Encoded temporal MSE {static:.3g} static, {dynamic:.3g} dynamic"
                elif name == "Z3":
                    displacement = values.mean_offset_norm_cells.mean()
                    transport = values.transport_rms.mean()
                    residual = values.residual_rms.mean()
                    row["Measured at final screening"] = f"Mean offset {displacement:.2f} cells; transport RMS {transport:.3g}, residual RMS {residual:.3g}"
                else:
                    train = data.query("model==@name and split=='screen' and updates==24576").iloc[0]
                    row["Measured at final screening"] = f"{train.peak_allocated_vram_mib:.0f} MiB peak tensor allocation; {train.average_updates_per_second:.2f} updates/s"
        rows.append(row)
    return pd.DataFrame(rows)


def final_comparisons(data, paired):
    rows = []
    for split in ("screen","confirm"):
        baseline = data.query("model=='Y7' and split==@split and updates==24576")
        if baseline.empty:
            continue
        base = baseline.iloc[0]
        for _,trial in data.query("model in @Z_RUNS and split==@split and updates==24576").iterrows():
            ci = paired[(paired.model==trial.model) & (paired.control=="Y7") & (paired.split==split) &
                        (paired.scene=="pooled") & (paired.horizon==0) & (paired.metric=="retrieval_top1")]
            interval = f"{100*ci.iloc[0].ci_low:+.2f} to {100*ci.iloc[0].ci_high:+.2f}" if len(ci) else "—"
            rows.append({"Model":trial.model,"Split":split,"Retrieval Δ (pp)":f"{100*(trial.top1-base.top1):+.2f}",
                         "95% paired interval (pp)":interval,
                         "Late retrieval Δ (pp)":f"{100*(trial.late_top1-base.late_top1):+.2f}",
                         "Green MLP displacement Δ (px)":f"{trial.green_maze_mlp_disp-base.green_maze_mlp_disp:+.2f}",
                         "Red MLP displacement Δ (px)":f"{trial.red_wall_mlp_disp-base.red_wall_mlp_disp:+.2f}"})
    return pd.DataFrame(rows)


def render():
    OUT.mkdir(parents=True,exist_ok=True)
    data,horizons,diagnostics,intervals = collect()
    data.to_csv(OUT/"milestones.csv",index=False)
    horizons.to_csv(OUT/"horizons.csv",index=False)
    intervals.to_csv(OUT/"paired_intervals.csv",index=False)
    for key in {key for key,_ in diagnostics}:
        pd.concat([rows for name,rows in diagnostics if name==key]).to_csv(OUT/f"{key}.csv",index=False)
    plots(data,horizons)
    suspension_report()
    screen = data.query("split=='screen'").sort_values("updates").groupby("model").tail(1)
    confirms = data.query("split=='confirm'")[["model","updates","top1"]].rename(columns={"top1":"confirmation"})
    latest = screen.merge(confirms,on=["model","updates"],how="left")
    latest = latest.assign(screen_pct=100*latest.top1, confirmation_pct=100*latest.confirmation)
    columns = ["model","updates","screen_pct","confirmation_pct","estimated_official","green_maze_mlp_disp",
               "red_wall_mlp_disp","predicted_velocity_mlp_rmse","onnx_mib","inference_parameters","train_minutes"]
    table = latest.sort_values("top1",ascending=False)[columns].round(4).astype(object).fillna("—")
    table.columns = ["Model","Updates","Screen %","Confirmation %","Estimated official","Green MLP displacement (px)",
                     "Red MLP displacement (px)","MLP velocity RMSE","ONNX MiB","Exported float parameters","Train min"]
    done = data.query("split=='screen' and updates==24576 and model in @Z_RUNS")
    info = (f"{len(done)}/4 Round Z final screening checkpoints evaluated. "
            "The table shows the latest scored checkpoint per model. Physical errors average horizon-specific MLP RMSEs. "
            "The milestone CSV contains the frozen seven-model calibration intervals and extrapolation flags. "
            "The new spatial variants carry additional transfer uncertainty. Confirmation episodes have been inspected previously.")
    if len(done):
        leader = done.sort_values("top1",ascending=False).iloc[0]
        info += (f" {leader.model} leads scored Round Z finals at {100*leader.top1:.2f}%. "
                 f"{sum(done.top1>=.896)} reached 89.60% and {sum(done.top1>=.90)} reached 90%.")
    architecture = architecture_table(data, diagnostics)
    comparisons = final_comparisons(data, intervals)
    comparison_md = "\n\n## Final comparisons against Y7\n\n"+markdown_table(comparisons) if len(comparisons) else ""
    comparison_html = "<h2>Final comparisons against Y7</h2>"+comparisons.to_html(index=False,border=0) if len(comparisons) else ""
    links = "[Reproduction](README.md) · [Suspensions](suspension_report.md) · [Milestones](milestones.csv) · [Paired intervals](paired_intervals.csv)"
    (OUT/"findings.md").write_text(f"# Round Z findings\n\n{info}\n\n{markdown_table(table)}\n\n"
                                f"## Architecture diagnostics\n\n{markdown_table(architecture)}{comparison_md}\n\n"
                                "![Learning curves](learning_curves.png)\n\n![Horizon comparisons](horizons.png)\n\n"+links+"\n")
    figures = ["learning_curves.png","horizons.png",*sorted(p.name for p in OUT.glob("Z*_*.png"))]
    (OUT/"findings.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Round Z findings</title>"
        "<style>body{font:16px system-ui;max-width:1240px;margin:32px auto;padding:8px}"
        "td,th{padding:8px;border-bottom:1px solid #ccd9e2}th{background:#eef4f7}img{max-width:100%}</style>"
        f"<h1>Round Z findings</h1><p>{html.escape(info)}</p>{table.to_html(index=False,border=0)}"
        f"<h2>Architecture diagnostics</h2>{architecture.to_html(index=False,border=0)}{comparison_html}"
        + "".join(f'<figure><img src="{fig}" alt="{fig}"></figure>' for fig in figures))


if __name__ == "__main__":
    render()
