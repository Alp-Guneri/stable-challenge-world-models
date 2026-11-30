"""Render matched Round Y evaluations and comparison plots."""
import html
import json
import os
import shutil
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from breakthrough_campaign import ARTIFACTS, BASES, ROOT, ROUND_Y, SHORT, Y_RUNS, archive, folder, milestones
from breakthrough_report import ARCHIVES, days_minutes, markdown_table
from hybrid_report import FIELDS, meta, uncertainty
from numerical_measurement import bootstrap
from paired import paired_intervals
from proxy_runs import REPORT as PROXY

REPORT = ROOT/"experiments/physics_informed/results/round_y"
CONTROLS = {"Y1": ("X4",), "Y2": ("X3",), "Y3": ("X4", "X8"), "Y4": ("X4",),
            "Y5": ("X4",), "Y6": ("X4",), "Y7": ("X3",), "Y8": ("X4", "X6")}


def directory(name, step, split):
    if split == "screen" and name in ARCHIVES:
        return ARCHIVES[name]/f"{name}_{step:05d}"
    return archive(name)/"evaluation"/split/f"{name}_{step:05d}"


def comparison(path, control):
    rows = paired_intervals(path, control, include_pooled=True)
    with np.load(path/"details.npz") as a, np.load(control/"details.npz") as b:
        np.testing.assert_array_equal(a["episode"], b["episode"])
        np.testing.assert_array_equal(a["scene"], b["scene"])
        if "retrieval_hits" not in a or "retrieval_hits" not in b:
            return rows
        delta = a["retrieval_hits"].astype(float)-b["retrieval_hits"]
        for k in (None, 0, 1, 2, 3, 4):
            score = delta.mean(1) if k is None else delta[:,k]
            sampled = bootstrap(a["episode"], a["scene"], {"top1": score[:,None]})["top1"]
            low, high = np.quantile(sampled, [.025, .975])
            rows.append(dict(scene="pooled", paths="all", horizon=0 if k is None else (k+1)*5,
                             metric="retrieval_top1", delta=score.mean(), ci_low=low, ci_high=high))
    return rows


def plot_curves(data):
    screen = data.query("split == 'screen'")
    groups = {"extended_curves": (*BASES, "Y1", "X4"),
              "y1_x4": ("Y1", "X4"), "y2_x3": ("Y2","X3"), "y3_controls": ("Y3","X4","X8"),
              "hard_negative_ablation": ("X4","Y4","Y5","Y6"), "y7_x3": ("Y7","X3"),
              "y8_controls": ("Y8","X4","X6")}
    for name, models in groups.items():
        fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
        for model in models:
            points = screen[screen.model == model].sort_values("updates")
            if len(points):
                ax.plot(points.updates, 100*points.top1, "o-", label=model)
        ax.axhline(90, linestyle=":", color="#555555")
        ax.set(xlabel="Optimizer updates", ylabel="Screening retrieval Top-1 (%)")
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        ax.grid(alpha=.2)
        fig.savefig(REPORT/f"{name}.png", dpi=140)
        plt.close(fig)
    return groups



def plot_optimization(data):
    tracked = (*BASES, "Y1", "X4")
    fig, axes = plt.subplots(1, 2, figsize=(11,4), layout="constrained")
    for name in tracked:
        screen = data[(data.model == name) & (data.split == "screen")]
        if screen.empty:
            continue
        step = int(screen.updates.max())
        path = directory(name, step, "screen")
        artifact = Path(meta(path/"evaluation.json")["checkpoint"])
        metric_file = artifact.parent/"metrics.csv"
        if not metric_file.exists():
            continue
        header = pd.read_csv(metric_file, nrows=0)
        columns = [key for key in ("step", "train/loss", "hparams/lr_encoder") if key in header.columns]
        if "step" not in columns:
            continue
        rows = pd.read_csv(metric_file, usecols=columns)
        for ax, column in zip(axes, ("train/loss", "hparams/lr_encoder")):
            if column in rows.columns:
                signal = rows[["step", column]].dropna()
                if column == "train/loss":
                    signal[column] = signal[column].rolling(250, min_periods=1).median()
                signal = signal.iloc[::max(1,len(signal)//500)]
                ax.plot(signal.step, signal[column], label=name)
    axes[0].set(xlabel="Optimizer updates", ylabel="Training loss (250-update median)")
    axes[1].set(xlabel="Optimizer updates", ylabel="Encoder learning rate")
    for ax in axes:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.savefig(REPORT/"optimization_curves.png", dpi=140)
    plt.close(fig)

def plot_horizons(table):
    final = table[table.apply(lambda r: r.updates == milestones(r.model)[-1], axis=1)]
    final = final.query("paths == 'all' and split == 'screen'")
    fig, axes = plt.subplots(2, 2, figsize=(11,7), layout="constrained")
    for col, scene in enumerate(("green_maze", "red_wall")):
        for name, rows in final[final.scene == scene].groupby("model"):
            if name not in (*Y_RUNS, "X3", "X4", "F5", "T1"):
                continue
            axes[0,col].plot(rows.horizon, 100*rows.top1, "o-", label=name)
            axes[1,col].plot(rows.horizon, rows.predicted_displacement_mlp_rmse, "o-", label=name)
        axes[0,col].set(title=scene.replace("_", " "), ylabel="Retrieval Top-1 (%)")
        axes[1,col].set(xlabel="Forecast horizon", ylabel="MLP displacement RMSE (px)")
        if axes[0,col].get_legend_handles_labels()[0]:
            axes[0,col].legend(ncol=3, fontsize=7)
    fig.savefig(REPORT/"horizons.png", dpi=140)
    plt.close(fig)


def render():
    REPORT.mkdir(parents=True, exist_ok=True)
    estimate = uncertainty()
    basis = meta(PROXY/"frozen_selection.json")["normalizers"]
    scores, detailed, diagnostics, intervals, hard = [], [], [], [], []
    universe = (*Y_RUNS, *BASES, "X3","X4","X6","X8","F5","T1","T4","T5")
    run_names = (*Y_RUNS, *BASES)
    for split in ("screen", "confirm"):
        for name in universe:
            for step in milestones(name):
                path = directory(name, step, split)
                if not (path/"evaluation.json").exists():
                    continue
                eval_meta = meta(path/"evaluation.json")
                table = pd.read_csv(path/"metrics.csv")
                detailed.append(table.assign(model=name, updates=step, split=split))
                pooled = table.query("scene=='pooled' and paths=='all'")
                row = pooled[FIELDS].mean().to_dict()
                row["blend_50_50"] = np.mean([(row[m]-basis[m][0])/(basis[m][1]-basis[m][0])
                                             for m in ("top1","motion_r2")])
                row["late_top1"] = pooled.query("horizon >= 20").top1.mean()
                if split == "screen":
                    row.update(estimate(row["top1"], path/"details.npz"))
                for scene in ("green_maze", "red_wall"):
                    for probe in ("mlp", "ridge"):
                        row[f"{scene}_{probe}_displacement"] = table.query("scene==@scene and paths=='all'")[
                            f"predicted_displacement_{probe}_rmse"].mean()
                artifact = Path(eval_meta["checkpoint"])
                validation = meta(artifact.parent/"submission_passed.json")
                row.update(model=name, updates=step, split=split, onnx_mib=artifact.stat().st_size/2**20,
                           training_minutes=days_minutes(name,step) if name in run_names else None,
                           cpu_estimated_seconds=validation.get("cpu_estimated_seconds"),
                           cpu_extraction_seconds=eval_meta.get("extraction_seconds"),
                           novel_family=name in ("X3", "Y2", "Y7"),
                           parameters=meta(artifact.parent/"export.json").get("training_parameters"))
                scores.append(row)
                for stem in ("components","component_probes","structured_transitions","spatial_state",
                             "motion_heads","motion_representation_probes","hard_negative_proximity"):
                    if (path/f"{stem}.csv").exists():
                        diagnostics.append((stem, pd.read_csv(path/f"{stem}.csv").assign(model=name, updates=step, split=split)))
                if name in run_names and step == milestones(name)[-1] and (path/"details.npz").exists():
                    for control in dict.fromkeys((*CONTROLS.get(name, ("F5","T1")), "F5","T1","X3","X4")):
                        other = directory(control, 24576, split)
                        if (other/"details.npz").exists():
                            for record in comparison(path, other):
                                intervals.append(dict(model=name, split=split, control=control, **record))
                training_csv = artifact.parent/"metrics.csv"
                if split == "screen" and training_csv.exists() and name in (*Y_RUNS,"X4"):
                    cols = pd.read_csv(training_csv, nrows=0).columns
                    metrics = [c for c in cols if any(key in c for key in
                               ("negative", "margin", "positive_similarity", "hard_infonce", "motion_spatial", "motion_embedding"))]
                    if metrics:
                        values = pd.read_csv(training_csv, usecols=metrics).tail(500).mean().to_dict()
                        hard.append(dict(model=name, updates=step, **values))
    data, horizons = pd.DataFrame(scores), pd.concat(detailed, ignore_index=True)
    data.to_csv(REPORT/"milestones.csv", index=False)
    horizons.to_csv(REPORT/"horizons.csv", index=False)
    pd.DataFrame(intervals).to_csv(REPORT/"paired_intervals.csv", index=False)
    pd.DataFrame(hard).to_csv(REPORT/"auxiliary_diagnostics.csv", index=False)
    for stem in {stem for stem, _ in diagnostics}:
        pd.concat([df for key, df in diagnostics if key == stem]).to_csv(REPORT/f"{stem}.csv", index=False)
    groups = plot_curves(data)
    plot_horizons(horizons)
    plot_optimization(data)
    screen = data.query("split=='screen'")
    last = screen.sort_values("updates").groupby("model").tail(1)
    confirm = data.query("split=='confirm'")[["model","updates","top1"]].rename(columns={"top1":"confirm"})
    last = last.merge(confirm, on=["model","updates"], how="left")
    last = last.assign(screen_percent=100*last.top1, confirm_percent=100*last.confirm,
                       action_percent=100*last.action_top1)
    cols = ["model","updates","screen_percent","confirm_percent","estimated_official","green_maze_mlp_displacement",
            "red_wall_mlp_displacement","predicted_velocity_mlp_rmse","action_percent","onnx_mib","training_minutes"]
    table = last.sort_values("top1",ascending=False)[cols].round(4).astype(object).fillna("—")
    table.columns = ["Model","Updates","Screen %","Confirmation %","Estimated score","Green displacement (px)",
                     "Red displacement (px)","Velocity RMSE","Action rank %","ONNX MiB","Train min"]
    count = sum(((screen.model == n) & (screen.updates == milestones(n)[-1])).any() for n in Y_RUNS)
    context = (f"{count}/8 Round Y final screening evaluations available. The table shows each model’s latest scored milestone. "
               "Physical errors use the MLP probe and average horizon-specific RMSEs. Ridge results are in the horizon CSV. "
               "The frozen calibration uses seven official models, and its predictive intervals and extrapolation flags are in the milestone CSV. "
               "The confirmation episodes are held out from training and have been inspected in previous research.")
    final = data[data.apply(lambda row: row.updates == milestones(row.model)[-1], axis=1)]
    evidence = []
    for model, controls in CONTROLS.items():
        for control in controls:
            for split in ("screen", "confirm"):
                a = final[(final.model == model) & (final.split == split)]
                b = final[(final.model == control) & (final.split == split)]
                if len(a) and len(b):
                    a, b = a.iloc[0], b.iloc[0]
                    evidence.append({"Variant": model, "Control": control, "Split": split,
                                     "Retrieval delta (pp)": round(100*(a.top1-b.top1), 3),
                                     "Late retrieval delta (pp)": round(100*(a.late_top1-b.late_top1), 3),
                                     "Green displacement delta (px)": round(a.green_maze_mlp_displacement-b.green_maze_mlp_displacement, 3),
                                     "Red displacement delta (px)": round(a.red_wall_mlp_displacement-b.red_wall_mlp_displacement, 3)})
    evidence = pd.DataFrame(evidence)
    evidence.to_csv(REPORT/"final_comparisons.csv", index=False)
    comparison_md = "\n\n## Final comparisons\n\n" + markdown_table(evidence) if len(evidence) else ""
    comparison_html = "<h2>Final comparisons</h2>" + evidence.to_html(index=False,border=0) if len(evidence) else ""
    figures = [*groups, "horizons", "optimization_curves"]
    for split in ("screen", "confirm"):
        motion_plot = directory("Y7", 24576, split)/"motion_targets_predictions.png"
        if motion_plot.exists():
            figure = f"y7_motion_{split}"
            shutil.copyfile(motion_plot, REPORT/f"{figure}.png")
            figures.append(figure)
    audit = ROUND_Y/"motion/target_audit.png"
    if audit.exists() and (ROUND_Y/"validation/Y7/passed.json").exists():
        shutil.copyfile(audit, REPORT/"y7_training_target_audit.png")
        figures.append("y7_training_target_audit")
    telemetry = ROUND_Y/"logs/concurrency.jsonl"
    if telemetry.exists():
        observations = []
        with telemetry.open() as source:
            for line in source:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("gpu_uuid"):
                    runs = r.pop("runs")
                    for model, values in runs.items():
                        observations.append(r | values | {"model": model, "peers": "+".join(runs)})
        pd.DataFrame(observations).to_csv(REPORT/"concurrency.csv", index=False)
    final_y = final[final.model.isin(Y_RUNS) & (final.split == "screen")]
    if len(final_y):
        best = final_y.sort_values("top1", ascending=False).iloc[0]
        context += (f" The highest scored Round Y final checkpoint so far is {best.model} at {100*best.top1:.2f}%. "
                    f"{int((final_y.top1 >= .896).sum())} Round Y final checkpoints meet 89.60%, "
                    f"and {int((final_y.top1 >= .9).sum())} meet 90%.")
    summary = []
    if len(final_y) == 8 and not evidence.empty:
        ablation = final_y[final_y.model.isin(("Y4","Y5","Y6"))]
        x4 = final[(final.model == "X4") & (final.split == "screen")]
        rule = pd.concat((ablation, x4)).sort_values("top1", ascending=False).iloc[0]
        summary.append(f"{rule.model} led the tested hard-negative settings on screening at {100*rule.top1:.2f}%.")
        confirm_y = final[final.model.isin(Y_RUNS) & (final.split == "confirm")]
        if len(confirm_y):
            leader = confirm_y.sort_values("top1", ascending=False).iloc[0]
            summary.append(f"{leader.model} led the scored Round Y confirmation checkpoints at {100*leader.top1:.2f}%.")
        benefits = []
        for model, control in BASES.items():
            short = final[(final.model == control) & (final.split == "screen")]
            long = final[(final.model == model) & (final.split == "screen")]
            if len(short) and len(long):
                benefits.append((long.iloc[0].top1-short.iloc[0].top1, model, control))
        if len(benefits) == 4:
            delta, model, control = max(benefits)
            summary.append(f"{model} had the largest retrieval change among the original long runs, "
                           f"{100*delta:+.2f} percentage points against {control} at 24,576 updates.")
        summary.append("Use the two splits and the paired episode intervals together when judging which candidate warrants "
                       "further work. These comparisons share one training seed per run. The official score of F5 is 1.139752.")
    research_md = "\n\n## Research decisions\n\n" + "\n\n".join(summary) if summary else ""
    research_html = "<h2>Research decisions</h2>" + "".join(f"<p>{html.escape(v)}</p>" for v in summary) if summary else ""
    figure_md = "\n\n".join(f"![{name.replace('_',' ')}]({name}.png)" for name in figures)
    (REPORT/"findings.md").write_text(f"# Round Y findings\n\n{context}\n\n{markdown_table(table)}{comparison_md}{research_md}\n\n{figure_md}"
                                     "\n\n[Milestones](milestones.csv) · [Horizons](horizons.csv) · "
                                     "[Paired intervals](paired_intervals.csv) · [Reproduction](README.md)\n")
    (REPORT/"findings.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Round Y findings</title>"
        "<style>body{font:16px system-ui;margin:32px auto;max-width:1240px;padding:0 16px;color:#192535}"
        "table{border-collapse:collapse;width:100%}th,td{padding:8px;border-bottom:1px solid #ccd9e2}"
        "th{background:#eef4f7}img{max-width:100%}</style>"
        f"<h1>Round Y findings</h1><p>{html.escape(context)}</p>{table.to_html(index=False,border=0)}{comparison_html}{research_html}"
        + "".join(f'<figure><img src="{name}.png" alt="{name.replace("_"," ")}"></figure>' for name in figures))


if __name__ == "__main__":
    render()
