"""Render milestone comparisons with the frozen score calibration."""
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from breakthrough_campaign import ARTIFACTS, BASES, ROOT, RUNS, SHORT, folder, milestones
from hybrid_report import FIELDS, meta, records, uncertainty
from numerical_measurement import bootstrap
from paired import paired_intervals
from proxy_runs import REPORT as PROXY

REPORT = ROOT/"experiments/physics_informed/results/breakthrough_campaign"
OLD = ROOT/"corpus/experiments"
ARCHIVES = {"F5": OLD/"campaign-stage6-final/evaluation/screen",
            **{name: OLD/"structured_dynamics_improvement/evaluation/screen" for name in ("T1", "T4", "T5")}}
MATCH = {**BASES, "X1": "F5", "X2": "T1", "X3": "X1", "X4": "T1", "X5": "F5",
         "X6": "T1", "X7": "T1", "X8": "T1"}


def days_minutes(name, step):
    logs = records(folder(name)/"throughput.jsonl")
    segments = {}
    for rec in logs:
        if rec["step"] <= step:
            segments[rec["start_step"]] = rec["wall_seconds"]
    return sum(segments.values())/60


def aggregate():
    estimate = uncertainty()
    anchor = meta(PROXY/"frozen_selection.json")["normalizers"]
    rows, horizons, internal = [], [], []
    for split in ("screen", "confirm"):
        for name in (*RUNS, *ARCHIVES):
            for step in (milestones(name) if name in RUNS else SHORT):
                root = ARTIFACTS/"evaluation"/split if name in RUNS else ARCHIVES[name]
                path = root/f"{name}_{step:05d}"
                if (name in ARCHIVES and split != "screen") or not (path/"evaluation.json").exists():
                    continue
                table = pd.read_csv(path/"metrics.csv")
                horizons.append(table.assign(model=name, updates=step, split=split))
                pooled = table.query("scene=='pooled' and paths=='all'")
                row = pooled[FIELDS].mean().to_dict()
                row["blend_50_50"] = np.mean([(row[m]-anchor[m][0])/(anchor[m][1]-anchor[m][0])
                                             for m in ("top1", "motion_r2")])
                row.update(estimate(row["top1"], path/"details.npz") if split == "screen" else {})
                artifact = Path(meta(path/"evaluation.json")["checkpoint"])
                contract = meta(artifact.parent/"submission_passed.json")
                params = meta(artifact.parent/"export.json")
                row.update(model=name, updates=step, split=split, path=str(path), late_top1=pooled.query("horizon>=20").top1.mean(),
                           parameters=params.get("training_parameters"), onnx_mib=artifact.stat().st_size/2**20,
                           training_minutes=days_minutes(name, step) if name in RUNS else
                           meta(artifact.parent.parent/"done.json").get("train_seconds", float("nan"))/60,
                           cpu_estimated_seconds=contract.get("cpu_estimated_seconds"),
                           novel_family=name in ("X1", "X2", "X3"))
                for env in ("red_wall", "green_maze"):
                    sub = table.query("scene==@env and paths=='all'")
                    row[f"{env}_top1"] = sub.top1.mean()
                    row[f"{env}_displacement_rmse"] = sub.predicted_displacement_mlp_rmse.mean()
                for file in ("structured_transitions", "components", "component_probes", "spatial_state"):
                    if (path/f"{file}.csv").exists():
                        internal.append((file, pd.read_csv(path/f"{file}.csv").assign(model=name, updates=step)))
                rows.append(row)
    return pd.DataFrame(rows), pd.concat(horizons, ignore_index=True), internal


def intervals(final):
    rows = []
    for model in RUNS:
        if model not in final.index:
            continue
        path = Path(final.loc[model, "path"])
        for baseline in ("F5", "T1", "T4"):
            old = ARCHIVES[baseline]/f"{baseline}_24576"
            for record in paired_intervals(path, old, include_pooled=True):
                rows.append(dict(model=model, control=baseline, **record))
            with np.load(path/"details.npz") as a, np.load(old/"details.npz") as b:
                np.testing.assert_array_equal(a["episode"], b["episode"])
                if "retrieval_hits" in b:
                    hits = b["retrieval_hits"]
                else:
                    from transition_report import archived_f5_hits
                    episodes, scenes, hits = archived_f5_hits()
                    np.testing.assert_array_equal(a["episode"], episodes)
                    np.testing.assert_array_equal(a["scene"], scenes)
                diff = a["retrieval_hits"].astype(float)-hits.astype(float)
                draw = bootstrap(a["episode"], a["scene"], {"top1": diff})["top1"]
                low, high = np.quantile(draw, [.025, .975])
                rows.append(dict(model=model, control=baseline, scene="pooled", paths="all", horizon=0,
                                 metric="retrieval_top1", delta=diff.mean(), ci_low=low, ci_high=high))
    return pd.DataFrame(rows)


def plots(data):
    colors = plt.color_sequences["tab10"]
    for names, filename, title in ((tuple(BASES), "extended_curves.png", "Extended training and archived short runs"),
                                   (RUNS[4:], "exploratory_curves.png", "Exploratory models and matched controls")):
        fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
        for index, name in enumerate(names):
            color = colors[index]
            for model, style in ((name, "-"), (MATCH[name], "--")):
                rows = data[(data.model == model)&(data.split == "screen")].sort_values("updates")
                if len(rows):
                    ax.plot(rows.updates, 100*rows.top1, marker="o", color=color, ls=style,
                            label=model if style == "-" else f"{model} ({name} control)")
        ax.set(xlabel="Optimizer updates", ylabel="Pooled top-1 retrieval (%)", title=title)
        ax.axhline(90, lw=1, color="#666666", ls=":")
        ax.legend(ncol=3, fontsize=8, loc="lower right")
        ax.grid(alpha=.2)
        fig.savefig(REPORT/filename, dpi=150)
        plt.close(fig)


def markdown_table(frame):
    columns = [str(c) for c in frame.columns]
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    rows.extend("| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def render():
    REPORT.mkdir(parents=True, exist_ok=True)
    data, horizons, internal = aggregate()
    data.to_csv(REPORT/"milestones.csv", index=False)
    horizons.to_csv(REPORT/"horizons.csv", index=False)
    for file in {name for name, _ in internal}:
        pd.concat([df for name, df in internal if name == file]).to_csv(REPORT/f"{file}.csv", index=False)
    plots(data)
    finalists = data.set_index(["model", "updates"]).query("split=='screen'")
    finals = [finalists.loc[(n, milestones(n)[-1])].to_dict() | {"model": n} for n in RUNS
              if (n, milestones(n)[-1]) in finalists.index]
    if finals:
        intervals(pd.DataFrame(finals).set_index("model")).to_csv(REPORT/"paired_intervals.csv", index=False)
    latest = data.query("split=='screen' and model in @RUNS").sort_values("updates").groupby("model").tail(1)
    cols = ["model", "updates", "retrieval_pct", "estimated_official", "late_pct", "action_rank_pct",
            "encoded_position_mlp_rmse", "green_maze_displacement_rmse", "red_wall_displacement_rmse",
            "parameters", "onnx_mib", "training_minutes"]
    headings = ["Model", "Updates", "Retrieval (%)", "Estimated official", "Late retrieval (%)", "Action rank (%)",
                "Encoded position RMSE", "Green displacement RMSE", "Red displacement RMSE",
                "Parameters", "ONNX MiB", "Training (min)"]
    latest = latest.assign(retrieval_pct=latest.top1*100, late_pct=latest.late_top1*100, action_rank_pct=latest.action_top1*100)
    table = latest[cols].round(3).fillna("—")
    table.columns = headings
    status = f"{len(finals)} of 12 final screening checkpoints scored. The table shows the newest scored checkpoint for each run."
    calibration = ("Official estimates use the frozen seven-model calibration. The milestone CSV contains its 80% and 95% "
                   "prediction intervals and flags extrapolation. Spatial dynamics introduce additional transfer uncertainty. "
                   "The best observed official score remains F5 at 1.139752.")
    intro = f"# Breakthrough campaign findings\n\n{status}\n\n{calibration}"
    figures = {"extended_curves.png": "Extended training", "exploratory_curves.png": "Exploratory dynamics"}
    md = intro + "\n\n" + markdown_table(table)
    md += "\n\n" + "\n\n".join(f"![{title}]({name})" for name, title in figures.items())
    md += "\n\n[All milestones](milestones.csv) · [By environment and horizon](horizons.csv) · [Reproduction](README.md)\n"
    (REPORT/"findings.md").write_text(md)
    content = (f"<h1>Breakthrough campaign findings</h1><p>{html.escape(status)}</p><p>{html.escape(calibration)}</p>"
               + table.to_html(index=False, border=0)
               + "".join(f'<figure><img src="{name}" alt="{title}"><figcaption>{title}</figcaption></figure>'
                         for name, title in figures.items())
               + '<p><a href="milestones.csv">All milestones</a> · <a href="horizons.csv">By environment and horizon</a></p>')
    (REPORT/"findings.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Breakthrough campaign findings</title>"
        "<style>body{font:16px system-ui;margin:40px auto;max-width:1190px;padding:12px;color:#192535}"
        "table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}"
        "th,td{padding:8px 10px;border-bottom:1px solid #ccd9e2;text-align:right}"
        "th{background:#eef4f7}figure{margin:28px 0}img{max-width:100%}p{max-width:78ch}</style>"+content)


if __name__ == "__main__":
    render()
