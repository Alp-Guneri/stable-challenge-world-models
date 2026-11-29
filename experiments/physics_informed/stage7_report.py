"""Rank Stage 7 screens and compare paired forecasts with archived controls."""
import json

import pandas as pd

from evaluate_stage import add_blend
from final_screen import METRICS, STEPS, atomic_csv, label, training_run
from paired import paired_intervals
from stage7_config import RUN, SEEDS

SCREEN = RUN / "evaluation/screen"
FINAL = RUN.parent / "campaign-stage6-final/evaluation/screen"
CONTROL = RUN.parent / "campaign-stage6/evaluation/screen"
KEYS = ["scene", "paths", "horizon"]
GROUPS = ["scene", "paths"]
PAIRS = {
    "G1": ((CONTROL, "nce8_s0"), (FINAL, "F2"), (FINAL, "F5")),
    "G2": ((CONTROL, "nce8_s1"), (FINAL, "F5")),
    "G3": ((CONTROL, "nce8_s1"), (FINAL, "F2")),
    "G4": ((CONTROL, "nce8_s1"), (SCREEN, "G2"), (SCREEN, "G3")),
    "G5": ((CONTROL, "nce8_s0"), (FINAL, "F4")),
    "G6": ((CONTROL, "nce8_s0"), (FINAL, "F4")),
    "G7": ((CONTROL, "nce8_s0"), (FINAL, "F4")),
}
NAMES = {
    "G1": "Velocity supervision + temporal action encoder",
    "G2": "Temporal action encoder (F5 replication)",
    "G3": "Velocity supervision (F2 replication)",
    "G4": "Velocity supervision + temporal action encoder",
    "G5": "State-dependent FiLM",
    "G6": "Multi-layer environment FiLM",
    "G7": "Environment-and-action-dependent FiLM",
}
DISP = "predicted_displacement_mlp_rmse"
VELOCITY = "predicted_velocity_mlp_rmse"
POSITION = "predicted_position_mlp_rmse"
FACTORIAL = (
    (0, (CONTROL, "nce8_s0"), (FINAL, "F2"), (FINAL, "F5"), (SCREEN, "G1")),
    (1, (CONTROL, "nce8_s1"), (SCREEN, "G3"), (SCREEN, "G2"), (SCREEN, "G4")),
)


def summary_lookup(folder):
    return pd.read_csv(folder / "summary.csv").set_index(["model", *GROUPS])


def factorial_comparison(summaries):
    rows = []
    for step in STEPS:
        for seed, baseline, velocity, actions, combined in FACTORIAL:
            models = (baseline, velocity, actions, combined)
            families = ("control", "velocity_only", "actions_only", "combined")
            for scene in ("pooled", "red_wall", "green_maze"):
                keys = [(label(name, step), scene, "all") for _, name in models]
                if not all(key in summaries[folder].index for (folder, _), key in zip(models, keys)):
                    continue
                scores = [summaries[folder].loc[key] for (folder, _), key in zip(models, keys)]
                for metric in METRICS:
                    base, vel, act, both = (float(row[metric]) for row in scores)
                    rows.append({"seed": seed, "step": step, "scene": scene, "metric": metric,
                                 **dict(zip(families, (base, vel, act, both))),
                                 "velocity_delta": vel - base, "action_delta": act - base,
                                 "combined_delta": both - base, "combined_minus_velocity": both - vel,
                                 "combined_minus_actions": both - act, "additive_interaction": both - vel - act + base})
    return pd.DataFrame(rows)


def comparisons():
    results, comparisons, intervals = [], [], []
    interval_store = RUN / "intervals"
    interval_store.mkdir(exist_ok=True)
    for step in STEPS:
        for candidate, seed in SEEDS.items():
            checkpoint = label(candidate, step)
            directory = SCREEN / checkpoint
            if not (directory / "evaluation.json").exists() or not (directory / "with_blend.csv").exists():
                continue
            scores = pd.read_csv(directory / "with_blend.csv")
            results.append(scores.assign(candidate=candidate, seed=seed, step=step))
            for folder, control in PAIRS[candidate]:
                tag = label(control, step)
                benchmark = folder / tag
                if not (benchmark / "with_blend.csv").exists():
                    continue
                a = scores[KEYS + list(METRICS)]
                b = pd.read_csv(benchmark / "with_blend.csv")[KEYS + list(METRICS)]
                both = a.merge(b, on=KEYS, suffixes=("", "_control"), validate="one_to_one")
                for metric in METRICS:
                    both[f"delta_{metric}"] = both[metric] - both[f"{metric}_control"]
                control_seed = SEEDS.get(control, int(control.endswith("s1")))
                info = {"candidate": candidate, "seed": seed, "step": step, "control": control,
                        "control_seed": control_seed, "seed_matched": seed == control_seed}
                comparisons.append(both.assign(**info))
                saved = interval_store / f"{checkpoint}-{control}.csv"
                if not saved.exists():
                    measures = paired_intervals(directory, benchmark, draws_count=10000,
                                                seed=61427, include_pooled=True)
                    atomic_csv(pd.DataFrame(measures).assign(**info), saved)
                intervals.append(pd.read_csv(saved))
    for frames, name in ((results, "horizons"), (comparisons, "comparison"), (intervals, "paired-intervals")):
        if frames:
            atomic_csv(pd.concat(frames, ignore_index=True), RUN / f"{name}.csv")


def rankings(summary):
    ranked = summary.reset_index()
    ready = {p.parent.name for p in SCREEN.glob("G*/evaluation.json")}
    ranked = ranked.loc[ranked.model.isin(ready) & ranked.paths.eq("all")].copy()
    checkpoint = ranked.model.str.split("_")
    ranked["candidate"] = checkpoint.str[0]
    ranked["step"] = checkpoint.str[1].astype(int)
    ranked["seed"] = ranked.candidate.map(SEEDS)
    by = ranked.groupby(["scene", "step"])
    ranked["blend_rank"] = by.blend_50_50.rank(method="min", ascending=False).astype(int)
    ranked["displacement_rank"] = by[DISP].rank(method="min").astype(int)
    ranked = ranked.sort_values(["step", "scene", "blend_rank"])
    atomic_csv(ranked, RUN / "ranked.csv")
    return ranked


def recommendations(ranked, factorial, summaries):
    step = STEPS[-1]
    scores = ranked[ranked.step.eq(step)]
    blend = scores.loc[scores.scene.eq("pooled")].set_index("candidate")["blend_50_50"]
    green = scores.loc[scores.scene.eq("green_maze")].set_index("candidate")[DISP]
    lines = ["", "## Confirmation and submission", ""]
    final = factorial[factorial.step.eq(step)]
    factors = {
        "Velocity supervision": "velocity_only", "Action encoding": "actions_only",
        "Combined model": "combined",
    }
    pooled = final[final.metric.eq("blend_50_50") & final.scene.eq("pooled")].set_index("seed")
    maze = final[final.metric.eq(DISP) & final.scene.eq("green_maze")].set_index("seed")
    if len(pooled) != 2 or len(maze) != 2:
        return lines + ["The final two-seed comparison is pending.", ""]
    qualifying = []
    for name, kind in factors.items():
        score_delta = pooled[kind] - pooled.control
        green_delta = maze[kind] - maze.control
        if (score_delta > 0).all() and (green_delta < 0).all():
            qualifying.append(name)
        lines.append(f"- {name} changed the blend by {score_delta.loc[0]:+.4f} and {score_delta.loc[1]:+.4f} "
                     f"for seeds 0 and 1. Green displacement changed by {green_delta.loc[0]:+.3f} and "
                     f"{green_delta.loc[1]:+.3f} px.")
    both_wins = (pooled.combined > pooled[["velocity_only", "actions_only"]].max(axis=1)).all() and (
        maze.combined < maze[["velocity_only", "actions_only"]].min(axis=1)).all()
    lines += ["", ("The combined model beats both individual changes on blend and green displacement in both seeds."
                   if both_wins else "Across the two seeds, the combined model fell short of an individual change "
                   "on at least one selection metric."), ""]
    control = summaries[CONTROL].loc[label("nce8_s0", step)]
    f4 = summaries[FINAL].loc[label("F4", step)]
    film = [name for name in ("G5", "G6", "G7") if name in blend.index and
            blend[name] > max(f4.loc[("pooled", "all"), "blend_50_50"],
                              control.loc[("pooled", "all"), "blend_50_50"]) and
            green[name] < min(f4.loc[("green_maze", "all"), DISP], control.loc[("green_maze", "all"), DISP])]
    if qualifying:
        lines.append(f"Advance {', '.join(qualifying)} to confirmation alongside the matched InfoNCE ×8 control. "
                     "These configurations improved both screening point estimates in both seeds.")
    else:
        lines.append("Keep the matched InfoNCE ×8 control as the primary confirmation benchmark. The two-seed "
                     "runs did not show a consistent joint gain in blend and green displacement.")
    if film:
        lines.append(f"{', '.join(film)} also cleared both FiLM screening comparisons and has one training seed.")
    else:
        lines.append("The FiLM variants yielded no joint improvement in blend and green displacement over both controls.")
    lines += ["Select the official submission after comparing the shortlisted checkpoints on the reserved episodes.", ""]
    return lines


def report(summaries, ranked, factorial):
    complete = ranked.loc[ranked.scene.eq("pooled")]
    lines = [
        "# Stage 7 world model screening",
        "",
        f"**{len(complete)} of 28 checkpoints screened.** The confirmation episodes remain reserved.",
        "",
        "All candidates use the Stage 6 reference CNN, 256-dimensional latent, InfoNCE ×8 and the same "
        "24,576-update training schedule. The screening set contains 167 episodes. "
        "Position and displacement use 2D RMSE in pixels. Velocity RMSE uses pixels per environment step.",
        "",
        "G2 and G3 reuse the F5 and F2 code paths and change the training seed to 1. G5 adds a nonlinear "
        "generator that sees the current latent and scene, G6 modulates both 512-wide hidden layers, and G7 adds "
        "a generator that sees the current raw action block and scene. All three retain F4's input modulation and "
        "reproduce F4 at initialization. G7's generator conditions on scene identity. F5 uses temporal convolutions "
        "over each action block independently of scene identity. Relative to F4, predictor parameters increase "
        "by 25,152 for G5, 4,096 for G6 and 17,280 for G7.",
        "",
        "## Ranked results",
        "",
        "| Updates | Pooled rank | Candidate | Seed | Blend ↑ | Retrieval ↑ | Motion R² ↑ | Latent NMSE ↓ | Action rank ↑ | Green displacement ↓ | Red displacement ↓ |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in complete.itertuples(index=False):
        group = summaries[SCREEN].loc[row.model]
        lines.append(f"| {row.step:,} | {row.blend_rank} | {row.candidate} | {row.seed} | {row.blend_50_50:.4f} | "
                     f"{row.top1:.2%} | {row.motion_r2:.4f} | {row.nmse:.4f} | {row.action_top1:.2%} | "
                     f"{group.loc[('green_maze', 'all'), DISP]:.3f} | {group.loc[('red_wall', 'all'), DISP]:.3f} |")
    lines += ["", "## Replication and combined objectives", ""]
    if not factorial.empty:
        final_step = factorial.step.max()
        selected = factorial[(factorial.step == final_step) &
                             ((factorial.metric.eq("blend_50_50") & factorial.scene.eq("pooled")) |
                              (factorial.metric.eq(DISP) & factorial.scene.eq("green_maze")))]
        lines += [f"Latest seed-matched four-way comparison at **{final_step:,} updates**.", "",
                  "| Seed | Metric | ×8 control | Velocity | Action encoder | Combined | Combined minus velocity | Combined minus action |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for row in selected.itertuples(index=False):
            metric = "Pooled blend" if row.metric == "blend_50_50" else "Green displacement (px)"
            lines.append(f"| {row.seed} | {metric} | {row.control:.4f} | {row.velocity_only:.4f} | "
                         f"{row.actions_only:.4f} | {row.combined:.4f} | {row.combined_minus_velocity:+.4f} | "
                         f"{row.combined_minus_actions:+.4f} |")
        lines.append("")
    lines += [
        "The factorial CSV reports the difference between the combined effect and the sum of the individual "
        "effects within each seed. Check agreement across both seeds before interpreting complementarity.",
        "",
        "## FiLM against F4",
        "",
        "| Updates | Candidate | Pooled blend Δ | Green displacement Δ (px) | Red displacement Δ (px) |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in complete.loc[complete.candidate.isin(("G5", "G6", "G7"))].itertuples(index=False):
        baseline = summaries[FINAL].loc[label("F4", row.step)]
        group = summaries[SCREEN].loc[row.model]
        green = group.loc[("green_maze", "all"), DISP] - baseline.loc[("green_maze", "all"), DISP]
        red = group.loc[("red_wall", "all"), DISP] - baseline.loc[("red_wall", "all"), DISP]
        lines.append(f"| {row.step:,} | {row.candidate} | "
                     f"{row.blend_50_50-baseline.loc[('pooled', 'all'), 'blend_50_50']:+.4f} | {green:+.3f} | {red:+.3f} |")
    lines += [
        "",
        "The physical metric intervals resample 10,000 matched screening episodes with replacement within "
        "each evaluation cohort. They quantify episode-level evaluation uncertainty for these checkpoints. "
        "The seed comparisons measure variability across the two trained seeds, with GPU model differences "
        "for some candidate-control pairs. G5–G7 each have one seed. Intervals are unadjusted.",
    ]
    interval_file = RUN / "paired-intervals.csv"
    if interval_file.exists():
        intervals = pd.read_csv(interval_file)
        final = intervals[intervals.step.eq(STEPS[-1]) & intervals.paths.eq("all") & intervals.horizon.eq(0) &
                          intervals.scene.eq("green_maze") & intervals.metric.eq(DISP)].sort_values(["candidate", "control"])
        if not final.empty:
            lines += ["", "### Final green displacement differences", "",
                      "| Candidate | Comparison | Δ RMSE (px) | Paired 95% interval (px) |",
                      "|---|---|---:|---:|"]
            for row in final.itertuples(index=False):
                lines.append(f"| {row.candidate} | {row.control} | {row.delta:+.3f} | "
                             f"{row.ci_low:+.3f} to {row.ci_high:+.3f} |")
    if len(complete) == len(SEEDS) * len(STEPS):
        lines += recommendations(ranked, factorial, summaries)
    lines += [
        "",
        "## Checkpoints and compute",
        "",
        "| Candidate | Configuration | GPU | Updates/s | Mean GPU utilization | Peak VRAM | Train minutes | Predictor parameters | ONNX |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    sample = RUN / "utilization.json"
    usage = json.loads(sample.read_text()) if sample.exists() else {}
    for name, seed in SEEDS.items():
        directory = training_run(name, RUN, seed)
        done, current = directory / "config.json", directory / "candidate-config.json"
        conf = json.loads((done if done.exists() else current).read_text()) if current.exists() else {}
        node = conf.get("host", "-").split(".")[0]
        gpu = usage.get(node, {})
        rate = gpu.get("processes", {}).get(name, {}).get("updates_per_s")
        used = gpu.get("gpu_utilization_pct", {}).get("mean")
        peak = gpu.get("gpu_vram_mib", {}).get("peak")
        mins = f"{conf['train_seconds']/60:.1f}" if "train_seconds" in conf else "—"
        config = directory / "step_24576/submission_passed.json"
        info = json.loads(config.read_text()) if config.exists() else {}
        size = f"{info['size_mib']:.2f} MiB" if info else "—"
        params = conf.get("parameters", {}).get("predictor", "—")
        lines.append(f"| {name} | {NAMES[name]} | {node} | {rate or '—'} | {f'{used:.1f}%' if used is not None else '—'} "
                     f"| {f'{peak/1024:.2f} GiB' if peak else '—'} | {mins} | {params} | {size} |")
    lines += ["", "- [Ranked metrics](ranked.csv)", "- [Environment and horizon metrics](horizons.csv)",
              "- [Matched comparison deltas](comparison.csv)", "- [Paired physical intervals](paired-intervals.csv)",
              "- [Factorial and seed comparisons](seed-comparison.csv)", "- [GPU telemetry](utilization.json)",
              "- [Checkpoint status](screen-status.json)", "- [Launch commands and allocations](launch-manifest.json)", ""]
    temporary = RUN / "results.partial"
    temporary.write_text("\n".join(lines))
    temporary.replace(RUN / "results.md")


def build():
    add_blend(SCREEN)
    summaries = {folder: summary_lookup(folder) for folder in (SCREEN, FINAL, CONTROL)}
    ranked = rankings(summaries[SCREEN])
    comparisons()
    factorial = factorial_comparison(summaries)
    if not factorial.empty:
        atomic_csv(factorial, RUN / "seed-comparison.csv")
    report(summaries, ranked, factorial)
