"""Prepare, train and evaluate the seven multi-predictor campaign runs (one seed each).

    R8  reference CNN + residual MLP with InfoNCE x8 (the matched control)
    F5  F5 rerun                    X8  X8 rerun
    M1-M4                           multi_predictor.py

All runs use the shared Stage 6 recipe (scratch training on episodes 0-2998, seed 0, batch 128, FP32 with TF32 off)
except the length: 32,768 updates on one cosine schedule, where the archived F5 and X8 used 24,576. Checkpoints at
4,096 / 8,192 / 16,384 / 24,576 / 32,768, plus a recovery checkpoint every 2,048 updates. Screening scores every
checkpoint; confirmation scores only the final checkpoints, once.

    python experiments/physics_informed/multi_predictor_campaign.py prepare        # once, before submitting
    python experiments/physics_informed/multi_predictor_campaign.py train M3       # in a GPU job; resumes
    python experiments/physics_informed/multi_predictor_campaign.py screen M3      # export, check, score
    python experiments/physics_informed/multi_predictor_campaign.py finish         # anchors, blend, confirmation
    python experiments/physics_informed/multi_predictor_campaign.py report         # rewrite summary.md only

Outputs: checkpoints and per-model scores under corpus/experiments/multi_predictor/{training,evaluation}/; the
comparison tables in experiments/physics_informed/results/multi_predictor/ (summary.md, summary_<split>.csv).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

from shared import ANCHORS, ROOT, STAGE, create_split, windows_path, write_json

RUNS = {"R8": None, "F5": "F5", "X8": "X8", "M1": "M1", "M2": "M2", "M3": "M3", "M4": "M4"}  # id: --candidate
# MP_SMOKE=1 runs the same pipeline for 64 updates into a separate folder, to test the jobs end to end.
SMOKE = os.environ.get("MP_SMOKE") == "1"
PREPARED = ROOT / "corpus/experiments/multi_predictor"
ARTIFACTS = PREPARED.with_name("multi_predictor_smoke") if SMOKE else PREPARED
EVALUATION = ARTIFACTS / "evaluation"
MILESTONES = (32, 64) if SMOKE else (4096, 8192, 16384, 24576, 32768)
REPORT = ARTIFACTS / "report" if SMOKE else ROOT / "experiments/physics_informed/results/multi_predictor"
DESCRIPTIONS = {
    "R8": "Reference CNN + residual MLP, InfoNCE ×8 (control)",
    "F5": "F5 rerun: + temporal action encoder",
    "X8": "X8 rerun: structured latent + noise recovery",
    "M1": "F5 + noise recovery",
    "M2": "F5 + noise recovery + 5 predictors",
    "M3": "F5 + 5 predictors",
    "M4": "X8 + 5 predictors",
}
STEPS = MILESTONES[-1]
SEED = 0
LOSS = "ref_nce8x"
RECOVERY_INTERVAL = 2048
LOCAL_ANCHORS = {"floor": ROOT / "experiments/ablations/results/main/anchors/floor/model.onnx",
                 "reference_anchor": ROOT / "experiments/ablations/results/main/anchors/ref_holdout/model.onnx"}
CORRUPTION_RECORD = "corpus/experiments/breakthrough_campaign/validation/X8/corruption.json"
# Recorded official results of submitted exports: id -> (score, export, SHA-256 prefix)
OFFICIAL = {"M4": ("1.163939", "step_32768/model.onnx", "c921836ef169faec")}


def folder(name):
    return ARTIFACTS / "training" / name / f"cnn-mlp-{LOSS}" / f"seed{SEED}"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare():
    """Window cache and split, X8's archived noise calibration, and the two blend anchors."""
    if not windows_path().exists():
        from data import prepare as build_windows
        build_windows(cache=STAGE, result=None)
    create_split()  # raises if it differs from configs/episode_split.json
    # X8 (and M4) read the corruption scale calibrated on T1. Restore only that record: the full provenance
    # restore would also write done.json markers that make train.py skip runs.
    records = json.loads((ROOT / "experiments/physics_informed/provenance/breakthrough_campaign.json").read_text())
    record = records[CORRUPTION_RECORD]
    content = record["content"].encode()
    assert hashlib.sha256(content).hexdigest() == record["sha256"]
    target = ROOT / CORRUPTION_RECORD
    if target.exists():
        assert target.read_bytes() == content, f"{target} differs from the archived calibration"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    # The evaluator reads its anchors at the repository root. These are this checkout's locally trained floor and
    # 6,000-update reference, not the archived campaign files (different digests), so blends compare within this
    # campaign only.
    for name, source in LOCAL_ANCHORS.items():
        if not ANCHORS[name].exists():
            shutil.copyfile(source, ANCHORS[name])
        assert sha(ANCHORS[name]) == sha(source), f"{ANCHORS[name]} is not the local anchor {source}"
    PREPARED.mkdir(parents=True, exist_ok=True)
    write_json(PREPARED / "prepared.json", {
        "split": str(STAGE / "split.json"), "windows": str(windows_path()),
        "corruption_calibration": {"path": CORRUPTION_RECORD, "sha256": record["sha256"]},
        "anchors": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha(path)} for name, path in ANCHORS.items()}})
    print(f"prepared {PREPARED}")


def train(name, workers):
    run = folder(name)
    final = run / f"step_{STEPS:05d}" / "training.ckpt"
    if final.exists():
        print(f"{name}: training already complete")
        return
    available = sorted(run.glob("step_*/training.ckpt")) + ([run / "recovery.ckpt"] if (run / "recovery.ckpt").exists() else [])
    resume = ["--resume-checkpoint", str(max(available, key=lambda p: p.stat().st_mtime))] if available else []
    candidate = ["--candidate", RUNS[name]] if RUNS[name] else []
    command = [sys.executable, "-u", str(ROOT / "experiments/ablations/train.py"), "--encoder", "cnn",
               "--predictor", "mlp", "--loss", LOSS, *candidate, "--name", name, "--steps", str(STEPS),
               "--milestones", *map(str, MILESTONES), "--seeds", "1", "--first-seed", str(SEED),
               "--workers", str(workers), "--val-frac", ".1", "--batch-size", "128", "--precision", "32-true",
               "--disable-tf32", "--recovery-interval", str(RECOVERY_INTERVAL),
               "--results-root", str(ARTIFACTS / "training"), "--skip-eval", *resume]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def check_submission(artifact):
    directory = artifact.parent
    if (directory / "submission_passed.json").exists():
        return
    log = directory / "test_submission.log"
    with log.open("w") as stream:
        code = subprocess.run([sys.executable, str(ROOT / "experiments/ablations/run_ort.py"),
                               str(ROOT / "test_submission.py"), str(artifact)],
                              cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"test_submission failed for {artifact}; see {log}")
    write_json(directory / "submission_passed.json", {"passed": True, "size_mib": artifact.stat().st_size / 2**20})


def assess(name, step, split):
    from checkpoints import export
    from evaluate_stage import assess as evaluate

    artifact = export(folder(name), step, candidate=RUNS[name])
    check_submission(artifact)
    tag = f"{name}_{step:05d}"
    target = EVALUATION / split / tag
    if not (target / "evaluation.json").exists():
        evaluate(artifact, tag, split, target)


def screen(name):
    done = [step for step in MILESTONES if (folder(name) / f"step_{step:05d}/training.ckpt").exists()]
    if not done:
        sys.exit(f"{name}: no checkpoints in {folder(name)}")
    for step in done:
        assess(name, step, "screen")
    print(f"{name}: screened {done}")


def anchors(split):
    from evaluate_stage import assess as evaluate
    for name, path in ANCHORS.items():
        if not (EVALUATION / split / name / "evaluation.json").exists():
            evaluate(path, name, split, EVALUATION / split / name)


def summarize(split):
    from evaluate_stage import add_blend

    add_blend(EVALUATION / split)
    REPORT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(EVALUATION / split / "summary.csv", REPORT / f"summary_{split}.csv")


# (metrics column, label, scene, paths, lower is better); values are means over the five horizons
COLUMNS = [
    ("blend_50_50", "Blend ↑", "pooled", "all", False),
    ("top1", "Retrieval top-1 ↑", "pooled", "all", False),
    ("top1_within", "Green same-maze top-1 ↑", "green_maze", "all", False),
    ("action_top1", "Action top-1 of 8 ↑", "pooled", "all", False),
    ("motion_r2", "Motion R² ↑", "pooled", "all", False),
    ("nmse", "Latent NMSE ↓", "pooled", "all", True),
    ("predicted_displacement_mlp_rmse", "Green disp. px ↓", "green_maze", "all", True),
    ("predicted_displacement_mlp_rmse", "Red disp. px ↓", "red_wall", "all", True),
]
PERCENT = {"top1", "top1_within", "action_top1"}


def fmt(column, value):
    import math
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{100 * value:.2f}%" if column in PERCENT else f"{value:.4f}" if column != "predicted_displacement_mlp_rmse" else f"{value:.3f}"


def markdown_table(header, rows):
    left = 2 if len(header) > 1 and header[1] == "Model" else 1
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join([":---"] * left + ["---:"] * (len(header) - left)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def final_table(table, split):
    """One row per run at its final checkpoint, plus the anchors; the best run in each column in bold."""
    def value(model, column, scene, paths):
        row = table[(table.model == model) & (table.scene == scene) & (table.paths == paths)]
        return float(row[column].iloc[0]) if len(row) else None

    models = [(name, f"{name}_{STEPS:05d}") for name in RUNS if (table.model == f"{name}_{STEPS:05d}").any()]
    best = {}
    for column, label, scene, paths, lower in COLUMNS:
        values = [v for _, m in models if (v := value(m, column, scene, paths)) is not None]
        if values:
            best[label] = min(values) if lower else max(values)
    rows = []
    for name, model in models + [("floor", "floor"), ("local reference", "reference_anchor")]:
        cells = [f"**{name}**" if name in RUNS else name, DESCRIPTIONS.get(name, "blend anchor")]
        for column, label, scene, paths, _ in COLUMNS:
            v = value(model, column, scene, paths)
            text = fmt(column, v)
            cells.append(f"**{text}**" if name in RUNS and v is not None and v == best.get(label) else text)
        rows.append(cells)
    return markdown_table(["Run", "Model"] + [label for _, label, *_ in COLUMNS], rows)


def report():
    import pandas as pd

    tables = {split: pd.read_csv(EVALUATION / split / "summary.csv") for split in ("screen", "confirm")
              if (EVALUATION / split / "summary.csv").exists()}
    if not tables:
        sys.exit("No evaluation summaries yet: run finish first")
    parts = [f"# Multi-predictor and noise-recovery campaign{' (smoke test)' if SMOKE else ''}", "",
             f"Seven runs, one seed each (seed {SEED}), {STEPS:,} updates on one cosine schedule. Generated by "
             "`multi_predictor_campaign.py report` from the evaluator's tables; regenerate after any rerun.", "",
             "**How to read this.** Blend is the local 50/50 mix of retrieval and motion R², scaled so this "
             "checkout's untrained floor is 0 and its 6,000-update reference is 1. It is a local proxy, not the "
             "official score, and these anchors differ from the archived campaign's, so blends are comparable "
             "within this table only. Retrieval has predicted official scores poorly across architectures, so "
             "weigh the displacement columns too. With one seed, treat differences smaller than the seed-to-seed "
             "spread of earlier replications (F5/G2, F2/G3) as ties.", "",
             "**Official score.** "
             + " ".join(f"{name}'s final export (`{path}`, SHA-256 prefix `{digest}`) scored **{score}** on the "
                        "official evaluation." for name, (score, path, digest) in OFFICIAL.items())
             + " It is the highest recorded official score; the archived X8 and F5 (24,576 updates) scored 1.140348 "
               "and 1.139752. No other run in this campaign has an official score.", ""]
    for split, title in (("screen", "Screening split (167 episodes): final checkpoints"),
                         ("confirm", "Confirmation split (166 episodes): final checkpoints, scored once")):
        if split in tables:
            parts += [f"## {title}", "", final_table(tables[split], split), ""]
    if "screen" in tables:
        table = tables["screen"]
        pooled = table[(table.scene == "pooled") & (table.paths == "all")].set_index("model")["blend_50_50"]
        rows = [[f"**{name}**"] + [fmt("blend_50_50", pooled.get(f"{name}_{step:05d}")) for step in MILESTONES]
                for name in RUNS if any(f"{name}_{step:05d}" in pooled.index for step in MILESTONES)]
        parts += ["## Screening blend by checkpoint", "",
                  markdown_table(["Run"] + [f"{step:,}" for step in MILESTONES], rows), ""]
        green = []
        for name in RUNS:
            path = EVALUATION / "screen" / f"{name}_{STEPS:05d}" / "metrics.csv"
            if path.exists():
                m = pd.read_csv(path)
                m = m[(m.scene == "green_maze") & (m.paths == "all")].set_index("horizon")
                green.append([f"**{name}**"] + [fmt("predicted_displacement_mlp_rmse",
                                                    float(m.predicted_displacement_mlp_rmse.get(h, float("nan"))))
                                                for h in (5, 10, 15, 20, 25)])
        if green:
            parts += ["## Green-maze displacement error by horizon (screening, final checkpoint, px)", "",
                      markdown_table(["Run", "+5", "+10", "+15", "+20", "+25"], green), ""]
    runs = []
    for name in RUNS:
        config_path = folder(name) / "config.json"
        export_path = folder(name) / f"step_{STEPS:05d}" / "export.json"
        if config_path.exists():
            config = json.loads(config_path.read_text())
            size = json.loads(export_path.read_text())["onnx_bytes"] / 2**20 if export_path.exists() else None
            params = sum(config["parameters"].values())
            runs.append([f"**{name}**", DESCRIPTIONS[name], f"{params / 1e6:.2f} M", "–" if size is None else f"{size:.2f}",
                         config.get("gpu") or "–", f"{config['train_seconds'] / 60:.0f}"])
    if runs:
        parts += ["## Runs", "", markdown_table(["Run", "Model", "Parameters", "ONNX MiB", "GPU",
                                                 "Training min (last segment)"], runs), ""]
    parts += ["## Method", "",
              "- R8, F5 and X8 rerun their archived recipes with this code at the longer schedule. M1–M4 are "
              "defined in `experiments/physics_informed/multi_predictor.py`.",
              "- Multi-predictor models average their predictors' rollouts. Prediction terms are averaged over "
              "predictors; encoder-only terms are counted once.",
              "- F5 noise recovery borrows the detached rollout error of a random same-maze sample at boundaries "
              "1–4, keeps half the pairs clean, and adds 0.5 × (25 × MSE + 8 × InfoNCE) for one predictor step "
              "from the noisy encoded state. X8 and M4 use X8's archived, T1-calibrated noise.",
              "- Displacement is the error of a ridge/MLP readout fitted on development episodes, in pixels, "
              "averaged over +5 to +25 steps unless stated.", "",
              "## Limitations", "",
              "- One seed per run.",
              *([f"- {STEPS:,} updates, longer than the archived F5 and X8 (24,576), so their official scores "
                 "do not transfer directly to these reruns."] if STEPS > 24576 else []),
              "- Local anchors and proxy metrics; no official scores.", ""]
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "summary.md").write_text("\n".join(parts))
    print(f"wrote {REPORT / 'summary.md'}")


def finish():
    missing = [name for name in RUNS if not (folder(name) / f"step_{STEPS:05d}/training.ckpt").exists()]
    if missing:
        print(f"Unfinished runs (left out of confirmation): {missing}", flush=True)
    for split in ("screen", "confirm"):
        anchors(split)
    for name in RUNS:  # scores any checkpoint a training job finished but did not screen
        if (folder(name) / f"step_{MILESTONES[0]:05d}/training.ckpt").exists():
            screen(name)
    summarize("screen")
    for name in RUNS:
        if name not in missing:
            assess(name, STEPS, "confirm")
    summarize("confirm")
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("prepare", "train", "screen", "finish", "report"))
    parser.add_argument("name", nargs="?", choices=tuple(RUNS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.mode in ("train", "screen") and not args.name:
        parser.error(f"{args.mode} needs a run id")
    if args.mode != "train":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # evaluation is CPU-only, as in the earlier campaigns
    {"prepare": prepare, "finish": finish, "report": report}.get(args.mode, lambda: None)()
    if args.mode == "train":
        train(args.name, args.workers)
    elif args.mode == "screen":
        screen(args.name)
