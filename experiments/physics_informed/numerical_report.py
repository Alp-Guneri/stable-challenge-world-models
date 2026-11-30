"""Plots and HTML for the numerical score calibration investigation."""
import html
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from numerical_calibration import BENCHMARK, CONFIG, OUTPUT, RECENT

COLORS = {"mean": "#176d60", "ols_top1": "#a05425", "anchor_soft_top1": "#545699",
          "bayes_top1_8": "#b66042", "nested_overall": "#526a7a"}
FOCUS = ["mean", "ols_blend", "ols_top1", "ols_nmse", "ols_action_top1",
         "ols_predicted_velocity_mlp_rmse", "prior_blend_ridge", "prior_retrieval_ridge",
         "prior_retrieval_nmse_blend_ridge", "bayes_top1_8", "bayes_top1_nmse_8_32",
         "anchor_hard_top1", "anchor_soft_top1", "anchor_hard_blend", "anchor_soft_blend",
         "ridge_expanded_top1_8", "nested_retrieval", "nested_single", "nested_pair", "nested_overall"]
SHOW = ["mean", "ols_top1", "anchor_soft_top1", "bayes_top1_8"]


def display(id_):
    return id_.replace("_24576", "").replace("nce8_s0", "×8 ref").replace("_", " ")


def table(data):
    return data.round(5).to_html(border=0, na_rep="—", classes="data")


def plots(details, estimates, windows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#20312d", "axes.edgecolor": "#78968b", "font.size": 10,
                         "savefig.dpi": 145, "figure.facecolor": "#ffffff"})
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2), layout="constrained", sharex=True, sharey=True)
    oof = details.query("cohort=='recent' and fold=='model'")
    for a, method in zip(ax.ravel(), SHOW):
        data = oof.query("estimator==@method")
        a.plot([1.06,1.155],[1.06,1.155], color="#9eaea8", linestyle="--", linewidth=1)
        a.errorbar(data.official, data.estimate,
                   yerr=[data.estimate-data.low80,data.high80-data.estimate],
                   linestyle="", fmt="o", color=COLORS[method], alpha=.75, capsize=2)
        for n, (_, r) in enumerate(data.iterrows()):
            a.annotate(display(r.id), (r.official,r.estimate), xytext=(4, (n%3-1)*9+2),
                       textcoords="offset points", fontsize=9)
        a.set_title(method.replace("_", " "))
        a.set_xlabel("Official score")
        a.set_ylabel("Held-out numerical estimate")
        a.grid(alpha=.15)
    fig.suptitle("Actual vs. predicted · seven recent models · vertical bars show approximate 80% prediction intervals")
    fig.savefig(OUTPUT / "actual_vs_predicted.png")
    plt.close(fig)

    fig, a = plt.subplots(figsize=(10,4.4), layout="constrained")
    for offset, method in zip((-.20,0,.20), ["mean","anchor_soft_top1","bayes_top1_8"]):
        data = oof.query("estimator==@method").set_index("id").loc[RECENT]
        a.bar(np.arange(len(data))+offset, data.residual, .19, color=COLORS[method], label=method.replace("_", " "))
    a.axhline(0, color="#63776f", linewidth=.7)
    a.set_xticks(np.arange(len(RECENT)), [display(i) for i in RECENT])
    a.set_ylabel("Predicted minus official score")
    a.legend(frameon=False, ncols=3, loc="upper left")
    a.set_title("Held-out residuals by model")
    a.grid(axis="y", alpha=.17)
    fig.savefig(OUTPUT / "residuals.png")
    plt.close(fig)

    fig, ax = plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for a, group in zip(ax, ["recent","recent_without_G1"]):
        s = estimates.query("cohort==@group and fold=='model'").set_index("estimator")
        for series, methods in {
            "Top-1": ["ols_top1", *[f"ridge_top1_{v}" for v in CONFIG["ridge_strengths"]]],
            "Blend": ["ols_blend", *[f"ridge_blend_{v}" for v in CONFIG["ridge_strengths"]]],
            "NMSE": ["ols_nmse", *[f"ridge_nmse_{v}" for v in CONFIG["ridge_strengths"]]],
            "Top-1 + NMSE": [None, *[f"ridge_top1_nmse_{v}" for v in CONFIG["ridge_strengths"]]],
        }.items():
            a.plot(range(len(methods)), [s.loc[k,"rmse"] if k else np.nan for k in methods], marker="o", label=series)
        a.axhline(s.loc["mean","rmse"], color="#657a70", linestyle="--", label="Mean baseline")
        a.set_xticks(range(4), [0,*CONFIG["ridge_strengths"]])
        a.set_xlabel("Ridge penalty in standardized units")
        a.set_ylabel("Leave-one-model-out RMSE")
        a.set_title(group.replace("_", " "))
        a.grid(alpha=.17)
    ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "regularization.png")
    plt.close(fig)

    fig, ax = plt.subplots(1,2,figsize=(10.5,4.25),layout="constrained")
    for id_, d in windows.query("panel=='all_holdout_8_windows'").groupby("id"):
        if id_ in RECENT:
            ax[0].plot(d.candidate_count,d.top1,marker="o", label=display(id_), alpha=.8)
    ax[0].set_xscale("log")
    ax[0].set_xticks(CONFIG["fixed_candidate_sizes"], [str(x) for x in CONFIG["fixed_candidate_sizes"]])
    ax[0].set_xlabel("Candidates per query")
    ax[0].set_ylabel("Pooled retrieval Top-1")
    ax[0].legend(frameon=False, fontsize=7.5, ncols=2)
    r = windows.query("candidate_count==665 and id in @RECENT").pivot(index="id",columns="panel",values="bootstrap_sd").loc[RECENT]
    for panel, symbol in [("campaign_screen", "o"),("all_holdout_8_windows", "s")]:
        ax[1].scatter(np.arange(len(r)),r[panel]*100,label=panel.replace("_", " "),marker=symbol)
    ax[1].set_xticks(np.arange(len(r)),[display(i) for i in RECENT],rotation=30)
    ax[1].set_ylabel("Episode bootstrap SD (percentage points)")
    ax[1].legend(frameon=False,fontsize=8)
    for a in ax:
        a.grid(alpha=.17)
    fig.savefig(OUTPUT / "measurement.png")
    plt.close(fig)


def report():
    validation = pd.read_csv(OUTPUT / "estimators.csv")
    details = pd.read_csv(OUTPUT / "out_of_sample.csv")
    candidates = pd.read_csv(OUTPUT / "checkpoint_estimates.csv").set_index("id")
    windows = pd.read_csv(OUTPUT / "window_sensitivity.csv")
    omissions = pd.read_csv(OUTPUT / "omissions.csv")
    anchors = pd.read_csv(OUTPUT / "anchors.csv").set_index("anchor")
    plots(details, validation, windows)
    cv = validation.set_index(["cohort","fold","estimator"]).sort_index()
    recent = cv.loc[("recent","model")].loc[FOCUS]
    transfer = cv.rmse.unstack(["cohort","fold"]).loc[FOCUS]
    transfer = transfer[[(cohort, "model") for cohort in ("all","without_ref_long","recent","recent_without_G1","competitive_all")]
                        + [("recent","family")]]
    transfer.columns = ["/".join(x) for x in transfer.columns]
    columns = ["rmse","mae","median_abs_error","max_abs_error","bias","spearman","leave_pair_accuracy","coverage80","coverage95"]
    fold_predictions = details.query("cohort=='recent' and fold=='model' and estimator in @SHOW")
    numeric = fold_predictions.pivot(index="id",columns="estimator",values="estimate").loc[RECENT]
    numeric.insert(0, "official", fold_predictions.drop_duplicates("id").set_index("id").loc[RECENT,"official"])
    omit = omissions.query("cohort=='recent'").pivot(index="removed",columns="estimator",values="rmse")
    key = ["G4_24576","G7_24576","G2_24576","F2_32768","F2_40000",BENCHMARK,"G5_24576"]
    cands = candidates.loc[key, ["known_official","top1","blend","mean_estimate","bayes_top1_8_estimate",
                                 "anchor_soft_top1_estimate","anchor_soft_top1_prediction_sd",
                                 "anchor_soft_top1_low80","anchor_soft_top1_high80",
                                 "anchor_soft_top1_low95","anchor_soft_top1_high95",
                                 "estimator_spread","retrieval_outside_recent_range"]]
    mean = candidates.loc[BENCHMARK]
    soft_recent = recent.loc["anchor_soft_top1","rmse"]
    soft_no_g1 = transfer.loc["anchor_soft_top1","recent_without_G1/model"]
    mean_no_g1 = transfer.loc["mean","recent_without_G1/model"]
    soft_family = transfer.loc["anchor_soft_top1","recent/family"]
    mean_family = transfer.loc["mean","recent/family"]
    mean_cov80, mean_cov95 = [int(round(recent.loc["mean",f"coverage{x}"]*7)) for x in (80,95)]
    soft_cov80, soft_cov95 = [int(round(recent.loc["anchor_soft_top1",f"coverage{x}"]*7)) for x in (80,95)]
    measurement = windows.query("candidate_count==665 and id in @RECENT")
    local = measurement.pivot(index="id",columns="panel",values=["top1","bootstrap_sd"])
    original, extra = [local["top1"][f"{k}_all_holdout"] for k in ("original","extra")]
    delta = (original-extra).abs()
    sd_screen = local.bootstrap_sd.campaign_screen.median()
    sd_expanded = local.bootstrap_sd.all_holdout_8_windows.median()
    fit = json.loads((OUTPUT / "calibration_fits.json").read_text())["fits"]["anchor_soft_top1"]
    beta = fit["coefficients"][1] / fit["standardization_scale"][0]
    alpha = fit["coefficients"][0] - beta*fit["standardization_center"][0]
    g7 = candidates.loc["G7_24576"]
    wins = int((omit.anchor_soft_top1 < omit["mean"]).sum())
    description = """Use weakly anchored retrieval for numerical estimates of comparable checkpoints, with the recent mean as a fallback. Stop searching for a tighter mapping on these labels and retain F5's official result."""
    summary = f"""{description}

The weakly anchored formula is **{alpha:+.5f} + {beta:.5f} × retrieval Top-1** (as a fraction). Its leave-one-model-out RMSE was **{soft_recent:.5f}**, compared with **{recent.loc['mean','rmse']:.5f}** for the mean. It beat the mean in **{wins}/{len(omit)}** recent-model omission analyses. The improvement is modest and still above the 0.020 target. With G1 excluded, its RMSE was {soft_no_g1:.5f}, compared with {mean_no_g1:.5f} for the mean.

For G7, the estimate is **{g7.anchor_soft_top1_estimate:.5f}** with predictive SD **{g7.anchor_soft_top1_prediction_sd:.5f}** and approximate 80% and 95% intervals of **[{g7.anchor_soft_top1_low80:.5f}, {g7.anchor_soft_top1_high80:.5f}]** and **[{g7.anchor_soft_top1_low95:.5f}, {g7.anchor_soft_top1_high95:.5f}]**. The mean fallback is **{mean.mean_estimate:.5f}**. The local window expansion reduced median retrieval measurement SD from **{100*sd_screen:.2f}** to **{100*sd_expanded:.2f}** percentage points.
"""
    (OUTPUT / "summary.md").write_text(summary)
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Numerically estimating the official world model score</title>
<style>
body{{margin:0;background:#eef3f1;color:#1b2d29;font:16px/1.52 system-ui,sans-serif}}main{{max-width:1180px;margin:auto;padding:34px 22px 80px}}header{{padding:36px;background:#193d35;color:#fff;border-radius:15px}}h1{{line-height:1.08;font-size:clamp(2rem,5vw,3.4rem);margin:12px 0 18px}}h2{{margin:0 0 12px;line-height:1.2}}section{{background:white;border:1px solid #dce8e2;border-radius:12px;padding:24px;margin-top:18px}}.number{{color:#ffdfa2;font-size:1.14em}}.scroll{{overflow:auto}}.data{{border-collapse:collapse;width:100%;font-size:.86rem;text-align:right}}th,td{{padding:7px 9px;border-bottom:1px solid #e1ebe6;white-space:nowrap}}th{{color:#36534a}}tbody tr:nth-child(2n){{background:#f5f9f7}}p{{max-width:98ch}}img{{display:block;max-width:100%;height:auto;margin:14px auto}}a{{color:#166c53}}.muted{{color:#52675f}}
</style>
<main><header><div>WORLD MODEL EVALUATION · NUMERICAL CALIBRATION</div><h1>Numerically estimating the official score</h1>
<p class="number">{html.escape(description)}</p>
<p>G7 estimate {g7.anchor_soft_top1_estimate:.5f} · held-out RMSE {soft_recent:.5f} · primary population seven recent checkpoints</p></header>
<section><h2>How accurate is the estimate?</h2>
<p>The weakly anchored estimate is <strong>{alpha:+.5f} + {beta:.5f} × pooled retrieval Top-1</strong>, with Top-1 expressed as a fraction. For G7 it gives {g7.anchor_soft_top1_estimate:.5f} with predictive SD {g7.anchor_soft_top1_prediction_sd:.5f}, an approximate 80% interval [{g7.anchor_soft_top1_low80:.5f}, {g7.anchor_soft_top1_high80:.5f}], and a 95% interval [{g7.anchor_soft_top1_low95:.5f}, {g7.anchor_soft_top1_high95:.5f}]. The intervals are for a new official score. They combine extrapolation leverage, residual variation, parameter uncertainty and local episode uncertainty.</p>
<p>The mean fallback predicts {mean.mean_estimate:.5f}. Its estimated predictive SD is {mean.mean_prediction_sd:.5f}, with an approximate 80% interval [{mean.mean_low80:.5f}, {mean.mean_high80:.5f}] and 95% interval [{mean.mean_low95:.5f}, {mean.mean_high95:.5f}]. These Student-t intervals rely on exchangeable, approximately Gaussian residuals across comparable models.</p>
<p>The reproduced recent RMSEs are {recent.loc['mean','rmse']:.5f} for the mean, {recent.loc['ols_blend','rmse']:.5f} for ordinary linear calibration of the blend, and {recent.loc['ols_top1','rmse']:.5f} for ordinary linear calibration of retrieval. The earlier nonnegative ridge fits used different estimators and reproduce their separate baseline results.</p>
<p>The weakly anchored Top-1 fit yielded {soft_recent:.5f} RMSE in the seven-model LOMO and {soft_family:.5f} in leave-family-out (mean {mean_family:.5f}). It beat the mean in {wins}/{len(omit)} recent-model omission analyses. With G1 excluded, its error was {soft_no_g1:.5f} (mean {mean_no_g1:.5f}). This is a modest improvement and misses the 0.020 research target. Priors that shrink the retrieval and NMSE slopes yield only small changes in recent numerical error.</p>
<img src="actual_vs_predicted.png" alt="Four labeled actual versus predicted scatter plots with identity lines and 80 percent intervals">
<div class="scroll">{table(numeric)}</div></section>
<section><h2>Validation and model selection</h2>
<p>The primary seven use the fixed screening protocol and trained outside its held-out episodes. The nine-model analysis uses the standardized metrics for both historical checkpoints. The full-corpus reference saw the screening episodes. The all-nine analysis is a stress test. The clean eight retains Strong CNN. The competitive subset includes all known actual scores at or above {CONFIG["competitive_score_floor"]:.2f} and is descriptive because inclusion depends on the official score. Families were fixed in the prior experiment: action encoder, FiLM, velocity head, reference, and Strong CNN.</p>
<p>OLS, fixed ridge, constrained ridge, and the anchored formulas are evaluated as prespecified estimators. Nested model, feature and penalty choices minimize inner leave-one-model-out RMSE with a {CONFIG['nested_rmse_tolerance']:.3f} near-tie preference for simpler, more strongly shrunk fits. Standardization, slope fitting and intercept fitting occur inside each training fold. The fold count is small and the previous feature investigation already used these official labels. Nesting reduces selection leakage within this run. It cannot make earlier exploration independent.</p>
<p>Ridge intercepts are unpenalized. Positive fits constrain retrieval and action slopes to be nonnegative and error slopes to be nonpositive. Bayesian slopes have zero-centered Gaussian priors scaled by residual noise and the indicated penalties. The fixed-prior point estimate equals ridge. The posterior predictive t distribution also includes uncertainty in the intercept, slopes and residual scale. For constrained and weakly anchored fits, the t interval is approximate. Fold coverage for the weak anchor is {soft_cov80}/7 at nominal 80% and {soft_cov95}/7 at nominal 95%. For the mean it is {mean_cov80}/7 and {mean_cov95}/7. That is too few cases to establish coverage.</p>
<div class="scroll">{table(recent[columns])}</div>
<p class="muted">Signed bias is predicted minus official. Leave-pair accuracy evaluates both predictions using the same training fold and gives half credit for ties. OOF Spearman can be negative for a constant mean because each prediction excludes its own observed score.</p>
<div class="scroll">{table(transfer)}</div>
<img src="residuals.png" alt="Held-out residual plots by model">
<img src="regularization.png" alt="Held-out RMSE sensitivity to ridge penalty for different metrics">
<h3>Remove one score and repeat LOMO</h3><div class="scroll">{table(omit)}</div>
<p><a href="estimators.csv">All estimators and validation cohorts</a> · <a href="out_of_sample.csv">Each out-of-sample prediction and interval</a> · <a href="omissions.csv">All and recent model omission analyses</a></p></section>
<section><h2>Official anchors</h2>
<p>The bundled organizer ONNX is screened directly. The 0 entry is the locally available artifact of the documented floor recipe. Its organizer-side file checksum is unavailable. The 1 entry denotes the organizer normalization reference. These are conceptual normalization points on the official scale. They supply no independent residuals from competitive submissions. The fully constrained mapping passes through both values. The soft fit assigns each point weight {CONFIG['weak_anchor_weight_each']} relative to one observed model and estimates the intercept and slope jointly. All recent retrieval values exceed the bundled reference's local retrieval, making the prediction an extrapolation from the normalization anchors alone.</p>
<div class="scroll">{table(anchors[["conceptual_official_score","top1","motion_r2","blend"]])}</div>
<p>The original local blend scales its components with the campaign floor and locally retrained 6k reference. That local 1 anchor has a different fingerprint from the bundle. Mapping the local blend to the conceptual official points performs poorly over the competitive range. See the full table for the hard and weak constraints.</p></section>
<section><h2>How much does local measurement move?</h2>
<p>For all models with official labels and the finalist set, we add four distinct observation windows per held-out episode. The expanded panel contains 2,664 windows over 333 episodes, including the already inspected confirmation episodes. The original and extra panels use the same episode population and candidate counts. The candidate pools are seeded, shared across models and identical in size, and exclude same-episode negatives. Sizes 32, 128 and 665 make the change in retrieval difficulty explicit. The 668-window original screen is independently replayed to verify campaign Top-1 and action ranking.</p>
<p>At fixed size 665, the median absolute recent-model difference between the original and extra windows is {100*delta.median():.2f} percentage points. Median bootstrap SD decreases from {100*sd_screen:.2f} percentage points on screening to {100*sd_expanded:.2f} across the expanded panel. Expanded retrieval with fixed ridge shrinkage has held-out RMSE {recent.loc['ridge_expanded_top1_8','rmse']:.5f}. Episode bootstrap resamples query episodes within environment while holding the candidate pool, development probes and calibration anchors fixed. It estimates local sampling variation. It supplies no new independent official evaluations.</p>
<img src="measurement.png" alt="Sensitivity to candidate pool size and bootstrap variability on each recent model">
<p>For metric-based predictions, model-specific episode covariance is mapped through the fitted slopes. For candidates without a matching per-window measurement, we use a typical recent-model covariance and mark it in the intervals table. The calculation combines this local component with the t predictive distribution. Residual error can already absorb some sampling variation, making this addition conservative. Leave-one-model prediction ranges separately show dependence on the calibration population. They are sensitivity ranges, not probability intervals.</p>
<p><a href="window_sensitivity.csv">Window and candidate pool results</a> · <a href="local_measurement_sd.csv">Measurement SD per model and metric</a> · <a href="anchors.csv">Anchor checksums and measurements</a></p></section>
<section><h2>Checkpoint application and stopping decision</h2>
<div class="scroll">{table(cands)}</div>
<p>The forecasting CSV keeps the original retrieval ordering so it remains useful for picking the most competitive candidates. Alternative estimates track numerical sensitivity. The candidate table flags marginal feature extrapolation relative to the seven calibration rows and separate transfer risk for historical, contaminated, or other-family checkpoints. The intervals are best interpreted within the recent model class. The mean is a safer fallback when the anchored formula requires substantial extrapolation.</p>
<p>G7 gives {g7.anchor_soft_top1_estimate:.5f} under the weak anchor and {g7.mean_estimate:.5f} under the mean. Its intervals include F5's measured official score. Alternative estimates and the local confirmation comparison provide insufficient evidence of improvement. There is no validated probability of beating F5.</p>
<p>Further metric search on these same nine labels has lower value than acquiring new official model-score pairs with comparable training and a prespecified validation protocol. We did not launch world model training or use the remaining submission. Keep F5’s current official result.</p>
<p><a href="checkpoint_estimates.csv">All {len(candidates)} checkpoints and estimates</a> · <a href="checkpoint_intervals.csv">Prediction SDs, intervals, and omission sensitivity</a> · <a href="calibration_fits.json">Final estimator parameters</a> · <a href="../../README.md">Reproduction commands</a></p></section>
</main></html>"""
    (OUTPUT / "findings.html").write_text(doc)
    print(summary)


if __name__ == "__main__":
    report()
