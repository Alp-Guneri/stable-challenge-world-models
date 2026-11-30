"""Render a standalone findings report from frozen proxy-calibration outputs."""
import html
import json

import numpy as np
import pandas as pd

from proxy_calibration import BENCHMARK, PRIMARY
from proxy_runs import REPORT, WORK

LABELS = {
    "top1": "Pooled retrieval Top-1",
    "top1_within": "Within-environment retrieval Top-1",
    "top1_late": "Late retrieval Top-1 (+20, +25)",
    "blend": "Campaign 50/50 blend",
    "nmse": "Normalized latent MSE",
    "action_top1": "Action ranking Top-1",
    "motion_r2": "Motion R²",
    "predicted_velocity_mlp_rmse": "Decoded velocity RMSE",
    "predicted_displacement_mlp_rmse": "Decoded displacement RMSE",
}


def table(frame):
    return frame.round(4).to_html(index=True, border=0, na_rep="—", classes="data")


def make_report():
    f = json.loads((REPORT / "frozen_selection.json").read_text())
    cal = pd.read_csv(REPORT / "calibration_features.csv").set_index("id")
    scores = pd.read_csv(REPORT / "correlations.csv")
    cv = pd.read_csv(REPORT / "validation.csv")
    cands = pd.read_csv(REPORT / "candidate_rankings.csv").set_index("id")
    conf = pd.read_csv(REPORT / "confirmation_rankings.csv").set_index("id")
    ci = pd.read_csv(REPORT / "confirmation_paired_intervals.csv")
    selected = f["recommended"]
    base = conf.loc[BENCHMARK]
    finalists = conf.loc[f["finalists"]].sort_values(selected, ascending=False)
    screen_f5 = cands.loc[BENCHMARK]
    accepted = []
    for name, r in finalists.iterrows():
        interval = ci.query("id == @name and scene == 'pooled' and metric == 'retrieval_hits' and horizon == 'all'").iloc[0]
        penalty = ci.query("id == @name and scene != 'pooled' and metric != 'retrieval_hits' and metric != 'within_retrieval_hits' and horizon == 'all'")
        if (cands.loc[name, selected] > screen_f5[selected] and r[selected] > base[selected]
                and interval.low > 0 and r.top1_late >= base.top1_late and not (penalty.low > 0).any()):
            accepted.append(name)
    outcome = (f"Consider {', '.join(accepted)} for the single remaining upload." if accepted
               else "Keep F5’s 1.139752 as the best official result. The evidence does not justify using the last submission on a challenger.")
    cont = [name for name in cands.index if name.startswith("F2_") and int(name.split("_")[1]) >= 24576]
    standard = ["official", "top1", "top1_late", "top1_within", "blend", "nmse", "action_top1",
                "motion_r2", "predicted_velocity_mlp_rmse", "predicted_displacement_mlp_rmse"]
    show = list(dict.fromkeys([selected, "top1", "top1_late", "blend_50", "nmse", "action_top1",
                "predicted_displacement_mlp_rmse_green", "predicted_displacement_mlp_rmse_red"]))
    by_cohort = scores[scores.metric.isin(PRIMARY)].pivot(index="metric", columns="cohort", values="spearman")
    by_cohort = by_cohort.reindex(PRIMARY).rename(index=LABELS)
    recent = cv.query("cohort == 'recent' and fold == 'model'").set_index("proxy")
    family = cv.query("cohort == 'recent' and fold == 'family'").set_index("proxy")
    focus = recent[["rmse", "mae", "leave_pair_out_accuracy", "oof_spearman", "top3_overlap", "oof_winner"]].copy()
    focus["family_mae"] = family.mae
    absolute = [item for item in scores.metric.unique() if cal[item].notna().sum() >= 4]
    plot_metrics = list(dict.fromkeys([*PRIMARY, *absolute]))
    plot_data = cal[["official", *plot_metrics]].where(lambda x: np.isfinite(x))
    x8 = cal.loc["nce8_s0_24576"]
    f2, g1 = cal.loc["F2_24576"], cal.loc["G1_24576"]
    f5 = cal.loc[BENCHMARK]
    recent_rho = scores.query("cohort == 'recent'").set_index("metric").spearman
    near = scores.query("cohort == 'top5'").set_index("metric").spearman
    sensitivity = scores.query("cohort == 'recent' and metric in @PRIMARY").set_index("metric")[["omit_min", "omit_max"]]
    sensitivity = sensitivity.reindex(PRIMARY).rename(index=LABELS)
    exploratory = ["pooled_top3", "hard_top1", "same_episode_top1", "temporal_disp_cos", "temporal_adjacent_order",
                   "target_cosine", "unrelated_target_margin", "sensitivity_small_perturb",
                   "geometry_effective_rank_fraction", "top1_green", "top1_red", "top1_late_green", "top1_late_red",
                   "predicted_displacement_mlp_rmse_green_late", "predicted_displacement_mlp_rmse_red_late"]
    signals = scores[scores.metric.isin(exploratory)].pivot(index="metric", columns="cohort", values="spearman").reindex(exploratory)
    combined = cands.loc[conf.index, [selected]].rename(columns={selected: "screen_proxy"})
    combined["confirm_proxy"] = conf[selected]
    combined["confirm_top1"] = conf.top1
    combined["confirm_late_top1"] = conf.top1_late
    combined["confirm_green_displacement_px"] = conf.predicted_displacement_mlp_rmse_green
    combined["confirm_red_displacement_px"] = conf.predicted_displacement_mlp_rmse_red
    for name in ci.id.unique():
        interval = ci.query("id == @name and scene == 'pooled' and metric == 'retrieval_hits' and horizon == 'all'").iloc[0]
        combined.loc[name, "retrieval_diff_95%_pp"] = f"[{100*interval.low:+.2f}, {100*interval.high:+.2f}]"
    nested = pd.read_csv(REPORT / "held_out_predictions.csv").query("proxy == 'nested_selection' and fold == 'model'")
    nest = pd.crosstab(nested.cohort, nested.selected)
    metadata = json.loads((WORK / "provenance.json").read_text())
    title = "Ranking world models for the final submission"
    payload = plot_data.to_json(orient="index")
    options = "".join(f'<option value="{html.escape(m)}">{html.escape(LABELS.get(m, m))}</option>' for m in plot_metrics)
    summary = f"""{outcome}

The recommended local proxy is **{selected}**. It is a ranking heuristic for the current model family. On the seven recent pairs, pooled retrieval had Spearman {recent_rho['top1']:+.3f}, versus {recent_rho['blend']:+.3f} for the 50/50 blend. Leave-pair-out accuracy was {recent.loc['retrieval','leave_pair_out_accuracy']:.1%} versus {recent.loc['blend_50','leave_pair_out_accuracy']:.1%}. Pooled retrieval had Spearman {near.get('top1', np.nan):+.3f} among the five highest recent official scores, but ranked G5 ahead of F5. See findings.html for model identities, cross-validation and the frozen confirmation decision.
"""
    (REPORT / "summary.md").write_text(summary)
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#eef3f2;color:#172725;font:16px/1.55 system-ui,sans-serif}} main{{max-width:1200px;margin:0 auto;padding:36px 24px 80px}} header{{padding:36px;background:#173a34;color:#f2f7f4;border-radius:14px}} h1{{font-size:clamp(2rem,5vw,3.5rem);line-height:1.05;margin:8px 0 22px}} h2{{margin:0 0 12px;line-height:1.15}} section{{padding:24px;background:#fff;border:1px solid #d8e3df;border-radius:12px;margin-top:18px}} .scroll{{overflow:auto}} .data{{border-collapse:collapse;width:100%;font-size:.85rem;text-align:right}} th,td{{padding:7px 10px;border-bottom:1px solid #e1ebe6;white-space:nowrap}} th{{color:#36534a}} tbody tr:nth-child(2n){{background:#f5f9f7}} label,select{{font:inherit}} select{{max-width:100%;margin:8px;padding:6px}} code{{overflow-wrap:anywhere}} a{{color:#176950}} svg{{max-width:820px;width:100%;display:block}} .muted{{color:#526860}} .accent{{color:#ffdd9a}} p{{max-width:93ch}}
</style>
<main><header><div>WORLD MODEL EVALUATION</div><h1>{title}</h1><p class="accent">{html.escape(outcome)}</p>
<p>Recommended proxy <strong>{html.escape(selected)}</strong> · 9 reported official scores · 167 screening episodes · 166 confirmation episodes</p></header>
<section><h2>What changed</h2>
<p>Pooled retrieval ranks the seven recent official results better than the equal-weight blend (Spearman {recent_rho['top1']:+.3f} versus {recent_rho['blend']:+.3f}). Its relationship across the five strongest recent models is {near.get('top1', np.nan):+.3f}. These are observed rank correlations from a small, related model set.</p>
<p>Matching pooled and within-environment Top-1 values show that separating the scenes did not change the winners of these retrieval queries. Green retrieval is more informative than red retrieval when the historical models are included. After removing G1 from the recent set, the green-only signal is weaker than the pooled result. The causal role of either environment in the official evaluator remains unknown.</p>
<p>F2 and G1 recorded motion R² of {f2.motion_r2:.4f} and {g1.motion_r2:.4f}, versus {f5.motion_r2:.4f} for F5 and {x8.motion_r2:.4f} for the ×8 control. The motion half of the blend therefore offsets weaker retrieval and elevates both checkpoints relative to their official ranks. F5 has better pooled retrieval ({f5.top1:.2%}) and action ranking ({f5.action_top1:.2%}) than those two. G5 leads the reported recent submissions in pooled retrieval. G6 has the lowest pooled latent NMSE among them. F3’s results show that no one of these signals is consistently decisive.</p>
<div class="scroll">{table(by_cohort)}</div>
<p class="muted">Correlations orient errors as accuracy (negative RMSE or MSE). “All” includes the contaminated 24k reference. “Held out” drops it. “Recent” drops both historical models. “Top5” is a descriptive comparison conditional on official results.</p></section>
<section><h2>Official score mapping and standardized screening</h2>
<div class="scroll">{table(cal[standard].rename(columns=LABELS))}</div>
<p>The seven recent labels come from the reported submissions and match the local run configurations and artifact fingerprints. The two historical labels also appear in the repository record. An upload-side checksum or file snapshot was unavailable, so official file byte identity remains unverified. The ×8 control is Stage 6 seed 0 at 24,576 updates, matching the prior copy command. The seed 1 artifact and older 32k weight sweep are separate. The 24,000-update <code>ref_long.onnx</code> used all the public episodes, including all 167 screening episodes. Strong CNN held out the last 10% under the archived training recipe. The old blends are preserved in the mapping, and all numbers above use the campaign windows and anchors.</p>
<p><a href="official_mapping.csv">Checkpoint paths, seeds, settings and SHA-256</a> · <a href="screen_horizons.csv">Full campaign metrics by scene, path and horizon</a></p></section>
<section><h2>Explore the score relationships</h2><label for="metric">Local metric</label><select id="metric">{options}</select>
<label for="cohort">Models</label><select id="cohort"><option value="all">All nine</option><option value="clean">Held out</option><option value="recent" selected>Seven recent</option><option value="top">Five strongest recent</option></select>
<svg id="chart" viewBox="0 0 780 405" role="img" aria-label="Local metric versus official score scatter plot"></svg>
<p><a href="correlations.csv">Pearson, Spearman, Kendall, LOMO errors and omission ranges</a> · <a href="metric_omissions.csv">Omission diagnostics</a></p>
<div class="scroll">{table(sensitivity)}</div></section>
<section><h2>Validation of candidate proxies</h2>
<p>Features in fixed proxies are scaled using the screening floor and the original reference anchor. The 50/50 baseline uses its matching split anchors. The calibrated estimators fit a nonnegative ridge slope and intercept on each training fold. The validation table includes leave-one-model-out errors, leave-one-family-out errors, and leave-pair-out ordering accuracy, with half-credit for ties. Pair comparisons use a shared fit for both held-out models. OOF correlations of the mean baseline can be negative because each held-out target is removed from its own mean. Families group by action encoder, FiLM, velocity head, reference, and Strong CNN. Some modifications cross those groups, so these folds test a coarse grouping.</p>
<div class="scroll">{table(focus)}</div>
<p>The nested selector chooses among predefined formulas inside each training fold. The choices below show how sensitive metric selection is to the available official examples. Observed correlations across the full diagnostic search are exploratory. The final choice uses the consistency rule saved before confirmation.</p>
<div class="scroll">{table(nest)}</div>
<p><a href="validation.csv">All cohorts and folds</a> · <a href="held_out_predictions.csv">Fold-level scores and selected formulas</a> · <a href="frozen_selection.json">Weights, anchors and frozen selection</a></p></section>
<section><h2>Additional diagnostics</h2>
<p>At +5, Top-3 across recent models ranges from {cal.loc[cal.index.difference(['ref_long','strong']),'pooled_top3_+5'].min():.1%} to {cal.loc[cal.index.difference(['ref_long','strong']),'pooled_top3_+5'].max():.1%}, leaving little room to distinguish them. The hard-negative task yields recent Spearman {recent_rho.get('hard_top1', np.nan):+.3f}, below pooled Top-1. Target cosine and latent displacement cosine change direction between the full and strongest cohorts. Late red displacement and the unrelated-action margin look promising on the strongest cohort, but that comparison is conditional on knowing the official results.</p>
<p>Cross-episode retrieval includes the matched target and removes same-episode alternatives. The separate within-episode task has four candidates and makes its smaller pool explicit. Fixed 32/128 pools use identical seeded targets for every model. Hard negatives are the 20 nearest within-environment states by position and one-step velocity, excluding same-episode windows and states within both 1 px and 0.25 px/step. Similarity still depends on partial observability, so apparent errors can include ambiguous alternatives.</p>
<p>Action margins compare the recorded target with outputs from reordered and unrelated controls. Zero, perturbed and unrelated action sensitivity is distance between model outputs. These counterfactuals lack observed outcomes. Temporal distances are normalized by square root of latent dimension where stated; cosine metrics use L2-normalized vectors. Prefix truncation tests that +5 and +10 are unchanged when later actions are zeroed. The geometry CSV includes entropy effective rank divided by dimension, covariance variance fractions, signed-state distance correlations and feature variance. “Not wall clear” flags paths that fail the full-path clearance mask, which can include low clearance without collision.</p>
<div class="scroll">{table(signals)}</div>
<p><a href="diagnostic_horizons.csv">Action, retrieval, trajectory and distance quantiles</a> · <a href="geometry.csv">Geometry</a> · <a href="eigenspectrum.csv">Eigenspectrum</a></p></section>
<section><h2>Candidate ranking and confirmation</h2>
<p>Screened {len(cands)} model/checkpoint records, including both campaign seeds where available. Distinct artifacts are shortlisted across formulas, with contaminated reference artifacts and unknown-split per-frame weights excluded. Confirmation evaluates local episode generalization. It supplies no new official-score pairs. The confidence intervals resample whole episodes within environment and hold the retrieval candidate sets fixed. They do not include official evaluator or seed uncertainty. All four unsubmitted finalists and the 40k F2 continuation passed the ONNX contract check on CPU.</p>
<div class="scroll">{table(combined)}</div>
<p>G7 improved on its single-layer FiLM control F4 in screening pooled retrieval ({cands.loc['G7_24576','top1']:.2%} versus {cands.loc['F4_24576','top1']:.2%}). It trailed F5 in screening pooled retrieval and confirmation late retrieval. Its confirmation red displacement RMSE was {conf.loc['G7_24576','predicted_displacement_mlp_rmse_red']:.3f} px versus {base.predicted_displacement_mlp_rmse_red:.3f} px for F5. G4 improved screening retrieval over its seed-0 counterpart G1, and neither replicate beat F5 in screening. The F5 seed-1 replica G2 trailed F5 seed 0 on both splits. G5 and F3 ranked ahead of F5 on confirmation retrieval, despite their already measured lower official scores.</p>
<h3>F2 continuation</h3><div class="scroll">{table(cands.loc[sorted(cont),show])}</div>
<p>The 32,768 checkpoint led the continuations on screening retrieval ({cands.loc['F2_32768','top1']:.2%}), below the original F2 ({cands.loc['F2_24576','top1']:.2%}). The 40,000 final export reached {cands.loc['F2_40000','top1']:.2%}. The continuation supplied no stronger submission candidate by the frozen rule.</p>
<p><a href="candidate_rankings.csv">All screening ranks and paths</a> · <a href="confirmation_rankings.csv">All confirmation proxy scores</a> · <a href="confirmation_horizons.csv">Confirmation horizon metrics</a> · <a href="confirmation_paired_intervals.csv">Paired episode intervals</a></p></section>
<section><h2>Reproduction and limits</h2>
<p>Screening windows SHA-256 <code>{metadata['windows_sha256']}</code>. Probe fitting uses the existing development episodes and target extraction through <code>evaluate_stage.py</code>. Archives without local ONNX artifacts, including the historical multi-weight InfoNCE sweep, are excluded from ranking. No world-model training or official submissions were executed.</p>
<p><a href="../README.md">Commands, inputs and raw output locations</a></p></section>
</main>
<script>
const data = {payload};
const svg = document.getElementById('chart');
const metric = document.getElementById('metric'), cohort = document.getElementById('cohort');
function draw() {{
  const recent = Object.entries(data).filter(([id]) => id !== 'ref_long' && id !== 'strong');
  let all = cohort.value === 'all' ? Object.entries(data) : cohort.value === 'clean' ? Object.entries(data).filter(([id]) => id !== 'ref_long') : recent;
  if (cohort.value === 'top') all = recent.sort((a,b) => b[1].official-a[1].official).slice(0,5);
  all = all.filter(([_,r]) => r[metric.value] !== null);
  svg.replaceChildren();
  const add = (kind, attrs, label) => {{
    const el = document.createElementNS('http://www.w3.org/2000/svg',kind);
    for (const [a,v] of Object.entries(attrs)) el.setAttribute(a,v);
    if (label !== undefined) el.textContent = label;
    svg.appendChild(el);
    return el;
  }};
  const xs = all.map(([_,r]) => r[metric.value]), ys = all.map(([_,r]) => r.official);
  if (!xs.length) {{ add('text',{{x:150,y:130}},'This cohort has no values.'); return; }}
  const axis = arr => {{
    const min = Math.min(...arr), max = Math.max(...arr), pad = Math.max((max-min)*.13,1e-7);
    return [min-pad,max+pad];
  }};
  const [xmin,xmax] = axis(xs), [ymin,ymax] = axis(ys);
  const X = v => 86 + 585*(v-xmin)/(xmax-xmin), Y = v => 336 - 300*(v-ymin)/(ymax-ymin);
  for (let i=0;i<=5;i++) {{
    const x=xmin+(xmax-xmin)*i/5, y=ymin+(ymax-ymin)*i/5;
    add('line',{{x1:86,x2:671,y1:Y(y),y2:Y(y),stroke:'#d8e3df'}});
    add('text',{{x:77,y:Y(y)+4,'text-anchor':'end','font-size':12}},y.toFixed(3));
    add('text',{{x:X(x),y:355,'text-anchor':'middle','font-size':12}},Number(x.toPrecision(4)).toString());
  }}
  add('text',{{x:360,y:384,'text-anchor':'middle','font-size':14}},metric.selectedOptions[0].textContent);
  add('text',{{x:14,y:22,'font-size':14}},'Official score');
  const positions = [];
  for (const [name,r] of all) {{
    const x=X(r[metric.value]), y=Y(r.official), label = name.replace('_24576','').replace('nce8_s0','Ref ×8 s0');
    add('circle',{{cx:x,cy:y,r:5.4,fill:name==='ref_long'?'#bc6321':'#177457'}});
    let ly = y-9;
    while (positions.some(([px,py]) => Math.abs(px-x)<96 && Math.abs(py-ly)<13)) ly-=13;
    if (Math.abs(ly-y)>13) add('line',{{x1:x,x2:x+5,y1:y-4,y2:ly+3,stroke:'#799088'}});
    add('text',{{x:x+7,y:ly,'font-size':13,fill:'#172725'}},label);
    positions.push([x,ly]);
  }}
}}
metric.addEventListener('change',draw);cohort.addEventListener('change',draw);draw();
</script></html>"""
    (REPORT / "findings.html").write_text(document)
    print(outcome)


if __name__ == "__main__":
    make_report()
