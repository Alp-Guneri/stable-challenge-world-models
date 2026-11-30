"""Numerical calibration of the official score using prespecified small models."""
import argparse
import itertools
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

from numerical_measurement import CONFIG, NUM_WORK
from proxy_calibration import normalizers, proxy_scores, rank_correlation
from proxy_runs import CONFIG as PROXY_CONFIG
from proxy_runs import REPORT, STAGE, relative, sha
from shared import windows_path, write_json

OUTPUT = REPORT / "numerical"
FAMILIES = {r["id"]: r["family"] for r in PROXY_CONFIG["official"]}
KNOWN = {r["id"]: r["official"] for r in PROXY_CONFIG["official"]}
RECENT = [r["id"] for r in PROXY_CONFIG["official"] if not r.get("legacy")]
BENCHMARK = PROXY_CONFIG["benchmark"]
METRICS = tuple(CONFIG["metrics"])
ERRORS = {"nmse", "predicted_velocity_mlp_rmse"}
DRAW_COLUMNS = (*METRICS, "top1_expanded")


@dataclass(frozen=True)
class Spec:
    name: str
    columns: tuple = ()
    penalties: tuple = ()
    positive: bool = False
    anchor: str = ""


MEAN = Spec("mean")
BASELINES = [MEAN, *(Spec(f"ols_{m}", (m,), (0,)) for m in METRICS),
             Spec("prior_blend_ridge", ("blend",), (1,), True), Spec("prior_retrieval_ridge", ("top1",), (1,), True),
             Spec("prior_retrieval_nmse_blend_ridge", ("old_nmse_blend",), (1,), True)]
SINGLE = [Spec(f"ridge_{m}_{p}", (m,), (p,)) for m, p in
          itertools.product(METRICS, CONFIG["ridge_strengths"])]
PAIR = [Spec(f"{'positive' if positive else 'ridge'}_top1_{m}_{p}", ("top1", m), (p, p), positive)
        for m, p, positive in itertools.product(CONFIG["complements"], CONFIG["ridge_strengths"], (False, True))]
# Gaussian slope priors conditional on residual scale, in within-fold SD units.
BAYES = [Spec("bayes_top1_8", ("top1",), (8,)),
         *(Spec(f"bayes_top1_{m}_8_32", ("top1", m), (8, 32)) for m in CONFIG["complements"])]
ANCHORED = [Spec(f"anchor_{kind}_{metric}", (metric,), (0,), anchor=kind)
            for metric, kind in itertools.product(("top1", "blend"), ("hard", "soft"))]
EXPANDED = [Spec("ols_expanded_top1", ("top1_expanded",), (0,)),
            Spec("ridge_expanded_top1_8", ("top1_expanded",), (8,))]
METHODS = [*BASELINES, *SINGLE, *PAIR, *BAYES, *ANCHORED, *EXPANDED,
           "nested_retrieval", "nested_single", "nested_pair", "nested_overall"]
POOLS = {
    "nested_retrieval": [s for s in SINGLE if s.columns == ("top1",)],
    "nested_single": SINGLE,
    "nested_pair": [*PAIR, *BAYES[1:]],
    "nested_overall": [MEAN, *SINGLE, *PAIR, *BAYES[1:]],
}


def name(method):
    return method if isinstance(method, str) else method.name


def points_from_campaign(directory):
    return pd.read_csv(directory / "metrics.csv").query("scene=='pooled' and paths=='all'")[["top1", "motion_r2"]].mean()


def load_anchors():
    paths = [STAGE / "evaluation/screen/floor", NUM_WORK / "screen/organizer_reference"]
    low, high = [points_from_campaign(p) for p in paths]
    old = normalizers()
    def blend(values):
        return sum((values[col]-old[col][0])/(old[col][1]-old[col][0]) for col in values.index)/2
    summary = [{"anchor": key, "conceptual_official_score": i, "top1": point.top1, "motion_r2": point.motion_r2,
                "blend": blend(point), "screen_evaluation": relative(path),
                "artifact_sha256": json.loads((path/"evaluation.json").read_text())["sha256"]}
               for i, (key, point, path) in enumerate(zip(("local_floor", "bundled_organizer"), (low, high), paths))]
    pd.DataFrame(summary).to_csv(OUTPUT / "anchors.csv", index=False)
    return {m: np.array([r[m] for r in summary]) for m in ("top1", "blend")}


def raw_x(frame, columns):
    return frame[list(columns)].to_numpy(float)


def design(x, center, spread):
    return np.column_stack((np.ones(len(x)), (x-center)/spread))


@dataclass
class Fit:
    spec: Spec
    coef: np.ndarray
    center: np.ndarray
    spread: np.ndarray
    variance_matrix: np.ndarray
    scale: float
    df: int
    interval_kind: str

    def predict(self, frame):
        x = design(raw_x(frame, self.spec.columns), self.center, self.spread)
        return x @ self.coef

    def uncertainty(self, frame):
        x = design(raw_x(frame, self.spec.columns), self.center, self.spread)
        leverage = np.maximum(np.einsum("ij,jk,ik->i", x, self.variance_matrix, x), 0)
        return self.scale*np.sqrt(1+leverage)


def fit_model(frame, spec, anchors):
    cols = spec.columns
    x, y = raw_x(frame, cols), frame.official.to_numpy()
    offset = x.mean(0)
    spread = x.std(0)
    spread[spread < 1e-12] = 1
    original = design(x, offset, spread)
    n = len(y)
    p = len(cols)
    prior = np.array([0, *spec.penalties], float)
    if spec.anchor == "hard":
        a, b = anchors[cols[0]]
        if b <= a:
            raise ValueError(f"nonpositive anchor span for {spec.name}")
        coef = np.array([(offset[0]-a)/(b-a), spread[0]/(b-a)])
        residual = y-original @ coef
        return Fit(spec, coef, offset, spread, np.zeros((2, 2)),
                   np.sqrt(residual @ residual/n), n, "empirical t scale for fixed anchor mapping")

    train = original
    weights = np.ones(n)
    y_fit = y
    if spec.anchor == "soft":
        train = np.vstack((train, design(anchors[cols[0]][:, None], offset, spread)))
        y_fit = np.r_[y, 0, 1]
        weights = np.r_[weights, [CONFIG["weak_anchor_weight_each"]]*2]
    weighted = train*np.sqrt(weights[:, None])
    info = weighted.T @ weighted + np.diag(prior)
    cov = np.linalg.pinv(info)
    if spec.positive:
        # Centering leaves the intercept completely unpenalized.
        sign = np.array([-1 if m in ERRORS else 1 for m in cols])
        z = original[:, 1:]*sign
        beta = nnls(np.vstack((z, np.diag(np.sqrt(prior[1:])))), np.r_[y-y.mean(), np.zeros(p)])[0]
        coef = np.r_[y.mean(), beta*sign]
    else:
        coef = cov @ (train.T @ (weights*y_fit))
    residual = y-original @ coef
    sse = residual @ residual + np.sum(prior*coef**2)
    if spec.anchor:
        df, interval_kind = n-p-1, "approximate t with competitive residuals; anchors weighted only in fit"
    elif p and np.all(prior[1:] > 0):
        df = n-1
        interval_kind = ("approximate t; slope constraint treated as regularization"
                         if spec.positive else "conjugate Gaussian shrinkage Student-t")
    else:
        df, interval_kind = n-np.linalg.matrix_rank(original), "classical Student-t"
    scale = np.sqrt(sse/df) if df > 0 else np.nan
    return Fit(spec, coef, offset, spread, cov, scale, int(df), interval_kind)


def folds(frame, kind):
    if kind == "model":
        return [[i] for i in frame.index]
    return [[i for i in frame.index if FAMILIES[i] == family]
            for family in sorted({FAMILIES[i] for i in frame.index})]


def inner_errors(train, specs, anchors):
    result = []
    for spec in specs:
        err = []
        for i in train.index:
            fit = fit_model(train.drop(i), spec, anchors)
            err.append(fit.predict(train.loc[[i]])[0]-train.loc[i, "official"])
        result.append((float(np.sqrt(np.mean(np.square(err)))), spec))
    return result


def select_spec(train, method, anchors):
    if not isinstance(method, str):
        return method, np.nan
    if len(train) < 3:
        return MEAN, np.nan
    results = inner_errors(train, POOLS[method], anchors)
    best = min(rmse for rmse, _ in results)
    # Favor fewer slopes and stronger shrinkage for nearly tied internal scores.
    near = [(r, s) for r, s in results if r <= best + CONFIG["nested_rmse_tolerance"]]
    r, s = min(near, key=lambda rs: (len(rs[1].columns), -sum(rs[1].penalties), rs[0], rs[1].name))
    return s, r


class Measurement:
    def __init__(self):
        inventory = pd.read_csv(REPORT / "inventory.csv").set_index("id")
        records, boot = [], {}
        window_sha = sha(windows_path())
        for folder in sorted((NUM_WORK / "measurement").iterdir()):
            if not (folder / "provenance.json").is_file():
                continue
            meta = json.loads((folder / "provenance.json").read_text())
            if (meta["sha256"] != inventory.loc[folder.name, "sha256"] or meta["campaign_windows_sha256"] != window_sha
                    or meta.get("motion_r2") != "mean of separate x and y R2, matching campaign"):
                raise ValueError(f"measurement provenance mismatch for {folder.name}")
            records.append(pd.read_csv(folder / "windows.csv"))
            with np.load(folder / "draws.npz") as arrays:
                boot[folder.name] = pd.DataFrame({metric: arrays[metric] for metric in DRAW_COLUMNS if metric in arrays})
        self.windows = pd.concat(records, ignore_index=True)
        self.windows.to_csv(OUTPUT / "window_sensitivity.csv", index=False)
        self.boot = boot
        keys = [k for k in RECENT if set(DRAW_COLUMNS) <= set(boot.get(k, {}))]
        matrices = [boot[k][list(DRAW_COLUMNS)].cov().to_numpy() for k in keys]
        if len(matrices) < 3:
            raise ValueError("missing measured recent bootstrap variability")
        self.typical = pd.DataFrame(np.mean(matrices, axis=0), index=DRAW_COLUMNS, columns=DRAW_COLUMNS)
        self.typical.to_csv(OUTPUT / "typical_metric_covariance.csv")
        rows = [{"id": key, "metric": col, "measurement_sd": values[col].std()} for key, values in boot.items()
                for col in values]
        pd.DataFrame(rows).to_csv(OUTPUT / "local_measurement_sd.csv", index=False)
        self.samples = np.random.default_rng(CONFIG["interval_seed"]).uniform(size=8192)
        self.normal = np.random.default_rng(CONFIG["interval_seed"] + 1).normal(size=8192)
        self.t_cache = {}
        norm = normalizers()
        self.old_nmse_blend_scales = np.array([.75/(norm["top1"][1]-norm["top1"][0]),
                                               .25/(norm["nmse"][1]-norm["nmse"][0])])

    def noise_sd(self, id_, fit):
        names = list(fit.spec.columns)
        if not names:
            return 0., "constant estimator"
        beta = fit.coef[1:]/fit.spread
        draws = self.boot.get(id_)
        if names == ["old_nmse_blend"]:
            # Same fixed calibration weights as the ranking investigation.
            beta = beta[0]*self.old_nmse_blend_scales
            names = ["top1", "nmse"]
        if draws is not None and all(col in draws for col in names):
            cov = draws[names].cov().to_numpy()
            source = "model episode bootstrap"
        else:
            cov = self.typical.loc[names, names].to_numpy()
            source = "recent-model typical episode covariance"
        return float(np.sqrt(max(beta @ cov @ beta, 0))), source

    def interval(self, prediction, scale, df, measurement_sd):
        if df < 1 or not np.isfinite(scale):
            return [np.nan]*5
        levels = [.025, .10, .90, .975]
        stdev = np.sqrt(scale**2 * df/(df-2) + measurement_sd**2) if df > 2 else np.nan
        if measurement_sd == 0:
            q = scale*stats.t.ppf(levels, df)
        else:
            if df not in self.t_cache:
                self.t_cache[df] = stats.t.ppf(self.samples, df)
            q = np.quantile(scale*self.t_cache[df] + measurement_sd*self.normal, levels)
        return [prediction+q[0], prediction+q[1], prediction+q[2], prediction+q[3], stdev]


def ranges(train, test, columns):
    if not columns:
        return np.zeros(len(test), bool)
    x = raw_x(train, columns)
    z = raw_x(test, columns)
    return ((z < x.min(0)-1e-12) | (z > x.max(0)+1e-12)).any(1)


def make_predictions(train, test, spec, anchors, measured):
    fit = fit_model(train, spec, anchors)
    predictions = fit.predict(test)
    scales = fit.uncertainty(test)
    extrapolated = ranges(train, test, spec.columns)
    results = []
    for i, (id_, prediction) in enumerate(zip(test.index, predictions)):
        measurement_sd, source = measured.noise_sd(id_, fit)
        lo95, lo80, hi80, hi95, sd = measured.interval(prediction, scales[i], fit.df, measurement_sd)
        results.append(dict(id=id_, estimate=prediction, prediction_sd=sd, low80=lo80, high80=hi80,
                            low95=lo95, high95=hi95, measurement_sd=measurement_sd,
                            posterior_predictive_scale=scales[i], interval_df=fit.df,
                            interval_kind=fit.interval_kind, measurement_source=source,
                            extrapolation=bool(extrapolated[i]), chosen=spec.name,
                            coefficients=json.dumps(fit.coef.tolist())))
    return results


def accuracy(actual, predicted):
    diff = (predicted[0]-predicted[1])*(actual[0]-actual[1])
    return 1. if diff > 1e-12 else 0. if diff < -1e-12 else .5


def test_method(frame, method, fold, anchors, measured, leave_pair=True):
    pred = []
    for ids in folds(frame, fold):
        train, test = frame.drop(ids), frame.loc[ids]
        if len(train) < 2:
            continue
        spec, inner_rmse = select_spec(train, method, anchors)
        for r in make_predictions(train, test, spec, anchors, measured):
            pred.append({**r, "official": frame.loc[r["id"], "official"], "held_out": ";".join(ids),
                         "training_models": len(train), "inner_rmse": inner_rmse})
    df = pd.DataFrame(pred)
    errors = df.estimate-df.official
    pair = []
    if leave_pair and fold == "model":
        for ids in itertools.combinations(frame.index, 2):
            train, test = frame.drop(list(ids)), frame.loc[list(ids)]
            spec, _ = select_spec(train, method, anchors)
            pair.append(accuracy(test.official.to_numpy(), fit_model(train, spec, anchors).predict(test)))
    for level in (80, 95):
        feasible = df[f"low{level}"].notna()
        df[f"covered{level}"] = (df.official.between(df[f"low{level}"], df[f"high{level}"])).where(feasible)
    summary = dict(n=len(df), rmse=np.sqrt((errors**2).mean()), mae=errors.abs().mean(),
                   median_abs_error=errors.abs().median(), max_abs_error=errors.abs().max(),
                   bias=errors.mean(), spearman=rank_correlation(df.estimate, df.official),
                   leave_pair_accuracy=np.mean(pair) if pair else np.nan,
                   oof_pair_accuracy=np.mean([accuracy(a, b) for a, b in
                     ((df.official.iloc[[i,j]].to_numpy(), df.estimate.iloc[[i,j]].to_numpy())
                      for i,j in itertools.combinations(range(len(df)), 2))]),
                   coverage80=df.covered80.mean(), coverage95=df.covered95.mean(),
                   interval_count80=df.covered80.notna().sum(), interval_count95=df.covered95.notna().sum(),
                   choices=json.dumps(Counter(df.chosen), sort_keys=True))
    return summary, df.assign(residual=errors)


def read_inputs(measured):
    original = pd.read_csv(REPORT / "calibration_features.csv").set_index("id")
    if original.official.to_dict() != KNOWN:
        raise ValueError("official pairs changed")
    old = proxy_scores(original, normalizers())
    f = original[[*METRICS, "official"]].assign(old_nmse_blend=old.retrieval_75_nmse_25)
    size = CONFIG["fixed_candidate_sizes"][-1]
    expanded = measured.windows.query("panel=='all_holdout_8_windows' and candidate_count==@size").set_index("id")
    return f.assign(top1_expanded=expanded.top1)


def cohorts(frame):
    yield "all", frame
    yield "without_ref_long", frame.drop(index="ref_long")
    yield "recent", frame.loc[RECENT]
    yield "recent_without_G1", frame.loc[RECENT].drop(index="G1_24576")
    yield "competitive_all", frame[frame.official >= CONFIG["competitive_score_floor"]]


def validate(frame, anchors, measured):
    results, details = [], []
    for cohort, population in cohorts(frame):
        for fold in ("model", "family"):
            for method in METHODS:
                r, d = test_method(population, method, fold, anchors, measured)
                results.append(dict(cohort=cohort, fold=fold, estimator=name(method), **r))
                details.append(d.assign(cohort=cohort, fold=fold, estimator=name(method)))
    comparison = pd.DataFrame(results)
    recent = comparison.query("cohort=='recent' and fold=='model'").set_index("estimator")
    for m, expected in CONFIG["baseline_ols_recent_rmse"].items():
        np.testing.assert_allclose(recent.loc[m, "rmse"], expected, atol=1e-8, rtol=0)
    comparison.to_csv(OUTPUT / "estimators.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(OUTPUT / "out_of_sample.csv", index=False)
    return comparison


def omission_analysis(frame, anchors, measured, methods):
    rows = []
    for group, ids in (("all", frame.index), ("recent", RECENT)):
        population = frame.loc[ids]
        for omit in ids:
            for method in methods:
                r, _ = test_method(population.drop(omit), method, "model", anchors, measured, leave_pair=False)
                rows.append(dict(cohort=group, removed=omit, estimator=name(method), **r))
    pd.DataFrame(rows).to_csv(OUTPUT / "omissions.csv", index=False)


def full_candidates(frame, anchors, measured, methods):
    inventory = pd.read_csv(REPORT / "candidate_rankings.csv").set_index("id")
    screen = pd.read_csv(REPORT / "screen_horizons.csv").query("scene=='pooled' and paths=='all'")
    average = screen.groupby("id")[list(set(METRICS)-{"blend"})].mean()
    ranks = inventory.rename(columns={"blend_50": "blend"})
    for metric in average:
        ranks[metric] = average[metric]
    ranks["old_nmse_blend"] = ranks.retrieval_75_nmse_25
    ranks = ranks.join(pd.Series(KNOWN, name="known_official"))
    ranks["split_transfer_warning"] = (~ranks.eligible_for_confirmation
                                       | ~ranks.index.str.startswith(("F", "G", "nce8_", "ref_s1_")))
    ranks["retrieval_outside_recent_range"] = ranges(frame, ranks, ("top1",))
    summaries, long = [], []
    for method in methods:
        spec, _ = select_spec(frame, method, anchors)
        scored = pd.DataFrame(make_predictions(frame, ranks, spec, anchors, measured)).set_index("id")
        scores = []
        for omit in frame.index:
            train = frame.drop(omit)
            sub, _ = select_spec(train, method, anchors)
            scores.append(fit_model(train, sub, anchors).predict(ranks))
        scored["remove_one_min"] = np.min(scores, axis=0)
        scored["remove_one_max"] = np.max(scores, axis=0)
        long.append(scored.reset_index().assign(estimator=name(method)))
        summaries.append(scored[["estimate", "low80", "high80", "low95", "high95", "prediction_sd", "extrapolation",
                                "remove_one_min", "remove_one_max"]].add_prefix(f"{name(method)}_"))
    keys = ["artifact", "sha256", "known_official", "top1", "blend", "nmse", "action_top1", "eligible_for_confirmation",
            "split_transfer_warning", "retrieval_outside_recent_range"]
    result = ranks[keys].join(pd.concat(summaries, axis=1))
    # Simple candidate agreement diagnostic based on the displayed estimators.
    estimates = result[[f"{name(method)}_estimate" for method in methods]]
    result["estimator_min"] = estimates.min(axis=1)
    result["estimator_max"] = estimates.max(axis=1)
    result["estimator_spread"] = result.estimator_max-result.estimator_min
    result.sort_values("top1", ascending=False).to_csv(OUTPUT / "checkpoint_estimates.csv")
    pd.concat(long, ignore_index=True).to_csv(OUTPUT / "checkpoint_intervals.csv", index=False)


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    anchors = load_anchors()
    measured = Measurement()
    observed = read_inputs(measured)
    comparison = validate(observed, anchors, measured)
    primary = observed.loc[RECENT]
    alternatives = [MEAN, BAYES[0], BAYES[1], BASELINES[-1], ANCHORED[1], "nested_overall"]
    omission_analysis(observed, anchors, measured, [*alternatives, BASELINES[1], BASELINES[2]])
    full_candidates(primary, anchors, measured, alternatives)
    fits = {}
    for method in alternatives:
        spec, rmse = select_spec(primary, method, anchors)
        fit = fit_model(primary, spec, anchors)
        fits[name(method)] = {"spec": spec.name, "columns": list(spec.columns), "inner_rmse": rmse if np.isfinite(rmse) else None,
                              "coefficients": fit.coef.tolist(), "standardization_center": fit.center.tolist(),
                              "standardization_scale": fit.spread.tolist(), "residual_scale": fit.scale,
                              "prediction_df": fit.df, "prediction_design_covariance": fit.variance_matrix.tolist()}
    write_json(OUTPUT / "calibration_fits.json", {"training_population": RECENT, "fits": fits})
    print(comparison.query("cohort=='recent' and fold=='model'").sort_values("rmse")
          [["estimator","rmse","mae","bias","coverage95","choices"]].head(14).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
