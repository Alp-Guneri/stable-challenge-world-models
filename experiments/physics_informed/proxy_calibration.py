"""Compare local ranking proxies with a small set of official scores."""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats

from proxy_runs import CONFIG, REPORT, ROOT, STAGE, WORK, official_records, relative, screen_rows
from shared import write_json

KEYS = ["scene", "paths", "horizon"]
HORIZONS = {"+5": [5], "+10": [10], "+15": [15], "+20": [20], "+25": [25],
            "short": [5, 10], "late": [20, 25], "all": [5, 10, 15, 20, 25]}
SCENES = {"pooled": "", "red_wall": "_red", "green_maze": "_green"}
PRIMARY = CONFIG["preliminary_metrics"]
BENCHMARK = CONFIG["benchmark"]
PROXIES = CONFIG["proxies"]
CALIBRATION = ["all", "held_out", "recent", "recent_without_G1", "top5"]
ERRORS = ("nmse", "_rmse", "target_distance", "magnitude_error", "_q")


def feature_sign(name):
    if "cosine" in name or "margin" in name:
        return 1
    return -1 if any(term in name for term in ERRORS) else 1


def anchors(split):
    root = STAGE / "evaluation/screen" if split == "screen" else WORK / "standardized/confirm"
    return [pd.read_csv(root / anchor / "metrics.csv").set_index(KEYS)
            for anchor in ("floor", "reference_anchor")]


def ratio(value, low, high):
    span = high - low
    return (value - low) / span if np.isfinite(span) and abs(span) > 1e-10 else np.nan


def standard_metrics(directory, lo, hi):
    tab = pd.read_csv(directory / "metrics.csv").set_index(KEYS)
    for col in list(tab):
        if col.startswith("predicted_") and col.replace("predicted_", "encoded_") in tab:
            tab[col.replace("predicted_", "prediction_gap_")] = tab[col] - tab[col.replace("predicted_", "encoded_")]
    errors = [col for col in tab if col.endswith("_rmse") and "prediction_gap" not in col]
    all_rows, clear_rows = [tab.xs(path, level="paths") for path in ("all", "wall_clear")]
    counts = all_rows.windows - clear_rows.windows
    # RMSE for the complement, whenever the campaign reported both original groups.
    squares = (all_rows[errors].pow(2).mul(all_rows.windows, axis=0)
               - clear_rows[errors].pow(2).mul(clear_rows.windows, axis=0))
    complement = np.sqrt(squares.div(counts.where(counts >= 20), axis=0).clip(lower=0))
    complement["windows"] = counts
    complement["paths"] = "not_wall_clear"
    complement = complement.set_index("paths", append=True).reorder_levels(KEYS)
    tab = pd.concat([tab, complement])
    scaled = (tab[["top1", "motion_r2"]] - lo) / (hi - lo).where(hi-lo > 0)
    tab["blend"] = scaled.mean(axis=1, skipna=False)
    return tab.sort_index()


def features(tab, lo=None, hi=None):
    ignored = {"windows", "episodes", "motion_windows", "sufficient", "mixed_candidates", "within_candidates"}
    cols = [col for col in tab if col not in ignored and not col.endswith("_candidates")]
    out = {}
    for scene, suffix in SCENES.items():
        for paths in ("all", "wall_clear", "not_wall_clear"):
            for interval, horizons in HORIZONS.items():
                idx = [(scene, paths, h) for h in horizons]
                vals = tab.reindex(idx)[cols].mean(skipna=False)
                if "blend" in vals and lo is not None:
                    metrics = ["top1", "motion_r2"]
                    a, b = lo.reindex(idx).mean(skipna=False), hi.reindex(idx).mean(skipna=False)
                    vals["blend"] = np.mean([ratio(vals[m], a[m], b[m]) if b[m] > a[m] else np.nan for m in metrics])
                end = suffix
                if paths != "all":
                    end += "_" + paths
                if interval != "all":
                    end += "_" + interval
                out.update({f"{col}{end}": val for col, val in vals.items()})
    for col in ("top1", "nmse", "motion_r2", "predicted_velocity_mlp_rmse", "predicted_displacement_mlp_rmse"):
        if col in cols:
            out[f"{col}_late_minus_short"] = out[f"{col}_late"] - out[f"{col}_short"]
    return out


def cohort_data():
    mapping = list(official_records())
    lo, hi = anchors("screen")
    lo, hi = [f[["top1", "motion_r2"]] for f in (lo, hi)]
    official, candidates, horizons, diag_horizons, geometry, spectra, inventory = {}, {}, [], [], [], [], []
    records = {r["id"]: r for r in mapping}
    seen = set()
    for name, (directory, model, digest) in screen_rows().items():
        tab = standard_metrics(directory, lo, hi)
        summary = features(tab, lo, hi)
        duplicate = digest in seen
        seen.add(digest)
        eligible = name not in {"ref_long", "ref_wide", "R24", "perframe"}
        inventory.append({"id": name, "artifact": relative(model), "sha256": digest,
                          "screen_evaluation": relative(directory), "eligible_for_confirmation": eligible,
                          "duplicate_hash": duplicate, "existing_contract_check": (model.parent / "submission_passed.json").is_file()})
        horizons.append(tab.reset_index().assign(id=name))
        candidates[name] = summary
        if name not in records:
            continue
        extra = WORK / "diagnostics/screen" / name
        metadata = json.loads((extra / "diagnostic.json").read_text())
        if metadata != {"sha256": digest, "split": "screen", "windows": 668}:
            raise ValueError(f"diagnostic identity mismatch: {name}")
        dh = pd.read_csv(extra / "diagnostics.csv")
        geo = pd.read_csv(extra / "geometry.csv")
        hist = pd.read_csv(extra / "eigenspectrum.csv")
        diag_horizons.append(dh.assign(id=name))
        geometry.append(geo.assign(id=name))
        spectra.append(hist.assign(id=name))
        d = features(dh.set_index(KEYS))
        if not np.isclose(d["pooled_top1"], summary["top1"]):
            raise ValueError(f"diagnostic retrieval differs from campaign: {name}")
        for row in geo.to_dict("records"):
            suffix = SCENES[row.pop("scene")]
            d.update({f"geometry_{col}{suffix}": val for col, val in row.items() if col != "dimension"})
        official[name] = {**summary, **d, "official": records[name]["official"]}
    pd.DataFrame(mapping).to_csv(REPORT / "official_mapping.csv", index=False)
    pd.DataFrame(inventory).to_csv(REPORT / "inventory.csv", index=False)
    for name, values in (("screen_horizons", horizons), ("diagnostic_horizons", diag_horizons),
                         ("geometry", geometry), ("eigenspectrum", spectra)):
        pd.concat(values, ignore_index=True).to_csv(REPORT / f"{name}.csv", index=False)
    df = pd.DataFrame.from_dict(official, orient="index").rename_axis("id").loc[list(records)]
    df.to_csv(REPORT / "calibration_features.csv")
    return df, pd.DataFrame.from_dict(candidates, orient="index").rename_axis("id"), pd.DataFrame(inventory)


def subset(df, name):
    if name == "all":
        return df
    if name == "held_out":
        return df.drop(index="ref_long")
    recent = df.drop(index=["ref_long", "strong"])
    if name == "recent":
        return recent
    if name == "recent_without_G1":
        return recent.drop(index="G1_24576")
    return recent.nlargest(5, "official")


def correlations(x, y):
    if len(x) < 3 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return np.nan, np.nan, np.nan
    return np.corrcoef(x, y)[0, 1], rank_correlation(x, y), stats.kendalltau(x, y).statistic


def rank_correlation(x, y):
    if len(x) < 3 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return np.nan
    return np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1]


def affine(x, y, x_test, alpha=1.0):
    avg = x.mean()
    s = x.std()
    if s < 1e-12:
        return np.full(len(x_test), y.mean())
    z = (x-avg)/s
    slope = max(0, z @ (y-y.mean()) / (z @ z + alpha))
    return y.mean() + slope*(x_test-avg)/s


def metric_correlations(df):
    records, omitted = [], []
    for key in CALIBRATION:
        group = subset(df, key)
        y_all = group.official.to_numpy()
        for col in group.columns.drop("official"):
            values = group[col].to_numpy()
            finite = np.isfinite(values)
            x, y = values[finite]*feature_sign(col), y_all[finite]
            if len(x) < 4 or np.ptp(x) < 1e-12:
                continue
            r = correlations(x, y)
            loo, sensitivity = [], []
            for i, model in enumerate(group.index[finite]):
                mask = np.arange(len(x)) != i
                loo.append(affine(x[mask], y[mask], x[i:i+1])[0])
                s = rank_correlation(x[mask], y[mask])
                sensitivity.append(s)
                if key == "recent" or col in PRIMARY:
                    omitted.append(dict(cohort=key, metric=col, removed=model, spearman=s))
            delta = np.asarray(loo)-y
            usable = np.asarray(sensitivity)[np.isfinite(sensitivity)]
            records.append(dict(cohort=key, metric=col, n=len(x), direction=feature_sign(col),
                                pearson=r[0], spearman=r[1], kendall=r[2],
                                exploratory_loo_mae=np.abs(delta).mean(), exploratory_loo_rmse=np.sqrt((delta**2).mean()),
                                omit_min=min(usable, default=np.nan), omit_max=max(usable, default=np.nan)))
    result = pd.DataFrame(records)
    result.to_csv(REPORT / "correlations.csv", index=False)
    pd.DataFrame(omitted).to_csv(REPORT / "metric_omissions.csv", index=False)
    return result


def normalizers():
    lo, hi = anchors("screen")
    f, r = features(lo), features(hi)
    fields = set().union(*(p.keys() for p in PROXIES.values()))
    result = {}
    for col in sorted(fields):
        base, anchor = float(f[col]), float(r[col])
        if not (np.isfinite(base) and np.isfinite(anchor) and (anchor-base)*feature_sign(col) > 0):
            raise ValueError(f"bad anchor for {col}")
        result[col] = [base, anchor]
    return result


def proxy_scores(data, norms):
    result = {}
    for key, weights in PROXIES.items():
        result[key] = sum(weight*(data[col]-norms[col][0])/(norms[col][1]-norms[col][0])
                          for col, weight in weights.items())
    # Historic 50/50 is always calibrated with anchors for the evaluation split.
    result["blend_50"] = data["blend"]
    return pd.DataFrame(result, index=data.index)


def predictions(train, test, proxy):
    if proxy == "mean":
        return np.full(len(test), train.official.mean())
    return affine(train[proxy].to_numpy(), train.official.to_numpy(), test[proxy].to_numpy())


def pairwise(train, proxy):
    y = train.official.to_numpy()
    if proxy == "mean":
        return 0.5
    x = train[proxy].to_numpy()
    outcomes = []
    for i, j in itertools.combinations(range(len(train)), 2):
        keep = np.ones(len(x), bool)
        keep[[i, j]] = False
        pred = affine(x[keep], y[keep], x[[i,j]])
        diff = (pred[0]-pred[1]) * (y[i]-y[j])
        outcomes.append(1 if diff > 1e-12 else 0 if diff < -1e-12 else 0.5)
    return np.mean(outcomes)


def choose_inside(training):
    # Nested selection is deliberately limited to a few fixed definitions, with retrieval first on ties.
    if len(training) < 3:
        return "retrieval"
    options = ["retrieval", "within_retrieval", "late_retrieval", "retrieval_75_motion_25",
               "retrieval_75_nmse_25", "retrieval_75_action_25", "retrieval_75_velocity_25"]
    return max(options, key=lambda p: pairwise(training, p))


def validation(scores, official):
    scores = scores.join(official[["official"]])
    families = {r["id"]: r["family"] for r in CONFIG["official"]}
    rows, held = [], []
    for label in CALIBRATION:
        group = subset(scores, label)
        for kind in ("model", "family"):
            groups = [[i] for i in group.index] if kind == "model" else [
                [i for i in group.index if families[i] == f] for f in sorted({families[i] for i in group.index})]
            for proxy in ["mean", *PROXIES, "nested_selection"]:
                out = {}
                for ids in groups:
                    train, test = group.drop(ids), group.loc[ids]
                    selected = choose_inside(train) if proxy == "nested_selection" else proxy
                    for name, pred in zip(ids, predictions(train, test, selected)):
                        out[name] = pred
                        held.append(dict(cohort=label, fold=kind, proxy=proxy, id=name, held_out=";".join(ids),
                                         selected=selected, prediction=pred, official=test.loc[name, "official"]))
                y = group.official.to_numpy()
                p = pd.Series(out).reindex(group.index).to_numpy()
                error = p-y
                top_true = set(group.official.nlargest(3).index)
                top_pred = set(pd.Series(out).nlargest(3).index)
                pair_score = np.nan
                if kind == "model":
                    if proxy != "nested_selection":
                        pair_score = pairwise(group, proxy)
                    else:
                        wins = []
                        for ids in itertools.combinations(group.index, 2):
                            tr, te = group.drop(list(ids)), group.loc[list(ids)]
                            a, b = predictions(tr, te, choose_inside(tr))
                            value = (a-b) * (te.official.iloc[0]-te.official.iloc[1])
                            wins.append(1 if value > 1e-12 else 0 if value < -1e-12 else .5)
                        pair_score = np.mean(wins)
                r = correlations(p, y)
                rows.append(dict(cohort=label, fold=kind, proxy=proxy, n=len(y),
                                 rmse=np.sqrt((error**2).mean()), mae=np.abs(error).mean(),
                                 oof_spearman=r[1], oof_kendall=r[2], leave_pair_out_accuracy=pair_score,
                                 top3_overlap=len(top_true & top_pred), oof_winner=pd.Series(out).idxmax(),
                                 correct_oof_winner=pd.Series(out).idxmax() == group.official.idxmax()))
    pd.DataFrame(held).to_csv(REPORT / "held_out_predictions.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(REPORT / "validation.csv", index=False)
    return result


def freeze(candidates, inventory, norms, validation_rows):
    scores = proxy_scores(candidates, norms)
    ranks = scores.rank(ascending=False, method="min").astype("Int64").add_prefix("rank_")
    physical = ["top1", "top1_late", "top1_within", "motion_r2", "nmse", "action_top1",
                "predicted_velocity_mlp_rmse_green", "predicted_displacement_mlp_rmse_green",
                "predicted_displacement_mlp_rmse_red"]
    result = inventory.set_index("id").join(scores).join(ranks).join(candidates[physical])
    result.sort_values("retrieval", ascending=False).to_csv(REPORT / "candidate_rankings.csv")

    # Prioritize interpretable fixed approaches and require agreement across the recent and clean cohorts.
    vv = validation_rows.set_index(["cohort", "fold", "proxy"])
    proxies = ["retrieval", "within_retrieval", "late_retrieval", "retrieval_75_nmse_25",
               "retrieval_75_action_25", "retrieval_75_velocity_25", "retrieval_75_motion_25"]
    selected = "retrieval"
    for proxy in proxies[1:]:
        def improvement(c):
            return (vv.loc[(c, "model", proxy), "leave_pair_out_accuracy"] -
                    vv.loc[(c, "model", "retrieval"), "leave_pair_out_accuracy"])
        family_error = vv.loc[("recent", "family", proxy), "mae"]
        base_error = vv.loc[("recent", "family", "retrieval"), "mae"]
        if all(improvement(c) > 0 for c in ("recent", "held_out", "recent_without_G1")) and family_error <= base_error:
            if selected == "retrieval" or vv.loc[("recent", "model", proxy), "leave_pair_out_accuracy"] > vv.loc[
                    ("recent", "model", selected), "leave_pair_out_accuracy"]:
                selected = proxy
    shortlist = ["retrieval", "late_retrieval", "retrieval_75_nmse_25", "blend_50"]
    if selected not in shortlist:
        shortlist.insert(0, selected)
    eligible = result[result.eligible_for_confirmation & ~result.duplicate_hash]
    scored = {item["id"] for item in CONFIG["official"]}
    challengers = eligible[~eligible.index.isin(scored)]
    # Include the best unsubmitted model by each shortlist proxy and the best F2 continuation by the final proxy.
    finalists = list(dict.fromkeys([challengers[p].idxmax() for p in shortlist]))
    continuations = [f"F2_{s}" for s in CONFIG["continuation_steps"]]
    if not set(continuations) <= set(challengers.index):
        raise ValueError("missing continuation screens")
    finalists.append(challengers.loc[continuations, selected].idxmax())
    controls = [BENCHMARK, "G2_24576", "G5_24576", "G6_24576", "F3_24576", "nce8_s0_24576", "F2_24576"]
    ids = list(dict.fromkeys(finalists + controls))
    entries = [{"id": name, "artifact": result.loc[name, "artifact"], "sha256": result.loc[name, "sha256"]}
               for name in ids]
    from shared import ANCHORS
    from proxy_runs import sha
    entries += [{"id": name, "artifact": relative(path), "sha256": sha(path)} for name, path in ANCHORS.items()]
    frozen = {"recommended": selected, "shortlist_proxies": shortlist, "normalizers": norms, "definitions": PROXIES,
              "rule": "Prefer retrieval. Alternatives must improve held-out pair ranking in recent, clean and recent excluding G1, without increasing recent leave-family-out MAE.",
              "finalists": list(dict.fromkeys(finalists)), "controls": controls, "confirmation": entries,
              "submission_rule": "Consider unsubmitted finalists only. Require better final proxy on screening and confirmation, positive confirmation paired retrieval interval versus F5, competitive short/late ranking and no important physical regression. Compare the training seed and architecture controls."}
    path = REPORT / "frozen_selection.json"
    if path.exists():
        if json.loads(path.read_text()) != frozen:
            raise ValueError("selection has already been frozen with different contents")
    else:
        write_json(path, frozen)
    return frozen


def paired_confirmation(test, baseline, metric, cohort, horizons):
    with np.load(test) as a, np.load(baseline) as b:
        for key in ("episode", "scene"):
            np.testing.assert_array_equal(a[key], b[key])
        use = np.ones(len(a["scene"]), bool) if cohort is None else a["scene"] == cohort
        scene = a["scene"][use]
        episode, inv = np.unique(a["episode"][use], return_inverse=True)
        count = np.bincount(inv)
        rng = np.random.default_rng(61427)
        draws = np.zeros((10000, len(episode)), int)
        for s in np.unique(scene):
            idx = np.isin(episode, a["episode"][use][scene == s])
            m = idx.sum()
            draws[:, idx] = rng.multinomial(m, np.full(m, 1/m), size=len(draws))
        sizes = (draws @ count)[:, None]
        def score(source):
            values = source[metric][use][:, horizons]
            sums = np.vstack([np.bincount(inv, weights=c) for c in values.T]).T
            avg = (draws @ sums) / sizes
            return (np.sqrt(avg) if metric.endswith("squared_error") else avg).mean(1)
        return np.quantile(score(a)-score(b), [0.025, 0.975])


def confirmation(frozen):
    low, high = [d[["top1", "motion_r2"]] for d in anchors("confirm")]
    directory = WORK / "standardized/confirm"
    features_by_id, horizons, intervals = {}, [], []
    for row in frozen["confirmation"]:
        name = row["id"]
        meta = json.loads((directory / name / "evaluation.json").read_text())
        if meta["split"] != "confirm" or row["sha256"] != meta["sha256"]:
            raise ValueError(f"confirmation provenance mismatch: {name}")
        tab = standard_metrics(directory / name, low, high)
        horizons.append(tab.reset_index().assign(id=name))
        features_by_id[name] = features(tab, low, high)
        if name in {"floor", "reference_anchor", BENCHMARK}:
            continue
        for scene, s in [("pooled", None), ("red_wall", 0), ("green_maze", 1)]:
            for metric in ("retrieval_hits", "within_retrieval_hits", "displacement_squared_error", "velocity_squared_error"):
                for label, h in [("all", list(range(5))), ("late", [3, 4])]:
                    lower, upper = paired_confirmation(directory / name / "details.npz",
                                                       directory / BENCHMARK / "details.npz", metric, s, h)
                    intervals.append(dict(id=name, scene=scene, metric=metric, horizon=label, low=lower, high=upper))
    pd.concat(horizons, ignore_index=True).to_csv(REPORT / "confirmation_horizons.csv", index=False)
    bootstrap = pd.DataFrame(intervals)
    bootstrap.to_csv(REPORT / "confirmation_paired_intervals.csv", index=False)
    f = pd.DataFrame.from_dict(features_by_id, orient="index").rename_axis("id")
    physical = ["top1", "top1_late", "top1_within", "nmse", "motion_r2", "action_top1",
                "predicted_velocity_mlp_rmse_green", "predicted_displacement_mlp_rmse_green",
                "predicted_displacement_mlp_rmse_red"]
    scores = proxy_scores(f, frozen["normalizers"]).join(f[physical])
    scores = scores.drop(["floor","reference_anchor"]).sort_values(frozen["recommended"], ascending=False)
    scores.to_csv(REPORT / "confirmation_rankings.csv")
    return scores, bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["screen", "select", "correlate", "confirm"])
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    if args.phase in ("screen", "select", "correlate"):
        if args.phase == "screen":
            observed, candidates, inventory = cohort_data()
        else:
            observed = pd.read_csv(REPORT / "calibration_features.csv").set_index("id")
        if args.phase == "correlate":
            metric_correlations(observed)
            return
        if args.phase == "select":
            inventory = pd.read_csv(REPORT / "inventory.csv")
            lo, hi = [f[["top1", "motion_r2"]] for f in anchors("screen")]
            all_rows = pd.read_csv(REPORT / "screen_horizons.csv")
            records = {name: features(rows.drop(columns="id").set_index(KEYS), lo, hi)
                       for name, rows in all_rows.groupby("id", sort=False)}
            candidates = pd.DataFrame.from_dict(records, orient="index").rename_axis("id")
        norms = normalizers()
        validation_rows = validation(proxy_scores(observed, norms), observed)
        frozen = freeze(candidates, inventory, norms, validation_rows)
        print(json.dumps(frozen, indent=2))
        if args.phase == "screen":
            metric_correlations(observed)
    else:
        frozen = json.loads((REPORT / "frozen_selection.json").read_text())
        print(confirmation(frozen)[0].round(4).to_string())


if __name__ == "__main__":
    main()
