"""Train, calibrate, choose the decision rule, backtest, and save the artifacts.

Real data:       python -m creditroa.train --data data/accepted_2007_to_2018Q4.csv.gz
Quick test:      python -m creditroa.train --synthetic 60000
With LC pricing: add --use-lc-pricing   (feeds LC's grade and rate to the model)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from .data import bureau_coverage, feature_lists, load_raw, prepare, time_split  # noqa: E402
from .decision import (ProfitModel, ReturnCalibrator, approve_all, choose_hurdle,  # noqa: E402
                       policy_table)
from .metrics import (gap_by_group, reliability_table, return_calibration_summary,  # noqa: E402
                      return_reliability, score_all)
from .models import IsotonicCalibrator, ScoringModel, build_glm, build_xgb  # noqa: E402
from .synthetic import make_synthetic  # noqa: E402


def load_prepared(args) -> tuple[pd.DataFrame, str]:
    if args.synthetic:
        return prepare(make_synthetic(args.synthetic, seed=0)), f"synthetic ({args.synthetic:,} raw rows)"
    path = Path(args.data)
    # the cache name includes a short hash of the column list, so adding columns
    # in config.py makes a fresh cache instead of silently reusing an old one
    import hashlib
    tag = hashlib.md5(",".join(C.RAW_COLUMNS).encode()).hexdigest()[:8]
    cache = C.DATA_DIR / f"prepared_{path.name.split('.')[0]}_{tag}.parquet"
    if path.suffix == ".parquet":
        return pd.read_parquet(path), str(path)
    if cache.exists() and not args.nrows:
        print(f"[data] using cached {cache}")
        return pd.read_parquet(cache), str(path)
    t = time.time()
    raw = load_raw(path, nrows=args.nrows)
    print(f"[data] read {len(raw):,} rows in {time.time() - t:.0f}s")
    d = prepare(raw)
    if not args.nrows:
        d.to_parquet(cache)
        print(f"[data] cached prepared data to {cache}")
    return d, str(path)


def plot_reliability(y, curves: dict, path: Path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hi = 0
    for name, p in curves.items():
        t = reliability_table(y, p, 10)
        ax.plot(t["p_mean"], t["y_rate"], marker="o", label=name)
        hi = max(hi, t["p_mean"].max(), t["y_rate"].max())
    ax.plot([0, hi], [0, hi], "k--", lw=1, label="perfect calibration")
    ax.set_xlabel("average predicted default probability (bin)")
    ax.set_ylabel("observed default rate (bin)")
    ax.set_title("Reliability on the test year")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_return_reliability(curves: dict, path: Path):
    """curves: name -> (predicted E[r], realized return)"""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    lo, hi = 0, 0
    for name, (er, r) in curves.items():
        t = return_reliability(er, r, 10)
        ax.plot(t["er_mean"], t["r_mean"], marker="o", label=name)
        lo = min(lo, t["er_mean"].min(), t["r_mean"].min())
        hi = max(hi, t["er_mean"].max(), t["r_mean"].max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect calibration")
    ax.set_xlabel("average predicted return E[r] (bin)")
    ax.set_ylabel("average realized return (bin)")
    ax.set_title("Return calibration on the test year")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_frontier(tables: dict, base: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, t in tables.items():
        t = t[t["approval_rate"] >= 0.05]  # tiny approved sets are pure noise
        axes[0].plot(t["approval_rate"], t["roa"], label=name)
        axes[1].plot(t["approval_rate"], t["net_profit"] / 1e6, label=name)
    axes[0].axhline(base["roa"], color="grey", ls=":", label="approve all")
    axes[1].axhline(base["net_profit"] / 1e6, color="grey", ls=":", label="approve all")
    axes[0].set_ylabel("ROA = realized profit / amount lent")
    axes[1].set_ylabel("net profit after cost of funds ($M)")
    for ax in axes:
        ax.set_xlabel("approval rate")
        ax.legend(fontsize=8)
    fig.suptitle("Test-year backtest: decline the loans with the lowest expected return")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="Lending Club csv / csv.gz / prepared parquet")
    ap.add_argument("--synthetic", type=int, help="use N synthetic rows instead")
    ap.add_argument("--nrows", type=int, help="read only the first N rows (quick look)")
    ap.add_argument("--use-lc-pricing", action="store_true")
    ap.add_argument("--min-approval", type=float, default=0.5)
    ap.add_argument("--bureau", action="store_true",
                    help="add credit-report fields (acc_open_past_24mths, bc_util, ...)")
    ap.add_argument("--train-start", help="first issue date used for training, e.g. 2012-01-01. "
                    "With --bureau the default is the first year where a typical bureau field is >= 90%% present")
    ap.add_argument("--monotone", action="store_true",
                    help="XGBoost monotone constraints (directions in config.MONOTONE)")
    ap.add_argument("--deploy-refit", action="store_true",
                    help="after evaluating, refit the chosen model on train+valid and "
                         "calibrate it on the test year, for serving")
    ap.add_argument("--cost-of-funds", type=float, default=C.ANNUAL_COST_OF_FUNDS,
                    help="annual cost of the money lent, e.g. 0.04 = 4%% a year")
    ap.add_argument("--xgb-trees", type=int, default=600)
    ap.add_argument("--models-dir", default=str(C.MODELS_DIR))
    ap.add_argument("--reports-dir", default=str(C.REPORTS_DIR))
    args = ap.parse_args(argv)
    if not (args.data or args.synthetic):
        ap.error("give --data PATH or --synthetic N")

    models_dir, reports_dir = Path(args.models_dir), Path(args.reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. data -----------------------------------------------------------
    d, source = load_prepared(args)
    train, valid, test = time_split(d)
    coverage = None
    if args.bureau:
        coverage = bureau_coverage(d)
        coverage.to_csv(reports_dir / "bureau_coverage.csv")
        print("[bureau] share of bureau fields present, by year: " +
              ", ".join(f"{y}: {v:.0%}" for y, v in coverage["typical"].items()))
        if not args.train_start:
            good = coverage.index[coverage["typical"] >= 0.9]
            if len(good):
                args.train_start = f"{int(good.min())}-01-01"
    if args.train_start:
        train = train[train["issue_d"] >= pd.Timestamp(args.train_start)].reset_index(drop=True)
        print(f"[split] training starts {args.train_start}")
    print(f"[split] train {len(train):,} | valid {len(valid):,} | test {len(test):,}")
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        if len(part) < 200 or part["y"].nunique() < 2:
            raise SystemExit(f"[split] {name} is too small or has one class: check the data/date ranges")
    num, cat = feature_lists(args.use_lc_pricing, args.bureau)

    # 2. fit both models on the training years --------------------------
    results, scorers = {}, {}
    builders = {"glm": lambda: build_glm(num, cat),
                "xgb": lambda: build_xgb(num, cat, args.xgb_trees, args.monotone)}
    for name, builder in builders.items():
        t = time.time()
        pipe = builder().fit(train[num + cat], train["y"])
        raw = ScoringModel(pipe, None, num, cat, name)
        # 3. calibrate on the validation year (later than training) -------
        cal = IsotonicCalibrator().fit(raw.predict_raw(valid), valid["y"])
        scorers[name] = ScoringModel(pipe, cal, num, cat, name).set_background(
            train.sample(min(50000, len(train)), random_state=C.RANDOM_STATE))
        results[name] = {
            "fit_seconds": round(time.time() - t, 1),
            "valid_raw": score_all(valid["y"], raw.predict_raw(valid)),
            "test_raw": score_all(test["y"], raw.predict_raw(test)),
            "test_calibrated": score_all(test["y"], scorers[name].predict(test)),
        }
        r = results[name]
        print(f"[{name}] test AUC {r['test_calibrated']['auc']:.3f} | "
              f"ECE raw {r['test_raw']['ece']:.4f} -> calibrated {r['test_calibrated']['ece']:.4f}")

    # 4. decision layer --------------------------------------------------
    profit_model = ProfitModel().fit(train)
    cost = args.cost_of_funds * C.CAPITAL_YEARS  # per dollar lent, over the loan's life
    print(f"[decision] cost of funds {args.cost_of_funds:.1%}/yr x {C.CAPITAL_YEARS} yr = "
          f"{cost:.3f} per dollar lent (the ideal hurdle if p is calibrated)")
    base_test = approve_all(test, cost)
    tables, decisions, ret_cal, ret_curves, ret_calibrators = {}, {}, {}, {}, {}
    for name, sm in scorers.items():
        er_valid = profit_model.expected_return(sm.predict(valid), valid["int_rate"])
        er_test = profit_model.expected_return(sm.predict(test), test["int_rate"])
        # calibrate E[r] on the validation year, weighting loans by amount
        rcal = ReturnCalibrator().fit(er_valid, valid["realized_return"], valid["funded_amnt"])
        ret_calibrators[name] = rcal
        er_valid_c, er_test_c = rcal.transform(er_valid), rcal.transform(er_test)
        h = choose_hurdle(policy_table(valid, er_valid_c, cost), args.min_approval)
        tables[name] = policy_table(test, er_test_c, cost)
        row = tables[name].iloc[(tables[name]["hurdle"] - h).abs().argmin()]
        decisions[name] = {"hurdle": h, **{k: float(row[k]) for k in
                           ["approval_rate", "default_rate", "total_profit", "roa",
                            "net_profit", "net_roa"]}}
        print(f"[{name}] hurdle {h:+.4f} (ideal {cost:.4f}): approve {row['approval_rate']:.1%}, "
              f"net ROA {row['net_roa']:+.4f} vs approve-all {base_test['net_roa']:+.4f}, "
              f"net profit {row['net_profit'] / 1e6:,.1f}M vs {base_test['net_profit'] / 1e6:,.1f}M")
        # return calibration: is E[r], the number the decision uses, right?
        ret_cal[name] = {
            "valid": return_calibration_summary(er_valid, valid["realized_return"]),
            "test": return_calibration_summary(er_test, test["realized_return"]),
            "valid_bins": return_reliability(er_valid, valid["realized_return"]).to_dict("records"),
            "valid_low_er_gap_by_grade": gap_by_group(er_valid, valid["realized_return"],
                                                      valid["grade"]).to_dict("records"),
            "test_after_calibration": return_calibration_summary(er_test_c, test["realized_return"]),
        }
        ret_curves[f"{name} raw"] = (er_test, test["realized_return"])
        ret_curves[f"{name} calibrated"] = (er_test_c, test["realized_return"])
        rv = ret_cal[name]["valid"]
        print(f"[{name}] return calibration (valid): realized = {rv['intercept']:+.4f} + "
              f"{rv['slope']:.3f} * E[r], mean gap {rv['mean_gap']:+.4f}")
        rt = ret_cal[name]["test_after_calibration"]
        print(f"[{name}] after E[r] calibration (test): realized = {rt['intercept']:+.4f} + "
              f"{rt['slope']:.3f} * E[r], mean gap {rt['mean_gap']:+.4f}")

    # 5. pick the served model by VALIDATION log loss (never by test) ----
    best = min(scorers, key=lambda n: results[n]["valid_raw"]["log_loss"])

    # 6. which features drive the served model (mean |contribution|) ----
    sample = test.sample(min(20000, len(test)), random_state=C.RANDOM_STATE)
    contrib = scorers[best].contributions(sample)
    importance = contrib.abs().mean().sort_values(ascending=False)
    direction = {f: float(np.corrcoef(sample[f].astype(float).fillna(sample[f].astype(float).median()),
                                      contrib[f])[0, 1])
                 if f in sample and pd.api.types.is_numeric_dtype(sample[f]) and sample[f].nunique() > 1
                 else None for f in importance.index[:15]}

    # 7. save -----------------------------------------------------------
    bundle = {"scorer": scorers[best], "profit_model": profit_model,
              "return_calibrator": ret_calibrators[best], "hurdle": decisions[best]["hurdle"]}
    deployment = None
    if args.deploy_refit:
        # Evaluation is done; the numbers above stay the honest ones. For serving,
        # roll the window forward: fit on train+valid, calibrate on the newest year.
        full = pd.concat([train, valid], ignore_index=True)
        pipe = builders[best]().fit(full[num + cat], full["y"])
        raw = ScoringModel(pipe, None, num, cat, best)
        dep = ScoringModel(pipe, IsotonicCalibrator().fit(raw.predict_raw(test), test["y"]), num, cat, best)
        dep.set_background(full.sample(min(50000, len(full)), random_state=C.RANDOM_STATE))
        pm_dep = ProfitModel().fit(full)
        er = pm_dep.expected_return(dep.predict(test), test["int_rate"])
        rc_dep = ReturnCalibrator().fit(er, test["realized_return"], test["funded_amnt"])
        h_dep = choose_hurdle(policy_table(test, rc_dep.transform(er), cost), args.min_approval)
        bundle = {"scorer": dep, "profit_model": pm_dep, "return_calibrator": rc_dep, "hurdle": h_dep}
        deployment = {"fit_on": f"{full['issue_d'].min():%Y-%m} to {full['issue_d'].max():%Y-%m} ({len(full):,} loans)",
                      "calibrated_on": f"{test['issue_d'].min():%Y-%m} to {test['issue_d'].max():%Y-%m}",
                      "hurdle": h_dep}
        print(f"[deploy] refit {best} on {deployment['fit_on']}, calibrated on {deployment['calibrated_on']}, "
              f"hurdle {h_dep:+.4f}")
    joblib.dump(bundle, models_dir / "model.joblib")
    meta = {
        "model_name": best,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source,
        "synthetic": bool(args.synthetic),
        "use_lc_pricing": args.use_lc_pricing,
        "use_bureau": args.bureau,
        "train_start": args.train_start,
        "numeric_features": num, "categorical_features": cat,
        "split": {"train_end": C.TRAIN_END, "valid_end": C.VALID_END, "test_end": C.TEST_END,
                  "n_train": len(train), "n_valid": len(valid), "n_test": len(test)},
        "profit_model": profit_model.to_dict(),
        "hurdle": bundle["hurdle"],
        "monotone": args.monotone,
        "deployment": deployment,
        "importance": [{"feature": f, "mean_abs_contribution": float(v), "corr_with_value": direction.get(f)}
                       for f, v in importance.head(15).items()],
        "cost_of_funds_annual": args.cost_of_funds,
        "cost_per_dollar": cost,
        "metrics": results, "decisions_test": decisions, "approve_all_test": base_test,
        "return_calibration": ret_cal,
    }
    (models_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    # 7. reports --------------------------------------------------------
    curves = {}
    for n, sm in scorers.items():
        curves[f"{n} raw"] = sm.predict_raw(test)
        curves[f"{n} calibrated"] = sm.predict(test)
    plot_reliability(test["y"], curves, reports_dir / "reliability.png")
    plot_frontier(tables, base_test, reports_dir / "roa_frontier.png")
    plot_return_reliability(ret_curves, reports_dir / "return_reliability.png")
    for n, t in tables.items():
        t.to_csv(reports_dir / f"policy_table_{n}.csv", index=False)
    write_report(meta, reports_dir / "report.md")
    print(f"[done] served model: {best}. Artifacts in {models_dir}, reports in {reports_dir}")
    return meta


def write_report(meta: dict, path: Path):
    m, dec, base = meta["metrics"], meta["decisions_test"], meta["approve_all_test"]
    lines = [
        "# Results",
        "",
        f"Data: {meta['data_source']}" + ("  \n**Synthetic data: these numbers say nothing about real credit risk.**" if meta["synthetic"] else ""),
        f"Split (36-month loans): train to {meta['split']['train_end']} ({meta['split']['n_train']:,}), "
        f"valid to {meta['split']['valid_end']} ({meta['split']['n_valid']:,}), "
        f"test to {meta['split']['test_end']} ({meta['split']['n_test']:,}).",
        f"LC pricing features used: {meta['use_lc_pricing']}. Bureau features used: {meta['use_bureau']}"
        + (f" (training from {meta['train_start']})" if meta["train_start"] else "")
        + f". Monotone constraints: {meta['monotone']}",
        "",
        "## Probability of default, test year",
        "",
        "| model | AUC | Brier | log loss | ECE raw | ECE calibrated | mean pred | default rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, r in m.items():
        c, raw = r["test_calibrated"], r["test_raw"]
        lines.append(f"| {n} | {c['auc']:.3f} | {c['brier']:.4f} | {c['log_loss']:.4f} | "
                     f"{raw['ece']:.4f} | {c['ece']:.4f} | {c['mean_pred']:.3f} | {c['default_rate']:.3f} |")
    lines += [
        "",
        "## Decision rule, test year backtest (realized profit)",
        "",
        f"Cost of funds: {meta['cost_of_funds_annual']:.1%} a year, "
        f"= {meta['cost_per_dollar']:.3f} per dollar lent (ideal hurdle if p is calibrated).",
        "",
        "| policy | hurdle | approval rate | default rate | ROA | net ROA | total profit | net profit |",
        "|---|---|---|---|---|---|---|---|",
        f"| approve all | | 100% | {base['default_rate']:.3f} | {base['roa']:.4f} | {base['net_roa']:+.4f} | "
        f"{base['total_profit']:,.0f} | {base['net_profit']:,.0f} |",
    ]
    for n, dd in dec.items():
        lines.append(f"| {n} | {dd['hurdle']:+.4f} | {dd['approval_rate']:.1%} | {dd['default_rate']:.3f} | "
                     f"{dd['roa']:.4f} | {dd['net_roa']:+.4f} | {dd['total_profit']:,.0f} | {dd['net_profit']:,.0f} |")
    pm = meta["profit_model"]
    lines += [
        "",
        f"Profit model (fit on train): r_good = {pm['a']:.4f} + {pm['b']:.5f} * int_rate, r_bad = {pm['r_bad']:.4f}",
        f"Served model: **{meta['model_name']}** (chosen by validation log loss), hurdle {meta['hurdle']:+.4f}",
        (f"Served model refit on {meta['deployment']['fit_on']} and calibrated on "
         f"{meta['deployment']['calibrated_on']}; all numbers in this report come from the evaluation run."
         if meta["deployment"] else ""),
        "",
    ]
    rc = meta["return_calibration"]
    lines += [
        "## Return calibration (is E[r] right?)",
        "",
        "Line fit: realized return = a + b * E[r]. Perfect: a = 0, b = 1.",
        "Rows marked 'valid' and 'test' use the raw E[r]. 'test, calibrated' uses E[r] after the",
        "isotonic map fit on the validation year (the hurdle and the decisions above use this one).",
        "",
        "| model | period | a | b | mean E[r] | mean realized | mean gap |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, d in rc.items():
        for period, key in (("valid", "valid"), ("test", "test"), ("test, calibrated", "test_after_calibration")):
            x = d[key]
            lines.append(f"| {n} | {period} | {x['intercept']:+.4f} | {x['slope']:.3f} | "
                         f"{x['mean_predicted']:+.4f} | {x['mean_realized']:+.4f} | {x['mean_gap']:+.4f} |")
    best = meta["model_name"]
    lines += [
        "",
        f"Validation bins for **{best}** (sorted by E[r], gap = realized - predicted):",
        "",
        "| bin | mean E[r] | mean realized | gap | loans |",
        "|---|---|---|---|---|",
    ]
    for b in rc[best]["valid_bins"]:
        lines.append(f"| {int(b['bin']) + 1} | {b['er_mean']:+.4f} | {b['r_mean']:+.4f} | {b['gap']:+.4f} | {int(b['n']):,} |")
    lines += [
        "",
        f"Missing-information check for **{best}**: among the 20% of validation loans with the "
        "lowest E[r], the gap by Lending Club grade. If LC knew good things our model cannot see, "
        "the gap is larger for the better grades.",
        "",
        "| LC grade | loans | mean E[r] | mean realized | gap |",
        "|---|---|---|---|---|",
    ]
    for g in rc[best]["valid_low_er_gap_by_grade"]:
        lines.append(f"| {g['group']} | {int(g['n']):,} | {g['er_mean']:+.4f} | {g['r_mean']:+.4f} | {g['gap']:+.4f} |")
    lines += [
        "",
        "## What drives the served model",
        "",
        "Mean absolute contribution to the log-odds of default on 20,000 test loans "
        "(TreeSHAP for XGBoost, coefficient x value for the GLM). The last column is the "
        "correlation between the feature value and its contribution: + means a higher value "
        "raises predicted risk.",
        "",
        "| feature | mean abs contribution | direction |",
        "|---|---|---|",
    ]
    for f in meta["importance"]:
        d = f["corr_with_value"]
        lines.append(f"| {f['feature']} | {f['mean_abs_contribution']:.4f} | "
                     f"{'' if d is None else f'{d:+.2f}'} |")
    lines += [
        "",
        "![reliability](reliability.png)",
        "",
        "![return reliability](return_reliability.png)",
        "",
        "![frontier](roa_frontier.png)",
    ]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
