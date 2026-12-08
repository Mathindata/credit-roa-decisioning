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
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from .data import feature_lists, load_raw, prepare, time_split  # noqa: E402
from .decision import ProfitModel, approve_all, choose_hurdle, policy_table  # noqa: E402
from .metrics import reliability_table, score_all  # noqa: E402
from .models import IsotonicCalibrator, ScoringModel, build_glm, build_xgb  # noqa: E402
from .synthetic import make_synthetic  # noqa: E402


def load_prepared(args) -> tuple[pd.DataFrame, str]:
    if args.synthetic:
        return prepare(make_synthetic(args.synthetic, seed=0)), f"synthetic ({args.synthetic:,} raw rows)"
    path = Path(args.data)
    cache = C.DATA_DIR / f"prepared_{path.name.split('.')[0]}.parquet"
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


def plot_frontier(tables: dict, base: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, t in tables.items():
        t = t[t["approval_rate"] >= 0.05]  # tiny approved sets are pure noise
        axes[0].plot(t["approval_rate"], t["roa"], label=name)
        axes[1].plot(t["approval_rate"], t["total_profit"] / 1e6, label=name)
    axes[0].axhline(base["roa"], color="grey", ls=":", label="approve all")
    axes[1].axhline(base["total_profit"] / 1e6, color="grey", ls=":", label="approve all")
    axes[0].set_ylabel("ROA = realized profit / amount lent")
    axes[1].set_ylabel("total realized profit ($M)")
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
    print(f"[split] train {len(train):,} | valid {len(valid):,} | test {len(test):,}")
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        if len(part) < 200 or part["y"].nunique() < 2:
            raise SystemExit(f"[split] {name} is too small or has one class: check the data/date ranges")
    num, cat = feature_lists(args.use_lc_pricing)

    # 2. fit both models on the training years --------------------------
    results, scorers = {}, {}
    for name, builder in [("glm", lambda: build_glm(num, cat)),
                          ("xgb", lambda: build_xgb(num, cat, args.xgb_trees))]:
        t = time.time()
        pipe = builder().fit(train[num + cat], train["y"])
        raw = ScoringModel(pipe, None, num, cat, name)
        # 3. calibrate on the validation year (later than training) -------
        cal = IsotonicCalibrator().fit(raw.predict_raw(valid), valid["y"])
        scorers[name] = ScoringModel(pipe, cal, num, cat, name)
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
    base_test = approve_all(test)
    tables, decisions = {}, {}
    for name, sm in scorers.items():
        er_valid = profit_model.expected_return(sm.predict(valid), valid["int_rate"])
        h = choose_hurdle(policy_table(valid, er_valid), args.min_approval)
        er_test = profit_model.expected_return(sm.predict(test), test["int_rate"])
        tables[name] = policy_table(test, er_test)
        row = tables[name].iloc[(tables[name]["hurdle"] - h).abs().argmin()]
        decisions[name] = {"hurdle": h, **{k: float(row[k]) for k in
                           ["approval_rate", "default_rate", "total_profit", "roa"]}}
        print(f"[{name}] hurdle {h:+.3f}: approve {row['approval_rate']:.1%}, "
              f"ROA {row['roa']:.4f} vs approve-all {base_test['roa']:.4f}")

    # 5. pick the served model by VALIDATION log loss (never by test) ----
    best = min(scorers, key=lambda n: results[n]["valid_raw"]["log_loss"])

    # 6. save -----------------------------------------------------------
    joblib.dump({"scorer": scorers[best], "profit_model": profit_model,
                 "hurdle": decisions[best]["hurdle"]}, models_dir / "model.joblib")
    meta = {
        "model_name": best,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source,
        "synthetic": bool(args.synthetic),
        "use_lc_pricing": args.use_lc_pricing,
        "numeric_features": num, "categorical_features": cat,
        "split": {"train_end": C.TRAIN_END, "valid_end": C.VALID_END, "test_end": C.TEST_END,
                  "n_train": len(train), "n_valid": len(valid), "n_test": len(test)},
        "profit_model": profit_model.to_dict(),
        "hurdle": decisions[best]["hurdle"],
        "metrics": results, "decisions_test": decisions, "approve_all_test": base_test,
    }
    (models_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    # 7. reports --------------------------------------------------------
    curves = {}
    for n, sm in scorers.items():
        curves[f"{n} raw"] = sm.predict_raw(test)
        curves[f"{n} calibrated"] = sm.predict(test)
    plot_reliability(test["y"], curves, reports_dir / "reliability.png")
    plot_frontier(tables, base_test, reports_dir / "roa_frontier.png")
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
        f"LC pricing features used: {meta['use_lc_pricing']}",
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
        "| policy | hurdle | approval rate | default rate | ROA | total profit |",
        "|---|---|---|---|---|---|",
        f"| approve all | | 100% | {base['default_rate']:.3f} | {base['roa']:.4f} | {base['total_profit']:,.0f} |",
    ]
    for n, dd in dec.items():
        lines.append(f"| {n} | {dd['hurdle']:+.3f} | {dd['approval_rate']:.1%} | {dd['default_rate']:.3f} | "
                     f"{dd['roa']:.4f} | {dd['total_profit']:,.0f} |")
    pm = meta["profit_model"]
    lines += [
        "",
        f"Profit model (fit on train): r_good = {pm['a']:.4f} + {pm['b']:.5f} * int_rate, r_bad = {pm['r_bad']:.4f}",
        f"Served model: **{meta['model_name']}** (chosen by validation log loss), hurdle {meta['hurdle']:+.3f}",
        "",
        "![reliability](reliability.png)",
        "",
        "![frontier](roa_frontier.png)",
    ]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
