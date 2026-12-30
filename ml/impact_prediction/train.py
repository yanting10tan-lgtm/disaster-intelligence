"""Compare Logistic Regression, Random Forest and XGBoost on the impact dataset, without leakage.

Run: python -m ml.impact_prediction.train --config ml/configs/impact.yaml

Protocol:
  1. Development set = train + val events. Hyperparameters are searched with GroupKFold, so
     every fold holds out whole events.
  2. The model with the best grouped-CV PR-AUC is selected. Its threshold maximises F1 on
     out-of-fold predictions. Test events are still untouched.
  3. Test events are scored once. A no-training baseline (pred_frac_severe, the share of
     buildings the damage model calls severe) is scored on the same cells. If XGBoost does not
     beat it, say so.
  4. SHAP values (exact TreeSHAP built into XGBoost) explain the XGBoost model.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.common.config import parse_args_and_config
from ml.common.tracking import start_run

NOT_FEATURES = {"event", "cell", "true_severe_share", "high_impact"}
CATEGORICAL = ["disaster_type"]


def preprocessor(num: list[str], scale: bool) -> ColumnTransformer:
    steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(steps), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


def candidates(num: list[str], pos_weight: float, seed: int) -> dict:
    return {
        "logistic_regression": (
            Pipeline([("prep", preprocessor(num, True)),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
            {"clf__C": np.logspace(-3, 2, 12)}),
        "random_forest": (
            Pipeline([("prep", preprocessor(num, False)),
                      ("clf", RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=-1))]),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 4, 8],
             "clf__min_samples_leaf": [1, 5, 10]}),
        "xgboost": (
            Pipeline([("prep", preprocessor(num, False)),
                      ("clf", XGBClassifier(eval_metric="logloss", tree_method="hist", scale_pos_weight=pos_weight,
                                            random_state=seed, n_jobs=-1))]),
            {"clf__n_estimators": [100, 200, 400], "clf__max_depth": [2, 3, 4],
             "clf__learning_rate": [0.03, 0.1], "clf__subsample": [0.8, 1.0],
             "clf__min_child_weight": [1, 5]}),
    }


def binary_report(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    k = max(1, int(np.ceil(0.1 * len(y))))
    return {"n": int(len(y)), "positive_rate": float(y.mean()), "threshold": float(threshold),
            "roc_auc": float(roc_auc_score(y, p)) if both else None,
            "pr_auc": float(average_precision_score(y, p)) if both else None,
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)),
            "precision_at_top10pct": float(y[np.argsort(-p)[:k]].mean())}


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.quantile(p, np.linspace(0.02, 0.98, 49))
    return float(max(grid, key=lambda t: (f1_score(y, (p >= t).astype(int), zero_division=0), -abs(t - 0.5))))


def shap_summary(model: Pipeline, X: pd.DataFrame) -> dict:
    import xgboost as xgb

    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    contrib = clf.get_booster().predict(xgb.DMatrix(prep.transform(X)), pred_contribs=True)[:, :-1]
    names = list(prep.get_feature_names_out())
    mean_abs = np.abs(contrib).mean(0)
    return {names[i]: float(mean_abs[i]) for i in np.argsort(-mean_abs)}


def main() -> None:
    cfg = parse_args_and_config("Train impact models")
    ic, seed = cfg["impact"], cfg["seed"]
    splits = cfg["data"]["splits"]
    df = pd.read_csv(ic["dataset"])
    dev = df[df["event"].isin(splits["train"] + splits["val"])].reset_index(drop=True)
    test = df[df["event"].isin(splits["test"])].reset_index(drop=True)
    num = [c for c in df.columns if c not in NOT_FEATURES and c not in CATEGORICAL]
    X, y, groups = dev[num + CATEGORICAL], dev["high_impact"].to_numpy(), dev["event"].to_numpy()
    cv = GroupKFold(n_splits=min(ic["cv_folds"], len(set(groups))))
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    y_test = test["high_impact"].to_numpy()

    results, fitted = {}, {}
    for name, (pipe, grid) in candidates(num, pos_weight, seed).items():
        search = RandomizedSearchCV(pipe, grid, n_iter=ic["search_iter"], scoring="average_precision", cv=cv,
                                    random_state=seed, n_jobs=1, error_score=np.nan)
        search.fit(X, y, groups=groups)
        oof = cross_val_predict(search.best_estimator_, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
        thr = best_f1_threshold(y, oof)
        results[name] = {"cv_pr_auc": float(search.best_score_), "threshold": thr,
                         "best_params": {k: (v.item() if hasattr(v, "item") else v)
                                         for k, v in search.best_params_.items()},
                         "test": binary_report(y_test, search.best_estimator_.predict_proba(test[num + CATEGORICAL])[:, 1], thr)}
        fitted[name] = search.best_estimator_
        print(f"{name:20s} grouped-CV PR-AUC {search.best_score_:.4f}")

    # Baseline with no training: its threshold is also picked on development cells, never on test.
    base_thr = best_f1_threshold(y, dev["pred_frac_severe"].to_numpy())
    chosen = max(results, key=lambda k: np.nan_to_num(results[k]["cv_pr_auc"], nan=-1))  # chosen on CV, not test
    out_dir = Path(ic["output_dir"]) / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"target": ic["target"], "cell_size_m": ic["cell_size_m"], "features": num + CATEGORICAL,
              "dev_events": sorted(set(groups)), "test_events": sorted(test["event"].unique()),
              "n_dev_cells": len(dev), "n_test_cells": len(test), "selected_model": chosen,
              "selection": "highest grouped-CV PR-AUC on development events", "models": results,
              "baseline_pred_frac_severe_test": binary_report(y_test, test["pred_frac_severe"].to_numpy(), base_thr),
              "xgboost_mean_abs_shap_test": shap_summary(fitted["xgboost"], test[num + CATEGORICAL]),
              "note": "Predicts a label-derived high-impact category for map cells; not casualties or emergency need."}
    (out_dir / "impact_report.json").write_text(json.dumps(report, indent=2))
    for name, model in fitted.items():
        joblib.dump({"model": model, "features": num + CATEGORICAL, "threshold": results[name]["threshold"]},
                    out_dir / f"{name}.joblib")
    t = results[chosen]["test"]
    b = report["baseline_pred_frac_severe_test"]
    print(f"\nSelected {chosen}. Test PR-AUC {t['pr_auc']}, F1 {t['f1']:.3f} | baseline PR-AUC {b['pr_auc']}")
    with start_run(cfg["experiment"], cfg["run_name"], cfg, ic["dataset"]) as tr:
        tr.params({"selected_model": chosen})
        for name, r in results.items():
            tr.metrics({f"{name}_cv_pr_auc": r["cv_pr_auc"],
                        **{f"{name}_test_{k}": v for k, v in r["test"].items() if isinstance(v, float)}})
        tr.metrics({f"baseline_test_{k}": v for k, v in b.items() if isinstance(v, float)})
        tr.artifact(out_dir / "impact_report.json")
    print(f"Report and models in {out_dir}")


if __name__ == "__main__":
    main()
