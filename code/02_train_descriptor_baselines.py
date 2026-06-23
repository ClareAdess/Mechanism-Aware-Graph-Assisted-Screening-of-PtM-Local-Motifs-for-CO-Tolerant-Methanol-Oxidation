#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_train_descriptor_baselines.py

Fixed version.

Main fix:
    sklearn.cross_val_predict cannot be used with RepeatedKFold because repeated CV
    is not a partition: each sample appears in test sets multiple times.

This version uses an explicit CV loop and therefore supports:
    - KFold5
    - RepeatedKFold5x10
    - LOOCV

Outputs:
    outputs/tables/descriptor_baseline_results.csv
    outputs/tables/descriptor_baseline_fold_results.csv
    outputs/tables/descriptor_baseline_cv_predictions.csv
    outputs/models/*.joblib  [optional]
"""
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.model_selection import KFold, RepeatedKFold, LeaveOneOut
from sklearn.metrics import mean_absolute_error, r2_score

from ml_utils import ensure_dirs, load_all_targets, make_xy, TABLE_OUT, MODEL_OUT, rmse


def make_preprocessor(numeric, categorical):
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    return ColumnTransformer(transformers)


def models(include_gpr=False, quick=False):
    out = {
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.005, max_iter=20000),
        "RandomForest": RandomForestRegressor(
            n_estimators=300 if not quick else 100,
            random_state=2026,
            min_samples_leaf=2,
        ),
        "SVR_RBF": SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.03),
    }
    if include_gpr:
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-3)
        out["GPR"] = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=2026)
    return out


def build_cv_list(quick=False):
    if quick:
        return [
            ("KFold5", KFold(n_splits=5, shuffle=True, random_state=2026)),
        ]
    return [
        ("KFold5", KFold(n_splits=5, shuffle=True, random_state=2026)),
        ("RepeatedKFold5x10", RepeatedKFold(n_splits=5, n_repeats=10, random_state=2026)),
        ("LOOCV", LeaveOneOut()),
    ]


def safe_r2(y_true, y_pred):
    if len(y_true) <= 1:
        return np.nan
    return r2_score(y_true, y_pred)


def evaluate_cv_loop(target, model_name, model, X, y, base_df, numeric, categorical, cv, cv_name):
    """
    Manual CV loop.

    For partition CVs such as KFold and LOOCV, each sample has one prediction.
    For RepeatedKFold, each sample has multiple predictions; we save all prediction
    rows and also compute aggregate metrics over all fold-level test predictions.
    """
    pipe_template = lambda: Pipeline([
        ("prep", make_preprocessor(numeric, categorical)),
        ("model", model),
    ])

    pred_rows = []
    fold_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        pipe = pipe_template()
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        fold_rows.append({
            "target": target,
            "model": model_name,
            "cv": cv_name,
            "fold": fold_idx,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": rmse(y_test, pred),
            "R2": safe_r2(y_test, pred),
        })

        tmp = base_df.iloc[test_idx][[
            "ml_sample_id", "structure_id", "alloy", "M_element", "motif", "adsorption_type"
        ]].copy()
        tmp["target"] = target
        tmp["model"] = model_name
        tmp["cv"] = cv_name
        tmp["fold"] = fold_idx
        tmp["y_true"] = y_test
        tmp["y_pred"] = pred
        tmp["residual"] = tmp["y_pred"] - tmp["y_true"]
        pred_rows.append(tmp)

    pred_df = pd.concat(pred_rows, ignore_index=True)

    # Aggregate metrics over all test predictions.
    # For RepeatedKFold this means repeated test appearances are counted repeatedly,
    # which matches the repeated-CV mean behavior and avoids invalid cross_val_predict.
    metrics = {
        "target": target,
        "model": model_name,
        "cv": cv_name,
        "n_samples": int(len(base_df)),
        "n_prediction_rows": int(len(pred_df)),
        "MAE": mean_absolute_error(pred_df["y_true"], pred_df["y_pred"]),
        "RMSE": rmse(pred_df["y_true"], pred_df["y_pred"]),
        "R2": safe_r2(pred_df["y_true"], pred_df["y_pred"]),
    }

    return metrics, pred_df, pd.DataFrame(fold_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Run faster baseline: KFold5 only, fewer RF trees, no GPR unless requested.")
    parser.add_argument("--include-gpr", action="store_true",
                        help="Include GaussianProcessRegressor. This can be slower.")
    parser.add_argument("--save-models", action="store_true",
                        help="Fit models on full data and save joblib files.")
    args = parser.parse_args()

    ensure_dirs()
    datasets = load_all_targets()

    results = []
    all_predictions = []
    all_fold_results = []

    for target, df in datasets.items():
        X, y, numeric, categorical, groups_alloy, _ = make_xy(df)

        for model_name, model in models(include_gpr=args.include_gpr, quick=args.quick).items():
            for cv_name, cv in build_cv_list(args.quick):
                print(f"[RUN] target={target}, model={model_name}, cv={cv_name}")
                metrics, pred_df, fold_df = evaluate_cv_loop(
                    target, model_name, model, X, y, df, numeric, categorical, cv, cv_name
                )
                results.append(metrics)
                all_predictions.append(pred_df)
                all_fold_results.append(fold_df)

            if args.save_models:
                pipe = Pipeline([
                    ("prep", make_preprocessor(numeric, categorical)),
                    ("model", model),
                ])
                pipe.fit(X, y)
                joblib.dump(pipe, MODEL_OUT / f"{target}_{model_name}.joblib")

    results_df = pd.DataFrame(results)
    results_df = results_df[[
        "target", "model", "cv", "n_samples", "n_prediction_rows", "MAE", "RMSE", "R2"
    ]]
    results_df.to_csv(TABLE_OUT / "descriptor_baseline_results.csv", index=False)

    if all_fold_results:
        pd.concat(all_fold_results, ignore_index=True).to_csv(
            TABLE_OUT / "descriptor_baseline_fold_results.csv", index=False
        )

    if all_predictions:
        pd.concat(all_predictions, ignore_index=True).to_csv(
            TABLE_OUT / "descriptor_baseline_cv_predictions.csv", index=False
        )

    print("\nDescriptor baseline finished.")
    print(f"Results:      {TABLE_OUT / 'descriptor_baseline_results.csv'}")
    print(f"Fold results: {TABLE_OUT / 'descriptor_baseline_fold_results.csv'}")
    print(f"Predictions:  {TABLE_OUT / 'descriptor_baseline_cv_predictions.csv'}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
