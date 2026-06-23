#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_feature_set_ablation.py

Feature-set ablation for PtM MOR adsorption-energy baseline models.

Patch v2:
    Fixes GaussianProcessRegressor failure when categorical one-hot features are sparse.
    The preprocessor now forces dense output for all models by using:
        - OneHotEncoder(sparse_output=False) for modern scikit-learn
        - OneHotEncoder(sparse=False) fallback for old scikit-learn
        - ColumnTransformer(..., sparse_threshold=0.0)

Why:
    GaussianProcessRegressor does not accept sparse input matrices.
"""

from pathlib import Path
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

from ml_utils import ensure_dirs, load_all_targets, TABLE_OUT, FIG_OUT, rmse


ELEMENT_PROP_NUMERIC = [
    "M_atomic_number",
    "M_period",
    "M_group",
    "M_electronegativity",
    "M_atomic_radius_pm",
]

MOTIF_NUMERIC = [
    "top_M_count",
    "sub_M_count",
    "is_Pt_skin",
    "is_top_M1",
    "is_top_M2",
    "is_top_M3",
    "is_top_M2_adj",
    "is_top_M2_sep",
    "is_top_M3_compact",
    "is_sub_M1",
    "is_sub_M3",
    "is_mixed",
    "n_atoms",
    "n_Pt",
    "n_M",
    "cell_a",
    "cell_b",
    "cell_c",
]

MOTIF_CATEGORICAL = ["motif_family"]
ELEMENT_ID_CATEGORICAL = ["M_element"]

FEATURE_SETS = [
    "element_props_only",
    "element_identity_only",
    "motif_only",
    "element_props_plus_motif",
    "full_current_descriptor",
]


def dense_onehot_encoder():
    """
    sklearn compatibility:
    - sklearn >= 1.2 uses sparse_output
    - older sklearn uses sparse
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def available(cols, df):
    return [c for c in cols if c in df.columns]


def get_feature_set(df, name):
    if name == "element_props_only":
        return available(ELEMENT_PROP_NUMERIC, df), []

    if name == "element_identity_only":
        return [], available(ELEMENT_ID_CATEGORICAL, df)

    if name == "motif_only":
        return available(MOTIF_NUMERIC, df), available(MOTIF_CATEGORICAL, df)

    if name == "element_props_plus_motif":
        return available(ELEMENT_PROP_NUMERIC + MOTIF_NUMERIC, df), available(MOTIF_CATEGORICAL, df)

    if name == "full_current_descriptor":
        return (
            available(ELEMENT_PROP_NUMERIC + MOTIF_NUMERIC, df),
            available(ELEMENT_ID_CATEGORICAL + MOTIF_CATEGORICAL, df),
        )

    raise ValueError(f"Unknown feature set: {name}")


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
            ("onehot", dense_onehot_encoder()),
        ]), categorical))
    # Force dense output so GPR can consume the transformed matrix.
    return ColumnTransformer(transformers, sparse_threshold=0.0)


def model_dict(include_gpr=False, quick=False):
    models = {
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.005, max_iter=20000),
        "RandomForest": RandomForestRegressor(
            n_estimators=100 if quick else 300,
            random_state=2026,
            min_samples_leaf=2,
        ),
        "SVR_RBF": SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.03),
    }
    if include_gpr:
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-3)
        models["GPR"] = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=2026)
    return models


def safe_r2(y_true, y_pred):
    if len(y_true) <= 1:
        return np.nan
    return r2_score(y_true, y_pred)


def evaluate_partition_cv(target, feature_set, model_name, model, cv_name, cv, X, y, meta_df, numeric, categorical):
    pred_rows = []
    fold_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        pipe = Pipeline([
            ("prep", make_preprocessor(numeric, categorical)),
            ("model", model),
        ])
        pipe.fit(X.iloc[train_idx], y[train_idx])
        pred = pipe.predict(X.iloc[test_idx])
        y_test = y[test_idx]

        fold_rows.append({
            "target": target,
            "feature_set": feature_set,
            "model": model_name,
            "cv": cv_name,
            "fold": fold_idx,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": rmse(y_test, pred),
            "R2": safe_r2(y_test, pred),
        })

        tmp = meta_df.iloc[test_idx][[
            "ml_sample_id", "structure_id", "alloy", "M_element", "motif", "motif_family", "adsorption_type"
        ]].copy()
        tmp["target"] = target
        tmp["feature_set"] = feature_set
        tmp["model"] = model_name
        tmp["cv"] = cv_name
        tmp["fold"] = fold_idx
        tmp["left_out_alloy"] = ""
        tmp["y_true"] = y_test
        tmp["y_pred"] = pred
        tmp["residual"] = tmp["y_pred"] - tmp["y_true"]
        tmp["abs_error"] = np.abs(tmp["residual"])
        pred_rows.append(tmp)

    pred_df = pd.concat(pred_rows, ignore_index=True)
    metrics = {
        "target": target,
        "feature_set": feature_set,
        "model": model_name,
        "cv": cv_name,
        "n_samples": len(meta_df),
        "n_prediction_rows": len(pred_df),
        "MAE": mean_absolute_error(pred_df["y_true"], pred_df["y_pred"]),
        "RMSE": rmse(pred_df["y_true"], pred_df["y_pred"]),
        "R2": safe_r2(pred_df["y_true"], pred_df["y_pred"]),
        "mean_residual": float(pred_df["residual"].mean()),
        "max_abs_error": float(pred_df["abs_error"].max()),
    }
    return metrics, pred_df, pd.DataFrame(fold_rows)


def evaluate_leave_one_alloy(target, feature_set, model_name, model, X, y, meta_df, numeric, categorical):
    pred_rows = []
    fold_rows = []
    groups = meta_df["M_element"].astype(str).values
    alloys = sorted(pd.Series(groups).dropna().unique())

    for fold_idx, alloy in enumerate(alloys, start=1):
        test_mask = groups == alloy
        train_mask = ~test_mask
        if train_mask.sum() < 5 or test_mask.sum() < 1:
            continue

        pipe = Pipeline([
            ("prep", make_preprocessor(numeric, categorical)),
            ("model", model),
        ])
        pipe.fit(X.loc[train_mask], y[train_mask])
        pred = pipe.predict(X.loc[test_mask])
        y_test = y[test_mask]

        fold_rows.append({
            "target": target,
            "feature_set": feature_set,
            "model": model_name,
            "cv": "LeaveOneAlloyOut",
            "fold": fold_idx,
            "left_out_alloy": alloy,
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": rmse(y_test, pred),
            "R2": safe_r2(y_test, pred),
        })

        tmp = meta_df.loc[test_mask][[
            "ml_sample_id", "structure_id", "alloy", "M_element", "motif", "motif_family", "adsorption_type"
        ]].copy()
        tmp["target"] = target
        tmp["feature_set"] = feature_set
        tmp["model"] = model_name
        tmp["cv"] = "LeaveOneAlloyOut"
        tmp["fold"] = fold_idx
        tmp["left_out_alloy"] = alloy
        tmp["y_true"] = y_test
        tmp["y_pred"] = pred
        tmp["residual"] = tmp["y_pred"] - tmp["y_true"]
        tmp["abs_error"] = np.abs(tmp["residual"])
        pred_rows.append(tmp)

    pred_df = pd.concat(pred_rows, ignore_index=True)
    metrics = {
        "target": target,
        "feature_set": feature_set,
        "model": model_name,
        "cv": "LeaveOneAlloyOut",
        "n_samples": len(meta_df),
        "n_prediction_rows": len(pred_df),
        "MAE": mean_absolute_error(pred_df["y_true"], pred_df["y_pred"]),
        "RMSE": rmse(pred_df["y_true"], pred_df["y_pred"]),
        "R2": safe_r2(pred_df["y_true"], pred_df["y_pred"]),
        "mean_residual": float(pred_df["residual"].mean()),
        "max_abs_error": float(pred_df["abs_error"].max()),
    }
    return metrics, pred_df, pd.DataFrame(fold_rows)


def cv_list(cv_set):
    if cv_set == "quick":
        return [("KFold5", KFold(n_splits=5, shuffle=True, random_state=2026))]
    if cv_set == "core":
        return [("KFold5", KFold(n_splits=5, shuffle=True, random_state=2026)), ("LeaveOneAlloyOut", None)]
    if cv_set == "full":
        return [
            ("KFold5", KFold(n_splits=5, shuffle=True, random_state=2026)),
            ("RepeatedKFold5x10", RepeatedKFold(n_splits=5, n_repeats=10, random_state=2026)),
            ("LOOCV", LeaveOneOut()),
            ("LeaveOneAlloyOut", None),
        ]
    raise ValueError(f"Unknown cv-set: {cv_set}")


def plot_ablation(results_df, cv_name):
    sub = results_df[results_df["cv"] == cv_name].copy()
    if sub.empty:
        return

    for target, g0 in sub.groupby("target"):
        best = (
            g0.sort_values("MAE")
            .groupby("feature_set", as_index=False)
            .first()
            .sort_values("MAE")
        )
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.bar(best["feature_set"], best["MAE"])
        ax.set_ylabel("Best MAE / eV")
        ax.set_xlabel("Feature set")
        ax.set_title(f"{target}: feature-set ablation ({cv_name})")
        ax.tick_params(axis="x", rotation=35)
        for i, (_, row) in enumerate(best.iterrows()):
            ax.text(i, row["MAE"], row["model"], ha="center", va="bottom", fontsize=8, rotation=90)
        fig.tight_layout()
        fig.savefig(FIG_OUT / f"feature_set_ablation_best_MAE_{target}_{cv_name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIG_OUT / f"feature_set_ablation_best_MAE_{target}_{cv_name}.svg", bbox_inches="tight")
        plt.close(fig)

        pivot = g0.pivot_table(index="model", columns="feature_set", values="MAE", aggfunc="min")
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        im = ax.imshow(pivot.values, aspect="auto")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
        ax.set_yticklabels(pivot.index)
        ax.set_title(f"{target}: MAE heatmap ({cv_name})")
        ax.set_xlabel("Feature set")
        ax.set_ylabel("Model")
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("MAE / eV")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_OUT / f"feature_set_model_MAE_heatmap_{target}_{cv_name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIG_OUT / f"feature_set_model_MAE_heatmap_{target}_{cv_name}.svg", bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-set", choices=["quick", "core", "full"], default="core")
    parser.add_argument("--include-gpr", action="store_true")
    parser.add_argument("--feature-sets", nargs="+", default=FEATURE_SETS)
    parser.add_argument("--targets", nargs="+", default=None)
    parser.add_argument("--quick-models", action="store_true", help="Use fewer RF trees.")
    args = parser.parse_args()

    ensure_dirs()
    datasets = load_all_targets()
    if args.targets:
        datasets = {k: v for k, v in datasets.items() if k in args.targets}

    result_rows = []
    pred_tables = []
    fold_tables = []

    for target, df in datasets.items():
        y = df["target_adsorption_energy_eV"].astype(float).values
        meta_df = df.copy()

        for feature_set in args.feature_sets:
            numeric, categorical = get_feature_set(df, feature_set)
            if not numeric and not categorical:
                print(f"[SKIP] target={target}, feature_set={feature_set}: no available features")
                continue

            X = df[numeric + categorical].copy()

            for model_name, model in model_dict(include_gpr=args.include_gpr, quick=args.quick_models).items():
                for cv_name, cv in cv_list(args.cv_set):
                    print(f"[RUN] target={target}, feature_set={feature_set}, model={model_name}, cv={cv_name}")

                    if cv_name == "LeaveOneAlloyOut":
                        metrics, pred_df, fold_df = evaluate_leave_one_alloy(
                            target, feature_set, model_name, model, X, y, meta_df, numeric, categorical
                        )
                    else:
                        metrics, pred_df, fold_df = evaluate_partition_cv(
                            target, feature_set, model_name, model, cv_name, cv, X, y, meta_df, numeric, categorical
                        )

                    result_rows.append(metrics)
                    pred_tables.append(pred_df)
                    fold_tables.append(fold_df)

    results_df = pd.DataFrame(result_rows)
    preds_df = pd.concat(pred_tables, ignore_index=True)
    folds_df = pd.concat(fold_tables, ignore_index=True)

    results_df.to_csv(TABLE_OUT / "feature_set_ablation_results.csv", index=False)
    preds_df.to_csv(TABLE_OUT / "feature_set_ablation_predictions.csv", index=False)
    folds_df.to_csv(TABLE_OUT / "feature_set_ablation_fold_results.csv", index=False)

    best = (
        results_df.sort_values("MAE")
        .groupby(["target", "cv"], as_index=False)
        .first()
    )
    best.to_csv(TABLE_OUT / "feature_set_ablation_best_by_target_cv.csv", index=False)

    for cv_name in sorted(results_df["cv"].unique()):
        plot_ablation(results_df, cv_name)

    print("\nFeature-set ablation finished.")
    print(f"Results:     {TABLE_OUT / 'feature_set_ablation_results.csv'}")
    print(f"Predictions: {TABLE_OUT / 'feature_set_ablation_predictions.csv'}")
    print(f"Best:        {TABLE_OUT / 'feature_set_ablation_best_by_target_cv.csv'}")
    print("\nBest rows:")
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
