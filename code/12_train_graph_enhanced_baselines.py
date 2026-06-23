#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12_train_graph_enhanced_baselines.py

Train graph-enhanced descriptor baselines.

Inputs:
    outputs/tables/graph_local_descriptors.csv
    data/PtM_MOR_ML_handoff_v1/data_tables/ml_dataset_*.csv

Outputs:
    outputs/tables/graph_enhanced_benchmark_results.csv
    outputs/tables/graph_enhanced_predictions.csv
    outputs/tables/graph_enhanced_best_by_target_cv.csv
    outputs/figures/graph_enhanced_best_MAE_*.png
    outputs/figures/graph_enhanced_parity_*.png

Feature sets:
    baseline_element_props_plus_motif
    graph_local_only
    element_props_plus_graph
    element_props_plus_motif_plus_graph
    full_current_plus_graph

Default validation:
    --cv-set core = KFold5 + LeaveOneAlloyOut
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
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score

from ml_utils import ensure_dirs, load_all_targets, TABLE_OUT, FIG_OUT, rmse


ELEMENT_PROP_NUMERIC = [
    "M_atomic_number", "M_period", "M_group", "M_electronegativity", "M_atomic_radius_pm",
]

MOTIF_NUMERIC = [
    "top_M_count", "sub_M_count", "is_Pt_skin", "is_top_M1", "is_top_M2", "is_top_M3",
    "is_top_M2_adj", "is_top_M2_sep", "is_top_M3_compact", "is_sub_M1", "is_sub_M3", "is_mixed",
    "n_atoms", "n_Pt", "n_M", "cell_a", "cell_b", "cell_c",
]

MOTIF_CATEGORICAL = ["motif_family"]
ELEMENT_ID_CATEGORICAL = ["M_element"]


def dense_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def available(cols, df):
    return [c for c in cols if c in df.columns]


def graph_cols_for_target(df, target):
    general = [c for c in df.columns if c.startswith("general_")]
    if target in ["CO_at_Pt", "OH_at_Pt"]:
        local = [c for c in df.columns if c.startswith("ptsite_")]
    elif target == "OH_at_M":
        local = [c for c in df.columns if c.startswith("msite_")]
    else:
        local = [c for c in df.columns if c.startswith("ptsite_") or c.startswith("msite_")]
    cols = general + local
    # keep numeric only
    numeric_cols = []
    for c in cols:
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce")
            # keep columns with at least one non-na value
            if vals.notna().any():
                numeric_cols.append(c)
    return sorted(set(numeric_cols))


def get_feature_set(df, target, name):
    graph_numeric = graph_cols_for_target(df, target)

    if name == "baseline_element_props_plus_motif":
        return available(ELEMENT_PROP_NUMERIC + MOTIF_NUMERIC, df), available(MOTIF_CATEGORICAL, df)

    if name == "graph_local_only":
        return graph_numeric, []

    if name == "element_props_plus_graph":
        return available(ELEMENT_PROP_NUMERIC, df) + graph_numeric, []

    if name == "element_props_plus_motif_plus_graph":
        return available(ELEMENT_PROP_NUMERIC + MOTIF_NUMERIC, df) + graph_numeric, available(MOTIF_CATEGORICAL, df)

    if name == "full_current_plus_graph":
        return available(ELEMENT_PROP_NUMERIC + MOTIF_NUMERIC, df) + graph_numeric, available(ELEMENT_ID_CATEGORICAL + MOTIF_CATEGORICAL, df)

    raise ValueError(f"Unknown feature set: {name}")


FEATURE_SETS = [
    "baseline_element_props_plus_motif",
    "graph_local_only",
    "element_props_plus_graph",
    "element_props_plus_motif_plus_graph",
    "full_current_plus_graph",
]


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


def evaluate_kfold(target, feature_set, model_name, model, X, y, meta_df, numeric, categorical):
    cv = KFold(n_splits=5, shuffle=True, random_state=2026)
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
            "target": target, "feature_set": feature_set, "model": model_name, "cv": "KFold5",
            "fold": fold_idx, "n_train": len(train_idx), "n_test": len(test_idx),
            "MAE": mean_absolute_error(y_test, pred), "RMSE": rmse(y_test, pred),
            "R2": safe_r2(y_test, pred),
        })

        tmp = meta_df.iloc[test_idx][["ml_sample_id", "structure_id", "alloy", "M_element", "motif", "motif_family", "adsorption_type"]].copy()
        tmp["target"] = target
        tmp["feature_set"] = feature_set
        tmp["model"] = model_name
        tmp["cv"] = "KFold5"
        tmp["fold"] = fold_idx
        tmp["left_out_alloy"] = ""
        tmp["y_true"] = y_test
        tmp["y_pred"] = pred
        tmp["residual"] = tmp["y_pred"] - tmp["y_true"]
        tmp["abs_error"] = np.abs(tmp["residual"])
        pred_rows.append(tmp)

    pred_df = pd.concat(pred_rows, ignore_index=True)
    metrics = {
        "target": target, "feature_set": feature_set, "model": model_name, "cv": "KFold5",
        "n_samples": len(meta_df), "n_prediction_rows": len(pred_df),
        "MAE": mean_absolute_error(pred_df["y_true"], pred_df["y_pred"]),
        "RMSE": rmse(pred_df["y_true"], pred_df["y_pred"]),
        "R2": safe_r2(pred_df["y_true"], pred_df["y_pred"]),
        "mean_residual": float(pred_df["residual"].mean()),
        "max_abs_error": float(pred_df["abs_error"].max()),
    }
    return metrics, pred_df, pd.DataFrame(fold_rows)


def evaluate_leave_one_alloy(target, feature_set, model_name, model, X, y, meta_df, numeric, categorical):
    groups = meta_df["M_element"].astype(str).values
    alloys = sorted(pd.Series(groups).unique())
    pred_rows = []
    fold_rows = []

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
            "target": target, "feature_set": feature_set, "model": model_name, "cv": "LeaveOneAlloyOut",
            "fold": fold_idx, "left_out_alloy": alloy,
            "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
            "MAE": mean_absolute_error(y_test, pred), "RMSE": rmse(y_test, pred),
            "R2": safe_r2(y_test, pred),
        })

        tmp = meta_df.loc[test_mask][["ml_sample_id", "structure_id", "alloy", "M_element", "motif", "motif_family", "adsorption_type"]].copy()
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
        "target": target, "feature_set": feature_set, "model": model_name, "cv": "LeaveOneAlloyOut",
        "n_samples": len(meta_df), "n_prediction_rows": len(pred_df),
        "MAE": mean_absolute_error(pred_df["y_true"], pred_df["y_pred"]),
        "RMSE": rmse(pred_df["y_true"], pred_df["y_pred"]),
        "R2": safe_r2(pred_df["y_true"], pred_df["y_pred"]),
        "mean_residual": float(pred_df["residual"].mean()),
        "max_abs_error": float(pred_df["abs_error"].max()),
    }
    return metrics, pred_df, pd.DataFrame(fold_rows)


def plot_results(results_df):
    for cv_name, sub_cv in results_df.groupby("cv"):
        for target, g0 in sub_cv.groupby("target"):
            best = g0.sort_values("MAE").groupby("feature_set", as_index=False).first().sort_values("MAE")
            fig, ax = plt.subplots(figsize=(7.4, 4.0))
            ax.bar(best["feature_set"], best["MAE"])
            ax.set_ylabel("Best MAE / eV")
            ax.set_xlabel("Feature set")
            ax.set_title(f"{target}: graph-enhanced benchmark ({cv_name})")
            ax.tick_params(axis="x", rotation=35)
            for i, (_, row) in enumerate(best.iterrows()):
                ax.text(i, row["MAE"], row["model"], ha="center", va="bottom", fontsize=8, rotation=90)
            fig.tight_layout()
            fig.savefig(FIG_OUT / f"graph_enhanced_best_MAE_{target}_{cv_name}.png", dpi=300, bbox_inches="tight")
            fig.savefig(FIG_OUT / f"graph_enhanced_best_MAE_{target}_{cv_name}.svg", bbox_inches="tight")
            plt.close(fig)


def plot_parity(preds_df, best_df):
    for _, row in best_df.iterrows():
        target, feature_set, model, cv = row["target"], row["feature_set"], row["model"], row["cv"]
        g = preds_df[
            (preds_df["target"] == target) &
            (preds_df["feature_set"] == feature_set) &
            (preds_df["model"] == model) &
            (preds_df["cv"] == cv)
        ]
        if g.empty:
            continue
        fig, ax = plt.subplots(figsize=(4.3, 4.3))
        ax.scatter(g["y_true"], g["y_pred"], s=25, alpha=0.85)
        lo = min(g["y_true"].min(), g["y_pred"].min())
        hi = max(g["y_true"].max(), g["y_pred"].max())
        pad = 0.06 * (hi - lo) if hi > lo else 0.1
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], linestyle="--", linewidth=1.0)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("DFT adsorption energy / eV")
        ax.set_ylabel("Predicted adsorption energy / eV")
        ax.set_title(f"{target}: {feature_set}\n{model}, {cv}")
        ax.text(0.04, 0.96, f"MAE={row['MAE']:.3f} eV\n$R^2$={row['R2']:.3f}",
                transform=ax.transAxes, va="top", ha="left")
        fig.tight_layout()
        fig.savefig(FIG_OUT / f"graph_enhanced_parity_{target}_{feature_set}_{model}_{cv}.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIG_OUT / f"graph_enhanced_parity_{target}_{feature_set}_{model}_{cv}.svg", bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-set", choices=["quick", "core"], default="core")
    parser.add_argument("--include-gpr", action="store_true")
    parser.add_argument("--quick-models", action="store_true")
    parser.add_argument("--feature-sets", nargs="+", default=FEATURE_SETS)
    parser.add_argument("--targets", nargs="+", default=None)
    parser.add_argument("--graph-table", default=str(TABLE_OUT / "graph_local_descriptors.csv"))
    args = parser.parse_args()

    ensure_dirs()
    graph = pd.read_csv(args.graph_table)
    datasets = load_all_targets()
    if args.targets:
        datasets = {k: v for k, v in datasets.items() if k in args.targets}

    result_rows = []
    pred_tables = []
    fold_tables = []

    for target, df0 in datasets.items():
        df = df0.merge(graph, on=["structure_id", "alloy", "M_element", "motif", "bare_structure_path"], how="left", suffixes=("", "_graph"))
        df = df[df["graph_descriptor_status"] == "ok"].copy()
        y = df["target_adsorption_energy_eV"].astype(float).values
        meta_df = df.copy()

        for feature_set in args.feature_sets:
            numeric, categorical = get_feature_set(df, target, feature_set)
            if not numeric and not categorical:
                print(f"[SKIP] target={target}, feature_set={feature_set}: no features")
                continue

            # Force numeric graph columns to numeric.
            for c in numeric:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            X = df[numeric + categorical].copy()

            for model_name, model in model_dict(include_gpr=args.include_gpr, quick=args.quick_models).items():
                cv_names = ["KFold5"] if args.cv_set == "quick" else ["KFold5", "LeaveOneAlloyOut"]
                for cv_name in cv_names:
                    print(f"[RUN] target={target}, feature_set={feature_set}, model={model_name}, cv={cv_name}")
                    if cv_name == "KFold5":
                        metrics, pred_df, fold_df = evaluate_kfold(target, feature_set, model_name, model, X, y, meta_df, numeric, categorical)
                    else:
                        metrics, pred_df, fold_df = evaluate_leave_one_alloy(target, feature_set, model_name, model, X, y, meta_df, numeric, categorical)

                    result_rows.append(metrics)
                    pred_tables.append(pred_df)
                    fold_tables.append(fold_df)

    results_df = pd.DataFrame(result_rows)
    preds_df = pd.concat(pred_tables, ignore_index=True)
    folds_df = pd.concat(fold_tables, ignore_index=True)

    results_df.to_csv(TABLE_OUT / "graph_enhanced_benchmark_results.csv", index=False)
    preds_df.to_csv(TABLE_OUT / "graph_enhanced_predictions.csv", index=False)
    folds_df.to_csv(TABLE_OUT / "graph_enhanced_fold_results.csv", index=False)

    best = results_df.sort_values("MAE").groupby(["target", "cv"], as_index=False).first()
    best.to_csv(TABLE_OUT / "graph_enhanced_best_by_target_cv.csv", index=False)

    plot_results(results_df)
    plot_parity(preds_df, best)

    print("\nGraph-enhanced baseline finished.")
    print(f"Results:     {TABLE_OUT / 'graph_enhanced_benchmark_results.csv'}")
    print(f"Predictions: {TABLE_OUT / 'graph_enhanced_predictions.csv'}")
    print(f"Best:        {TABLE_OUT / 'graph_enhanced_best_by_target_cv.csv'}")
    print("\nBest rows:")
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
