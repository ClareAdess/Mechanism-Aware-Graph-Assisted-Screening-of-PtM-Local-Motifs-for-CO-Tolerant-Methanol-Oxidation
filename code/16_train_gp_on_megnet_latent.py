#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
16_train_gp_on_megnet_latent.py

Gaussian-process surrogate models on descriptor-guided MEGNet-style latent vectors.

Scientific role
---------------
This script is the second half of the MEGNet-GP workflow:

    bare atomic graph
    -> descriptor-guided MEGNet-style encoder
    -> latent vector
    -> Gaussian Process surrogate
    -> adsorption-energy prediction + predictive uncertainty

The goal is not simply to maximize KFold accuracy. The GP layer provides
uncertainty estimates that will be used in the next retrospective active
learning stage.

Inputs
------
Required:
    outputs/tables/megnet_latent_vectors.csv
    data/PtM_MOR_ML_handoff_v1/data_tables/ml_dataset_CO_at_Pt.csv
    data/PtM_MOR_ML_handoff_v1/data_tables/ml_dataset_OH_at_Pt.csv
    data/PtM_MOR_ML_handoff_v1/data_tables/ml_dataset_OH_at_M.csv

Optional:
    outputs/tables/graph_local_descriptors.csv

Outputs
-------
    outputs/tables/megnet_gp_benchmark_results.csv
    outputs/tables/megnet_gp_predictions.csv
    outputs/tables/megnet_gp_fold_results.csv
    outputs/tables/megnet_gp_uncertainty_calibration.csv
    outputs/tables/megnet_gp_best_by_target_cv.csv

    outputs/figures/megnet_gp_best_MAE_*.png
    outputs/figures/megnet_gp_parity_*.png
    outputs/figures/megnet_gp_uncertainty_calibration_*.png

Recommended run
---------------
    /opt/anaconda3/envs/gpnet-analysis/bin/python \
        scripts/16_train_gp_on_megnet_latent.py --cv-set core
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "PtM_MOR_ML_handoff_v1"
TABLE_DIR = DATA_ROOT / "data_tables"
OUTPUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
OUTPUT_FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

TARGET_FILES = {
    "CO_at_Pt": "ml_dataset_CO_at_Pt.csv",
    "OH_at_Pt": "ml_dataset_OH_at_Pt.csv",
    "OH_at_M": "ml_dataset_OH_at_M.csv",
}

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


def rmse(y_true, y_pred) -> float:
    """Root-mean-square error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def safe_r2(y_true, y_pred) -> float:
    """R2 score; return NaN for one-sample folds."""
    if len(y_true) <= 1:
        return np.nan
    return float(r2_score(y_true, y_pred))


def dense_onehot_encoder():
    """OneHotEncoder compatibility for different scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def available(cols: List[str], df: pd.DataFrame) -> List[str]:
    """Return columns that exist in df."""
    return [c for c in cols if c in df.columns]


def make_preprocessor(numeric: List[str], categorical: List[str]) -> ColumnTransformer:
    """
    Build a dense preprocessing pipeline.

    GPR requires dense numeric input. Categorical variables are one-hot encoded
    and continuous features are median-imputed and standardized.
    """
    transformers = []
    if numeric:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", dense_onehot_encoder()),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers, sparse_threshold=0.0)


def make_gpr(seed: int) -> GaussianProcessRegressor:
    """
    Standard small-data Gaussian Process.

    normalize_y=True helps when different adsorption targets have different
    energy ranges. The kernel is intentionally simple for interpretability and
    numerical stability in a 90-142 sample-per-target regime.
    """
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e0))
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        random_state=seed,
        n_restarts_optimizer=2,
    )


def load_target_tables() -> Dict[str, pd.DataFrame]:
    """Load the three target-specific ML tables and attach target names."""
    out = {}
    for target, filename in TARGET_FILES.items():
        path = TABLE_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing ML dataset table: {path}")
        df = pd.read_csv(path)
        df["target"] = target
        out[target] = df
    return out


def load_modeling_table(latent_path: Path, graph_local_path: Path | None = None) -> Dict[str, pd.DataFrame]:
    """
    Merge target-specific descriptor tables with MEGNet latent vectors and,
    when available, graph-local descriptors.
    """
    if not latent_path.exists():
        raise FileNotFoundError(f"Missing MEGNet latent vector table: {latent_path}")

    latent = pd.read_csv(latent_path)
    if "ml_sample_id" not in latent.columns:
        raise KeyError("megnet_latent_vectors.csv must contain ml_sample_id.")

    target_tables = load_target_tables()

    graph_local = None
    if graph_local_path is not None and graph_local_path.exists():
        graph_local = pd.read_csv(graph_local_path)
        join_cols = ["structure_id", "alloy", "M_element", "motif", "bare_structure_path"]
        graph_local_cols = join_cols + [
            c for c in graph_local.columns
            if c.startswith("general_") or c.startswith("ptsite_") or c.startswith("msite_")
        ]
        graph_local = graph_local[graph_local_cols].drop_duplicates(subset=join_cols)

    merged = {}
    for target, df in target_tables.items():
        # Latent rows are sample-level, so ml_sample_id is the safest join key.
        m = df.merge(
            latent[[c for c in latent.columns if c.startswith("z_")] + ["ml_sample_id"]],
            on="ml_sample_id",
            how="inner",
        )

        if graph_local is not None:
            join_cols = ["structure_id", "alloy", "M_element", "motif", "bare_structure_path"]
            m = m.merge(graph_local, on=join_cols, how="left", suffixes=("", "_graphlocal"))

        if len(m) != len(df):
            print(f"[WARN] target={target}: merged rows {len(m)} != original rows {len(df)}")

        merged[target] = m

    return merged


def graph_numeric_cols_for_target(df: pd.DataFrame, target: str) -> List[str]:
    """
    Select graph-local numeric columns relevant to a target site.

    Pt-site tasks use p-site descriptors; M-site task uses m-site descriptors.
    General layer composition descriptors are always allowed.
    """
    general = [c for c in df.columns if c.startswith("general_")]
    if target in ["CO_at_Pt", "OH_at_Pt"]:
        local = [c for c in df.columns if c.startswith("ptsite_")]
    elif target == "OH_at_M":
        local = [c for c in df.columns if c.startswith("msite_")]
    else:
        local = [c for c in df.columns if c.startswith("ptsite_") or c.startswith("msite_")]

    cols = []
    for c in sorted(set(general + local)):
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().any():
            cols.append(c)
    return cols


def get_feature_columns(df: pd.DataFrame, target: str, feature_set: str) -> Tuple[List[str], List[str]]:
    """
    Define feature-set variants for comparing hand-crafted descriptors,
    graph-local descriptors, MEGNet latent vectors, and their hybrids.
    """
    latent_cols = sorted([c for c in df.columns if c.startswith("z_")])
    graph_cols = graph_numeric_cols_for_target(df, target)

    descriptor_num = available(ELEMENT_PROP_NUMERIC + MOTIF_NUMERIC, df)
    descriptor_cat = available(MOTIF_CATEGORICAL, df)
    full_cat = available(ELEMENT_ID_CATEGORICAL + MOTIF_CATEGORICAL, df)

    if feature_set == "descriptor_element_props_motif":
        return descriptor_num, descriptor_cat

    if feature_set == "full_current_descriptor":
        return descriptor_num, full_cat

    if feature_set == "megnet_latent_only":
        return latent_cols, []

    if feature_set == "descriptor_plus_megnet_latent":
        return descriptor_num + latent_cols, descriptor_cat

    if feature_set == "full_current_plus_megnet_latent":
        return descriptor_num + latent_cols, full_cat

    if feature_set == "graph_local_plus_megnet_latent":
        return graph_cols + latent_cols, []

    if feature_set == "descriptor_graph_plus_megnet_latent":
        return descriptor_num + graph_cols + latent_cols, descriptor_cat

    raise ValueError(f"Unknown feature set: {feature_set}")


DEFAULT_FEATURE_SETS = [
    "descriptor_element_props_motif",
    "full_current_descriptor",
    "megnet_latent_only",
    "descriptor_plus_megnet_latent",
    "full_current_plus_megnet_latent",
    "graph_local_plus_megnet_latent",
    "descriptor_graph_plus_megnet_latent",
]


def fit_predict_gpr(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    numeric: List[str],
    categorical: List[str],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Fit a preprocessing pipeline plus GPR and return mean/std predictions.

    The preprocessor is fitted only on the training fold, preventing leakage.
    """
    preprocessor = make_preprocessor(numeric, categorical)
    gpr = make_gpr(seed=seed)

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    gpr.fit(X_train_t, y_train)
    mean, std = gpr.predict(X_test_t, return_std=True)
    return mean.astype(float), std.astype(float), str(gpr.kernel_)


def calibration_metrics(y_true, y_mean, y_std) -> Dict[str, float]:
    """
    Simple uncertainty diagnostics for GPR predictions.

    These are not perfect calibration tests, but they provide interpretable
    first-pass diagnostics for small-data surrogate models.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_mean = np.asarray(y_mean, dtype=float)
    y_std = np.asarray(y_std, dtype=float)
    abs_err = np.abs(y_mean - y_true)
    y_std_safe = np.maximum(y_std, 1e-8)

    return {
        "mean_pred_std": float(np.mean(y_std)),
        "median_pred_std": float(np.median(y_std)),
        "corr_abs_error_std": float(np.corrcoef(abs_err, y_std_safe)[0, 1]) if len(y_true) > 2 else np.nan,
        "coverage_1sigma": float(np.mean(abs_err <= y_std_safe)),
        "coverage_2sigma": float(np.mean(abs_err <= 2.0 * y_std_safe)),
        "mean_abs_zscore": float(np.mean(abs_err / y_std_safe)),
    }


def evaluate_kfold(
    df: pd.DataFrame,
    target: str,
    feature_set: str,
    numeric: List[str],
    categorical: List[str],
    seed: int,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    """Evaluate a feature set with 5-fold CV."""
    X = df[numeric + categorical].copy()
    y = df["target_adsorption_energy_eV"].astype(float).values
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)

    pred_rows = []
    fold_rows = []
    kernels = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        mean, std, kernel = fit_predict_gpr(
            X.iloc[train_idx], y[train_idx], X.iloc[test_idx],
            numeric, categorical, seed + fold_idx,
        )
        kernels.append(kernel)
        y_test = y[test_idx]

        fold_rows.append({
            "target": target,
            "feature_set": feature_set,
            "cv": "KFold5",
            "fold": fold_idx,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "MAE": mean_absolute_error(y_test, mean),
            "RMSE": rmse(y_test, mean),
            "R2": safe_r2(y_test, mean),
            **calibration_metrics(y_test, mean, std),
        })

        meta_cols = [
            "ml_sample_id", "structure_id", "alloy", "M_element",
            "motif", "motif_family", "target",
        ]
        tmp = df.iloc[test_idx][meta_cols].copy()
        tmp["feature_set"] = feature_set
        tmp["cv"] = "KFold5"
        tmp["fold"] = fold_idx
        tmp["left_out_alloy"] = ""
        tmp["y_true"] = y_test
        tmp["y_mean"] = mean
        tmp["y_std"] = std
        tmp["residual"] = tmp["y_mean"] - tmp["y_true"]
        tmp["abs_error"] = np.abs(tmp["residual"])
        pred_rows.append(tmp)

    pred_df = pd.concat(pred_rows, ignore_index=True)
    metrics = {
        "target": target,
        "feature_set": feature_set,
        "cv": "KFold5",
        "n_samples": len(df),
        "n_prediction_rows": len(pred_df),
        "MAE": mean_absolute_error(pred_df["y_true"], pred_df["y_mean"]),
        "RMSE": rmse(pred_df["y_true"], pred_df["y_mean"]),
        "R2": safe_r2(pred_df["y_true"], pred_df["y_mean"]),
        "example_kernel": kernels[0] if kernels else "",
        **calibration_metrics(pred_df["y_true"], pred_df["y_mean"], pred_df["y_std"]),
    }
    return metrics, pred_df, pd.DataFrame(fold_rows)


def evaluate_leave_one_alloy(
    df: pd.DataFrame,
    target: str,
    feature_set: str,
    numeric: List[str],
    categorical: List[str],
    seed: int,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    """Evaluate a feature set with Leave-One-Alloy-Out CV."""
    X = df[numeric + categorical].copy()
    y = df["target_adsorption_energy_eV"].astype(float).values
    groups = df["M_element"].astype(str).values
    alloys = sorted(pd.Series(groups).dropna().unique())

    pred_rows = []
    fold_rows = []
    kernels = []

    for fold_idx, alloy in enumerate(alloys, start=1):
        test_mask = groups == alloy
        train_mask = ~test_mask
        if train_mask.sum() < 5 or test_mask.sum() < 1:
            continue

        mean, std, kernel = fit_predict_gpr(
            X.loc[train_mask], y[train_mask], X.loc[test_mask],
            numeric, categorical, seed + fold_idx,
        )
        kernels.append(kernel)
        y_test = y[test_mask]

        fold_rows.append({
            "target": target,
            "feature_set": feature_set,
            "cv": "LeaveOneAlloyOut",
            "fold": fold_idx,
            "left_out_alloy": alloy,
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "MAE": mean_absolute_error(y_test, mean),
            "RMSE": rmse(y_test, mean),
            "R2": safe_r2(y_test, mean),
            **calibration_metrics(y_test, mean, std),
        })

        meta_cols = [
            "ml_sample_id", "structure_id", "alloy", "M_element",
            "motif", "motif_family", "target",
        ]
        tmp = df.loc[test_mask][meta_cols].copy()
        tmp["feature_set"] = feature_set
        tmp["cv"] = "LeaveOneAlloyOut"
        tmp["fold"] = fold_idx
        tmp["left_out_alloy"] = alloy
        tmp["y_true"] = y_test
        tmp["y_mean"] = mean
        tmp["y_std"] = std
        tmp["residual"] = tmp["y_mean"] - tmp["y_true"]
        tmp["abs_error"] = np.abs(tmp["residual"])
        pred_rows.append(tmp)

    pred_df = pd.concat(pred_rows, ignore_index=True)
    metrics = {
        "target": target,
        "feature_set": feature_set,
        "cv": "LeaveOneAlloyOut",
        "n_samples": len(df),
        "n_prediction_rows": len(pred_df),
        "MAE": mean_absolute_error(pred_df["y_true"], pred_df["y_mean"]),
        "RMSE": rmse(pred_df["y_true"], pred_df["y_mean"]),
        "R2": safe_r2(pred_df["y_true"], pred_df["y_mean"]),
        "example_kernel": kernels[0] if kernels else "",
        **calibration_metrics(pred_df["y_true"], pred_df["y_mean"], pred_df["y_std"]),
    }
    return metrics, pred_df, pd.DataFrame(fold_rows)


def plot_benchmark(results: pd.DataFrame) -> None:
    """Create quick-look MAE benchmark bar plots."""
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    for cv_name, cv_df in results.groupby("cv"):
        for target, g in cv_df.groupby("target"):
            g = g.sort_values("MAE")
            fig, ax = plt.subplots(figsize=(8.0, 4.2))
            ax.bar(g["feature_set"], g["MAE"])
            ax.set_ylabel("MAE / eV")
            ax.set_xlabel("Feature set")
            ax.set_title(f"{target}: MEGNet-latent GP benchmark ({cv_name})")
            ax.tick_params(axis="x", rotation=35)
            fig.tight_layout()
            fig.savefig(OUTPUT_FIG_DIR / f"megnet_gp_best_MAE_{target}_{cv_name}.png", dpi=300, bbox_inches="tight")
            fig.savefig(OUTPUT_FIG_DIR / f"megnet_gp_best_MAE_{target}_{cv_name}.svg", bbox_inches="tight")
            plt.close(fig)


def plot_parity(preds: pd.DataFrame, best: pd.DataFrame) -> None:
    """Create parity plots for the best feature set for each target and CV."""
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    for _, row in best.iterrows():
        target = row["target"]
        feature_set = row["feature_set"]
        cv_name = row["cv"]

        g = preds[
            (preds["target"] == target)
            & (preds["feature_set"] == feature_set)
            & (preds["cv"] == cv_name)
        ].copy()
        if g.empty:
            continue

        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.errorbar(
            g["y_true"], g["y_mean"],
            yerr=g["y_std"],
            fmt="o",
            markersize=4,
            alpha=0.75,
            linewidth=0.8,
        )
        lo = min(g["y_true"].min(), g["y_mean"].min())
        hi = max(g["y_true"].max(), g["y_mean"].max())
        pad = 0.06 * (hi - lo) if hi > lo else 0.1
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], linestyle="--", linewidth=1.0)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("DFT adsorption energy / eV")
        ax.set_ylabel("GP predicted energy / eV")
        ax.set_title(f"{target}\n{feature_set}, {cv_name}")
        ax.text(
            0.04, 0.96,
            f"MAE={row['MAE']:.3f} eV\nR²={row['R2']:.3f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
        )
        fig.tight_layout()
        safe_feature = feature_set.replace("/", "_")
        fig.savefig(OUTPUT_FIG_DIR / f"megnet_gp_parity_{target}_{safe_feature}_{cv_name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(OUTPUT_FIG_DIR / f"megnet_gp_parity_{target}_{safe_feature}_{cv_name}.svg", bbox_inches="tight")
        plt.close(fig)


def plot_uncertainty(preds: pd.DataFrame, best: pd.DataFrame) -> None:
    """Plot absolute error versus GP predictive standard deviation."""
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    for _, row in best.iterrows():
        target = row["target"]
        feature_set = row["feature_set"]
        cv_name = row["cv"]

        g = preds[
            (preds["target"] == target)
            & (preds["feature_set"] == feature_set)
            & (preds["cv"] == cv_name)
        ].copy()
        if g.empty:
            continue

        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        ax.scatter(g["y_std"], g["abs_error"], s=26, alpha=0.80)
        ax.set_xlabel("GP predictive std / eV")
        ax.set_ylabel("Absolute error / eV")
        ax.set_title(f"Uncertainty diagnostic: {target}\n{feature_set}, {cv_name}")
        fig.tight_layout()
        safe_feature = feature_set.replace("/", "_")
        fig.savefig(OUTPUT_FIG_DIR / f"megnet_gp_uncertainty_calibration_{target}_{safe_feature}_{cv_name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(OUTPUT_FIG_DIR / f"megnet_gp_uncertainty_calibration_{target}_{safe_feature}_{cv_name}.svg", bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-path", default=str(OUTPUT_TABLE_DIR / "megnet_latent_vectors.csv"))
    parser.add_argument("--graph-local-path", default=str(OUTPUT_TABLE_DIR / "graph_local_descriptors.csv"))
    parser.add_argument("--feature-sets", nargs="+", default=DEFAULT_FEATURE_SETS)
    parser.add_argument("--cv-set", choices=["quick", "core"], default="core")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    OUTPUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    graph_path = Path(args.graph_local_path)
    if not graph_path.exists():
        print(f"[WARN] Graph-local descriptor table not found: {graph_path}")
        print("[WARN] Graph-local feature sets will be skipped if no graph columns are available.")

    tables = load_modeling_table(Path(args.latent_path), graph_path)

    result_rows = []
    pred_tables = []
    fold_tables = []

    for target, df in tables.items():
        for feature_set in args.feature_sets:
            numeric, categorical = get_feature_columns(df, target, feature_set)

            # Skip feature sets that are not available because graph-local table is missing.
            if not numeric and not categorical:
                print(f"[SKIP] target={target}, feature_set={feature_set}: no columns available.")
                continue

            # Coerce numeric columns once here. The imputer handles missing values.
            for col in numeric:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            print(f"[RUN] target={target}, feature_set={feature_set}, cv=KFold5")
            metrics, pred_df, fold_df = evaluate_kfold(
                df=df,
                target=target,
                feature_set=feature_set,
                numeric=numeric,
                categorical=categorical,
                seed=args.seed,
            )
            result_rows.append(metrics)
            pred_tables.append(pred_df)
            fold_tables.append(fold_df)

            if args.cv_set == "core":
                print(f"[RUN] target={target}, feature_set={feature_set}, cv=LeaveOneAlloyOut")
                metrics, pred_df, fold_df = evaluate_leave_one_alloy(
                    df=df,
                    target=target,
                    feature_set=feature_set,
                    numeric=numeric,
                    categorical=categorical,
                    seed=args.seed,
                )
                result_rows.append(metrics)
                pred_tables.append(pred_df)
                fold_tables.append(fold_df)

    results = pd.DataFrame(result_rows)
    predictions = pd.concat(pred_tables, ignore_index=True)
    fold_results = pd.concat(fold_tables, ignore_index=True)

    results = results.sort_values(["target", "cv", "MAE"])
    results.to_csv(OUTPUT_TABLE_DIR / "megnet_gp_benchmark_results.csv", index=False)
    predictions.to_csv(OUTPUT_TABLE_DIR / "megnet_gp_predictions.csv", index=False)
    fold_results.to_csv(OUTPUT_TABLE_DIR / "megnet_gp_fold_results.csv", index=False)

    calibration_cols = [
        "target", "feature_set", "cv",
        "mean_pred_std", "median_pred_std", "corr_abs_error_std",
        "coverage_1sigma", "coverage_2sigma", "mean_abs_zscore",
    ]
    results[calibration_cols].to_csv(OUTPUT_TABLE_DIR / "megnet_gp_uncertainty_calibration.csv", index=False)

    best = results.sort_values("MAE").groupby(["target", "cv"], as_index=False).first()
    best.to_csv(OUTPUT_TABLE_DIR / "megnet_gp_best_by_target_cv.csv", index=False)

    plot_benchmark(results)
    plot_parity(predictions, best)
    plot_uncertainty(predictions, best)

    print("\nMEGNet-latent GP surrogate benchmark finished.")
    print(f"Results:     {OUTPUT_TABLE_DIR / 'megnet_gp_benchmark_results.csv'}")
    print(f"Predictions: {OUTPUT_TABLE_DIR / 'megnet_gp_predictions.csv'}")
    print(f"Best:        {OUTPUT_TABLE_DIR / 'megnet_gp_best_by_target_cv.csv'}")
    print("\nBest rows:")
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
