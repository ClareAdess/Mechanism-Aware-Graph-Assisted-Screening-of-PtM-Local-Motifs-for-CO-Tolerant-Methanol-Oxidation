#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
17_retrospective_active_learning.py

Retrospective active-learning simulation for the PtM MOR MEGNet-GP workflow.

Scientific role
---------------
This script evaluates whether the descriptor-guided MEGNet-style latent vectors
and Gaussian Process uncertainty can support data-efficient DFT screening.

The simulation uses the full DFT dataset retrospectively:

    1. Hide all adsorption-energy labels.
    2. Start from a small initial labeled set.
    3. Train a GP surrogate on the current labeled set.
    4. Select the next batch from the unlabeled pool by an acquisition strategy.
    5. Reveal the selected labels.
    6. Repeat until the label budget is exhausted.

This is not meant to prove that the GP is perfectly calibrated. It tests whether
uncertainty-aware acquisition can recover useful adsorption trends or top
candidates with fewer DFT labels than random sampling.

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
    outputs/tables/active_learning_curves.csv
    outputs/tables/active_learning_selected_samples.csv
    outputs/tables/active_learning_summary.csv
    outputs/tables/active_learning_config.json

    outputs/figures/active_learning_MAE_*.png
    outputs/figures/active_learning_topk_recovery_*.png

Recommended run
---------------
    /opt/anaconda3/envs/gpnet-analysis/bin/python \
        scripts/17_retrospective_active_learning.py \
        --feature-sets descriptor_plus_megnet_latent full_current_plus_megnet_latent \
        --strategies random uncertainty ucb_goal \
        --n-repeats 5 --n-initial 20 --batch-size 5
"""

from __future__ import annotations

import argparse
import json
import math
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
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics import pairwise_distances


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

# Direction of desirable candidates for target-specific candidate recovery.
# CO tolerance favors weaker CO binding, i.e. higher/less negative CO adsorption energy.
# OH formation on M is treated as favorable when OH@M is lower/more exothermic.
TARGET_GOAL = {
    "CO_at_Pt": "maximize",
    "OH_at_Pt": "minimize",
    "OH_at_M": "minimize",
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
    """R2 score with a NaN fallback for tiny evaluation pools."""
    if len(y_true) <= 1:
        return np.nan
    return float(r2_score(y_true, y_pred))


def dense_onehot_encoder():
    """OneHotEncoder compatibility across scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def available(cols: List[str], df: pd.DataFrame) -> List[str]:
    """Return columns present in df."""
    return [c for c in cols if c in df.columns]


def make_preprocessor(numeric: List[str], categorical: List[str]) -> ColumnTransformer:
    """Build a dense preprocessing pipeline for GPR."""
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


def make_fast_gpr(seed: int) -> GaussianProcessRegressor:
    """
    Small-data GPR used inside active-learning loops.

    n_restarts_optimizer is set to 0 for speed because this model is refit many
    times during simulation. The benchmark script can use heavier optimization.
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
        n_restarts_optimizer=0,
    )


def load_target_tables() -> Dict[str, pd.DataFrame]:
    """Load target-specific ML tables."""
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
    """Merge target descriptor tables with MEGNet latent vectors and graph-local descriptors."""
    if not latent_path.exists():
        raise FileNotFoundError(f"Missing MEGNet latent vector table: {latent_path}")

    latent = pd.read_csv(latent_path)
    target_tables = load_target_tables()

    graph_local = None
    if graph_local_path is not None and graph_local_path.exists():
        graph_local = pd.read_csv(graph_local_path)
        join_cols = ["structure_id", "alloy", "M_element", "motif", "bare_structure_path"]
        graph_cols = join_cols + [
            c for c in graph_local.columns
            if c.startswith("general_") or c.startswith("ptsite_") or c.startswith("msite_")
        ]
        graph_local = graph_local[graph_cols].drop_duplicates(subset=join_cols)

    merged = {}
    for target, df in target_tables.items():
        latent_cols = [c for c in latent.columns if c.startswith("z_")]
        m = df.merge(latent[["ml_sample_id"] + latent_cols], on="ml_sample_id", how="inner")

        if graph_local is not None:
            join_cols = ["structure_id", "alloy", "M_element", "motif", "bare_structure_path"]
            m = m.merge(graph_local, on=join_cols, how="left", suffixes=("", "_graphlocal"))

        if len(m) != len(df):
            print(f"[WARN] target={target}: merged rows {len(m)} != original rows {len(df)}")

        merged[target] = m

    return merged


def graph_numeric_cols_for_target(df: pd.DataFrame, target: str) -> List[str]:
    """Select target-relevant graph-local descriptor columns."""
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
    """Define available feature sets for active learning."""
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


def fit_surrogate_for_pool(
    df: pd.DataFrame,
    labeled_idx: np.ndarray,
    pool_idx: np.ndarray,
    numeric: List[str],
    categorical: List[str],
    seed: int,
):
    """
    Fit preprocessing + GPR on labeled_idx and predict pool_idx.

    Returns:
        mean, std, transformed feature matrix for all rows under the fold
        fitted preprocessor
    """
    X = df[numeric + categorical].copy()
    y = df["target_adsorption_energy_eV"].astype(float).values

    preprocessor = make_preprocessor(numeric, categorical)
    X_labeled = preprocessor.fit_transform(X.iloc[labeled_idx])
    X_pool = preprocessor.transform(X.iloc[pool_idx])
    X_all = preprocessor.transform(X)

    gpr = make_fast_gpr(seed=seed)
    gpr.fit(X_labeled, y[labeled_idx])
    mean, std = gpr.predict(X_pool, return_std=True)

    return mean.astype(float), std.astype(float), X_all, preprocessor


def select_next_batch(
    strategy: str,
    pool_idx: np.ndarray,
    labeled_idx: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    X_all: np.ndarray,
    y_labeled: np.ndarray,
    goal: str,
    batch_size: int,
    rng: np.random.Generator,
    beta: float,
) -> np.ndarray:
    """
    Select the next active-learning batch.

    Strategy definitions:
        random:
            Uniform random selection from the pool.

        uncertainty:
            Select largest GP predictive standard deviation.

        ucb_goal:
            Goal-directed upper/lower confidence bound.
            For maximization: mean + beta*std.
            For minimization: -mean + beta*std.

        uncertainty_diversity:
            Select by a simple normalized combination of uncertainty and
            distance to the nearest labeled sample in transformed feature space.
    """
    if len(pool_idx) <= batch_size:
        return pool_idx.copy()

    if strategy == "random":
        return rng.choice(pool_idx, size=batch_size, replace=False)

    if strategy == "uncertainty":
        score = std

    elif strategy == "ucb_goal":
        if goal == "maximize":
            score = mean + beta * std
        else:
            score = -mean + beta * std

    elif strategy == "uncertainty_diversity":
        X_pool = X_all[pool_idx]
        X_labeled = X_all[labeled_idx]
        dist = pairwise_distances(X_pool, X_labeled, metric="euclidean").min(axis=1)

        def normalize(v):
            v = np.asarray(v, dtype=float)
            denom = v.max() - v.min()
            if denom < 1e-12:
                return np.zeros_like(v)
            return (v - v.min()) / denom

        score = 0.5 * normalize(std) + 0.5 * normalize(dist)

    else:
        raise ValueError(f"Unknown active-learning strategy: {strategy}")

    order = np.argsort(-score)
    return pool_idx[order[:batch_size]]


def true_topk_indices(y: np.ndarray, goal: str, k: int) -> set:
    """Return the true top-k candidate indices under a target-specific goal."""
    if goal == "maximize":
        order = np.argsort(-y)
    else:
        order = np.argsort(y)
    return set(order[:k].tolist())


def evaluate_state(
    df: pd.DataFrame,
    labeled_idx: np.ndarray,
    pool_idx: np.ndarray,
    mean_pool: np.ndarray,
    std_pool: np.ndarray,
    topk_set: set,
    goal: str,
) -> Dict[str, float]:
    """
    Evaluate active-learning state.

    We report:
        - pool MAE/RMSE/R2: prediction quality on currently unlabeled samples
        - selected top-k recovery: how many true top-k candidates have already
          been selected by the simulated DFT campaign
        - predicted top-k recall in the current pool: how many true top-k
          candidates are present among the model's predicted top-k pool samples
    """
    y = df["target_adsorption_energy_eV"].astype(float).values
    y_pool = y[pool_idx]

    pool_mae = mean_absolute_error(y_pool, mean_pool) if len(pool_idx) else np.nan
    pool_rmse = rmse(y_pool, mean_pool) if len(pool_idx) else np.nan
    pool_r2 = safe_r2(y_pool, mean_pool) if len(pool_idx) else np.nan

    selected_set = set(labeled_idx.tolist())
    selected_topk_recovered = len(selected_set.intersection(topk_set))
    selected_topk_recovery_rate = selected_topk_recovered / max(len(topk_set), 1)

    # Predicted top-k from unlabeled pool.
    k = min(len(topk_set), len(pool_idx))
    if k > 0:
        if goal == "maximize":
            pred_order = np.argsort(-mean_pool)
        else:
            pred_order = np.argsort(mean_pool)
        pred_top_pool_idx = set(pool_idx[pred_order[:k]].tolist())
        predicted_topk_recovered = len(pred_top_pool_idx.intersection(topk_set))
        predicted_topk_recovery_rate = predicted_topk_recovered / max(len(topk_set), 1)
    else:
        predicted_topk_recovered = 0
        predicted_topk_recovery_rate = np.nan

    abs_err = np.abs(mean_pool - y_pool) if len(pool_idx) else np.array([])
    corr = float(np.corrcoef(abs_err, std_pool)[0, 1]) if len(pool_idx) > 2 and np.std(std_pool) > 1e-12 else np.nan

    return {
        "n_labeled": int(len(labeled_idx)),
        "n_pool": int(len(pool_idx)),
        "pool_MAE": float(pool_mae),
        "pool_RMSE": float(pool_rmse),
        "pool_R2": float(pool_r2),
        "selected_topk_recovered": int(selected_topk_recovered),
        "selected_topk_recovery_rate": float(selected_topk_recovery_rate),
        "predicted_topk_recovered": int(predicted_topk_recovered),
        "predicted_topk_recovery_rate": float(predicted_topk_recovery_rate),
        "mean_pool_std": float(np.mean(std_pool)) if len(std_pool) else np.nan,
        "corr_abs_error_std": corr,
    }


def run_one_simulation(
    df: pd.DataFrame,
    target: str,
    feature_set: str,
    numeric: List[str],
    categorical: List[str],
    strategy: str,
    repeat: int,
    seed: int,
    n_initial: int,
    batch_size: int,
    max_labels: int | None,
    topk: int,
    beta: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run one retrospective active-learning trajectory."""
    rng = np.random.default_rng(seed + 1000 * repeat)
    n = len(df)
    y = df["target_adsorption_energy_eV"].astype(float).values
    goal = TARGET_GOAL.get(target, "minimize")

    n_initial_eff = min(n_initial, max(5, n - 1))
    max_labels_eff = n if max_labels is None else min(max_labels, n)
    max_labels_eff = max(max_labels_eff, n_initial_eff)

    all_idx = np.arange(n)
    labeled_idx = np.sort(rng.choice(all_idx, size=n_initial_eff, replace=False))
    pool_idx = np.array([i for i in all_idx if i not in set(labeled_idx.tolist())], dtype=int)

    topk_set = true_topk_indices(y, goal=goal, k=min(topk, n))

    curve_rows = []
    selected_rows = []
    round_id = 0

    while len(labeled_idx) < max_labels_eff and len(pool_idx) > 0:
        mean_pool, std_pool, X_all, _ = fit_surrogate_for_pool(
            df=df,
            labeled_idx=labeled_idx,
            pool_idx=pool_idx,
            numeric=numeric,
            categorical=categorical,
            seed=seed + repeat + round_id,
        )

        state = evaluate_state(
            df=df,
            labeled_idx=labeled_idx,
            pool_idx=pool_idx,
            mean_pool=mean_pool,
            std_pool=std_pool,
            topk_set=topk_set,
            goal=goal,
        )
        state.update({
            "target": target,
            "feature_set": feature_set,
            "strategy": strategy,
            "repeat": repeat,
            "round": round_id,
            "goal": goal,
            "topk": int(min(topk, n)),
        })
        curve_rows.append(state)

        next_batch_size = min(batch_size, max_labels_eff - len(labeled_idx), len(pool_idx))
        if next_batch_size <= 0:
            break

        next_idx = select_next_batch(
            strategy=strategy,
            pool_idx=pool_idx,
            labeled_idx=labeled_idx,
            mean=mean_pool,
            std=std_pool,
            X_all=X_all,
            y_labeled=y[labeled_idx],
            goal=goal,
            batch_size=next_batch_size,
            rng=rng,
            beta=beta,
        )

        for idx in next_idx:
            selected_rows.append({
                "target": target,
                "feature_set": feature_set,
                "strategy": strategy,
                "repeat": repeat,
                "round_selected": round_id + 1,
                "sample_index_within_target": int(idx),
                "ml_sample_id": df.iloc[idx]["ml_sample_id"],
                "structure_id": df.iloc[idx]["structure_id"],
                "alloy": df.iloc[idx]["alloy"],
                "M_element": df.iloc[idx]["M_element"],
                "motif": df.iloc[idx]["motif"],
                "motif_family": df.iloc[idx].get("motif_family", ""),
                "target_adsorption_energy_eV": float(y[idx]),
                "is_true_topk": int(idx in topk_set),
            })

        labeled_set = set(labeled_idx.tolist())
        labeled_set.update(next_idx.tolist())
        labeled_idx = np.array(sorted(labeled_set), dtype=int)
        pool_idx = np.array([i for i in all_idx if i not in labeled_set], dtype=int)
        round_id += 1

    # Final state after last acquisition.
    if len(pool_idx) > 0 and len(labeled_idx) >= 5:
        mean_pool, std_pool, X_all, _ = fit_surrogate_for_pool(
            df=df,
            labeled_idx=labeled_idx,
            pool_idx=pool_idx,
            numeric=numeric,
            categorical=categorical,
            seed=seed + repeat + round_id,
        )
        state = evaluate_state(df, labeled_idx, pool_idx, mean_pool, std_pool, topk_set, goal)
        state.update({
            "target": target,
            "feature_set": feature_set,
            "strategy": strategy,
            "repeat": repeat,
            "round": round_id,
            "goal": goal,
            "topk": int(min(topk, n)),
        })
        curve_rows.append(state)

    return pd.DataFrame(curve_rows), pd.DataFrame(selected_rows)


def summarize_curves(curves: pd.DataFrame) -> pd.DataFrame:
    """Summarize active-learning curves over repeats."""
    group_cols = ["target", "feature_set", "strategy", "n_labeled"]
    value_cols = [
        "pool_MAE",
        "pool_RMSE",
        "pool_R2",
        "selected_topk_recovery_rate",
        "predicted_topk_recovery_rate",
        "mean_pool_std",
        "corr_abs_error_std",
    ]
    rows = []
    for keys, g in curves.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        for col in value_cols:
            row[f"{col}_mean"] = float(g[col].mean())
            row[f"{col}_std"] = float(g[col].std(ddof=0))
            row[f"{col}_median"] = float(g[col].median())
        row["n_repeats_observed"] = int(g["repeat"].nunique())
        rows.append(row)
    return pd.DataFrame(rows)


def plot_active_learning(summary: pd.DataFrame) -> None:
    """Create quick-look active-learning figures."""
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    for target, g_target in summary.groupby("target"):
        for feature_set, g in g_target.groupby("feature_set"):
            safe_feature = feature_set.replace("/", "_")

            fig, ax = plt.subplots(figsize=(6.2, 4.0))
            for strategy, gs in g.groupby("strategy"):
                gs = gs.sort_values("n_labeled")
                ax.plot(gs["n_labeled"], gs["pool_MAE_mean"], marker="o", linewidth=1.4, label=strategy)
            ax.set_xlabel("Number of labeled DFT samples")
            ax.set_ylabel("Pool MAE / eV")
            ax.set_title(f"Active learning MAE: {target}\n{feature_set}")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(OUTPUT_FIG_DIR / f"active_learning_MAE_{target}_{safe_feature}.png", dpi=300, bbox_inches="tight")
            fig.savefig(OUTPUT_FIG_DIR / f"active_learning_MAE_{target}_{safe_feature}.svg", bbox_inches="tight")
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(6.2, 4.0))
            for strategy, gs in g.groupby("strategy"):
                gs = gs.sort_values("n_labeled")
                ax.plot(gs["n_labeled"], gs["selected_topk_recovery_rate_mean"], marker="o", linewidth=1.4, label=strategy)
            ax.set_xlabel("Number of labeled DFT samples")
            ax.set_ylabel("True top-k recovery rate")
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"Candidate recovery: {target}\n{feature_set}")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(OUTPUT_FIG_DIR / f"active_learning_topk_recovery_{target}_{safe_feature}.png", dpi=300, bbox_inches="tight")
            fig.savefig(OUTPUT_FIG_DIR / f"active_learning_topk_recovery_{target}_{safe_feature}.svg", bbox_inches="tight")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-path", default=str(OUTPUT_TABLE_DIR / "megnet_latent_vectors.csv"))
    parser.add_argument("--graph-local-path", default=str(OUTPUT_TABLE_DIR / "graph_local_descriptors.csv"))
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=["descriptor_plus_megnet_latent", "full_current_plus_megnet_latent"],
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["random", "uncertainty", "ucb_goal"],
        choices=["random", "uncertainty", "ucb_goal", "uncertainty_diversity"],
    )
    parser.add_argument("--targets", nargs="+", default=["CO_at_Pt", "OH_at_Pt", "OH_at_M"])
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--n-initial", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-labels", type=int, default=0, help="0 means use all available labels.")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    OUTPUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    max_labels = None if args.max_labels <= 0 else args.max_labels

    tables = load_modeling_table(Path(args.latent_path), Path(args.graph_local_path))

    all_curves = []
    all_selected = []

    for target in args.targets:
        if target not in tables:
            print(f"[SKIP] target={target}: no data table loaded.")
            continue

        df = tables[target].copy()
        for feature_set in args.feature_sets:
            numeric, categorical = get_feature_columns(df, target, feature_set)
            if not numeric and not categorical:
                print(f"[SKIP] target={target}, feature_set={feature_set}: no features.")
                continue

            for col in numeric:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            for strategy in args.strategies:
                for repeat in range(args.n_repeats):
                    print(
                        f"[RUN] target={target}, feature_set={feature_set}, "
                        f"strategy={strategy}, repeat={repeat+1}/{args.n_repeats}"
                    )
                    curve_df, selected_df = run_one_simulation(
                        df=df,
                        target=target,
                        feature_set=feature_set,
                        numeric=numeric,
                        categorical=categorical,
                        strategy=strategy,
                        repeat=repeat,
                        seed=args.seed,
                        n_initial=args.n_initial,
                        batch_size=args.batch_size,
                        max_labels=max_labels,
                        topk=args.topk,
                        beta=args.beta,
                    )
                    all_curves.append(curve_df)
                    if not selected_df.empty:
                        all_selected.append(selected_df)

    curves = pd.concat(all_curves, ignore_index=True)
    selected = pd.concat(all_selected, ignore_index=True) if all_selected else pd.DataFrame()
    summary = summarize_curves(curves)

    curves.to_csv(OUTPUT_TABLE_DIR / "active_learning_curves.csv", index=False)
    selected.to_csv(OUTPUT_TABLE_DIR / "active_learning_selected_samples.csv", index=False)
    summary.to_csv(OUTPUT_TABLE_DIR / "active_learning_summary.csv", index=False)

    config = vars(args).copy()
    config["max_labels_resolved"] = max_labels
    (OUTPUT_TABLE_DIR / "active_learning_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    plot_active_learning(summary)

    print("\nRetrospective active-learning simulation finished.")
    print(f"Curves:   {OUTPUT_TABLE_DIR / 'active_learning_curves.csv'}")
    print(f"Selected: {OUTPUT_TABLE_DIR / 'active_learning_selected_samples.csv'}")
    print(f"Summary:  {OUTPUT_TABLE_DIR / 'active_learning_summary.csv'}")
    print("\nFinal summary preview:")
    final_rows = summary.sort_values("n_labeled").groupby(["target", "feature_set", "strategy"], as_index=False).tail(1)
    cols = [
        "target", "feature_set", "strategy", "n_labeled",
        "pool_MAE_mean", "selected_topk_recovery_rate_mean", "predicted_topk_recovery_rate_mean",
    ]
    print(final_rows[cols].to_string(index=False))


if __name__ == "__main__":
    main()
