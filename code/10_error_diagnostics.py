#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_error_diagnostics.py

Generate error-analysis tables and simple figures from existing ML prediction outputs.

Inputs:
    outputs/tables/descriptor_baseline_results.csv
    outputs/tables/descriptor_baseline_cv_predictions.csv

Outputs:
    outputs/tables/best_model_by_target_<CV>.csv
    outputs/tables/top_error_cases_best_models.csv
    outputs/tables/error_by_M_element_all_best_models.csv
    outputs/tables/error_by_motif_family_all_best_models.csv
    outputs/figures/error_by_M_element_<target>_<model>_<CV>.png
    outputs/figures/error_by_motif_family_<target>_<model>_<CV>.png
    outputs/figures/residual_vs_true_<target>_<model>_<CV>.png

Run from project root:
    python scripts/10_error_diagnostics.py

Options:
    python scripts/10_error_diagnostics.py --cv KFold5
    python scripts/10_error_diagnostics.py --top-n 20
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_OUT = PROJECT_ROOT / "outputs" / "tables"
FIG_OUT = PROJECT_ROOT / "outputs" / "figures"

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def r2_score_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return np.nan
    return float(1.0 - ss_res / ss_tot)

def recompute_metrics(pred):
    rows = []
    for (target, model, cv), g in pred.groupby(["target", "model", "cv"]):
        y_true = g["y_true"].astype(float)
        y_pred = g["y_pred"].astype(float)
        rows.append({
            "target": target,
            "model": model,
            "cv": cv,
            "n_prediction_rows": len(g),
            "MAE": float(np.mean(np.abs(y_pred - y_true))),
            "RMSE": rmse(y_true, y_pred),
            "R2": r2_score_np(y_true, y_pred),
            "mean_residual": float(np.mean(y_pred - y_true)),
            "max_abs_error": float(np.max(np.abs(y_pred - y_true))),
        })
    return pd.DataFrame(rows)

def save_bar(df, xcol, ycol, title, xlabel, ylabel, path_png):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(df[xcol].astype(str), df[ycol])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", default="KFold5", help="CV split to analyze, e.g. KFold5, LOOCV, RepeatedKFold5x10")
    parser.add_argument("--top-n", type=int, default=15)
    args = parser.parse_args()

    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    pred_path = TABLE_OUT / "descriptor_baseline_cv_predictions.csv"
    result_path = TABLE_OUT / "descriptor_baseline_results.csv"

    if not pred_path.exists():
        raise FileNotFoundError(f"Missing {pred_path}. Run 02_train_descriptor_baselines.py first.")

    pred = pd.read_csv(pred_path)
    for col in ["y_true", "y_pred"]:
        pred[col] = pd.to_numeric(pred[col], errors="coerce")
    pred["residual"] = pred["y_pred"] - pred["y_true"]
    pred["abs_error"] = pred["residual"].abs()

    if result_path.exists():
        results = pd.read_csv(result_path)
    else:
        results = recompute_metrics(pred)

    if args.cv not in set(pred["cv"]):
        available = ", ".join(sorted(pred["cv"].dropna().unique()))
        raise ValueError(f"CV {args.cv} not found. Available CVs: {available}")

    # Best model per target under selected CV.
    result_cv = results[results["cv"] == args.cv].copy()
    if result_cv.empty:
        result_cv = recompute_metrics(pred[pred["cv"] == args.cv])
    best = (
        result_cv.sort_values(["target", "MAE"])
        .groupby("target", as_index=False)
        .first()
    )
    best.to_csv(TABLE_OUT / f"best_model_by_target_{args.cv}.csv", index=False)

    top_cases = []
    error_by_element = []
    error_by_motif = []

    for _, row in best.iterrows():
        target = row["target"]
        model = row["model"]
        cv = row["cv"]

        g = pred[
            (pred["target"] == target) &
            (pred["model"] == model) &
            (pred["cv"] == cv)
        ].copy()

        if g.empty:
            continue

        # Top error cases.
        top = g.sort_values("abs_error", ascending=False).head(args.top_n)
        top_cases.append(top)

        # Error by element or alloy.
        group_col = "M_element" if "M_element" in g.columns else "alloy"
        if group_col in g.columns:
            e = (
                g.groupby(group_col, as_index=False)
                .agg(
                    n=("abs_error", "size"),
                    MAE=("abs_error", "mean"),
                    median_abs_error=("abs_error", "median"),
                    max_abs_error=("abs_error", "max"),
                    mean_residual=("residual", "mean"),
                )
                .sort_values("MAE", ascending=False)
            )
            e["target"] = target
            e["model"] = model
            e["cv"] = cv
            error_by_element.append(e)

            e.to_csv(TABLE_OUT / f"error_by_{group_col}_{target}_{model}_{cv}.csv", index=False)
            save_bar(
                e, group_col, "MAE",
                f"{target}: error by {group_col} ({model}, {cv})",
                group_col, "MAE / eV",
                FIG_OUT / f"error_by_{group_col}_{target}_{model}_{cv}.png"
            )

        # Error by motif family.
        if "motif_family" in g.columns:
            m = (
                g.groupby("motif_family", as_index=False)
                .agg(
                    n=("abs_error", "size"),
                    MAE=("abs_error", "mean"),
                    median_abs_error=("abs_error", "median"),
                    max_abs_error=("abs_error", "max"),
                    mean_residual=("residual", "mean"),
                )
                .sort_values("MAE", ascending=False)
            )
            m["target"] = target
            m["model"] = model
            m["cv"] = cv
            error_by_motif.append(m)

            m.to_csv(TABLE_OUT / f"error_by_motif_family_{target}_{model}_{cv}.csv", index=False)
            save_bar(
                m, "motif_family", "MAE",
                f"{target}: error by motif family ({model}, {cv})",
                "motif_family", "MAE / eV",
                FIG_OUT / f"error_by_motif_family_{target}_{model}_{cv}.png"
            )

        # Residual vs true.
        fig, ax = plt.subplots(figsize=(5.2, 3.9))
        ax.scatter(g["y_true"], g["residual"], s=28, alpha=0.85)
        ax.axhline(0.0, linestyle="--", linewidth=1.0)
        ax.set_xlabel("DFT adsorption energy / eV")
        ax.set_ylabel("Prediction residual / eV")
        ax.set_title(f"{target}: residual vs DFT ({model}, {cv})")
        fig.tight_layout()
        fig.savefig(FIG_OUT / f"residual_vs_true_{target}_{model}_{cv}.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIG_OUT / f"residual_vs_true_{target}_{model}_{cv}.svg", bbox_inches="tight")
        plt.close(fig)

    if top_cases:
        pd.concat(top_cases, ignore_index=True).to_csv(TABLE_OUT / "top_error_cases_best_models.csv", index=False)
    if error_by_element:
        pd.concat(error_by_element, ignore_index=True).to_csv(TABLE_OUT / "error_by_M_element_all_best_models.csv", index=False)
    if error_by_motif:
        pd.concat(error_by_motif, ignore_index=True).to_csv(TABLE_OUT / "error_by_motif_family_all_best_models.csv", index=False)

    print("Error diagnostics finished.")
    print(f"Best models:       {TABLE_OUT / ('best_model_by_target_' + args.cv + '.csv')}")
    print(f"Top error cases:   {TABLE_OUT / 'top_error_cases_best_models.csv'}")
    print(f"Error by element:  {TABLE_OUT / 'error_by_M_element_all_best_models.csv'}")
    print(f"Error by motif:    {TABLE_OUT / 'error_by_motif_family_all_best_models.csv'}")
    print(f"Figures:           {FIG_OUT}")

if __name__ == "__main__":
    main()
