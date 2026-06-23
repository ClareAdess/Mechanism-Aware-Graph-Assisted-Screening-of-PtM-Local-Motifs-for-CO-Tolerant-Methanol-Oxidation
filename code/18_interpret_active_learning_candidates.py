#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
18_interpret_active_learning_candidates.py

Interpret active-learning-selected PtM local motifs and extract design-rule
tables for the manuscript.

This script is a lightweight "candidate interpretation" layer, not a new model.
It converts the completed descriptor-guided MEGNet-GP active-learning workflow
into motif-level candidate interpretation.

Mechanistic screening filter:
    CO@Pt  : weaker CO binding is preferred, so higher E_CO@Pt is better.
    OH@M   : easier OH formation on M is preferred, so lower E_OH@M is better.
    OH pref: M should stabilize OH relative to Pt, so lower E_OH@M - E_OH@Pt is better.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "PtM_MOR_ML_handoff_v1"
TABLE_DIR = DATA_ROOT / "data_tables"
OUTPUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
OUTPUT_FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

TARGET_FILES = {
    "CO_at_Pt": "ml_dataset_CO_at_Pt.csv",
    "OH_at_Pt": "ml_dataset_OH_at_Pt.csv",
    "OH_at_M": "ml_dataset_OH_at_M.csv",
}

TARGET_GOAL = {
    "CO_at_Pt": "maximize",
    "OH_at_Pt": "minimize",
    "OH_at_M": "minimize",
}


def safe_rank(values: pd.Series, ascending: bool) -> pd.Series:
    """Return ranks while preserving NaN as bottom-ranked."""
    return values.rank(method="min", ascending=ascending, na_option="bottom")


def normalize_01(values: pd.Series, higher_is_better: bool) -> pd.Series:
    """Normalize a numeric series to [0, 1]."""
    v = pd.to_numeric(values, errors="coerce").astype(float)
    if v.notna().sum() == 0:
        return pd.Series(np.nan, index=values.index)
    v_min, v_max = float(v.min()), float(v.max())
    if abs(v_max - v_min) < 1e-12:
        return pd.Series(0.5, index=values.index)
    score = (v - v_min) / (v_max - v_min)
    if not higher_is_better:
        score = 1.0 - score
    return score


def load_target_tables() -> Dict[str, pd.DataFrame]:
    """Load target-specific adsorption-energy tables."""
    out = {}
    for target, filename in TARGET_FILES.items():
        path = TABLE_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing ML dataset table: {path}")
        df = pd.read_csv(path)
        df["target"] = target
        out[target] = df
    return out


def build_energy_pivot(target_tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a structure-level table with CO@Pt, OH@Pt, and OH@M energies."""
    base_cols = [
        "structure_id", "alloy", "M_element", "motif", "motif_family",
        "top_M_count", "sub_M_count", "is_Pt_skin",
        "is_top_M1", "is_top_M2", "is_top_M3",
        "is_top_M2_adj", "is_top_M2_sep", "is_top_M3_compact",
        "is_sub_M1", "is_sub_M3", "is_mixed",
        "n_atoms", "n_Pt", "n_M", "cell_a", "cell_b", "cell_c",
        "bare_structure_path",
    ]

    meta_frames = []
    for _, df in target_tables.items():
        cols = [c for c in base_cols if c in df.columns]
        meta_frames.append(df[cols].copy())
    meta = pd.concat(meta_frames, ignore_index=True).drop_duplicates(subset=["structure_id"])

    out = meta.copy()
    for target, df in target_tables.items():
        energy_col = f"E_{target}_eV"
        tmp = df[["structure_id", "target_adsorption_energy_eV"]].rename(
            columns={"target_adsorption_energy_eV": energy_col}
        )
        out = out.merge(tmp, on="structure_id", how="left")

    out["Delta_OH_M_minus_Pt_eV"] = out["E_OH_at_M_eV"] - out["E_OH_at_Pt_eV"]
    out["CO_minus_OH_M_eV"] = out["E_CO_at_Pt_eV"] - out["E_OH_at_M_eV"]

    out["has_CO_at_Pt"] = out["E_CO_at_Pt_eV"].notna().astype(int)
    out["has_OH_at_Pt"] = out["E_OH_at_Pt_eV"].notna().astype(int)
    out["has_OH_at_M"] = out["E_OH_at_M_eV"].notna().astype(int)
    out["has_all_three_targets"] = (
        out["has_CO_at_Pt"] & out["has_OH_at_Pt"] & out["has_OH_at_M"]
    ).astype(int)
    return out


def add_mechanistic_filter_scores(pivot: pd.DataFrame) -> pd.DataFrame:
    """
    Add transparent CO-tolerance candidate filter scores.

    This is a candidate interpretation filter, not a universal catalytic descriptor.
    """
    out = pivot.copy()

    out["CO_weak_score"] = normalize_01(out["E_CO_at_Pt_eV"], higher_is_better=True)
    out["OH_M_score"] = normalize_01(out["E_OH_at_M_eV"], higher_is_better=False)
    out["OH_M_preference_score"] = normalize_01(out["Delta_OH_M_minus_Pt_eV"], higher_is_better=False)

    score_cols = ["CO_weak_score", "OH_M_score", "OH_M_preference_score"]
    out["CO_tolerance_filter_score"] = out[score_cols].mean(axis=1, skipna=True)
    out["n_score_components_available"] = out[score_cols].notna().sum(axis=1)

    out["rank_CO_weak"] = safe_rank(out["E_CO_at_Pt_eV"], ascending=False)
    out["rank_OH_M"] = safe_rank(out["E_OH_at_M_eV"], ascending=True)
    out["rank_OH_M_preference"] = safe_rank(out["Delta_OH_M_minus_Pt_eV"], ascending=True)
    out["rank_CO_tolerance_filter"] = safe_rank(out["CO_tolerance_filter_score"], ascending=False)
    return out


def target_specific_top_candidates(target_tables: Dict[str, pd.DataFrame], topk: int) -> pd.DataFrame:
    """Return target-specific true top-k candidates based on target goals."""
    rows = []
    for target, df in target_tables.items():
        goal = TARGET_GOAL[target]
        ascending = (goal == "minimize")
        d = df.copy()
        d["target_rank"] = d["target_adsorption_energy_eV"].rank(method="first", ascending=ascending)
        top = d.sort_values("target_rank").head(topk)
        for _, r in top.iterrows():
            rows.append({
                "target": target,
                "goal": goal,
                "target_rank": int(r["target_rank"]),
                "ml_sample_id": r.get("ml_sample_id", ""),
                "structure_id": r["structure_id"],
                "alloy": r.get("alloy", ""),
                "M_element": r.get("M_element", ""),
                "motif": r.get("motif", ""),
                "motif_family": r.get("motif_family", ""),
                "top_M_count": r.get("top_M_count", np.nan),
                "sub_M_count": r.get("sub_M_count", np.nan),
                "target_adsorption_energy_eV": r["target_adsorption_energy_eV"],
            })
    return pd.DataFrame(rows)


def compute_first_hits(selected: pd.DataFrame, top_candidates: pd.DataFrame) -> pd.DataFrame:
    """Compute first active-learning hit for each true top-k candidate."""
    if selected.empty:
        return pd.DataFrame()

    rows = []
    top_keys = top_candidates[["target", "structure_id", "target_rank"]].drop_duplicates()

    for _, top in top_keys.iterrows():
        target = top["target"]
        sid = top["structure_id"]
        rank = int(top["target_rank"])
        subset = selected[(selected["target"] == target) & (selected["structure_id"] == sid)]

        if subset.empty:
            rows.append({
                "target": target,
                "structure_id": sid,
                "target_rank": rank,
                "feature_set": "",
                "strategy": "",
                "first_round_selected": np.nan,
                "first_n_labeled_estimate": np.nan,
                "n_repeats_selected": 0,
            })
            continue

        for (feature_set, strategy), g in subset.groupby(["feature_set", "strategy"]):
            first_round = float(g["round_selected"].min())
            rows.append({
                "target": target,
                "structure_id": sid,
                "target_rank": rank,
                "feature_set": feature_set,
                "strategy": strategy,
                "first_round_selected": first_round,
                "first_n_labeled_estimate": float(20 + 5 * first_round),
                "median_round_selected": float(g["round_selected"].median()),
                "n_repeats_selected": int(g["repeat"].nunique()),
                "n_total_selections": int(len(g)),
            })
    return pd.DataFrame(rows)


def summarize_selected_top_candidates(selected: pd.DataFrame) -> pd.DataFrame:
    """Summarize active-learning selected samples by strategy and feature set."""
    if selected.empty:
        return pd.DataFrame()

    rows = []
    group_cols = ["target", "feature_set", "strategy"]
    for keys, g in selected.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        row["n_selected_rows"] = int(len(g))
        row["n_unique_structures_selected"] = int(g["structure_id"].nunique())
        row["true_topk_fraction_selected_rows"] = float(g["is_true_topk"].mean()) if "is_true_topk" in g else np.nan
        row["n_true_topk_selected_rows"] = int(g["is_true_topk"].sum()) if "is_true_topk" in g else np.nan
        if "round_selected" in g:
            row["median_round_selected"] = float(g["round_selected"].median())
            row["mean_round_selected"] = float(g["round_selected"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def design_rule_summaries(filter_table: pd.DataFrame, top_n: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize top mechanistic-filter candidates by M element and motif family."""
    candidates = filter_table[
        filter_table["n_score_components_available"] >= 2
    ].sort_values("CO_tolerance_filter_score", ascending=False).head(top_n).copy()

    def summarize(group_cols: List[str]) -> pd.DataFrame:
        rows = []
        for keys, g in candidates.groupby(group_cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(group_cols, keys))
            row["n_candidates"] = int(len(g))
            row["mean_CO_tolerance_filter_score"] = float(g["CO_tolerance_filter_score"].mean())
            row["median_CO_tolerance_filter_score"] = float(g["CO_tolerance_filter_score"].median())
            row["mean_E_CO_at_Pt_eV"] = float(g["E_CO_at_Pt_eV"].mean()) if g["E_CO_at_Pt_eV"].notna().any() else np.nan
            row["mean_E_OH_at_M_eV"] = float(g["E_OH_at_M_eV"].mean()) if g["E_OH_at_M_eV"].notna().any() else np.nan
            row["mean_Delta_OH_M_minus_Pt_eV"] = float(g["Delta_OH_M_minus_Pt_eV"].mean()) if g["Delta_OH_M_minus_Pt_eV"].notna().any() else np.nan
            row["mean_top_M_count"] = float(pd.to_numeric(g["top_M_count"], errors="coerce").mean()) if "top_M_count" in g else np.nan
            row["mean_sub_M_count"] = float(pd.to_numeric(g["sub_M_count"], errors="coerce").mean()) if "sub_M_count" in g else np.nan
            rows.append(row)
        out = pd.DataFrame(rows)
        if not out.empty:
            out = out.sort_values(["n_candidates", "mean_CO_tolerance_filter_score"], ascending=[False, False])
        return out

    return summarize(["M_element"]), summarize(["motif_family"]), summarize(["M_element", "motif_family"])


def plot_candidate_figures(filter_table: pd.DataFrame, by_M: pd.DataFrame, by_motif: pd.DataFrame) -> None:
    """Generate quick-look candidate interpretation figures."""
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    d = filter_table[
        filter_table["E_CO_at_Pt_eV"].notna() & filter_table["E_OH_at_M_eV"].notna()
    ].copy()
    if not d.empty:
        fig, ax = plt.subplots(figsize=(5.2, 4.3))
        sc = ax.scatter(
            d["E_CO_at_Pt_eV"],
            d["E_OH_at_M_eV"],
            c=d["CO_tolerance_filter_score"],
            s=40,
            alpha=0.85,
        )
        ax.set_xlabel("E_CO@Pt / eV")
        ax.set_ylabel("E_OH@M / eV")
        ax.set_title("Candidate filter map: CO@Pt vs OH@M")
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("CO-tolerance filter score")
        fig.tight_layout()
        fig.savefig(OUTPUT_FIG_DIR / "candidate_interpretation_CO_vs_OH_M_score.png", dpi=300, bbox_inches="tight")
        fig.savefig(OUTPUT_FIG_DIR / "candidate_interpretation_CO_vs_OH_M_score.svg", bbox_inches="tight")
        plt.close(fig)

    if by_M is not None and not by_M.empty:
        top = by_M.head(12)
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        ax.bar(top["M_element"].astype(str), top["n_candidates"])
        ax.set_xlabel("M element")
        ax.set_ylabel("Count in top filtered candidates")
        ax.set_title("M-element enrichment in top candidate motifs")
        fig.tight_layout()
        fig.savefig(OUTPUT_FIG_DIR / "candidate_interpretation_top_M_elements.png", dpi=300, bbox_inches="tight")
        fig.savefig(OUTPUT_FIG_DIR / "candidate_interpretation_top_M_elements.svg", bbox_inches="tight")
        plt.close(fig)

    if by_motif is not None and not by_motif.empty:
        top = by_motif.head(12)
        fig, ax = plt.subplots(figsize=(7.0, 3.8))
        ax.bar(top["motif_family"].astype(str), top["n_candidates"])
        ax.set_xlabel("Motif family")
        ax.set_ylabel("Count in top filtered candidates")
        ax.set_title("Motif-family enrichment in top candidate motifs")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(OUTPUT_FIG_DIR / "candidate_interpretation_top_motif_families.png", dpi=300, bbox_inches="tight")
        fig.savefig(OUTPUT_FIG_DIR / "candidate_interpretation_top_motif_families.svg", bbox_inches="tight")
        plt.close(fig)


def write_markdown_report(
    path: Path,
    topk: int,
    filter_table: pd.DataFrame,
    top_candidates: pd.DataFrame,
    by_M: pd.DataFrame,
    by_motif: pd.DataFrame,
    by_M_motif: pd.DataFrame,
) -> None:
    """Write a manuscript-planning Markdown report."""
    path.parent.mkdir(parents=True, exist_ok=True)

    full = filter_table[filter_table["has_all_three_targets"] == 1]
    top_filter = filter_table.sort_values("CO_tolerance_filter_score", ascending=False).head(topk)

    lines = []
    lines.append("# Active-learning candidate interpretation\n")
    lines.append("## Purpose\n")
    lines.append(
        "This report interprets the active-learning-selected PtM local motifs. "
        "It does not introduce a new model. It converts the completed "
        "descriptor-guided MEGNet-GP active-learning workflow into candidate-level "
        "motif interpretation and design-rule evidence.\n"
    )
    lines.append("## Dataset coverage\n")
    lines.append(f"- Structures with all three adsorption targets: **{len(full)}**\n")
    lines.append(f"- Top candidates inspected by the mechanistic filter: **{topk}**\n")
    lines.append("## Mechanistic screening filter\n")
    lines.append(
        "The filter combines weak CO binding at Pt, favorable OH formation at M, "
        "and preferential OH formation at M relative to Pt. The score is used only "
        "for interpretation and ranking, not as a universal catalytic descriptor.\n"
    )

    lines.append("## Top mechanistic-filter candidates\n")
    cols = [
        "structure_id", "alloy", "M_element", "motif", "motif_family",
        "E_CO_at_Pt_eV", "E_OH_at_M_eV", "E_OH_at_Pt_eV",
        "Delta_OH_M_minus_Pt_eV", "CO_tolerance_filter_score",
    ]
    cols = [c for c in cols if c in top_filter.columns]
    lines.append(top_filter[cols].to_markdown(index=False))
    lines.append("\n")

    lines.append("## M-element enrichment among top filtered candidates\n")
    lines.append(by_M.head(12).to_markdown(index=False) if by_M is not None and not by_M.empty else "No M summary.")
    lines.append("\n")

    lines.append("## Motif-family enrichment among top filtered candidates\n")
    lines.append(by_motif.head(12).to_markdown(index=False) if by_motif is not None and not by_motif.empty else "No motif summary.")
    lines.append("\n")

    lines.append("## M element × motif-family combinations\n")
    lines.append(by_M_motif.head(20).to_markdown(index=False) if by_M_motif is not None and not by_M_motif.empty else "No M×motif summary.")
    lines.append("\n")

    lines.append("## Target-specific top candidates\n")
    target_cols = [
        "target", "goal", "target_rank", "structure_id", "alloy", "M_element",
        "motif", "motif_family", "target_adsorption_energy_eV",
    ]
    target_cols = [c for c in target_cols if c in top_candidates.columns]
    lines.append(top_candidates[target_cols].to_markdown(index=False))
    lines.append("\n")

    lines.append("## Suggested manuscript wording\n")
    lines.append(
        "Retrospective active learning was further interpreted at the candidate "
        "level to identify which local PtM motifs were repeatedly recovered as "
        "CO-tolerance-relevant candidates. Rather than introducing a separate "
        "optimization problem, the three adsorption targets were used as a "
        "transparent mechanistic filter: weak CO binding at Pt, favorable OH "
        "formation at M, and preferential OH stabilization on M relative to Pt. "
        "This analysis converts the MEGNet-GP active-learning workflow from a "
        "prediction task into motif-level design guidance.\n"
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--candidate-top-n", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    OUTPUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    target_tables = load_target_tables()
    pivot = build_energy_pivot(target_tables)
    filter_table = add_mechanistic_filter_scores(pivot)
    top_candidates = target_specific_top_candidates(target_tables, topk=args.topk)

    selected_path = OUTPUT_TABLE_DIR / "active_learning_selected_samples.csv"
    if selected_path.exists():
        selected = pd.read_csv(selected_path)
    else:
        selected = pd.DataFrame()
        print(f"[WARN] Missing active-learning selected-samples table: {selected_path}")

    first_hits = compute_first_hits(selected, top_candidates)
    strategy_summary = summarize_selected_top_candidates(selected)
    by_M, by_motif, by_M_motif = design_rule_summaries(filter_table, top_n=args.candidate_top_n)

    pivot.to_csv(OUTPUT_TABLE_DIR / "candidate_energy_pivot.csv", index=False)
    filter_table.sort_values("CO_tolerance_filter_score", ascending=False).to_csv(
        OUTPUT_TABLE_DIR / "candidate_mechanistic_filter_table.csv", index=False
    )
    top_candidates.to_csv(OUTPUT_TABLE_DIR / "target_specific_top_candidates.csv", index=False)
    first_hits.to_csv(OUTPUT_TABLE_DIR / "active_learning_top_candidate_first_hits.csv", index=False)
    strategy_summary.to_csv(OUTPUT_TABLE_DIR / "active_learning_candidate_strategy_summary.csv", index=False)
    by_M.to_csv(OUTPUT_TABLE_DIR / "candidate_design_rule_summary_by_M.csv", index=False)
    by_motif.to_csv(OUTPUT_TABLE_DIR / "candidate_design_rule_summary_by_motif.csv", index=False)
    by_M_motif.to_csv(OUTPUT_TABLE_DIR / "candidate_design_rule_summary_by_M_and_motif.csv", index=False)

    key_numbers = {
        "topk": args.topk,
        "candidate_top_n": args.candidate_top_n,
        "n_structures_total": int(len(filter_table)),
        "n_structures_with_all_three_targets": int((filter_table["has_all_three_targets"] == 1).sum()),
        "n_target_specific_top_candidates": int(len(top_candidates)),
        "n_active_learning_selected_rows": int(len(selected)),
        "n_first_hit_rows": int(len(first_hits)),
        "best_filter_score": float(filter_table["CO_tolerance_filter_score"].max()),
    }
    (OUTPUT_TABLE_DIR / "active_learning_candidate_interpretation_key_numbers.json").write_text(
        json.dumps(key_numbers, indent=2), encoding="utf-8"
    )

    plot_candidate_figures(filter_table, by_M, by_motif)
    write_markdown_report(
        path=OUTPUT_REPORT_DIR / "active_learning_candidate_interpretation.md",
        topk=args.topk,
        filter_table=filter_table,
        top_candidates=top_candidates,
        by_M=by_M,
        by_motif=by_motif,
        by_M_motif=by_M_motif,
    )

    print("\nActive-learning candidate interpretation finished.")
    print(f"Mechanistic filter: {OUTPUT_TABLE_DIR / 'candidate_mechanistic_filter_table.csv'}")
    print(f"Top candidates:     {OUTPUT_TABLE_DIR / 'target_specific_top_candidates.csv'}")
    print(f"Design rules by M:  {OUTPUT_TABLE_DIR / 'candidate_design_rule_summary_by_M.csv'}")
    print(f"Design rules motif: {OUTPUT_TABLE_DIR / 'candidate_design_rule_summary_by_motif.csv'}")
    print(f"Report:             {OUTPUT_REPORT_DIR / 'active_learning_candidate_interpretation.md'}")
    print("\nKey numbers:")
    print(json.dumps(key_numbers, indent=2))


if __name__ == "__main__":
    main()
