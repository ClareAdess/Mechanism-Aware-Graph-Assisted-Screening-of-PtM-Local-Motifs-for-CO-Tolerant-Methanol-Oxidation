#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_build_megnet_graph_dataset.py

Build TensorFlow-ready graph inputs for the descriptor-guided MEGNet-style encoder.

Purpose
-------
Convert the current clean PtM MOR ML dataset into graph samples:

    bare relaxed POSCAR
    -> node features
    -> edge index and edge features
    -> state features
    -> adsorption-energy target
    -> auxiliary local-environment targets

This script DOES NOT train a model. It only prepares the graph input dataset.

Important leakage rule
----------------------
Only bare relaxed structures are used as graph inputs. Adsorption-relaxed
structures are not read or used.

Default output
--------------
outputs/megnet_graph_dataset/
    graph_samples_all_targets.pkl
    graph_tensors_all_targets.npz
    graph_dataset_manifest.csv
    graph_feature_spec.json
    graph_dataset_summary.json

    graph_tensors_CO_at_Pt.npz
    graph_tensors_OH_at_Pt.npz
    graph_tensors_OH_at_M.npz

Usage
-----
From project root:

    python scripts/13_build_megnet_graph_dataset.py

Optional:

    python scripts/13_build_megnet_graph_dataset.py --cutoff 5.0 --rbf-count 16 --overwrite
"""

from pathlib import Path
import argparse
import json
import math
import pickle
import shutil
from collections import Counter

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "PtM_MOR_ML_handoff_v1"
TABLE_DIR = DATA_ROOT / "data_tables"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "megnet_graph_dataset"
GRAPH_LOCAL_PATH = PROJECT_ROOT / "outputs" / "tables" / "graph_local_descriptors.csv"


TARGET_FILES = {
    "CO_at_Pt": "ml_dataset_CO_at_Pt.csv",
    "OH_at_Pt": "ml_dataset_OH_at_Pt.csv",
    "OH_at_M": "ml_dataset_OH_at_M.csv",
}

TARGET_TO_INDEX = {
    "CO_at_Pt": 0,
    "OH_at_Pt": 1,
    "OH_at_M": 2,
}

LAYER_TO_INDEX = {
    "top": 0,
    "subsurface": 1,
    "bottom": 2,
    "extra": 3,
    "unknown": 4,
}

MOTIF_FAMILY_TO_INDEX = {
    "Pt_skin": 0,
    "top_M1": 1,
    "top_M2_adj": 2,
    "top_M2_sep": 3,
    "top_M3": 4,
    "top_M3_compact": 5,
    "sub_M1": 6,
    "sub_M3": 7,
    "mixed": 8,
    "unknown": 9,
}

# Simple periodic-table / elemental property table used in earlier scripts.
# Values are deliberately simple physical descriptors, not adsorption-derived labels.
ELEMENT_PROPS = {
    "Ag": {"Z": 47, "period": 5, "group": 11, "chi": 1.93, "radius": 144.0},
    "Au": {"Z": 79, "period": 6, "group": 11, "chi": 2.54, "radius": 144.0},
    "Bi": {"Z": 83, "period": 6, "group": 15, "chi": 2.02, "radius": 156.0},
    "Cd": {"Z": 48, "period": 5, "group": 12, "chi": 1.69, "radius": 151.0},
    "Co": {"Z": 27, "period": 4, "group": 9,  "chi": 1.88, "radius": 125.0},
    "Cu": {"Z": 29, "period": 4, "group": 11, "chi": 1.90, "radius": 128.0},
    "Fe": {"Z": 26, "period": 4, "group": 8,  "chi": 1.83, "radius": 126.0},
    "Ir": {"Z": 77, "period": 6, "group": 9,  "chi": 2.20, "radius": 136.0},
    "Mo": {"Z": 42, "period": 5, "group": 6,  "chi": 2.16, "radius": 139.0},
    "Ni": {"Z": 28, "period": 4, "group": 10, "chi": 1.91, "radius": 124.0},
    "Os": {"Z": 76, "period": 6, "group": 8,  "chi": 2.20, "radius": 135.0},
    "Pb": {"Z": 82, "period": 6, "group": 14, "chi": 2.33, "radius": 154.0},
    "Pd": {"Z": 46, "period": 5, "group": 10, "chi": 2.20, "radius": 137.0},
    "Pt": {"Z": 78, "period": 6, "group": 10, "chi": 2.28, "radius": 139.0},
    "Rh": {"Z": 45, "period": 5, "group": 9,  "chi": 2.28, "radius": 134.0},
    "Ru": {"Z": 44, "period": 5, "group": 8,  "chi": 2.20, "radius": 134.0},
    "Sn": {"Z": 50, "period": 5, "group": 14, "chi": 1.96, "radius": 145.0},
    "Zn": {"Z": 30, "period": 4, "group": 12, "chi": 1.65, "radius": 134.0},
}


NODE_FEATURE_NAMES = [
    "atomic_number_scaled",
    "is_Pt",
    "is_M",
    "electronegativity_scaled",
    "atomic_radius_scaled",
    "group_scaled",
    "period_scaled",
    "layer_top",
    "layer_subsurface",
    "layer_bottom",
    "layer_extra_or_unknown",
    "is_target_site",
    "distance_to_target_scaled",
    "z_relative_scaled",
]

EDGE_BASE_FEATURE_NAMES = [
    "distance_scaled",
    "same_layer",
    "cross_layer",
    "source_is_target",
    "target_is_target",
]

STATE_FEATURE_NAMES = [
    "target_CO_at_Pt",
    "target_OH_at_Pt",
    "target_OH_at_M",
    "M_atomic_number_scaled",
    "M_electronegativity_scaled",
    "M_atomic_radius_scaled",
    "M_group_scaled",
    "M_period_scaled",
]

AUX_NUMERIC_NAMES = [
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
    "ptsite_n_M_within_4.0A",
    "ptsite_M_fraction_within_4.0A",
    "ptsite_sum_M_exp_decay_lambda_2.0",
    "msite_n_M_within_4.0A",
    "msite_M_fraction_within_4.0A",
    "msite_sum_M_exp_decay_lambda_2.0",
]


def parse_poscar(path: Path):
    lines = [ln.rstrip() for ln in path.read_text(errors="ignore").splitlines() if ln.strip()]
    if len(lines) < 8:
        raise ValueError(f"POSCAR too short: {path}")
    scale = float(lines[1].split()[0])
    lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in range(2, 5)], dtype=float) * scale

    elements = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    natoms = sum(counts)

    idx = 7
    selective = False
    if lines[idx].lower().startswith("s"):
        selective = True
        idx += 1

    mode = lines[idx].strip().lower()
    direct = mode.startswith("d")
    cart = mode.startswith("c") or mode.startswith("k")
    idx += 1

    coords_raw = []
    for i in range(natoms):
        coords_raw.append([float(x) for x in lines[idx + i].split()[:3]])
    coords_raw = np.array(coords_raw, dtype=float)

    symbols = []
    for el, ct in zip(elements, counts):
        symbols.extend([el] * ct)

    if direct:
        frac = coords_raw.copy()
        frac = frac - np.floor(frac)
        cart_coords = frac @ lattice
    elif cart:
        cart_coords = coords_raw * scale
        frac = cart_coords @ np.linalg.inv(lattice)
        frac = frac - np.floor(frac)
        cart_coords = frac @ lattice
    else:
        raise ValueError(f"Unknown POSCAR coordinate mode in {path}: {mode}")

    return symbols, lattice, frac, cart_coords


def assign_layers(cart_coords, atoms_per_layer=9):
    z = cart_coords[:, 2]
    order = np.argsort(-z)
    layer = np.array(["unknown"] * len(z), dtype=object)
    n = len(z)

    if n >= 3 * atoms_per_layer:
        layer[order[:atoms_per_layer]] = "top"
        layer[order[atoms_per_layer:2*atoms_per_layer]] = "subsurface"
        layer[order[2*atoms_per_layer:3*atoms_per_layer]] = "bottom"
        if n > 3 * atoms_per_layer:
            layer[order[3*atoms_per_layer:]] = "extra"
    else:
        k = max(n // 3, 1)
        layer[order[:k]] = "top"
        layer[order[k:2*k]] = "subsurface"
        layer[order[2*k:]] = "bottom"
    return layer


def min_image_delta(frac_i, frac_j, lattice):
    df = np.array(frac_j, dtype=float) - np.array(frac_i, dtype=float)
    # Slab: periodic in x/y, not in z.
    df[0] -= np.round(df[0])
    df[1] -= np.round(df[1])
    cart = df @ lattice
    return cart


def min_image_distance(frac_i, frac_j, lattice):
    return float(np.linalg.norm(min_image_delta(frac_i, frac_j, lattice)))


def xy_center_distance(frac_i, lattice):
    df = np.array(frac_i, dtype=float).copy()
    df[0] -= 0.5
    df[1] -= 0.5
    df[0] -= np.round(df[0])
    df[1] -= np.round(df[1])
    df[2] = 0.0
    return float(np.linalg.norm(df @ lattice))


def choose_target_site(symbols, frac, lattice, layers, m_element, adsorption_type):
    top_indices = [i for i, lay in enumerate(layers) if lay == "top"]

    if adsorption_type in ["CO_at_Pt", "OH_at_Pt"]:
        candidates = [i for i in top_indices if symbols[i] == "Pt"]
        note = "top_layer_Pt_closest_to_xy_center"
        if not candidates:
            candidates = [i for i, s in enumerate(symbols) if s == "Pt"]
            note = "no_top_Pt_found_closest_Pt_selected"
    elif adsorption_type == "OH_at_M":
        candidates = [i for i in top_indices if symbols[i] == m_element]
        note = "top_layer_M_closest_to_xy_center"
        if not candidates:
            candidates = [i for i, s in enumerate(symbols) if s == m_element]
            note = "no_top_M_found_closest_M_selected"
    else:
        raise ValueError(f"Unknown adsorption_type: {adsorption_type}")

    if not candidates:
        return None, "no_valid_target_site"

    target_idx = min(candidates, key=lambda i: xy_center_distance(frac[i], lattice))
    return int(target_idx), note


def rbf_expand(distance, centers, gamma):
    d = float(distance)
    return np.exp(-gamma * (d - centers) ** 2)


def onehot(index, size):
    arr = np.zeros(size, dtype=np.float32)
    if index is not None and 0 <= index < size:
        arr[index] = 1.0
    return arr


def atom_props(symbol):
    return ELEMENT_PROPS.get(symbol, {"Z": 0, "period": 0, "group": 0, "chi": 0.0, "radius": 0.0})


def build_node_features(symbols, frac, cart_coords, lattice, layers, m_element, target_idx):
    target_frac = frac[target_idx]
    target_z = cart_coords[target_idx, 2]
    features = []

    for i, sym in enumerate(symbols):
        p = atom_props(sym)
        layer = str(layers[i])
        layer_top = 1.0 if layer == "top" else 0.0
        layer_sub = 1.0 if layer == "subsurface" else 0.0
        layer_bottom = 1.0 if layer == "bottom" else 0.0
        layer_other = 1.0 if layer not in ["top", "subsurface", "bottom"] else 0.0
        dist_to_target = min_image_distance(target_frac, frac[i], lattice)

        features.append([
            p["Z"] / 100.0,
            1.0 if sym == "Pt" else 0.0,
            1.0 if sym == m_element else 0.0,
            p["chi"] / 3.0,
            p["radius"] / 200.0,
            p["group"] / 18.0,
            p["period"] / 7.0,
            layer_top,
            layer_sub,
            layer_bottom,
            layer_other,
            1.0 if i == target_idx else 0.0,
            dist_to_target / 10.0,
            (cart_coords[i, 2] - target_z) / 10.0,
        ])

    return np.array(features, dtype=np.float32)


def build_edges(symbols, frac, lattice, layers, target_idx, cutoff, rbf_centers, rbf_gamma):
    edge_index = []
    edge_features = []

    n = len(symbols)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dist = min_image_distance(frac[i], frac[j], lattice)
            if dist <= cutoff:
                same_layer = 1.0 if str(layers[i]) == str(layers[j]) else 0.0
                cross_layer = 1.0 - same_layer
                base = np.array([
                    dist / cutoff,
                    same_layer,
                    cross_layer,
                    1.0 if i == target_idx else 0.0,
                    1.0 if j == target_idx else 0.0,
                ], dtype=np.float32)
                rbf = rbf_expand(dist, rbf_centers, rbf_gamma).astype(np.float32)
                edge_index.append([i, j])
                edge_features.append(np.concatenate([base, rbf], axis=0))

    if not edge_index:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0, len(EDGE_BASE_FEATURE_NAMES) + len(rbf_centers)), dtype=np.float32)

    return np.array(edge_index, dtype=np.int32), np.array(edge_features, dtype=np.float32)


def build_state_features(target, m_element):
    t = onehot(TARGET_TO_INDEX[target], len(TARGET_TO_INDEX))
    p = atom_props(m_element)
    props = np.array([
        p["Z"] / 100.0,
        p["chi"] / 3.0,
        p["radius"] / 200.0,
        p["group"] / 18.0,
        p["period"] / 7.0,
    ], dtype=np.float32)
    return np.concatenate([t, props], axis=0).astype(np.float32)


def safe_float(row, col, default=np.nan):
    if col not in row:
        return default
    try:
        return float(row[col])
    except Exception:
        return default


def build_aux_numeric(row):
    return np.array([safe_float(row, col) for col in AUX_NUMERIC_NAMES], dtype=np.float32)


def motif_family_index(row):
    fam = str(row.get("motif_family", "unknown"))
    return int(MOTIF_FAMILY_TO_INDEX.get(fam, MOTIF_FAMILY_TO_INDEX["unknown"]))


def load_clean_target_rows():
    tables = []
    for target, fn in TARGET_FILES.items():
        path = TABLE_DIR / fn
        if not path.exists():
            raise FileNotFoundError(f"Missing target table: {path}")
        df = pd.read_csv(path)
        df["target"] = target
        tables.append(df)
    data = pd.concat(tables, ignore_index=True)

    # Add graph-local descriptors if available; useful for auxiliary supervision labels.
    if GRAPH_LOCAL_PATH.exists():
        graph_local = pd.read_csv(GRAPH_LOCAL_PATH)
        join_cols = ["structure_id", "alloy", "M_element", "motif", "bare_structure_path"]
        keep_cols = join_cols + [c for c in AUX_NUMERIC_NAMES if c in graph_local.columns]
        graph_local = graph_local[keep_cols].drop_duplicates(subset=join_cols)
        data = data.merge(graph_local, on=join_cols, how="left", suffixes=("", "_graphlocal"))

    return data


def build_samples(args):
    data = load_clean_target_rows()
    rbf_centers = np.linspace(args.rbf_min, args.cutoff, args.rbf_count).astype(np.float32)
    rbf_gamma = float(args.rbf_gamma)
    if args.rbf_gamma <= 0:
        spacing = float(rbf_centers[1] - rbf_centers[0]) if len(rbf_centers) > 1 else 0.5
        rbf_gamma = 1.0 / max(spacing, 1e-6) ** 2

    samples = []
    error_rows = []

    for row_idx, row in data.iterrows():
        target = str(row["target"])
        rel = str(row["bare_structure_path"])
        poscar = DATA_ROOT / rel

        sample_id = str(row.get("ml_sample_id", f"sample_{row_idx:05d}"))
        m_element = str(row["M_element"])

        if not poscar.exists():
            error_rows.append({
                "ml_sample_id": sample_id,
                "target": target,
                "bare_structure_path": rel,
                "status": "missing_poscar",
            })
            continue

        try:
            symbols, lattice, frac, cart_coords = parse_poscar(poscar)
            layers = assign_layers(cart_coords, atoms_per_layer=args.atoms_per_layer)
            target_idx, target_note = choose_target_site(
                symbols=symbols,
                frac=frac,
                lattice=lattice,
                layers=layers,
                m_element=m_element,
                adsorption_type=target,
            )
            if target_idx is None:
                error_rows.append({
                    "ml_sample_id": sample_id,
                    "target": target,
                    "bare_structure_path": rel,
                    "status": "missing_target_site",
                })
                continue

            node_features = build_node_features(symbols, frac, cart_coords, lattice, layers, m_element, target_idx)
            edge_index, edge_features = build_edges(
                symbols=symbols,
                frac=frac,
                lattice=lattice,
                layers=layers,
                target_idx=target_idx,
                cutoff=args.cutoff,
                rbf_centers=rbf_centers,
                rbf_gamma=rbf_gamma,
            )
            state_features = build_state_features(target, m_element)
            y = float(row["target_adsorption_energy_eV"])

            sample = {
                "ml_sample_id": sample_id,
                "structure_id": str(row.get("structure_id", "")),
                "alloy": str(row.get("alloy", "")),
                "M_element": m_element,
                "motif": str(row.get("motif", "")),
                "motif_family": str(row.get("motif_family", "unknown")),
                "target": target,
                "target_index": int(TARGET_TO_INDEX[target]),
                "target_adsorption_energy_eV": y,
                "bare_structure_path": rel,
                "target_site_index_0based": int(target_idx),
                "target_site_element": symbols[target_idx],
                "target_site_layer": str(layers[target_idx]),
                "target_site_selection_note": target_note,
                "n_nodes": int(node_features.shape[0]),
                "n_edges": int(edge_index.shape[0]),
                "node_features": node_features,
                "edge_index": edge_index,
                "edge_features": edge_features,
                "state_features": state_features,
                "aux_numeric": build_aux_numeric(row),
                "motif_family_index": motif_family_index(row),
            }
            samples.append(sample)

        except Exception as exc:
            error_rows.append({
                "ml_sample_id": sample_id,
                "target": target,
                "bare_structure_path": rel,
                "status": "parse_or_graph_error",
                "error_message": str(exc),
            })

    return samples, pd.DataFrame(error_rows), rbf_centers, rbf_gamma


def pad_graph_tensors(samples):
    n = len(samples)
    max_nodes = max(s["n_nodes"] for s in samples)
    max_edges = max(s["n_edges"] for s in samples)
    node_dim = samples[0]["node_features"].shape[1]
    edge_dim = samples[0]["edge_features"].shape[1]
    state_dim = samples[0]["state_features"].shape[0]
    aux_dim = samples[0]["aux_numeric"].shape[0]

    node_features = np.zeros((n, max_nodes, node_dim), dtype=np.float32)
    node_mask = np.zeros((n, max_nodes), dtype=np.float32)
    edge_index = np.zeros((n, max_edges, 2), dtype=np.int32)
    edge_features = np.zeros((n, max_edges, edge_dim), dtype=np.float32)
    edge_mask = np.zeros((n, max_edges), dtype=np.float32)
    state_features = np.zeros((n, state_dim), dtype=np.float32)
    y = np.zeros((n,), dtype=np.float32)
    target_index = np.zeros((n,), dtype=np.int32)
    aux_numeric = np.zeros((n, aux_dim), dtype=np.float32)
    motif_family_index_arr = np.zeros((n,), dtype=np.int32)

    for i, s in enumerate(samples):
        nn = s["n_nodes"]
        ne = s["n_edges"]
        node_features[i, :nn, :] = s["node_features"]
        node_mask[i, :nn] = 1.0
        edge_index[i, :ne, :] = s["edge_index"]
        edge_features[i, :ne, :] = s["edge_features"]
        edge_mask[i, :ne] = 1.0
        state_features[i, :] = s["state_features"]
        y[i] = s["target_adsorption_energy_eV"]
        target_index[i] = s["target_index"]
        aux_numeric[i, :] = s["aux_numeric"]
        motif_family_index_arr[i] = s["motif_family_index"]

    return {
        "node_features": node_features,
        "node_mask": node_mask,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "edge_mask": edge_mask,
        "state_features": state_features,
        "y": y,
        "target_index": target_index,
        "aux_numeric": aux_numeric,
        "motif_family_index": motif_family_index_arr,
    }


def manifest_from_samples(samples):
    rows = []
    for i, s in enumerate(samples):
        rows.append({
            "graph_sample_index": i,
            "ml_sample_id": s["ml_sample_id"],
            "structure_id": s["structure_id"],
            "alloy": s["alloy"],
            "M_element": s["M_element"],
            "motif": s["motif"],
            "motif_family": s["motif_family"],
            "target": s["target"],
            "target_index": s["target_index"],
            "target_adsorption_energy_eV": s["target_adsorption_energy_eV"],
            "bare_structure_path": s["bare_structure_path"],
            "target_site_index_0based": s["target_site_index_0based"],
            "target_site_element": s["target_site_element"],
            "target_site_layer": s["target_site_layer"],
            "target_site_selection_note": s["target_site_selection_note"],
            "n_nodes": s["n_nodes"],
            "n_edges": s["n_edges"],
        })
    return pd.DataFrame(rows)


def save_npz_for_subset(samples, subset_name, out_path):
    if not samples:
        return
    tensors = pad_graph_tensors(samples)
    manifest = manifest_from_samples(samples)
    np.savez_compressed(out_path, **tensors)
    manifest.to_csv(out_path.with_suffix(".manifest.csv"), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", type=float, default=5.0, help="Edge cutoff in Angstrom.")
    parser.add_argument("--rbf-count", type=int, default=16)
    parser.add_argument("--rbf-min", type=float, default=0.5)
    parser.add_argument("--rbf-gamma", type=float, default=-1.0, help="If <=0, infer gamma from RBF spacing.")
    parser.add_argument("--atoms-per-layer", type=int, default=9)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if OUTPUT_ROOT.exists() and args.overwrite:
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    samples, errors, rbf_centers, rbf_gamma = build_samples(args)

    if len(samples) == 0:
        raise RuntimeError("No graph samples were built. Check input tables and POSCAR paths.")

    manifest = manifest_from_samples(samples)
    tensors = pad_graph_tensors(samples)

    with open(OUTPUT_ROOT / "graph_samples_all_targets.pkl", "wb") as f:
        pickle.dump(samples, f, protocol=4)

    np.savez_compressed(OUTPUT_ROOT / "graph_tensors_all_targets.npz", **tensors)
    manifest.to_csv(OUTPUT_ROOT / "graph_dataset_manifest.csv", index=False)

    if not errors.empty:
        errors.to_csv(OUTPUT_ROOT / "graph_dataset_build_errors.csv", index=False)

    # Per target tensor files.
    for target in TARGET_TO_INDEX:
        subset = [s for s in samples if s["target"] == target]
        save_npz_for_subset(subset, target, OUTPUT_ROOT / f"graph_tensors_{target}.npz")

    feature_spec = {
        "node_feature_names": NODE_FEATURE_NAMES,
        "edge_feature_names": EDGE_BASE_FEATURE_NAMES + [f"rbf_{i:02d}" for i in range(len(rbf_centers))],
        "state_feature_names": STATE_FEATURE_NAMES,
        "aux_numeric_names": AUX_NUMERIC_NAMES,
        "target_to_index": TARGET_TO_INDEX,
        "motif_family_to_index": MOTIF_FAMILY_TO_INDEX,
        "cutoff_A": args.cutoff,
        "rbf_centers": [float(x) for x in rbf_centers],
        "rbf_gamma": float(rbf_gamma),
        "leakage_rule": "Only bare relaxed POSCAR structures are used. Adsorption-relaxed structures are not used.",
    }
    (OUTPUT_ROOT / "graph_feature_spec.json").write_text(json.dumps(feature_spec, indent=2), encoding="utf-8")

    summary = {
        "n_samples": int(len(samples)),
        "n_errors": int(len(errors)),
        "n_by_target": {k: int(v) for k, v in Counter([s["target"] for s in samples]).items()},
        "n_by_M_element": {k: int(v) for k, v in Counter([s["M_element"] for s in samples]).items()},
        "max_nodes": int(tensors["node_features"].shape[1]),
        "max_edges": int(tensors["edge_features"].shape[1]),
        "node_feature_dim": int(tensors["node_features"].shape[2]),
        "edge_feature_dim": int(tensors["edge_features"].shape[2]),
        "state_feature_dim": int(tensors["state_features"].shape[1]),
        "aux_numeric_dim": int(tensors["aux_numeric"].shape[1]),
        "output_dir": str(OUTPUT_ROOT),
    }
    (OUTPUT_ROOT / "graph_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("MEGNet-style graph dataset build finished.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("")
    print("Key outputs:")
    print(f"  {OUTPUT_ROOT / 'graph_tensors_all_targets.npz'}")
    print(f"  {OUTPUT_ROOT / 'graph_samples_all_targets.pkl'}")
    print(f"  {OUTPUT_ROOT / 'graph_dataset_manifest.csv'}")
    print(f"  {OUTPUT_ROOT / 'graph_feature_spec.json'}")


if __name__ == "__main__":
    main()
