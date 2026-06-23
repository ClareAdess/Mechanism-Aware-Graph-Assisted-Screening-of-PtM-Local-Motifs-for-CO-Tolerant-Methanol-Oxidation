#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_extract_graph_local_descriptors.py

Extract site-centered graph-derived local descriptors from bare relaxed POSCAR files.

Input:
    data/PtM_MOR_ML_handoff_v1/data_tables/graph_structure_manifest.csv
    data/PtM_MOR_ML_handoff_v1/structures/bare_relaxed/<alloy>/<motif>/POSCAR

Output:
    outputs/tables/graph_local_descriptors.csv

Design:
    - Use bare relaxed structures only.
    - No adsorption structures are used, avoiding target leakage.
    - 3-layer / 27-atom slab is assumed by default.
    - Top/subsurface/bottom layers are assigned by sorted Cartesian z coordinate.
    - Pt-site descriptors: target Pt = top-layer Pt closest to xy cell center.
    - M-site descriptors: target M = top-layer M closest to xy cell center; if absent, closest non-Pt atom is recorded with layer note.

These descriptors are intended as interpretable graph/local-environment descriptors,
not as a full end-to-end GNN representation.
"""

from pathlib import Path
import argparse
import math
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "PtM_MOR_ML_handoff_v1"
TABLE_DIR = DATA_ROOT / "data_tables"
OUTPUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

M_PROPERTIES = {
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
    "Rh": {"Z": 45, "period": 5, "group": 9,  "chi": 2.28, "radius": 134.0},
    "Ru": {"Z": 44, "period": 5, "group": 8,  "chi": 2.20, "radius": 134.0},
    "Sn": {"Z": 50, "period": 5, "group": 14, "chi": 1.96, "radius": 145.0},
    "Zn": {"Z": 30, "period": 4, "group": 12, "chi": 1.65, "radius": 134.0},
    "Pt": {"Z": 78, "period": 6, "group": 10, "chi": 2.28, "radius": 139.0},
}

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
        raise ValueError(f"Cannot parse coordinate mode in POSCAR: {path}")

    return symbols, lattice, frac, cart_coords

def min_image_distance(frac_i, frac_j, lattice):
    df = np.array(frac_j) - np.array(frac_i)
    # Slab: periodic x/y, non-periodic z.
    df[0] -= np.round(df[0])
    df[1] -= np.round(df[1])
    # Keep z unwrapped to avoid vacuum wrapping.
    cart = df @ lattice
    return float(np.linalg.norm(cart)), cart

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
        # fallback: equal thirds
        k = max(n // 3, 1)
        layer[order[:k]] = "top"
        layer[order[k:2*k]] = "subsurface"
        layer[order[2*k:]] = "bottom"
    return layer

def xy_center_distance(frac, lattice):
    # Distance in periodic xy plane to fractional center (0.5, 0.5).
    df = frac.copy()
    df[0] -= 0.5
    df[1] -= 0.5
    df[0] -= np.round(df[0])
    df[1] -= np.round(df[1])
    df[2] = 0.0
    return float(np.linalg.norm(df @ lattice))

def choose_target_indices(symbols, frac, cart_coords, layers, m_element):
    top_indices = [i for i, lay in enumerate(layers) if lay == "top"]
    top_pt = [i for i in top_indices if symbols[i] == "Pt"]
    top_m = [i for i in top_indices if symbols[i] == m_element]

    pt_target = None
    if top_pt:
        pt_target = min(top_pt, key=lambda i: xy_center_distance(frac[i], lattice_global))

    m_target = None
    m_target_layer = ""
    m_target_note = ""
    if top_m:
        m_target = min(top_m, key=lambda i: xy_center_distance(frac[i], lattice_global))
        m_target_layer = "top"
        m_target_note = "top_layer_M_closest_to_xy_center"
    else:
        all_m = [i for i, s in enumerate(symbols) if s == m_element]
        if all_m:
            m_target = min(all_m, key=lambda i: xy_center_distance(frac[i], lattice_global))
            m_target_layer = str(layers[m_target])
            m_target_note = "no_top_M_found_closest_M_selected"
        else:
            m_target_note = "no_M_atom_found"

    return pt_target, m_target, m_target_layer, m_target_note

def local_descriptors(prefix, target_idx, symbols, frac, lattice, layers, m_element, radii=(3.0, 4.0, 5.0), lam=2.0):
    out = {}
    if target_idx is None:
        out[f"{prefix}_target_exists"] = 0
        for r in radii:
            out[f"{prefix}_n_M_within_{r:.1f}A"] = np.nan
            out[f"{prefix}_M_fraction_within_{r:.1f}A"] = np.nan
        return out

    out[f"{prefix}_target_exists"] = 1
    out[f"{prefix}_target_atom_index_0based"] = int(target_idx)
    out[f"{prefix}_target_element"] = symbols[target_idx]
    out[f"{prefix}_target_layer"] = layers[target_idx]

    neighbors = []
    for j, sym in enumerate(symbols):
        if j == target_idx:
            continue
        d, vec = min_image_distance(frac[target_idx], frac[j], lattice)
        neighbors.append({
            "idx": j,
            "element": sym,
            "is_M": 1 if sym == m_element else 0,
            "is_Pt": 1 if sym == "Pt" else 0,
            "layer": layers[j],
            "distance": d,
        })

    for r in radii:
        subset = [n for n in neighbors if n["distance"] <= r]
        n_total = len(subset)
        n_m = sum(n["is_M"] for n in subset)
        n_pt = sum(n["is_Pt"] for n in subset)
        out[f"{prefix}_n_atoms_within_{r:.1f}A"] = n_total
        out[f"{prefix}_n_M_within_{r:.1f}A"] = n_m
        out[f"{prefix}_n_Pt_within_{r:.1f}A"] = n_pt
        out[f"{prefix}_M_fraction_within_{r:.1f}A"] = n_m / n_total if n_total else 0.0

        for lay in ["top", "subsurface", "bottom"]:
            ss = [n for n in subset if n["layer"] == lay]
            out[f"{prefix}_{lay}_n_M_within_{r:.1f}A"] = sum(n["is_M"] for n in ss)
            out[f"{prefix}_{lay}_n_Pt_within_{r:.1f}A"] = sum(n["is_Pt"] for n in ss)

    first = [n for n in neighbors if n["distance"] <= 3.25]
    second = [n for n in neighbors if 3.25 < n["distance"] <= 5.00]
    out[f"{prefix}_first_shell_M_count"] = sum(n["is_M"] for n in first)
    out[f"{prefix}_first_shell_Pt_count"] = sum(n["is_Pt"] for n in first)
    out[f"{prefix}_second_shell_M_count"] = sum(n["is_M"] for n in second)
    out[f"{prefix}_second_shell_Pt_count"] = sum(n["is_Pt"] for n in second)
    out[f"{prefix}_first_shell_M_fraction"] = out[f"{prefix}_first_shell_M_count"] / len(first) if first else 0.0
    out[f"{prefix}_second_shell_M_fraction"] = out[f"{prefix}_second_shell_M_count"] / len(second) if second else 0.0

    # Distance-weighted M environment.
    m_neighbors = [n for n in neighbors if n["is_M"]]
    out[f"{prefix}_sum_M_exp_decay_lambda_{lam:.1f}"] = float(sum(math.exp(-n["distance"] / lam) for n in m_neighbors))
    out[f"{prefix}_sum_M_inverse_distance"] = float(sum(1.0 / max(n["distance"], 1e-8) for n in m_neighbors))
    out[f"{prefix}_min_M_distance"] = float(min([n["distance"] for n in m_neighbors], default=np.nan))
    out[f"{prefix}_mean_M_distance"] = float(np.mean([n["distance"] for n in m_neighbors])) if m_neighbors else np.nan

    props = M_PROPERTIES.get(m_element, {})
    chi = props.get("chi", np.nan)
    radius = props.get("radius", np.nan)
    znum = props.get("Z", np.nan)
    group = props.get("group", np.nan)

    # Since all M atoms in a structure have same element, these descriptors encode local weighted amount × M property.
    weight_exp = [math.exp(-n["distance"] / lam) for n in m_neighbors]
    weight_inv = [1.0 / max(n["distance"], 1e-8) for n in m_neighbors]
    out[f"{prefix}_weighted_M_chi_exp"] = float(sum(w * chi for w in weight_exp)) if m_neighbors else 0.0
    out[f"{prefix}_weighted_M_radius_exp"] = float(sum(w * radius for w in weight_exp)) if m_neighbors else 0.0
    out[f"{prefix}_weighted_M_Z_exp"] = float(sum(w * znum for w in weight_exp)) if m_neighbors else 0.0
    out[f"{prefix}_weighted_M_group_exp"] = float(sum(w * group for w in weight_exp)) if m_neighbors else 0.0
    out[f"{prefix}_weighted_M_chi_inv"] = float(sum(w * chi for w in weight_inv)) if m_neighbors else 0.0
    out[f"{prefix}_weighted_M_radius_inv"] = float(sum(w * radius for w in weight_inv)) if m_neighbors else 0.0

    return out

def general_layer_descriptors(symbols, layers, m_element):
    out = {}
    for lay in ["top", "subsurface", "bottom"]:
        idx = [i for i, l in enumerate(layers) if l == lay]
        n_total = len(idx)
        n_m = sum(1 for i in idx if symbols[i] == m_element)
        n_pt = sum(1 for i in idx if symbols[i] == "Pt")
        out[f"general_{lay}_n_atoms"] = n_total
        out[f"general_{lay}_n_M"] = n_m
        out[f"general_{lay}_n_Pt"] = n_pt
        out[f"general_{lay}_M_fraction"] = n_m / n_total if n_total else 0.0
    out["general_top_sub_M_ratio"] = (
        out["general_top_n_M"] / out["general_subsurface_n_M"]
        if out["general_subsurface_n_M"] else np.nan
    )
    out["general_total_n_M"] = sum(1 for s in symbols if s == m_element)
    out["general_total_n_Pt"] = sum(1 for s in symbols if s == "Pt")
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--atoms-per-layer", type=int, default=9)
    parser.add_argument("--manifest", default=str(TABLE_DIR / "graph_structure_manifest.csv"))
    parser.add_argument("--output", default=str(OUTPUT_TABLE_DIR / "graph_local_descriptors.csv"))
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    rows = []
    missing = []

    global lattice_global

    for _, r in manifest.iterrows():
        structure_id = str(r["structure_id"])
        rel = str(r["bare_structure_path"])
        poscar = DATA_ROOT / rel

        base = {
            "structure_id": structure_id,
            "alloy": r.get("alloy", ""),
            "M_element": r.get("M_element", ""),
            "motif": r.get("motif", ""),
            "bare_structure_path": rel,
        }

        if not poscar.exists():
            base["graph_descriptor_status"] = "missing_poscar"
            missing.append(base.copy())
            rows.append(base)
            continue

        try:
            symbols, lattice, frac, cart_coords = parse_poscar(poscar)
            lattice_global = lattice
            m_element = str(r.get("M_element", ""))
            layers = assign_layers(cart_coords, atoms_per_layer=args.atoms_per_layer)
            pt_idx, m_idx, m_layer, m_note = choose_target_indices(symbols, frac, cart_coords, layers, m_element)

            row = base.copy()
            row["graph_descriptor_status"] = "ok"
            row["n_atoms_parsed"] = len(symbols)
            row["cell_a"] = float(np.linalg.norm(lattice[0]))
            row["cell_b"] = float(np.linalg.norm(lattice[1]))
            row["cell_c"] = float(np.linalg.norm(lattice[2]))
            row["m_target_layer_selected"] = m_layer
            row["m_target_selection_note"] = m_note

            row.update(general_layer_descriptors(symbols, layers, m_element))
            row.update(local_descriptors("ptsite", pt_idx, symbols, frac, lattice, layers, m_element))
            row.update(local_descriptors("msite", m_idx, symbols, frac, lattice, layers, m_element))

            rows.append(row)

        except Exception as exc:
            base["graph_descriptor_status"] = "parse_or_descriptor_error"
            base["error_message"] = str(exc)
            rows.append(base)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)

    report = {
        "n_rows": int(len(df)),
        "n_ok": int((df["graph_descriptor_status"] == "ok").sum()),
        "n_missing_or_error": int((df["graph_descriptor_status"] != "ok").sum()),
        "output": str(out),
    }
    (out.parent / "graph_local_descriptors_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Graph-local descriptor extraction finished.")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
