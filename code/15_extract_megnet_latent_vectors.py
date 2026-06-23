#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15_extract_megnet_latent_vectors.py

Extract latent vectors from the descriptor-guided MEGNet-style encoder.

These latent vectors are the bridge from graph representation learning to the
next GP surrogate step:

    graph -> MEGNet-style encoder -> latent vector -> Gaussian Process

Recommended run:

    /opt/anaconda3/envs/gpnet-analysis/bin/python \
        scripts/15_extract_megnet_latent_vectors.py

Outputs:
    outputs/tables/megnet_latent_vectors.csv
    outputs/tables/megnet_latent_vectors.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from megnet_tf_model_utils import (
    load_graph_npz,
    make_input_dict,
    build_model_from_config,
    load_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(PROJECT_ROOT / "outputs" / "megnet_graph_dataset"))
    parser.add_argument("--pretrain-dir", default=str(PROJECT_ROOT / "outputs" / "megnet_pretraining"))
    parser.add_argument("--output-csv", default=str(PROJECT_ROOT / "outputs" / "tables" / "megnet_latent_vectors.csv"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    pretrain_dir = Path(args.pretrain_dir)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    arrays = load_graph_npz(dataset_dir)
    manifest = pd.read_csv(dataset_dir / "graph_dataset_manifest.csv")
    config = load_json(pretrain_dir / "model_config.json")

    model = build_model_from_config(config)

    # Build model variables by calling it once before loading weights.
    x_all = make_input_dict(arrays)
    _ = model({k: v[:1] for k, v in x_all.items()}, training=False)
    model.load_weights(pretrain_dir / "model.weights.h5")

    latent = model.encode(x_all, training=False).numpy()

    out_df = manifest.copy()
    for j in range(latent.shape[1]):
        out_df[f"z_{j:03d}"] = latent[:, j]

    out_df.to_csv(output_csv, index=False)
    np.savez_compressed(output_csv.with_suffix(".npz"), latent=latent)

    print("MEGNet latent vector extraction finished.")
    print(f"Latent shape: {latent.shape}")
    print(f"CSV: {output_csv}")
    print(f"NPZ: {output_csv.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
