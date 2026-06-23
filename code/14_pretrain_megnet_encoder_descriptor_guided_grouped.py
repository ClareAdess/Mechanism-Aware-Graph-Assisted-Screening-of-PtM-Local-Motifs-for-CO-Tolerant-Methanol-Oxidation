#!/usr/bin/env python3
# GENERATED GROUPED-SPLIT VERSION. Original script is not modified.

# -*- coding: utf-8 -*-
"""
14_pretrain_megnet_encoder_descriptor_guided.py

Descriptor-guided pretraining for a lightweight MEGNet-style graph encoder.

The model is trained to reconstruct physically meaningful local-environment
descriptors and motif labels from atomic graphs. This is the key step that
connects the hand-crafted motif logic to a learned graph representation.

Recommended run:

    /opt/anaconda3/envs/gpnet-analysis/bin/python \
        scripts/14_pretrain_megnet_encoder_descriptor_guided.py \
        --epochs 300 --batch-size 16 --hidden-dim 64 --latent-dim 32 \
        --energy-loss-weight 0.0 --overwrite

Outputs:
    outputs/megnet_pretraining/model.weights.h5
    outputs/megnet_pretraining/model_config.json
    outputs/megnet_pretraining/training_history.csv
    outputs/megnet_pretraining/pretraining_metrics.json
    outputs/megnet_pretraining/descriptor_reconstruction_predictions.csv
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from megnet_tf_model_utils import (
    set_global_seed,
    load_graph_npz,
    make_input_dict,
    stratified_train_val_split,
    fit_standardizer,
    apply_standardizer,
    inverse_standardizer,
    make_tf_dataset,
    DescriptorGuidedMEGNet,
    save_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]



def grouped_train_val_split_by_structure(dataset_dir, arrays, val_fraction=0.20, seed=2026):
    import numpy as np
    import pandas as pd
    from pathlib import Path

    manifest = pd.read_csv(Path(dataset_dir) / "graph_dataset_manifest.csv")
    if "structure_id" not in manifest.columns:
        raise KeyError("graph_dataset_manifest.csv must contain structure_id.")

    groups = manifest["structure_id"].astype(str).values
    if len(groups) != int(arrays["y"].shape[0]):
        raise ValueError("Manifest row count does not match graph tensor sample count.")

    y_strata = arrays["motif_family_index"] if "motif_family_index" in arrays else arrays["target_index"]

    try:
        from sklearn.model_selection import StratifiedGroupKFold
        n_splits = max(int(round(1.0 / float(val_fraction))), 2)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, val_idx = next(splitter.split(X=np.zeros(len(groups)), y=y_strata, groups=groups))
        method = "StratifiedGroupKFold"
    except Exception as exc:
        from sklearn.model_selection import GroupShuffleSplit
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        train_idx, val_idx = next(splitter.split(X=np.zeros(len(groups)), y=None, groups=groups))
        method = "GroupShuffleSplit_fallback: %s" % repr(exc)

    train_groups = set(groups[train_idx])
    val_groups = set(groups[val_idx])
    overlap = sorted(train_groups.intersection(val_groups))
    if overlap:
        raise RuntimeError("Grouped split failed: shared structure_id remains: %s" % overlap[:10])

    print("\nGrouped split by structure_id")
    print("  Method: %s" % method)
    print("  Train samples: %d" % len(train_idx))
    print("  Val samples: %d" % len(val_idx))
    print("  Train unique structures: %d" % len(train_groups))
    print("  Val unique structures: %d" % len(val_groups))
    print("  Shared structures: %d" % len(overlap))
    return np.array(train_idx), np.array(val_idx)


def compute_metrics(y_true_aux, y_pred_aux, motif_true, motif_prob, y_true_energy, y_pred_energy):
    """Compute readable pretraining metrics in the original target scales."""
    motif_pred = np.argmax(motif_prob, axis=1)
    aux_mae_by_col = np.mean(np.abs(y_pred_aux - y_true_aux), axis=0)

    return {
        "aux_numeric_mae_mean": float(np.mean(aux_mae_by_col)),
        "aux_numeric_mae_median": float(np.median(aux_mae_by_col)),
        "motif_family_accuracy": float(np.mean(motif_pred == motif_true)),
        "energy_head_mae_eV": float(np.mean(np.abs(y_pred_energy - y_true_energy))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(PROJECT_ROOT / "outputs" / "megnet_graph_dataset"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "megnet_pretraining"))
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--n-blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--aux-loss-weight", type=float, default=1.0)
    parser.add_argument("--motif-loss-weight", type=float, default=0.5)
    parser.add_argument(
        "--energy-loss-weight",
        type=float,
        default=0.0,
        help="Default 0.0 keeps pretraining descriptor-guided rather than energy-supervised.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    set_global_seed(args.seed)

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)

    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays = load_graph_npz(dataset_dir)

    n_samples = int(arrays["y"].shape[0])
    aux_dim = int(arrays["aux_numeric"].shape[1])
    n_motif_classes = int(np.max(arrays["motif_family_index"]) + 1)

    train_idx, val_idx = grouped_train_val_split_by_structure(
        dataset_dir=dataset_dir,
        arrays=arrays,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    # Standardize auxiliary descriptor labels and adsorption energies.
    aux_scaler = fit_standardizer(arrays["aux_numeric"], train_idx)
    aux_scaled = apply_standardizer(arrays["aux_numeric"], aux_scaler)

    energy_scaler = fit_standardizer(arrays["y"].reshape(-1, 1), train_idx)
    y_scaled = apply_standardizer(arrays["y"].reshape(-1, 1), energy_scaler).reshape(-1)

    train_ds = make_tf_dataset(arrays, train_idx, aux_scaled, y_scaled, args.batch_size, True, args.seed)
    val_ds = make_tf_dataset(arrays, val_idx, aux_scaled, y_scaled, args.batch_size, False, args.seed)

    model = DescriptorGuidedMEGNet(
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        n_blocks=args.n_blocks,
        aux_dim=aux_dim,
        n_motif_classes=n_motif_classes,
        dropout=args.dropout,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss={
            "aux_numeric": tf.keras.losses.MeanSquaredError(),
            "motif_family": tf.keras.losses.SparseCategoricalCrossentropy(),
            "energy": tf.keras.losses.MeanSquaredError(),
        },
        loss_weights={
            "aux_numeric": args.aux_loss_weight,
            "motif_family": args.motif_loss_weight,
            "energy": args.energy_loss_weight,
        },
        metrics={
            "aux_numeric": [tf.keras.metrics.MeanAbsoluteError(name="mae")],
            "motif_family": [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
            "energy": [tf.keras.metrics.MeanAbsoluteError(name="mae")],
        },
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=40,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=15,
            min_lr=1e-5,
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "training_history.csv")),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    # Save model configuration and weights.
    config = {
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "n_blocks": args.n_blocks,
        "dropout": args.dropout,
        "aux_dim": aux_dim,
        "n_motif_classes": n_motif_classes,
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "aux_loss_weight": args.aux_loss_weight,
        "motif_loss_weight": args.motif_loss_weight,
        "energy_loss_weight": args.energy_loss_weight,
        "seed": args.seed,
    }
    save_json(output_dir / "model_config.json", config)
    save_json(output_dir / "aux_target_scaler.json", aux_scaler)
    save_json(output_dir / "energy_target_scaler.json", energy_scaler)

    split_df = pd.DataFrame({
        "graph_sample_index": np.concatenate([train_idx, val_idx]),
        "split": ["train"] * len(train_idx) + ["val"] * len(val_idx),
    }).sort_values("graph_sample_index")
    split_df.to_csv(output_dir / "train_val_split.csv", index=False)

    model.save_weights(output_dir / "model.weights.h5")

    # Generate reconstruction predictions for all samples.
    x_all = make_input_dict(arrays)
    pred = model.predict(x_all, batch_size=args.batch_size, verbose=0)

    aux_pred = inverse_standardizer(pred["aux_numeric"], aux_scaler)
    aux_true = arrays["aux_numeric"].astype("float32")

    energy_pred = inverse_standardizer(pred["energy"].reshape(-1, 1), energy_scaler).reshape(-1)
    energy_true = arrays["y"].astype("float32")

    metrics_all = compute_metrics(
        y_true_aux=aux_true,
        y_pred_aux=aux_pred,
        motif_true=arrays["motif_family_index"],
        motif_prob=pred["motif_family"],
        y_true_energy=energy_true,
        y_pred_energy=energy_pred,
    )

    # Also compute validation-only metrics.
    metrics_val = compute_metrics(
        y_true_aux=aux_true[val_idx],
        y_pred_aux=aux_pred[val_idx],
        motif_true=arrays["motif_family_index"][val_idx],
        motif_prob=pred["motif_family"][val_idx],
        y_true_energy=energy_true[val_idx],
        y_pred_energy=energy_pred[val_idx],
    )

    metrics = {
        "n_samples": n_samples,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "all": metrics_all,
        "validation": metrics_val,
        "best_epoch_count": int(len(history.history.get("loss", []))),
    }
    save_json(output_dir / "pretraining_metrics.json", metrics)

    # Save predictions in a tabular form for manual inspection and future figures.
    manifest = pd.read_csv(dataset_dir / "graph_dataset_manifest.csv")
    out_df = manifest.copy()
    out_df["split"] = "unused"
    out_df.loc[train_idx, "split"] = "train"
    out_df.loc[val_idx, "split"] = "val"
    out_df["energy_true_eV"] = energy_true
    out_df["energy_head_pred_eV"] = energy_pred
    out_df["motif_family_true_index"] = arrays["motif_family_index"]
    out_df["motif_family_pred_index"] = np.argmax(pred["motif_family"], axis=1)
    out_df["motif_family_pred_confidence"] = np.max(pred["motif_family"], axis=1)

    # Include auxiliary descriptor reconstruction columns.
    feature_spec = json.loads((dataset_dir / "graph_feature_spec.json").read_text(encoding="utf-8"))
    aux_names = feature_spec.get("aux_numeric_names", [f"aux_{i:02d}" for i in range(aux_dim)])
    for j, name in enumerate(aux_names):
        safe_name = name.replace(".", "p")
        out_df[f"aux_true__{safe_name}"] = aux_true[:, j]
        out_df[f"aux_pred__{safe_name}"] = aux_pred[:, j]
        out_df[f"aux_abs_error__{safe_name}"] = np.abs(aux_pred[:, j] - aux_true[:, j])

    out_df.to_csv(output_dir / "descriptor_reconstruction_predictions.csv", index=False)

    print("\nDescriptor-guided MEGNet-style pretraining finished.")
    print(f"Output directory: {output_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
