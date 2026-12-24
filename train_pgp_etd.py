#!/usr/bin/env python3
"""Command-line entrypoint for training and evaluating PGP-ETD."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from pgp_etd.preprocessing import load_npz_dataset
from pgp_etd.projection import (
    compute_destination_purity,
    compute_destination_weights,
    trace_edge_provenance,
)
from pgp_etd.protocol import make_stratified_splits, run_five_split_benchmark


def build_synthetic_demo_dataset(seed: int = 42) -> dict:
    """Create a small synthetic bipartite traffic dataset with mixed shared hubs.

    Intended solely for verifying installation and end-to-end execution of
    PGP-ETD without downloading external network captures.
    """
    rng = np.random.default_rng(seed)
    n_benign, n_mal = 160, 140
    n_src = n_benign + n_mal
    y = np.array([0] * n_benign + [1] * n_mal, dtype=np.int64)

    # 80-dimensional source attribute vectors with class-correlated signal
    X = rng.normal(0.0, 1.0, size=(n_src, 80)).astype(np.float32)
    X[y == 1, :10] += 0.65

    # Destinations: 20 benign-pure, 20 malicious-pure, 5 high-degree mixed shared hubs
    n_pure_b, n_pure_m, n_mixed = 20, 20, 5
    n_dst = n_pure_b + n_pure_m + n_mixed
    rows, cols = [], []
    for u in range(n_src):
        if y[u] == 0:
            chosen = rng.choice(n_pure_b, size=2, replace=False)
        else:
            chosen = n_pure_b + rng.choice(n_pure_m, size=2, replace=False)
        for d in chosen:
            rows.append(u)
            cols.append(int(d))
        # High-degree shared infrastructure visited by both benign and malicious sources
        for h in range(n_mixed):
            if rng.random() < 0.45:
                rows.append(u)
                cols.append(n_pure_b + n_pure_m + h)

    B = sp.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_src, n_dst),
    ).tocsr()
    B.sum_duplicates()
    B.data.fill(1.0)

    src_ids = np.array([f"src_{i:04d}" for i in range(n_src)], dtype=str)
    dst_ids = np.array(
        [f"198.51.100.{i + 1}" for i in range(n_pure_b)]
        + [f"203.0.113.{i + 1}" for i in range(n_pure_m)]
        + [f"192.0.2.{i + 1}" for i in range(n_mixed)],
        dtype=str,
    )
    return {
        "X": X,
        "y": y,
        "src_ids": src_ids,
        "dst_ids": dst_ids,
        "B": B,
        "has_corpus": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PGP-ETD (Purity-Guided Projection for Encrypted Traffic Detection)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to preprocessed .npz dataset (e.g., data/cicandmal2017.npz).",
    )
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run a fast synthetic smoke test with shared-infrastructure hubs.",
    )
    parser.add_argument(
        "--fallback",
        type=str,
        default="zero",
        choices=["zero", "degree", "prefix16", "neutral", "unit", "laplace"],
        help="Policy for destinations with no labeled training visitors (default: zero).",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of stratified splits (default: 5).")
    parser.add_argument("--train-frac", type=float, default=0.72, help="Training fraction (default: 0.72).")
    parser.add_argument("--val-frac", type=float, default=0.08, help="Validation fraction (default: 0.08).")
    parser.add_argument("--base-seed", type=int, default=42, help="Base random seed (default: 42).")
    parser.add_argument("--epochs", type=int, default=60, help="GCN training epochs per split (default: 60).")
    parser.add_argument("--lr", type=float, default=1e-2, help="Adam learning rate (default: 0.01).")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Adam weight decay (default: 5e-4).")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto', 'cuda', or 'cpu' (default: auto).",
    )
    args = parser.parse_args()

    if not args.demo_synthetic and args.data is None:
        parser.error("Provide --data <path.npz> or pass --demo-synthetic.")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    ds = build_synthetic_demo_dataset(seed=args.base_seed) if args.demo_synthetic else load_npz_dataset(args.data)

    print(
        f"Running PGP-ETD | sources={len(ds['y'])} | destinations={ds['B'].shape[1]} | "
        f"fallback={args.fallback} | splits={args.n_splits} | device={device}"
    )

    per_split, summary = run_five_split_benchmark(
        ds,
        fallback=args.fallback,
        n_splits=args.n_splits,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        base_seed=args.base_seed,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
    )

    for r in per_split:
        print(
            f"  Split {int(r['split'])} (seed {int(r['seed'])}): "
            f"Mean F1={r['Mean_F1']*100:.2f}% | Macro-F1={r['Macro_F1']*100:.2f}% | "
            f"GCN F1={r['GCN_F1']*100:.2f}% | MalRec={r['Malicious_Recall']*100:.2f}% | "
            f"BenRec={r['Benign_Recall']*100:.2f}%"
        )

    print("\nSummary (mean +/- SD, %):")
    for key in ["Mean_F1", "Macro_F1", "GCN_F1", "Malicious_Recall", "Benign_Recall", "LR", "NB", "KNN", "DT", "XGB"]:
        mean, sd = summary[key]
        print(f"  {key:18s}: {mean:6.2f} +/- {sd:4.2f}")

    if args.demo_synthetic:
        tr_idx, _, _ = make_stratified_splits(
            ds["y"], n_splits=1, train_frac=args.train_frac, val_frac=args.val_frac, base_seed=args.base_seed
        )[0]
        dstats = compute_destination_purity(ds["B"], ds["y"], tr_idx)
        w_dst = compute_destination_weights(dstats, dst_ids=ds["dst_ids"], fallback=args.fallback)
        prov = trace_edge_provenance(ds["B"], dstats, w_dst, ds["dst_ids"], u=0, v=1, top_k=3)
        print(f"\nSample edge provenance (u=0, v=1): {prov}")


if __name__ == "__main__":
    main()
