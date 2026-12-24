"""Purity-Guided Projection (PGP) core module (Algorithm 1 & Eq. 4-15).

Computes training-only destination semantic purity from source-destination
bipartite incidences, applies optional cold-start fallback policies for
unsupported destinations, projects weighted source-source co-visit edges,
supports edge-level destination provenance tracing, and builds the
symmetrically normalized adjacency matrix for GCN message passing.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch


def compute_destination_purity(
    B: sp.csr_matrix,
    y: np.ndarray,
    train_idx: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute per-destination training visitor counts, normalized entropy, and purity.

    Only labeled sources in ``train_idx`` contribute to destination statistics,
    preventing validation or test labels from entering graph construction.
    """
    _, n_dst = B.shape
    B_tr = B[train_idx]
    y_tr = y[train_idx]

    c0 = np.asarray(B_tr[y_tr == 0].sum(axis=0)).ravel().astype(np.float64)
    c1 = np.asarray(B_tr[y_tr == 1].sum(axis=0)).ravel().astype(np.float64)
    tot = c0 + c1
    supported = tot > 0

    entropy = np.zeros(n_dst, dtype=np.float64)
    p0 = np.divide(c0, tot, out=np.zeros_like(c0), where=supported)
    p1 = np.divide(c1, tot, out=np.zeros_like(c1), where=supported)
    m0 = p0 > 0
    m1 = p1 > 0
    entropy[m0] -= p0[m0] * np.log2(p0[m0])
    entropy[m1] -= p1[m1] * np.log2(p1[m1])

    purity = np.zeros(n_dst, dtype=np.float64)
    purity[supported] = 1.0 - entropy[supported]

    full_deg = np.asarray(B.sum(axis=0)).ravel().astype(np.float64)
    return {
        "c0": c0,
        "c1": c1,
        "tot": tot,
        "supported": supported,
        "entropy": entropy,
        "purity": purity,
        "full_deg": full_deg,
    }


def compute_destination_weights(
    dstats: Dict[str, np.ndarray],
    dst_ids: Optional[np.ndarray] = None,
    fallback: str = "zero",
    laplace_alpha: float = 1.0,
) -> np.ndarray:
    """Assign per-destination reliability weight w_d in [0, 1].

    Parameters
    ----------
    dstats:
        Output dictionary from :func:`compute_destination_purity`.
    dst_ids:
        Optional array of destination IP strings (required for ``prefix16``).
    fallback:
        Policy for destinations without labeled training visitors (Section 4.3):
        - ``"zero"`` (default): conservative w_d = 0 for unsupported destinations.
        - ``"degree"``: inverse-log-degree prior 1 / log2(2 + k_d).
        - ``"prefix16"``: mean purity of supported destinations in the same /16
          IPv4 prefix, falling back to inverse-log-degree when the prefix is unseen.
        - ``"neutral"``: constant neutral weight 0.5.
        - ``"unit"``: unpruned unit weight 1.0.
        - ``"laplace"``: Laplace-smoothed class counts (alpha per class, yielding
          w_d = 0 for unsupported destinations).
    laplace_alpha:
        Pseudo-count per class when ``fallback="laplace"``.
    """
    sup = dstats["supported"]
    c0, c1 = dstats["c0"], dstats["c1"]
    w = dstats["purity"].copy()

    if fallback == "zero":
        w[~sup] = 0.0
    elif fallback == "degree":
        deg = np.maximum(dstats["full_deg"], 1.0)
        w[~sup] = 1.0 / np.log2(2.0 + deg[~sup])
    elif fallback == "prefix16":
        if dst_ids is None:
            raise ValueError("dst_ids must be provided for fallback='prefix16'.")
        prefixes = np.array(
            [".".join(str(ip).split(".")[:2]) if "." in str(ip) else "other" for ip in dst_ids]
        )
        pref_sum: Dict[str, float] = {}
        pref_cnt: Dict[str, int] = {}
        for idx in np.where(sup)[0]:
            pr = prefixes[idx]
            pref_sum[pr] = pref_sum.get(pr, 0.0) + float(w[idx])
            pref_cnt[pr] = pref_cnt.get(pr, 0) + 1
        deg = np.maximum(dstats["full_deg"], 1.0)
        for idx in np.where(~sup)[0]:
            pr = prefixes[idx]
            if pr in pref_cnt:
                w[idx] = pref_sum[pr] / pref_cnt[pr]
            else:
                w[idx] = 1.0 / np.log2(2.0 + deg[idx])
    elif fallback == "neutral":
        w[~sup] = 0.5
    elif fallback == "unit":
        w[~sup] = 1.0
    elif fallback == "laplace":
        c0_s = c0 + laplace_alpha
        c1_s = c1 + laplace_alpha
        t_s = c0_s + c1_s
        p0 = c0_s / t_s
        p1 = c1_s / t_s
        h = -(p0 * np.log2(p0) + p1 * np.log2(p1))
        w = 1.0 - h
    else:
        raise ValueError(f"Unsupported fallback policy: {fallback}")

    return w.astype(np.float32)


def project_co_visit_graph(
    B: sp.csr_matrix,
    w_dst: np.ndarray,
    agg: str = "mean",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project bipartite incidence matrix B to upper-triangular weighted co-visit edges.

    Default ``agg="mean"`` computes the bounded average shared-destination purity
    r_ij = (sum_{d in D_ij} w_d) / |D_ij| in [0, 1] (Eq. 8-10).
    """
    if agg != "mean":
        raise ValueError("PGP-ETD uses bounded mean aggregation ('mean') by default.")

    raw = sp.triu(B @ B.T, k=1, format="csr")
    raw.eliminate_zeros()
    raw.sort_indices()

    n = B.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(raw.indptr))
    cols = raw.indices.astype(np.int32, copy=True)
    shared_counts = raw.data.astype(np.float32, copy=True)

    Bw = B.multiply(w_dst.astype(np.float32)[None, :]).tocsr()
    weighted = sp.triu(Bw @ B.T, k=1, format="csr")
    weighted.sort_indices()

    w_sum = np.zeros_like(shared_counts, dtype=np.float32)
    for r in range(n):
        cs, ce = raw.indptr[r], raw.indptr[r + 1]
        ws, we = weighted.indptr[r], weighted.indptr[r + 1]
        if ws != we:
            pos = np.searchsorted(raw.indices[cs:ce], weighted.indices[ws:we])
            w_sum[cs + pos] = weighted.data[ws:we]

    weights = (w_sum / np.maximum(shared_counts, 1.0)).astype(np.float32)
    return rows, cols, weights, shared_counts


def trace_edge_provenance(
    B: sp.csr_matrix,
    dstats: Dict[str, np.ndarray],
    w_dst: np.ndarray,
    dst_ids: np.ndarray,
    u: int,
    v: int,
    top_k: int = 5,
) -> Dict[str, object]:
    """Return auditable construction-stage destination provenance for source pair (u, v)."""
    du = set(B.indices[B.indptr[u] : B.indptr[u + 1]].tolist())
    dv = set(B.indices[B.indptr[v] : B.indptr[v + 1]].tolist())
    shared = sorted(du.intersection(dv))
    records: List[Dict[str, object]] = []
    for d in shared:
        records.append(
            {
                "dst_id": str(dst_ids[d]),
                "supported": bool(dstats["supported"][d]),
                "train_benign": int(dstats["c0"][d]),
                "train_malicious": int(dstats["c1"][d]),
                "entropy": float(dstats["entropy"][d]),
                "weight": float(w_dst[d]),
            }
        )
    records.sort(key=lambda item: (-float(item["weight"]), -(int(item["train_benign"]) + int(item["train_malicious"]))))
    mean_weight = float(np.mean([r["weight"] for r in records])) if records else 0.0
    return {
        "u": int(u),
        "v": int(v),
        "num_shared_destinations": len(records),
        "mean_edge_weight": mean_weight,
        "top_destinations": records[:top_k],
    }


def build_normalized_adjacency(
    num_nodes: int,
    rows: np.ndarray,
    cols: np.ndarray,
    weights: np.ndarray,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, sp.csr_matrix]:
    """Build Eq. (15) symmetrically normalized adjacency D^{-1/2} (A_tilde + I) D^{-1/2}."""
    keep = weights > 0
    r = rows[keep]
    c = cols[keep]
    v = weights[keep].astype(np.float32)
    ids = np.arange(num_nodes, dtype=np.int32)

    A_hat = sp.coo_matrix(
        (
            np.concatenate([v, v, np.ones(num_nodes, dtype=np.float32)]),
            (np.concatenate([r, c, ids]), np.concatenate([c, r, ids])),
        ),
        shape=(num_nodes, num_nodes),
    ).tocsr()

    deg = np.asarray(A_hat.sum(axis=1)).ravel().astype(np.float32)
    d_inv_sqrt = np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg), where=deg > 0)
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    A_norm = (D_inv_sqrt @ A_hat @ D_inv_sqrt).tocoo()

    idx = torch.from_numpy(np.vstack([A_norm.row, A_norm.col]).astype(np.int64))
    val = torch.from_numpy(A_norm.data.astype(np.float32))
    adj_tensor = torch.sparse_coo_tensor(idx, val, (num_nodes, num_nodes)).coalesce().to(device)
    return adj_tensor, A_norm.tocsr()
