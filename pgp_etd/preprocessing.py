"""Source-entity preprocessing and train-only feature transformation (Section 4.2 & 5.1)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

ZEEK_CONN_COLS = [
    "ts", "Uuid", "SrcIP", "SrcPort", "DstIP", "DstPort", "Protocol",
    "Service", "Duration", "SrcIPSendLength", "DstIPReceiveLength",
    "ConnStatus", "LocalSrcFlag", "LocalDstFlag", "MissedBytes", "History",
    "SendPacketCount", "orig_ip_bytes", "ReceivePacketCount", "resp_ip_bytes",
    "TunnelParents",
]

CIC_NUMERIC_COLS = [
    "Duration", "SrcIPSendLength", "DstIPReceiveLength", "MissedBytes",
    "SendPacketCount", "orig_ip_bytes", "ReceivePacketCount", "resp_ip_bytes",
]

# Eight categorical session fields excluding DstIP (Table 1 & Section 4.2)
CIC_CATEGORICAL_COLS = [
    "SrcPort", "Protocol", "Service", "ConnStatus",
    "LocalSrcFlag", "LocalDstFlag", "History", "TunnelParents",
]


def _parse_date_key(pcap_name: str) -> int:
    m = re.match(r"(\d{2})_(\d{2})_(\d{4})", str(pcap_name))
    if m:
        return int(m.group(3)) * 10000 + int(m.group(1)) * 100 + int(m.group(2))
    return -1


def build_cicandmal2017_npz(raw_dir: Path, out_path: Path) -> Dict[str, object]:
    """Build unified (capture, SrcIP) source-entity dataset from Zeek conn.log files.

    Expected layout under ``raw_dir``::

        raw_dir/
          Malware/<Family>/.../LOGS/<pcap_name>/conn.log
          Normal/<Category>/.../LOGS/<pcap_name>/conn.log

    Stores 32 numeric summary features, raw categorical text corpora (excluding
    DstIP) for train-only 48-dim TF-IDF fitting, labels, and the sparse
    source-destination bipartite incidence matrix ``B``.
    """
    raw_dir = Path(raw_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for subdir, label in [("Malware", 1), ("Normal", 0)]:
        top = raw_dir / subdir
        if not top.exists():
            raise FileNotFoundError(f"Expected directory not found: {top}")
        paths = sorted(p for p in top.rglob("conn.log") if "LOGS" in p.parts)
        for path in paths:
            rel_parts = path.relative_to(raw_dir).parts
            family = rel_parts[1] if len(rel_parts) > 1 else subdir
            pcap_name = path.parent.name
            frame = pd.read_csv(
                path,
                sep="\t",
                names=ZEEK_CONN_COLS,
                dtype=str,
                na_values=["-", "(empty)"],
                keep_default_na=True,
                on_bad_lines="skip",
            )
            if frame.empty:
                continue
            frame["pcap"] = pcap_name
            frame["family"] = family
            frame["label"] = label
            frames.append(frame)

    if not frames:
        raise RuntimeError(f"No valid Zeek conn.log files found under {raw_dir}")

    sess = pd.concat(frames, ignore_index=True)
    sess = sess.dropna(subset=["SrcIP", "DstIP"]).copy()
    sess["src_entity"] = sess["pcap"].astype(str) + "_" + sess["SrcIP"].astype(str)
    sess["DstIP"] = sess["DstIP"].astype(str).str.strip()
    sess["ts_num"] = pd.to_numeric(sess["ts"], errors="coerce")

    for col in CIC_NUMERIC_COLS:
        sess[col] = pd.to_numeric(sess[col], errors="coerce")

    stats = sess.groupby("src_entity", sort=True)[CIC_NUMERIC_COLS].agg(["mean", "max", "min", "std"])
    stats.columns = [f"{col}.{agg}" for col, agg in stats.columns]
    stats = stats.fillna(0.0)

    tdf = sess[["src_entity"] + CIC_CATEGORICAL_COLS].copy()
    for col in CIC_CATEGORICAL_COLS:
        tdf[col] = tdf[col].fillna("nan").astype(str)
    corpus_no_dst = tdf.groupby("src_entity", sort=True)[CIC_CATEGORICAL_COLS].agg(" ".join).agg(" ".join, axis=1)

    meta_grp = sess.groupby("src_entity", sort=True).agg(
        label=("label", "first"),
        family=("family", "first"),
        pcap=("pcap", "first"),
        ts_min=("ts_num", "min"),
    )
    nodes = meta_grp.index
    node_map = pd.Series(np.arange(len(nodes), dtype=np.int32), index=nodes)

    labels = meta_grp["label"].to_numpy(np.int64)
    families = meta_grp["family"].to_numpy(str)
    date_keys = np.array([_parse_date_key(p) for p in meta_grp["pcap"]], dtype=np.int64)
    ts_min = meta_grp["ts_min"].fillna(0.0).to_numpy(np.float64)
    X_num = stats.loc[nodes].to_numpy(np.float32)

    pairs = sess[["src_entity", "DstIP"]].drop_duplicates()
    src_idx = pairs["src_entity"].map(node_map).to_numpy(np.int32)
    dests = pd.Index(pairs["DstIP"].unique())
    dst_map = pd.Series(np.arange(len(dests), dtype=np.int32), index=dests)
    dst_idx = pairs["DstIP"].map(dst_map).to_numpy(np.int32)

    B = sp.coo_matrix(
        (np.ones(len(src_idx), dtype=np.float32), (src_idx, dst_idx)),
        shape=(len(nodes), len(dests)),
    ).tocsr()
    B.data.fill(1.0)
    raw_proj = sp.triu(B @ B.T, k=1, format="csr")
    raw_proj.eliminate_zeros()

    np.savez_compressed(
        out_path,
        X_num=X_num,
        y=labels,
        families=families,
        date_keys=date_keys,
        ts=ts_min,
        src_ids=nodes.to_numpy(str),
        dst_ids=dests.to_numpy(str),
        corpus_no_dst=corpus_no_dst.loc[nodes].to_numpy(object),
        B_data=B.data,
        B_indices=B.indices,
        B_indptr=B.indptr,
        B_shape=np.array(B.shape, dtype=np.int64),
    )

    meta = {
        "dataset": "CICAndMal2017",
        "sessions": int(len(sess)),
        "num_sources": int(len(nodes)),
        "num_benign": int((labels == 0).sum()),
        "num_malicious": int((labels == 1).sum()),
        "num_destinations": int(len(dests)),
        "num_bipartite_edges": int(B.nnz),
        "num_projected_edges": int(raw_proj.nnz),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_npz_dataset(npz_path: Path) -> Dict[str, object]:
    """Load a preprocessed source-destination ``.npz`` dataset."""
    z = np.load(Path(npz_path), allow_pickle=True)
    B = sp.csr_matrix((z["B_data"], z["B_indices"], z["B_indptr"]), shape=tuple(z["B_shape"]))
    ds: Dict[str, object] = {
        "y": z["y"].astype(np.int64),
        "src_ids": z["src_ids"],
        "dst_ids": z["dst_ids"],
        "B": B,
        "has_corpus": "corpus_no_dst" in z.files and "X_num" in z.files,
    }
    if ds["has_corpus"]:
        ds["X_num"] = z["X_num"].astype(np.float32)
        ds["corpus_no_dst"] = z["corpus_no_dst"]
    else:
        ds["X"] = z["X"].astype(np.float32)
    return ds


def prepare_split_features(ds: Dict[str, object], train_idx: np.ndarray) -> np.ndarray:
    """Fit TF-IDF (if corpus present) and clipped z-score scaling strictly on ``train_idx``."""
    if ds["has_corpus"]:
        X_num = ds["X_num"]
        corpus = ds["corpus_no_dst"]
        tfidf = TfidfVectorizer(min_df=10, max_df=0.6, max_features=48)
        tfidf.fit(corpus[train_idx])
        X_tf = tfidf.transform(corpus).toarray().astype(np.float32)
        X_raw = np.hstack([X_num, X_tf]).astype(np.float32)
    else:
        X_raw = np.array(ds["X"], dtype=np.float32, copy=True)

    scaler = StandardScaler()
    scaler.fit(X_raw[train_idx])
    X_scaled = scaler.transform(X_raw).astype(np.float32)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(X_scaled, -10.0, 10.0)
