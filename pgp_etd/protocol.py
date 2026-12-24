"""Five-split stratified evaluation protocol and training loop for PGP-ETD (Section 5.2)."""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .model import PGPETDModel
from .preprocessing import prepare_split_features
from .projection import (
    build_normalized_adjacency,
    compute_destination_purity,
    compute_destination_weights,
    project_co_visit_graph,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_stratified_splits(
    y: np.ndarray,
    n_splits: int = 5,
    train_frac: float = 0.72,
    val_frac: float = 0.08,
    base_seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate repeated stratified train/validation/test index tuples."""
    n = len(y)
    test_frac = round(1.0 - train_frac - val_frac, 6)
    splits: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(n_splits):
        s1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=base_seed + i * 17)
        tr_va, te = next(s1.split(np.zeros(n), y))
        val_rel = val_frac / (train_frac + val_frac)
        s2 = StratifiedShuffleSplit(n_splits=1, test_size=val_rel, random_state=base_seed + i * 17 + 7)
        tr_rel, va_rel = next(s2.split(np.zeros(len(tr_va)), y[tr_va]))
        splits.append((np.sort(tr_va[tr_rel]), np.sort(tr_va[va_rel]), np.sort(te)))
    return splits


def evaluate_downstream(
    emb_train: np.ndarray,
    y_train: np.ndarray,
    emb_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
) -> Dict[str, float]:
    """Fit five downstream classifiers strictly on training embeddings and score on test."""
    classifiers = {
        "LR": LogisticRegression(solver="liblinear", C=1.0, random_state=seed),
        "NB": BernoulliNB(alpha=1e-5, binarize=0.1),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "DT": DecisionTreeClassifier(random_state=seed),
        "XGB": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=seed,
            n_jobs=4,
            eval_metric="logloss",
            verbosity=0,
        ),
    }
    metrics: Dict[str, float] = {}
    benign_recalls, malicious_recalls, macro_f1s = [], [], []
    for name, clf in classifiers.items():
        clf.fit(emb_train, y_train)
        pred = clf.predict(emb_test)
        metrics[name] = float(f1_score(y_test, pred, pos_label=1, zero_division=0))
        benign_recalls.append(float(recall_score(y_test, pred, pos_label=0, zero_division=0)))
        malicious_recalls.append(float(recall_score(y_test, pred, pos_label=1, zero_division=0)))
        macro_f1s.append(float(f1_score(y_test, pred, average="macro", zero_division=0)))

    # Eq. (19): Mean F1 averages malicious-class F1 across the five classifiers
    metrics["Mean_F1"] = float(np.mean([metrics[k] for k in classifiers]))
    metrics["Benign_Recall"] = float(np.mean(benign_recalls))
    metrics["Malicious_Recall"] = float(np.mean(malicious_recalls))
    metrics["Macro_F1"] = float(np.mean(macro_f1s))
    return metrics


def train_pgp_etd_split(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    adj_t: torch.Tensor,
    epochs: int = 60,
    lr: float = 1e-2,
    weight_decay: float = 5e-4,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> Dict[str, float]:
    """Train PGP-ETD transductively with best-validation F1 checkpoint selection."""
    set_seed(seed)
    dev = torch.device(device)
    model = PGPETDModel(in_features=X.shape[1]).to(dev)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    xt = torch.from_numpy(X).to(dev)
    yt = torch.from_numpy(y).to(dev)
    tr_t = torch.from_numpy(train_idx).long().to(dev)
    va_t = torch.from_numpy(val_idx).long().to(dev)

    best_val_f1 = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        _, log_probs = model(xt, adj_t)
        loss = F.nll_loss(log_probs[tr_t], yt[tr_t])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, eval_logp = model(xt, adj_t)
            val_pred = eval_logp[va_t].argmax(dim=1).cpu().numpy()
            val_f1 = float(f1_score(y[val_idx], val_pred, pos_label=1, zero_division=0))
            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        emb, log_probs = model(xt, adj_t)
        emb_np = emb.cpu().numpy()
        gcn_pred_te = log_probs[test_idx].argmax(dim=1).cpu().numpy()

    gcn_f1 = float(f1_score(y[test_idx], gcn_pred_te, pos_label=1, zero_division=0))
    downstream = evaluate_downstream(emb_np[train_idx], y[train_idx], emb_np[test_idx], y[test_idx], seed=seed)
    return {
        "GCN_F1": gcn_f1,
        "Best_Val_F1": best_val_f1,
        **downstream,
    }


def run_five_split_benchmark(
    ds: Dict[str, object],
    fallback: str = "zero",
    n_splits: int = 5,
    train_frac: float = 0.72,
    val_frac: float = 0.08,
    base_seed: int = 42,
    epochs: int = 60,
    lr: float = 1e-2,
    weight_decay: float = 5e-4,
    device: str = "cpu",
) -> Tuple[List[Dict[str, float]], Dict[str, Tuple[float, float]]]:
    """Run PGP-ETD end to end across stratified splits paired with consecutive seeds."""
    y = ds["y"]
    B = ds["B"]
    dst_ids = ds["dst_ids"]
    splits = make_stratified_splits(
        y, n_splits=n_splits, train_frac=train_frac, val_frac=val_frac, base_seed=base_seed
    )

    per_split: List[Dict[str, float]] = []
    for s_idx, (tr_idx, va_idx, te_idx) in enumerate(splits):
        seed = base_seed + s_idx
        X_scaled = prepare_split_features(ds, tr_idx)
        dstats = compute_destination_purity(B, y, tr_idx)
        w_dst = compute_destination_weights(dstats, dst_ids=dst_ids, fallback=fallback)
        rows, cols, weights, _ = project_co_visit_graph(B, w_dst, agg="mean")
        adj_t, _ = build_normalized_adjacency(len(y), rows, cols, weights, device=device)

        res = train_pgp_etd_split(
            X_scaled,
            y,
            tr_idx,
            va_idx,
            te_idx,
            adj_t,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            device=device,
        )
        res["split"] = float(s_idx + 1)
        res["seed"] = float(seed)
        per_split.append(res)

    summary: Dict[str, Tuple[float, float]] = {}
    for metric in ["Mean_F1", "Macro_F1", "GCN_F1", "Benign_Recall", "Malicious_Recall", "LR", "NB", "KNN", "DT", "XGB"]:
        vals = np.array([r[metric] * 100.0 for r in per_split], dtype=np.float64)
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary[metric] = (mean, sd)
    return per_split, summary
