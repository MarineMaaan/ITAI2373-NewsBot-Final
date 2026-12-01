"""Model evaluation utilities: classification metrics, paired bootstrap CIs, topic diversity."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate_classifier(
    y_true: Sequence[Any], y_pred: Sequence[Any]
) -> Dict[str, Any]:
    """Compute accuracy, macro/weighted F1, and per-class classification report."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


def summarize_confusion_matrix(
    y_true: Sequence[Any], y_pred: Sequence[Any], labels: Sequence[str]
) -> np.ndarray:
    """Return ordered confusion matrix array."""
    return confusion_matrix(y_true, y_pred, labels=list(labels))


def paired_bootstrap_ci(
    y_true: Sequence[Any],
    pred_a: Sequence[Any],
    pred_b: Sequence[Any],
    repeats: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    """Stratified paired bootstrap 95% confidence interval for macro-F1(B) - macro-F1(A)."""
    y_arr = np.asarray(y_true)
    a_arr = np.asarray(pred_a)
    b_arr = np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    classes = np.unique(y_arr)
    diffs: List[float] = []
    for _ in range(repeats):
        idx = np.concatenate(
            [rng.choice(np.flatnonzero(y_arr == c), size=int(np.sum(y_arr == c)), replace=True) for c in classes]
        )
        diffs.append(
            float(
                f1_score(y_arr[idx], b_arr[idx], average="macro", zero_division=0)
                - f1_score(y_arr[idx], a_arr[idx], average="macro", zero_division=0)
            )
        )
    low, high = np.quantile(diffs, [0.025, 0.975])
    return float(low), float(high)


def evaluate_topic_diversity(topics: Dict[int, List[Tuple[str, float]]], top_n: int = 10) -> float:
    """Compute Topic Diversity: fraction of unique top-N words across all discovered topics."""
    if not topics:
        return 0.0
    all_words: List[str] = []
    for words in topics.values():
        all_words.extend(w for w, _ in words[:top_n])
    if not all_words:
        return 0.0
    return float(len(set(all_words)) / len(all_words))
