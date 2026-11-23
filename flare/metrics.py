"""Evaluation metrics as specified in Table II of the companion paper.

Metric definitions:
  - recall    = TP / (TP + FN)
  - precision = TP / (TP + FP)
  - far_ratio = FP / (TP + FP)
  - far_rate  = FP / (FP + TN)
  - tss       = recall - far_rate
  - hss       = 2*(TP*TN - FP*FN) / ((TP+FN)*(FN+TN) + (TP+FP)*(FP+TN))
"""

from typing import Dict, Optional, Union
import numpy as np


def confusion_matrix_counts(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, int]:
    """Compute TP, FP, FN, TN from binary true labels and binary predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    """Compute all evaluation metrics from confusion matrix counts."""
    # Recall = TP / (TP + FN)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    # Precision = TP / (TP + FP)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    # FAR ratio = FP / (TP + FP)
    far_ratio = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0

    # FAR rate = FP / (FP + TN)
    far_rate = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    # TSS = Recall - FAR rate
    tss = recall - far_rate

    # HSS = 2*(TP*TN - FP*FN) / ((TP+FN)*(FN+TN) + (TP+FP)*(FP+TN))
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = float(2.0 * (tp * tn - fp * fn) / denom) if denom > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": recall,
        "precision": precision,
        "far_ratio": far_ratio,
        "far_rate": far_rate,
        "tss": tss,
        "hss": hss,
    }


def compute_metrics(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list],
    y_prob: Optional[Union[np.ndarray, list]] = None,
) -> Dict[str, Union[int, float]]:
    """Compute confusion matrix counts, Table II metrics, and optionally AUC metrics."""
    counts = confusion_matrix_counts(np.asarray(y_true), np.asarray(y_pred))
    m = metrics_from_counts(
        tp=counts["tp"], fp=counts["fp"], fn=counts["fn"], tn=counts["tn"]
    )
    if y_prob is not None:
        y_true_arr = np.asarray(y_true, dtype=int)
        y_prob_arr = np.asarray(y_prob, dtype=float)
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            if len(np.unique(y_true_arr)) > 1:
                m["roc_auc"] = float(roc_auc_score(y_true_arr, y_prob_arr))
                m["pr_auc"] = float(average_precision_score(y_true_arr, y_prob_arr))
            else:
                m["roc_auc"] = 0.5
                m["pr_auc"] = float(np.mean(y_true_arr))
        except Exception:
            pass
    return m
