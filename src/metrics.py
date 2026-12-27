"""Evaluation: quadratic weighted kappa is the headline metric (it is the
official APTOS metric and the right one for ordinal grades), plus accuracy,
per-class recall, confusion matrix, and referable-DR binary metrics."""
import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             confusion_matrix, recall_score, roc_auc_score)

from dataset import binary_labels


def evaluate_grades(y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray | None = None) -> dict:
    out = {
        "qwk": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class_recall": [round(float(r), 4) for r in
                             recall_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3, 4],
                                          zero_division=0)],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4]).tolist(),
    }
    if y_proba is not None:
        referable_true = binary_labels(y_true)
        referable_score = y_proba[:, 2:].sum(axis=1)
        out["referable_dr_auc"] = round(float(roc_auc_score(referable_true, referable_score)), 4)
        pred_binary = binary_labels(y_pred)
        tp = int(((referable_true == 1) & (pred_binary == 1)).sum())
        fn = int(((referable_true == 1) & (pred_binary == 0)).sum())
        tn = int(((referable_true == 0) & (pred_binary == 0)).sum())
        fp = int(((referable_true == 0) & (pred_binary == 1)).sum())
        out["referable_dr_sensitivity"] = round(tp / (tp + fn), 4) if tp + fn else 0.0
        out["referable_dr_specificity"] = round(tn / (tn + fp), 4) if tn + fp else 0.0
    return out
