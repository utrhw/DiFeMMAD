"""Image- and pixel-level retrieval metrics.

Derived from FoundAD's metrics module (MIT License; Copyright (c) 2026
FoundAD authors, https://github.com/ymxlzgy/FoundAD) and subsequently
refactored. The official PRO protocol lives in `difemmad.metrics.pro`.
"""

import numpy as np
from sklearn import metrics


def _retrieval_metrics(labels, scores) -> dict:
    fpr, tpr, roc_thresholds = metrics.roc_curve(labels, scores)
    auroc = metrics.roc_auc_score(labels, scores)
    precision, recall, pr_thresholds = metrics.precision_recall_curve(labels, scores)
    aupr = metrics.average_precision_score(labels, scores)

    f1_scores = 2.0 * precision * recall / np.clip(precision + recall, 1e-8, None)
    best_idx = int(np.argmax(f1_scores))
    if best_idx < len(pr_thresholds):
        f1_max_threshold = pr_thresholds[best_idx]
    else:
        f1_max_threshold = 1.0

    return {
        "auroc": auroc,
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresholds,
        "aupr": aupr,
        "precision": precision,
        "recall": recall,
        "pr_thresholds": pr_thresholds,
        "f1_max": f1_scores[best_idx],
        "f1_max_threshold": f1_max_threshold,
    }


def compute_imagewise_retrieval_metrics(anomaly_prediction_weights, anomaly_ground_truth_labels) -> dict:
    return _retrieval_metrics(
        np.asarray(anomaly_ground_truth_labels), np.asarray(anomaly_prediction_weights)
    )


def compute_pixelwise_retrieval_metrics(anomaly_segmentations, ground_truth_masks) -> dict:
    if isinstance(anomaly_segmentations, list):
        anomaly_segmentations = np.stack(anomaly_segmentations, axis=0)
    if isinstance(ground_truth_masks, list):
        ground_truth_masks = np.stack(ground_truth_masks, axis=0)

    # Binarize the GT masks (>0) before the int cast: thin/soft defect pixels
    # would be truncated away by a plain int cast.
    flat_scores = anomaly_segmentations.ravel().astype(np.float32)
    flat_labels = (np.asarray(ground_truth_masks).ravel() > 0).astype(np.int32)
    return _retrieval_metrics(flat_labels, flat_scores)
