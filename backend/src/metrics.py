#!/usr/bin/env python3
"""
Evaluation metrics for protein function prediction.
Implements standard CAFA metrics: F-max, S-min, AUPR.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    multilabel_confusion_matrix
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compute standard multi-label classification metrics.
    
    Args:
        y_true: Ground truth labels [n_samples, n_labels]
        y_pred: Binary predictions [n_samples, n_labels]
        y_scores: Probability scores [n_samples, n_labels] (optional)
    
    Returns:
        Dictionary of metric values
    """
    metrics = {}
    
    # Micro-averaged metrics (treat all labels equally)
    metrics['precision'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
    
    # Macro-averaged metrics (average across labels)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    # Sample-averaged metrics (average across samples)
    metrics['precision_samples'] = precision_score(y_true, y_pred, average='samples', zero_division=0)
    metrics['recall_samples'] = recall_score(y_true, y_pred, average='samples', zero_division=0)
    metrics['f1_samples'] = f1_score(y_true, y_pred, average='samples', zero_division=0)
    
    # AUPR if scores provided
    if y_scores is not None:
        metrics['aupr_micro'] = compute_aupr(y_true, y_scores, average='micro')
        metrics['aupr_macro'] = compute_aupr(y_true, y_scores, average='macro')
    
    return metrics


def compute_aupr(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    average: str = 'micro'
) -> float:
    """
    Compute Area Under Precision-Recall Curve.
    
    Args:
        y_true: Ground truth labels
        y_scores: Probability scores
        average: 'micro' or 'macro'
    
    Returns:
        AUPR score
    """
    if average == 'micro':
        # Flatten for micro-averaging
        return average_precision_score(y_true.ravel(), y_scores.ravel())
    else:
        # Compute per-label and average
        n_labels = y_true.shape[1]
        auprs = []
        for i in range(n_labels):
            if y_true[:, i].sum() > 0:  # Only if there are positive samples
                aupr = average_precision_score(y_true[:, i], y_scores[:, i])
                auprs.append(aupr)
        return np.mean(auprs) if auprs else 0.0


def compute_fmax(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_thresholds: int = 100
) -> Tuple[float, float]:
    """
    Compute F-max (maximum F1 score across all thresholds).
    This is the primary metric used in CAFA challenges.
    
    Args:
        y_true: Ground truth labels [n_samples, n_labels]
        y_scores: Probability scores [n_samples, n_labels]
        n_thresholds: Number of thresholds to try
    
    Returns:
        Tuple of (f_max, best_threshold)
    """
    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    f_scores = []
    
    for threshold in thresholds:
        y_pred = (y_scores >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
        f_scores.append(f1)
    
    best_idx = np.argmax(f_scores)
    return f_scores[best_idx], thresholds[best_idx]


def compute_smin(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    ic_weights: Optional[np.ndarray] = None,
    n_thresholds: int = 100
) -> Tuple[float, float]:
    """
    Compute S-min (minimum semantic distance).
    
    Args:
        y_true: Ground truth labels [n_samples, n_labels]
        y_scores: Probability scores [n_samples, n_labels]
        ic_weights: Information content weights per label
        n_thresholds: Number of thresholds to try
    
    Returns:
        Tuple of (s_min, best_threshold)
    """
    if ic_weights is None:
        ic_weights = np.ones(y_true.shape[1])
    
    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    s_scores = []
    
    for threshold in thresholds:
        y_pred = (y_scores >= threshold).astype(int)
        
        # Remaining uncertainty (false negatives)
        fn_mask = (y_true == 1) & (y_pred == 0)
        ru = np.sum(fn_mask * ic_weights) / len(y_true)
        
        # Misinformation (false positives)
        fp_mask = (y_true == 0) & (y_pred == 1)
        mi = np.sum(fp_mask * ic_weights) / len(y_true)
        
        # Semantic distance
        s = np.sqrt(ru**2 + mi**2)
        s_scores.append(s)
    
    best_idx = np.argmin(s_scores)
    return s_scores[best_idx], thresholds[best_idx]


def per_label_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Optional[List[str]] = None
) -> List[Dict]:
    """
    Compute metrics for each label individually.
    
    Args:
        y_true: Ground truth labels
        y_pred: Binary predictions
        label_names: Optional list of label names
    
    Returns:
        List of dictionaries with per-label metrics
    """
    n_labels = y_true.shape[1]
    
    if label_names is None:
        label_names = [f"Label_{i}" for i in range(n_labels)]
    
    results = []
    mcm = multilabel_confusion_matrix(y_true, y_pred)
    
    for i in range(n_labels):
        tn, fp, fn, tp = mcm[i].ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        results.append({
            'label': label_names[i],
            'support': int(y_true[:, i].sum()),
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn),
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
    
    return results


def print_metrics_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None,
    label_names: Optional[List[str]] = None
):
    """Print a comprehensive metrics report."""
    print("\n" + "=" * 60)
    print("EVALUATION METRICS REPORT")
    print("=" * 60)
    
    # Overall metrics
    metrics = compute_metrics(y_true, y_pred, y_scores)
    
    print("\n1. Overall Metrics")
    print("-" * 40)
    print(f"  Micro F1:        {metrics['f1']:.4f}")
    print(f"  Micro Precision: {metrics['precision']:.4f}")
    print(f"  Micro Recall:    {metrics['recall']:.4f}")
    print(f"  Macro F1:        {metrics['f1_macro']:.4f}")
    print(f"  Sample F1:       {metrics['f1_samples']:.4f}")
    
    if y_scores is not None:
        print(f"  AUPR Micro:      {metrics['aupr_micro']:.4f}")
        print(f"  AUPR Macro:      {metrics['aupr_macro']:.4f}")
        
        # F-max
        fmax, fmax_thresh = compute_fmax(y_true, y_scores)
        print(f"  F-max:           {fmax:.4f} (threshold={fmax_thresh:.2f})")
    
    # Per-label metrics (top 10 by support)
    print("\n2. Per-Label Metrics (Top 10 by support)")
    print("-" * 40)
    
    per_label = per_label_metrics(y_true, y_pred, label_names)
    per_label_sorted = sorted(per_label, key=lambda x: x['support'], reverse=True)[:10]
    
    print(f"  {'Label':<30} {'Support':>8} {'Prec':>8} {'Recall':>8} {'F1':>8}")
    print("  " + "-" * 62)
    for item in per_label_sorted:
        print(f"  {item['label']:<30} {item['support']:>8} "
              f"{item['precision']:>8.3f} {item['recall']:>8.3f} {item['f1']:>8.3f}")
    
    print("\n" + "=" * 60)


def test_metrics():
    """Test metric implementations."""
    np.random.seed(42)
    
    # Create sample data
    n_samples = 100
    n_labels = 20
    
    y_true = np.random.randint(0, 2, (n_samples, n_labels))
    y_scores = np.random.random((n_samples, n_labels))
    y_pred = (y_scores > 0.5).astype(int)
    
    # Test metrics
    metrics = compute_metrics(y_true, y_pred, y_scores)
    print("Metrics:", metrics)
    
    # Test F-max
    fmax, thresh = compute_fmax(y_true, y_scores)
    print(f"F-max: {fmax:.4f} at threshold {thresh:.2f}")
    
    # Print report
    print_metrics_report(y_true, y_pred, y_scores)


if __name__ == "__main__":
    test_metrics()
