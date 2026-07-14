"""Client-wise fairness metrics for federated learning.

Measures equity across clients using variance, worst-client accuracy,
and the Gini coefficient to quantify accuracy inequality.
"""

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_gini_coefficient(values: List[float]) -> float:
    """Compute the Gini coefficient for a list of values.
    
    Gini index of 0 = perfect equality, 1 = maximum inequality.
    
    Formula: G = (2 * Σ(i * x_i)) / (n * Σ(x_i)) - (n+1)/n
    where x_i are sorted values and i is 1-indexed rank.
    
    Args:
        values: List of non-negative values (e.g., client accuracies).
    
    Returns:
        Gini coefficient in [0, 1].
    """
    sorted_values = np.sort(np.array(values, dtype=np.float64))
    n = len(sorted_values)
    
    if n == 0 or np.sum(sorted_values) == 0:
        return 0.0
    
    index = np.arange(1, n + 1)
    gini = (2.0 * np.sum(index * sorted_values)) / (n * np.sum(sorted_values)) - (n + 1) / n
    
    return max(0.0, gini)  # Clip to ensure non-negative


def compute_fairness_metrics(client_results: Dict[int, float]) -> Dict[str, float]:
    """Compute fairness metrics from per-client accuracy values.
    
    Args:
        client_results: Dictionary mapping client_id -> accuracy.
            Example: {0: 0.85, 1: 0.72, ..., 9: 0.88}
    
    Returns:
        Dictionary with fairness metrics:
            - mean_accuracy
            - accuracy_std (fairness variance — lower is better)
            - worst_client_acc (equity metric)
            - best_client_acc
            - accuracy_range (best - worst)
            - gini_coefficient (inequality measure [0,1])
    """
    accuracies = np.array(list(client_results.values()))
    
    return {
        "mean_accuracy": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "worst_client_acc": float(np.min(accuracies)),
        "best_client_acc": float(np.max(accuracies)),
        "accuracy_range": float(np.max(accuracies) - np.min(accuracies)),
        "gini_coefficient": compute_gini_coefficient(accuracies.tolist()),
        "num_clients": len(accuracies),
    }


def compute_per_client_metrics(
    model: nn.Module,
    client_dataloaders: Dict[int, DataLoader],
    device: torch.device = None,
) -> Dict[int, Dict[str, float]]:
    """Evaluate model on each client's test set separately.
    
    Args:
        model: PyTorch model to evaluate.
        client_dataloaders: Dict mapping client_id -> DataLoader.
        device: Compute device.
    
    Returns:
        Dict mapping client_id -> {'accuracy', 'f1', 'precision', 'recall'}.
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.to(device)
    model.eval()
    
    results = {}
    
    for client_id, loader in client_dataloaders.items():
        all_true = []
        all_pred = []
        
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                labels = labels.squeeze().long().to(device)
                
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                
                all_true.extend(labels.cpu().numpy())
                all_pred.extend(predicted.cpu().numpy())
        
        y_true = np.array(all_true)
        y_pred = np.array(all_pred)
        
        if len(y_true) == 0:
            results[client_id] = {
                "accuracy": 0.0, "f1": 0.0,
                "precision": 0.0, "recall": 0.0,
                "num_samples": 0,
            }
            continue
        
        results[client_id] = {
            "accuracy": float(np.mean(y_true == y_pred)),
            "f1": float(f1_score(y_true, y_pred, average='binary', zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, average='binary', zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average='binary', zero_division=0)),
            "num_samples": len(y_true),
        }
    
    return results


def format_fairness_report(metrics: Dict[str, float]) -> str:
    """Format fairness metrics as a readable report.
    
    Args:
        metrics: Output from compute_fairness_metrics().
    
    Returns:
        Formatted string report.
    """
    return (
        f"═══ Fairness Report ═══\n"
        f"  Mean Accuracy:     {metrics['mean_accuracy']:.4f}\n"
        f"  Accuracy Std:      {metrics['accuracy_std']:.4f}\n"
        f"  Worst Client:      {metrics['worst_client_acc']:.4f}\n"
        f"  Best Client:       {metrics['best_client_acc']:.4f}\n"
        f"  Accuracy Range:    {metrics['accuracy_range']:.4f}\n"
        f"  Gini Coefficient:  {metrics['gini_coefficient']:.4f}\n"
        f"  Num Clients:       {metrics['num_clients']}\n"
        f"═══════════════════════\n"
    )
