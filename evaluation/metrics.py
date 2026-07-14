"""Standard ML evaluation metrics for pneumonia classification."""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
) -> Dict[str, float]:
    """Compute comprehensive classification metrics.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        y_prob: Predicted probabilities for positive class (optional, for AUC).
    
    Returns:
        Dictionary with accuracy, precision, recall, F1, specificity, AUC.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='binary', zero_division=0),
        "recall": recall_score(y_true, y_pred, average='binary', zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average='binary', zero_division=0),
    }
    
    # Specificity: TN / (TN + FP)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["specificity"] = tn / max(tn + fp, 1)
        metrics["confusion_matrix"] = cm.tolist()
    
    # AUC-ROC
    if y_prob is not None:
        try:
            metrics["auc_roc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["auc_roc"] = 0.0
    
    return metrics


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device = None,
) -> Dict[str, float]:
    """Evaluate a model on a dataset and return comprehensive metrics.
    
    Args:
        model: PyTorch model.
        data_loader: DataLoader for evaluation data.
        device: Compute device.
    
    Returns:
        Dictionary with all metrics.
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.to(device)
    model.eval()
    
    all_true = []
    all_pred = []
    all_prob = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.squeeze().long().to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_true.extend(labels.cpu().numpy())
            all_pred.extend(predicted.cpu().numpy())
            all_prob.extend(probs[:, 1].cpu().numpy())  # Prob for class 1
    
    y_true = np.array(all_true)
    y_pred = np.array(all_pred)
    y_prob = np.array(all_prob)
    
    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = total_loss / max(len(y_true), 1)
    metrics["num_samples"] = len(y_true)
    
    return metrics


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None,
) -> str:
    """Generate formatted classification report.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: Names for each class.
    
    Returns:
        Formatted classification report string.
    """
    if class_names is None:
        class_names = ["Normal", "Pneumonia"]
    
    return classification_report(y_true, y_pred, target_names=class_names)
