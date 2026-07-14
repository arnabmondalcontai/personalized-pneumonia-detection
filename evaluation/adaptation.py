"""Adaptation speed analysis for federated meta-learning.

Measures how quickly each method's global model adapts to a new client
via few-shot fine-tuning. Key experiment: Per-FedAvg should reach high
accuracy with fewer adaptation steps than FedAvg/FedProx.
"""

import os
import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset
from sklearn.metrics import f1_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run_adaptation_experiment(
    global_model: nn.Module,
    client_datasets: Dict[int, Dataset],
    num_steps_list: List[int] = [1, 3, 5, 10, 20],
    num_support_shots: int = 5,
    learning_rate: float = 0.01,
    batch_size: int = 32,
    device: torch.device = None,
    method_name: str = "model",
) -> pd.DataFrame:
    """Run adaptation speed experiment for a single model.
    
    For each client:
        1. Take num_support_shots samples as fine-tuning data
        2. Fine-tune a copy of the global model for N steps
        3. Evaluate on remaining client data
    
    Args:
        global_model: Trained global model to adapt from.
        client_datasets: Dict mapping client_id -> Dataset.
        num_steps_list: List of adaptation step counts to evaluate.
        num_support_shots: Number of samples for few-shot support set.
        learning_rate: Fine-tuning learning rate.
        batch_size: Batch size for evaluation.
        device: Compute device.
        method_name: Name of the method for labeling.
    
    Returns:
        DataFrame with columns [method, client_id, num_adaptation_steps,
                                test_accuracy, f1_score].
    """
    if device is None:
        device = next(global_model.parameters()).device
    
    results = []
    
    for client_id, dataset in client_datasets.items():
        total_samples = len(dataset)
        if total_samples <= num_support_shots:
            continue
        
        # Split into support (few-shot) and query (evaluation)
        indices = list(range(total_samples))
        np.random.shuffle(indices)
        support_indices = indices[:num_support_shots]
        query_indices = indices[num_support_shots:]
        
        support_set = Subset(dataset, support_indices)
        query_set = Subset(dataset, query_indices)
        
        support_loader = DataLoader(support_set, batch_size=min(num_support_shots, batch_size), shuffle=True)
        query_loader = DataLoader(query_set, batch_size=batch_size, shuffle=False)
        
        # Evaluate at 0 steps (baseline without adaptation)
        acc_0, f1_0 = _evaluate_on_query(global_model, query_loader, device)
        results.append({
            "method": method_name,
            "client_id": client_id,
            "num_adaptation_steps": 0,
            "test_accuracy": acc_0,
            "f1_score": f1_0,
        })
        
        # Evaluate at each step count
        for num_steps in num_steps_list:
            adapted_model = copy.deepcopy(global_model)
            adapted_model.to(device)
            adapted_model.train()
            
            optimizer = torch.optim.SGD(adapted_model.parameters(), lr=learning_rate)
            criterion = nn.CrossEntropyLoss()
            
            step = 0
            while step < num_steps:
                for images, labels in support_loader:
                    if step >= num_steps:
                        break
                    
                    images = images.to(device)
                    labels = labels.squeeze().long().to(device)
                    
                    optimizer.zero_grad()
                    outputs = adapted_model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    step += 1
            
            # Evaluate adapted model
            acc, f1 = _evaluate_on_query(adapted_model, query_loader, device)
            
            results.append({
                "method": method_name,
                "client_id": client_id,
                "num_adaptation_steps": num_steps,
                "test_accuracy": acc,
                "f1_score": f1,
            })
            
            del adapted_model
    
    return pd.DataFrame(results)


def _evaluate_on_query(
    model: nn.Module,
    query_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on query set.
    
    Returns:
        Tuple of (accuracy, f1_score).
    """
    model.eval()
    all_true = []
    all_pred = []
    
    with torch.no_grad():
        for images, labels in query_loader:
            images = images.to(device)
            labels = labels.squeeze().long().to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_true.extend(labels.cpu().numpy())
            all_pred.extend(predicted.cpu().numpy())
    
    y_true = np.array(all_true)
    y_pred = np.array(all_pred)
    
    acc = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, average='binary', zero_division=0)) if len(y_true) > 0 else 0.0
    
    return acc, f1


def plot_adaptation_curves(
    df: pd.DataFrame,
    save_path: str = "results/figures/adaptation_comparison.png",
    title: str = "Adaptation Speed Comparison",
) -> str:
    """Plot adaptation curves comparing methods.
    
    Args:
        df: DataFrame from run_adaptation_experiment with columns
            [method, client_id, num_adaptation_steps, test_accuracy].
        save_path: Path to save figure.
        title: Plot title.
    
    Returns:
        Path to saved figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Method colors
    method_colors = {
        "FedAvg": "#2196F3",
        "fedavg": "#2196F3",
        "FedProx": "#FF9800",
        "fedprox": "#FF9800",
        "Per-FedAvg": "#4CAF50",
        "perfedavg": "#4CAF50",
    }
    
    methods = df["method"].unique()
    
    # --- Plot 1: Accuracy ---
    ax1 = axes[0]
    for method in methods:
        method_df = df[df["method"] == method]
        grouped = method_df.groupby("num_adaptation_steps")["test_accuracy"]
        mean_acc = grouped.mean()
        std_acc = grouped.std().fillna(0)
        
        color = method_colors.get(method, "#666666")
        ax1.plot(mean_acc.index, mean_acc.values, 'o-', label=method,
                 color=color, linewidth=2, markersize=6)
        ax1.fill_between(
            mean_acc.index,
            (mean_acc - std_acc).values,
            (mean_acc + std_acc).values,
            alpha=0.2, color=color,
        )
    
    ax1.set_xlabel("Number of Adaptation Steps", fontsize=12)
    ax1.set_ylabel("Test Accuracy", fontsize=12)
    ax1.set_title("Accuracy vs Adaptation Steps", fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)
    
    # --- Plot 2: F1 Score ---
    ax2 = axes[1]
    for method in methods:
        method_df = df[df["method"] == method]
        grouped = method_df.groupby("num_adaptation_steps")["f1_score"]
        mean_f1 = grouped.mean()
        std_f1 = grouped.std().fillna(0)
        
        color = method_colors.get(method, "#666666")
        ax2.plot(mean_f1.index, mean_f1.values, 's-', label=method,
                 color=color, linewidth=2, markersize=6)
        ax2.fill_between(
            mean_f1.index,
            (mean_f1 - std_f1).values,
            (mean_f1 + std_f1).values,
            alpha=0.2, color=color,
        )
    
    ax2.set_xlabel("Number of Adaptation Steps", fontsize=12)
    ax2.set_ylabel("F1 Score", fontsize=12)
    ax2.set_title("F1 Score vs Adaptation Steps", fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)
    
    fig.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path
