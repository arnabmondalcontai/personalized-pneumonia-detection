"""Publication-quality plot generators.

All plots use consistent styling, high DPI, and proper labels for
direct inclusion in academic papers.
"""

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# Consistent style
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 11,
    'figure.dpi': 300,
})

METHOD_COLORS = {
    "FedAvg": "#2196F3",
    "fedavg": "#2196F3",
    "FedProx": "#FF9800",
    "fedprox": "#FF9800",
    "Per-FedAvg": "#4CAF50",
    "perfedavg": "#4CAF50",
}

METHOD_LABELS = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "perfedavg": "Per-FedAvg",
}


def plot_convergence_curves(
    results_dir: str = "results",
    alphas: List[float] = None,
    seeds: List[int] = None,
    methods: List[str] = None,
    save_path: str = None,
) -> str:
    """Plot accuracy convergence curves across methods.
    
    Creates one subplot per alpha value, showing mean ± std across seeds.
    
    Args:
        results_dir: Directory containing experiment results.
        alphas: Alpha values to plot.
        seeds: Seeds to aggregate.
        methods: Methods to compare.
        save_path: Path to save the figure.
    
    Returns:
        Path to saved figure.
    """
    methods = methods or ["fedavg", "fedprox", "perfedavg"]
    alphas = alphas or [0.1, 0.5, 1.0, 10.0]
    seeds = seeds or [42, 123, 456]
    save_path = save_path or os.path.join(results_dir, "figures", "convergence_curves.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    n_alpha = len(alphas)
    fig, axes = plt.subplots(1, n_alpha, figsize=(5 * n_alpha, 5), sharey=True)
    if n_alpha == 1:
        axes = [axes]
    
    for idx, alpha in enumerate(alphas):
        ax = axes[idx]
        
        for method in methods:
            all_histories = []
            
            for seed in seeds:
                exp_dir = os.path.join(
                    results_dir, "experiments",
                    f"{method}_alpha{alpha}_seed{seed}"
                )
                csv_path = os.path.join(exp_dir, "training_history.csv")
                
                if os.path.exists(csv_path):
                    df = pd.read_csv(csv_path)
                    all_histories.append(df["accuracy"].values)
            
            if not all_histories:
                continue
            
            # Align lengths
            min_len = min(len(h) for h in all_histories)
            aligned = np.array([h[:min_len] for h in all_histories])
            
            mean_acc = np.mean(aligned, axis=0)
            std_acc = np.std(aligned, axis=0)
            rounds = np.arange(1, min_len + 1)
            
            label = METHOD_LABELS.get(method, method)
            color = METHOD_COLORS.get(method, "#666666")
            
            ax.plot(rounds, mean_acc, label=label, color=color, linewidth=2)
            ax.fill_between(rounds, mean_acc - std_acc, mean_acc + std_acc,
                          alpha=0.15, color=color)
        
        ax.set_title(f"α = {alpha}", fontweight='bold')
        ax.set_xlabel("Communication Round")
        if idx == 0:
            ax.set_ylabel("Test Accuracy")
        ax.set_ylim(0.4, 1.0)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    fig.suptitle("Convergence Curves under Non-IID Settings",
                fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path


def plot_fairness_comparison(
    results_path: str = "results/summary_table.csv",
    save_path: str = None,
) -> str:
    """Plot fairness metrics (worst-client accuracy, Gini) comparison.
    
    Args:
        results_path: Path to summary CSV.
        save_path: Path to save figure.
    
    Returns:
        Path to saved figure.
    """
    save_path = save_path or os.path.join(
        os.path.dirname(results_path), "figures", "fairness_comparison.png"
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    df = pd.read_csv(results_path)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Bar chart: Mean accuracy by method and alpha
    ax = axes[0]
    grouped = df.groupby(["method", "alpha"])["final_accuracy"]
    means = grouped.mean().reset_index()
    
    alphas = sorted(means["alpha"].unique())
    methods = means["method"].unique()
    x = np.arange(len(alphas))
    width = 0.25
    
    for i, method in enumerate(methods):
        method_df = means[means["method"] == method]
        vals = [method_df[method_df["alpha"] == a]["final_accuracy"].values[0]
                if len(method_df[method_df["alpha"] == a]) > 0 else 0
                for a in alphas]
        label = METHOD_LABELS.get(method, method)
        color = METHOD_COLORS.get(method, "#666666")
        ax.bar(x + i * width, vals, width, label=label, color=color, edgecolor='white')
    
    ax.set_xlabel("Dirichlet α")
    ax.set_ylabel("Mean Accuracy")
    ax.set_title("Accuracy by Heterogeneity", fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([f"α={a}" for a in alphas])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 2. Worst-client accuracy
    ax2 = axes[1]
    if "worst_client_acc" in df.columns:
        grouped2 = df.groupby(["method", "alpha"])["worst_client_acc"]
        means2 = grouped2.mean().reset_index()
        
        for i, method in enumerate(methods):
            method_df = means2[means2["method"] == method]
            vals = [method_df[method_df["alpha"] == a]["worst_client_acc"].values[0]
                    if len(method_df[method_df["alpha"] == a]) > 0 else 0
                    for a in alphas]
            label = METHOD_LABELS.get(method, method)
            color = METHOD_COLORS.get(method, "#666666")
            ax2.bar(x + i * width, vals, width, label=label, color=color, edgecolor='white')
        
        ax2.set_xlabel("Dirichlet α")
        ax2.set_ylabel("Worst-Client Accuracy")
        ax2.set_title("Equity: Worst-Client Performance", fontweight='bold')
        ax2.set_xticks(x + width)
        ax2.set_xticklabels([f"α={a}" for a in alphas])
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
    
    # 3. Gini coefficient (lower is better)
    ax3 = axes[2]
    if "gini_coefficient" in df.columns:
        grouped3 = df.groupby(["method", "alpha"])["gini_coefficient"]
        means3 = grouped3.mean().reset_index()
        
        for i, method in enumerate(methods):
            method_df = means3[means3["method"] == method]
            vals = [method_df[method_df["alpha"] == a]["gini_coefficient"].values[0]
                    if len(method_df[method_df["alpha"] == a]) > 0 else 0
                    for a in alphas]
            label = METHOD_LABELS.get(method, method)
            color = METHOD_COLORS.get(method, "#666666")
            ax3.bar(x + i * width, vals, width, label=label, color=color, edgecolor='white')
        
        ax3.set_xlabel("Dirichlet α")
        ax3.set_ylabel("Gini Coefficient (↓ better)")
        ax3.set_title("Fairness: Gini Index", fontweight='bold')
        ax3.set_xticks(x + width)
        ax3.set_xticklabels([f"α={a}" for a in alphas])
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path


def plot_communication_efficiency(
    results_path: str = "results/summary_table.csv",
    save_path: str = None,
) -> str:
    """Plot communication cost vs accuracy scatter.
    
    Args:
        results_path: Path to summary CSV.
        save_path: Path to save figure.
    
    Returns:
        Path to saved figure.
    """
    save_path = save_path or os.path.join(
        os.path.dirname(results_path), "figures", "communication_efficiency.png"
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    df = pd.read_csv(results_path)
    
    if "total_comm_mb" not in df.columns or "final_accuracy" not in df.columns:
        return save_path
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for method in df["method"].unique():
        method_df = df[df["method"] == method]
        label = METHOD_LABELS.get(method, method)
        color = METHOD_COLORS.get(method, "#666666")
        
        ax.scatter(
            method_df["total_comm_mb"],
            method_df["final_accuracy"],
            label=label,
            color=color,
            s=80,
            alpha=0.8,
            edgecolors='white',
            linewidth=0.5,
        )
    
    ax.set_xlabel("Total Communication (MB)", fontsize=12)
    ax.set_ylabel("Final Accuracy", fontsize=12)
    ax.set_title("Communication Efficiency", fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path


def plot_confusion_matrices(
    confusion_data: Dict[str, np.ndarray],
    class_names: List[str] = None,
    save_path: str = "results/figures/confusion_matrices.png",
) -> str:
    """Plot side-by-side confusion matrices for all methods.
    
    Args:
        confusion_data: Dict mapping method_name -> 2x2 confusion matrix array.
        class_names: Names for each class.
        save_path: Path to save figure.
    
    Returns:
        Path to saved figure.
    """
    class_names = class_names or ["Normal", "Pneumonia"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    n = len(confusion_data)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    
    for idx, (method, cm) in enumerate(confusion_data.items()):
        ax = axes[idx]
        
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax, cbar=False,
        )
        
        ax.set_title(METHOD_LABELS.get(method, method), fontweight='bold', fontsize=13)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    
    fig.suptitle("Confusion Matrices", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path
