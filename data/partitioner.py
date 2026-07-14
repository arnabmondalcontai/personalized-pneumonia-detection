"""Non-IID data partitioning using Dirichlet distribution.

Simulates heterogeneous hospital data distributions by splitting
training data among clients using a Dirichlet concentration parameter α.
  - α=0.1: Highly heterogeneous (some clients get mostly one class)
  - α=10.0: Nearly IID (balanced distribution)
"""

import os
import json
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def partition_non_iid_dirichlet(
    labels: np.ndarray,
    num_clients: int = 10,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples_per_client: int = 10,
) -> Dict[int, List[int]]:
    """Partition data indices using Dirichlet distribution for non-IID splits.
    
    For each class, draws a probability vector from Dir(α) and distributes
    samples of that class to clients according to these proportions.
    
    Args:
        labels: 1D array of integer class labels.
        num_clients: Number of federated clients (hospitals).
        alpha: Dirichlet concentration parameter. Lower = more heterogeneous.
        seed: Random seed for reproducibility.
        min_samples_per_client: Minimum samples each client should receive.
    
    Returns:
        Dictionary mapping client_id -> list of sample indices.
    """
    np.random.seed(seed)
    labels = np.asarray(labels).flatten()
    num_classes = len(np.unique(labels))
    
    client_indices: Dict[int, List[int]] = {i: [] for i in range(num_clients)}
    
    for k in range(num_classes):
        # Get all indices for class k
        idx_k = np.where(labels == k)[0]
        np.random.shuffle(idx_k)
        
        # Draw Dirichlet proportions for this class
        proportions = np.random.dirichlet([alpha] * num_clients)
        
        # Compute split points from proportions
        split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        splits = np.split(idx_k, split_points)
        
        for client_id, indices in enumerate(splits):
            client_indices[client_id].extend(indices.tolist())
    
    # Shuffle each client's indices
    for client_id in client_indices:
        np.random.shuffle(client_indices[client_id])
    
    # Ensure minimum samples (redistribute if needed)
    _ensure_min_samples(client_indices, labels, min_samples_per_client)
    
    return client_indices


def _ensure_min_samples(
    client_indices: Dict[int, List[int]],
    labels: np.ndarray,
    min_samples: int,
) -> None:
    """Ensure each client has at least min_samples by taking from largest clients."""
    for client_id in client_indices:
        while len(client_indices[client_id]) < min_samples:
            # Find the client with the most samples
            largest = max(client_indices, key=lambda c: len(client_indices[c]))
            if len(client_indices[largest]) <= min_samples + 1:
                break  # Can't take more without starving others
            # Transfer one sample
            sample = client_indices[largest].pop()
            client_indices[client_id].append(sample)


def get_partition_metadata(
    partition: Dict[int, List[int]],
    labels: np.ndarray,
    class_names: List[str] = None,
) -> Dict[str, Dict[str, int]]:
    """Compute per-client class distribution metadata.
    
    Args:
        partition: client_id -> list of indices.
        labels: Full label array.
        class_names: Names for each class. Defaults to ["Normal", "Pneumonia"].
    
    Returns:
        Dict like {'client_0': {'Normal': 234, 'Pneumonia': 45}, ...}
    """
    if class_names is None:
        class_names = ["Normal", "Pneumonia"]
    
    metadata = {}
    for client_id, indices in partition.items():
        client_labels = labels[indices]
        unique, counts = np.unique(client_labels, return_counts=True)
        dist = dict(zip(unique.tolist(), counts.tolist()))
        metadata[f"client_{client_id}"] = {
            class_names[k]: dist.get(k, 0) for k in range(len(class_names))
        }
    
    return metadata


def save_partition(
    partition: Dict[int, List[int]],
    labels: np.ndarray,
    alpha: float,
    seed: int,
    save_dir: str = "results/partitions",
) -> str:
    """Save partition indices and metadata to JSON.
    
    Args:
        partition: client_id -> list of indices.
        labels: Full label array.
        alpha: Alpha value used.
        seed: Seed used.
        save_dir: Directory for saving.
    
    Returns:
        Path to saved JSON file.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    metadata = get_partition_metadata(partition, labels)
    
    save_data = {
        "alpha": alpha,
        "seed": seed,
        "num_clients": len(partition),
        "total_samples": sum(len(v) for v in partition.values()),
        "client_distributions": metadata,
        "client_indices": {str(k): v for k, v in partition.items()},
    }
    
    filename = f"alpha_{alpha}_seed_{seed}.json"
    filepath = os.path.join(save_dir, filename)
    
    with open(filepath, 'w') as f:
        json.dump(save_data, f, indent=2)
    
    return filepath


def load_partition(filepath: str) -> Dict[int, List[int]]:
    """Load a saved partition from JSON.
    
    Args:
        filepath: Path to partition JSON file.
    
    Returns:
        Dictionary mapping client_id -> list of indices.
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    return {int(k): v for k, v in data["client_indices"].items()}


def plot_client_distribution(
    partition: Dict[int, List[int]],
    labels: np.ndarray,
    save_path: str = "results/figures/non_iid_distribution.png",
    alpha: Optional[float] = None,
    class_names: List[str] = None,
) -> str:
    """Create stacked bar chart of class distribution per client.
    
    Args:
        partition: client_id -> list of indices.
        labels: Full label array.
        save_path: Path to save the figure.
        alpha: Alpha value to include in title.
        class_names: Names for each class.
    
    Returns:
        Path to saved figure.
    """
    if class_names is None:
        class_names = ["Normal", "Pneumonia"]
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    metadata = get_partition_metadata(partition, labels, class_names)
    
    num_clients = len(partition)
    client_ids = sorted(partition.keys())
    
    # Build data for stacked bar
    class_counts = {name: [] for name in class_names}
    for cid in client_ids:
        client_meta = metadata[f"client_{cid}"]
        for name in class_names:
            class_counts[name].append(client_meta.get(name, 0))
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # --- Stacked Bar Chart ---
    ax = axes[0]
    x = np.arange(num_clients)
    colors = ['#4CAF50', '#FF6F61']
    bottom = np.zeros(num_clients)
    
    for i, name in enumerate(class_names):
        counts = np.array(class_counts[name])
        ax.bar(x, counts, bottom=bottom, label=name, color=colors[i], edgecolor='white', linewidth=0.5)
        bottom += counts
    
    ax.set_xlabel("Client (Hospital)", fontsize=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    title = "Non-IID Data Distribution per Client"
    if alpha is not None:
        title += f" (α={alpha})"
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"C{i}" for i in client_ids])
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    # --- Heatmap ---
    ax2 = axes[1]
    heatmap_data = np.array([class_counts[name] for name in class_names]).T
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt='d',
        cmap='YlOrRd',
        xticklabels=class_names,
        yticklabels=[f"Client {i}" for i in client_ids],
        ax=ax2,
        cbar_kws={'label': 'Sample Count'},
    )
    ax2.set_title("Class Distribution Heatmap", fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path


def plot_alpha_comparison(
    labels: np.ndarray,
    alphas: List[float] = [0.1, 0.5, 1.0, 10.0],
    num_clients: int = 10,
    seed: int = 42,
    save_path: str = "results/figures/alpha_comparison.png",
) -> str:
    """Create comparison visualization of different alpha values.
    
    Args:
        labels: Full label array.
        alphas: List of alpha values to compare.
        num_clients: Number of clients.
        seed: Random seed.
        save_path: Path to save the figure.
    
    Returns:
        Path to saved figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, len(alphas), figsize=(5 * len(alphas), 5), sharey=True)
    if len(alphas) == 1:
        axes = [axes]
    
    colors = ['#4CAF50', '#FF6F61']
    class_names = ["Normal", "Pneumonia"]
    
    for idx, alpha in enumerate(alphas):
        partition = partition_non_iid_dirichlet(labels, num_clients, alpha, seed)
        metadata = get_partition_metadata(partition, labels, class_names)
        
        ax = axes[idx]
        x = np.arange(num_clients)
        bottom = np.zeros(num_clients)
        
        for i, name in enumerate(class_names):
            counts = []
            for cid in range(num_clients):
                counts.append(metadata[f"client_{cid}"].get(name, 0))
            counts = np.array(counts)
            ax.bar(x, counts, bottom=bottom, label=name, color=colors[i], edgecolor='white', linewidth=0.5)
            bottom += counts
        
        ax.set_title(f"α = {alpha}", fontsize=13, fontweight='bold')
        ax.set_xlabel("Client")
        if idx == 0:
            ax.set_ylabel("Samples")
            ax.legend()
        ax.set_xticks(x)
        ax.set_xticklabels([f"C{i}" for i in range(num_clients)], fontsize=8)
        ax.grid(axis='y', alpha=0.3)
    
    fig.suptitle("Effect of Dirichlet α on Data Heterogeneity", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path
