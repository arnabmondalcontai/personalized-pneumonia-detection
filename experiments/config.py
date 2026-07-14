"""Experiment configuration dataclasses."""

from dataclasses import dataclass, field
from typing import List

import yaml


@dataclass
class ExperimentConfig:
    """Configuration for a federated learning experiment.
    
    Attributes:
        methods: List of FL methods to compare.
        alphas: Dirichlet alpha values for non-IID partitioning.
        seeds: Random seeds for reproducibility.
        num_rounds: Number of federated communication rounds.
        num_clients: Number of simulated hospitals.
        model_name: Model architecture to use.
        batch_size: Training batch size.
        local_epochs: Local training epochs per round.
        learning_rate: Client learning rate.
        meta_lr: Server-side meta learning rate (Per-FedAvg).
        inner_lr: Client-side inner loop learning rate (Per-FedAvg).
        inner_steps: MAML inner loop steps (Per-FedAvg).
        fedprox_mu: Proximal term coefficient (FedProx).
        support_fraction: Support set fraction (Per-FedAvg).
        class_weights: Class weights for imbalanced loss.
        data_path: Path to the .npz dataset.
        results_dir: Output directory for results.
        log_every: Log metrics every N rounds.
        checkpoint_every: Save checkpoint every N rounds.
        adaptation_steps: Steps to test in adaptation study.
        num_support_shots: Few-shot support set size.
    """
    methods: List[str] = field(default_factory=lambda: ["fedavg", "fedprox", "perfedavg"])
    alphas: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 10.0])
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 999])
    num_rounds: int = 100
    num_clients: int = 10
    model_name: str = "HybridResNetCNN"
    batch_size: int = 32
    local_epochs: int = 5
    learning_rate: float = 0.001
    meta_lr: float = 0.001
    inner_lr: float = 0.01
    inner_steps: int = 5
    fedprox_mu: float = 0.01
    support_fraction: float = 0.8
    class_weights: List[float] = field(default_factory=lambda: [1.0, 2.0])
    data_path: str = "data/pneumoniamnist.npz"
    results_dir: str = "results"
    log_every: int = 10
    checkpoint_every: int = 25
    adaptation_steps: List[int] = field(default_factory=lambda: [1, 3, 5, 10, 20])
    num_support_shots: int = 5
    
    def to_training_config(self) -> dict:
        """Convert to the config dict expected by training functions."""
        return {
            "batch_size": self.batch_size,
            "local_epochs": self.local_epochs,
            "learning_rate": self.learning_rate,
            "meta_lr": self.meta_lr,
            "inner_lr": self.inner_lr,
            "inner_steps": self.inner_steps,
            "fedprox_mu": self.fedprox_mu,
            "support_fraction": self.support_fraction,
            "class_weights": self.class_weights,
        }
    
    @classmethod
    def from_yaml(cls, filepath: str) -> "ExperimentConfig":
        """Load config from YAML file."""
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        
        # Flatten nested config
        flat = {}
        for section in data.values():
            if isinstance(section, dict):
                flat.update(section)
            else:
                continue
        
        # Map YAML keys to ExperimentConfig fields
        field_map = {
            "num_rounds": "num_rounds",
            "num_clients": "num_clients",
            "model": "model_name",
            "batch_size": "batch_size",
            "local_epochs": "local_epochs",
            "learning_rate": "learning_rate",
            "meta_lr": "meta_lr",
            "inner_lr": "inner_lr",
            "inner_steps": "inner_steps",
            "fedprox_mu": "fedprox_mu",
            "support_fraction": "support_fraction",
            "class_weights": "class_weights",
            "path": "data_path",
            "alphas": "alphas",
            "seeds": "seeds",
        }
        
        kwargs = {}
        for yaml_key, config_key in field_map.items():
            if yaml_key in flat:
                kwargs[config_key] = flat[yaml_key]
        
        return cls(**kwargs)
