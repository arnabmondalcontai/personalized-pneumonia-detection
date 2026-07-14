"""Federated learning server orchestration.

Manages the federated training loop: distributing global model to clients,
collecting updates, aggregating, and evaluating. Supports FedAvg, FedProx,
and Per-FedAvg strategies.
"""

import os
import copy
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.utils import get_model, get_model_size_mb
from data.loader import PneumoniaMNISTLoader
from data.partitioner import partition_non_iid_dirichlet, save_partition
from data.transforms import get_train_transforms, get_eval_transforms
from federated.client import FederatedClient
from evaluation.communication import CommunicationTracker
from utils.seed import seed_everything
from utils.device import get_device
from utils.logging_utils import get_logger
from utils.checkpointing import save_checkpoint


logger = get_logger(__name__)


def create_strategy(
    method: str,
    global_model: torch.nn.Module,
    config: dict,
    device: torch.device,
):
    """Create the appropriate federated strategy.
    
    Args:
        method: One of 'fedavg', 'fedprox', 'perfedavg'.
        global_model: Initial global model.
        config: Configuration dictionary.
        device: Compute device.
    
    Returns:
        Strategy instance.
    """
    if method == "fedavg":
        from federated.strategies.fedavg import FedAvgStrategy
        return FedAvgStrategy(
            global_model=global_model,
            learning_rate=config.get("learning_rate", 0.001),
            local_epochs=config.get("local_epochs", 5),
            device=device,
        )
    elif method == "fedprox":
        from federated.strategies.fedprox import FedProxStrategy
        return FedProxStrategy(
            global_model=global_model,
            learning_rate=config.get("learning_rate", 0.001),
            local_epochs=config.get("local_epochs", 5),
            mu=config.get("fedprox_mu", 0.01),
            device=device,
        )
    elif method == "perfedavg":
        from federated.strategies.perfedavg import PerFedAvgStrategy
        return PerFedAvgStrategy(
            global_model=global_model,
            meta_lr=config.get("meta_lr", 0.001),
            inner_lr=config.get("inner_lr", 0.01),
            inner_steps=config.get("inner_steps", 5),
            support_fraction=config.get("support_fraction", 0.8),
            device=device,
        )
    else:
        raise ValueError(f"Unknown method: {method}")


def run_federated_training(
    method: str,
    model_name: str,
    data_loader: PneumoniaMNISTLoader,
    partition: Dict[int, List[int]],
    num_rounds: int = 100,
    config: dict = None,
    results_dir: str = "results",
    log_every: int = 10,
    checkpoint_every: int = 25,
    seed: int = 42,
    alpha: float = 0.5,
) -> Dict:
    """Run complete federated training simulation.
    
    Args:
        method: Training method ('fedavg', 'fedprox', 'perfedavg').
        model_name: Model architecture name.
        data_loader: PneumoniaMNISTLoader instance.
        partition: Client data partition (client_id -> indices).
        num_rounds: Number of federated communication rounds.
        config: Hyperparameter configuration dict.
        results_dir: Directory for saving results.
        log_every: Log metrics every N rounds.
        checkpoint_every: Save checkpoint every N rounds.
        seed: Random seed.
        alpha: Dirichlet alpha value (for naming).
    
    Returns:
        Dictionary with training history and final metrics.
    """
    config = config or {}
    device = get_device()
    seed_everything(seed)
    
    # Create output directories
    exp_dir = os.path.join(results_dir, "experiments", f"{method}_alpha{alpha}_seed{seed}")
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "checkpoints"), exist_ok=True)
    
    # Initialize global model
    global_model = get_model(model_name)
    global_model.to(device)
    
    # Create strategy
    strategy = create_strategy(method, global_model, config, device)
    
    # Create test loader
    transform = get_eval_transforms()
    test_loader = data_loader.get_dataloader("test", batch_size=32, shuffle=False, transform=transform)
    
    # Create clients
    train_transform = get_train_transforms()
    clients = []
    for client_id, indices in partition.items():
        client_dataset = data_loader.get_client_dataset(indices, train_transform)
        client = FederatedClient(
            client_id=client_id,
            dataset=client_dataset,
            model_name=model_name,
            method=method,
            batch_size=config.get("batch_size", 32),
            local_epochs=config.get("local_epochs", 5),
            learning_rate=config.get("learning_rate", 0.001),
            class_weights=config.get("class_weights"),
            fedprox_mu=config.get("fedprox_mu", 0.01),
            inner_steps=config.get("inner_steps", 5),
            inner_lr=config.get("inner_lr", 0.01),
            support_fraction=config.get("support_fraction", 0.8),
            device=device,
        )
        clients.append(client)
    
    # Communication tracker
    comm_tracker = CommunicationTracker(model_name=model_name)
    
    # Training history
    history = {
        "rounds": [],
        "accuracy": [],
        "loss": [],
        "client_losses": [],
    }
    
    logger.info(f"Starting {method} training: {num_rounds} rounds, {len(clients)} clients")
    logger.info(f"Model: {model_name}, Alpha: {alpha}, Seed: {seed}")
    
    # Federated training loop
    for round_num in tqdm(range(1, num_rounds + 1), desc=f"{method} Training"):
        round_start = time.time()
        
        # Distribute global parameters to all clients
        global_params = strategy.get_global_parameters()
        
        # Client training
        client_results = []
        for client in clients:
            client.set_parameters(global_params)
            result = client.train()
            client_results.append(result)
        
        # Aggregate
        strategy.aggregate(client_results)
        
        # Track communication
        comm_tracker.log_round(round_num, len(clients), strategy.global_model)
        
        # Evaluate global model
        eval_metrics = strategy.evaluate(test_loader)
        accuracy = eval_metrics["accuracy"]
        loss = eval_metrics["loss"]
        
        # Update communication tracker with accuracy
        comm_tracker.update_accuracy(round_num, accuracy)
        
        # Store history
        history["rounds"].append(round_num)
        history["accuracy"].append(accuracy)
        history["loss"].append(loss)
        history["client_losses"].append(
            [r[2].get("loss", r[2].get("meta_loss", 0.0)) for r in client_results]
        )
        
        round_time = time.time() - round_start
        
        # Periodic logging
        if round_num % log_every == 0 or round_num == 1:
            logger.info(
                f"Round {round_num}/{num_rounds} | "
                f"Accuracy: {accuracy:.4f} | Loss: {loss:.4f} | "
                f"Time: {round_time:.1f}s"
            )
        
        # Checkpointing
        if round_num % checkpoint_every == 0:
            ckpt_path = os.path.join(
                results_dir, "checkpoints",
                f"{method}_alpha{alpha}_seed{seed}_round{round_num}.pth"
            )
            save_checkpoint(strategy.global_model, ckpt_path, round_num, eval_metrics)
    
    # Save final checkpoint
    final_ckpt = os.path.join(
        results_dir, "checkpoints",
        f"{method}_alpha{alpha}_seed{seed}_final.pth"
    )
    save_checkpoint(strategy.global_model, final_ckpt, num_rounds, eval_metrics)
    
    # Save training history
    history_df = pd.DataFrame({
        "round": history["rounds"],
        "accuracy": history["accuracy"],
        "loss": history["loss"],
    })
    history_df.to_csv(os.path.join(exp_dir, "training_history.csv"), index=False)
    
    # Save communication log
    comm_tracker.save_log(os.path.join(exp_dir, "communication_log.csv"), method=method)
    
    logger.info(f"Training complete. Final accuracy: {accuracy:.4f}")
    
    return {
        "method": method,
        "alpha": alpha,
        "seed": seed,
        "final_accuracy": accuracy,
        "final_loss": loss,
        "history": history,
        "communication": comm_tracker.get_summary(),
        "global_model": strategy.global_model,
        "clients": clients,
        "exp_dir": exp_dir,
    }
