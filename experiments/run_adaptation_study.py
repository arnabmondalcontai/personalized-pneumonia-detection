"""Adaptation speed study.

After federated training, evaluates how quickly each method's global model
can be personalized to individual clients via few-shot fine-tuning.

Usage:
    python -m experiments.run_adaptation_study \\
        --checkpoints-dir results/checkpoints \\
        --alpha 0.5 --seed 42 \\
        --methods fedavg,fedprox,perfedavg
"""

import os
import sys
import argparse

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import PneumoniaMNISTLoader
from data.partitioner import partition_non_iid_dirichlet
from data.transforms import get_eval_transforms
from models.utils import get_model
from evaluation.adaptation import run_adaptation_experiment, plot_adaptation_curves
from utils.seed import seed_everything
from utils.device import get_device
from utils.checkpointing import load_checkpoint
from utils.logging_utils import get_logger


logger = get_logger(__name__)


def run_adaptation_study(
    checkpoints_dir: str = "results/checkpoints",
    data_path: str = "data/pneumoniamnist.npz",
    alpha: float = 0.5,
    seed: int = 42,
    methods: list = None,
    model_name: str = "HybridResNetCNN",
    num_clients: int = 10,
    adaptation_steps: list = None,
    num_support_shots: int = 5,
    results_dir: str = "results",
) -> pd.DataFrame:
    """Run the full adaptation speed study.
    
    Args:
        checkpoints_dir: Directory containing trained model checkpoints.
        data_path: Path to dataset.
        alpha: Dirichlet alpha value.
        seed: Random seed (used for partitioning).
        methods: Methods to compare.
        model_name: Model architecture.
        num_clients: Number of clients.
        adaptation_steps: Steps to evaluate.
        num_support_shots: Support set size.
        results_dir: Output directory.
    
    Returns:
        Combined DataFrame with adaptation results.
    """
    methods = methods or ["fedavg", "fedprox", "perfedavg"]
    adaptation_steps = adaptation_steps or [1, 3, 5, 10, 20]
    device = get_device()
    
    # Load data and partition
    data_loader = PneumoniaMNISTLoader(data_path)
    _, train_labels = data_loader.get_train_data()
    
    seed_everything(seed)
    partition = partition_non_iid_dirichlet(train_labels, num_clients, alpha, seed)
    
    # Create per-client datasets
    transform = get_eval_transforms()
    client_datasets = {}
    for cid, indices in partition.items():
        client_datasets[cid] = data_loader.get_client_dataset(indices, transform)
    
    # Run adaptation for each method
    all_dfs = []
    
    method_display = {
        "fedavg": "FedAvg",
        "fedprox": "FedProx",
        "perfedavg": "Per-FedAvg",
    }
    
    for method in methods:
        ckpt_path = os.path.join(
            checkpoints_dir,
            f"{method}_alpha{alpha}_seed{seed}_final.pth"
        )
        
        if not os.path.exists(ckpt_path):
            logger.warning(f"Checkpoint not found: {ckpt_path}, skipping {method}")
            continue
        
        logger.info(f"Loading checkpoint for {method}: {ckpt_path}")
        
        model = get_model(model_name)
        model.to(device)
        load_checkpoint(model, ckpt_path, device)
        
        display_name = method_display.get(method, method)
        
        df = run_adaptation_experiment(
            global_model=model,
            client_datasets=client_datasets,
            num_steps_list=adaptation_steps,
            num_support_shots=num_support_shots,
            device=device,
            method_name=display_name,
        )
        all_dfs.append(df)
        
        logger.info(f"  {display_name}: avg accuracy at step {adaptation_steps[-1]} = "
                    f"{df[df['num_adaptation_steps']==adaptation_steps[-1]]['test_accuracy'].mean():.4f}")
    
    if not all_dfs:
        logger.error("No checkpoints found. Run main experiments first.")
        return pd.DataFrame()
    
    # Combine results
    combined_df = pd.concat(all_dfs, ignore_index=True)
    
    # Save
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "adaptation_curves.csv")
    combined_df.to_csv(csv_path, index=False)
    logger.info(f"Saved adaptation data to {csv_path}")
    
    # Plot
    fig_path = os.path.join(results_dir, "figures", "adaptation_comparison.png")
    plot_adaptation_curves(combined_df, save_path=fig_path)
    logger.info(f"Saved adaptation plot to {fig_path}")
    
    return combined_df


def parse_args():
    parser = argparse.ArgumentParser(description="Run adaptation speed study")
    parser.add_argument("--checkpoints-dir", type=str, default="results/checkpoints")
    parser.add_argument("--data", type=str, default="data/pneumoniamnist.npz")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods", type=str, default="fedavg,fedprox,perfedavg")
    parser.add_argument("--model", type=str, default="HybridResNetCNN")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--results-dir", type=str, default="results")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_adaptation_study(
        checkpoints_dir=args.checkpoints_dir,
        data_path=args.data,
        alpha=args.alpha,
        seed=args.seed,
        methods=args.methods.split(","),
        model_name=args.model,
        num_clients=args.clients,
        results_dir=args.results_dir,
    )
