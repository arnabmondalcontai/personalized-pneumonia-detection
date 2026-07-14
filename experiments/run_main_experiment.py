"""Master experiment runner for federated meta-learning comparison.

Automates all comparative experiments across methods, alpha values,
and random seeds. Generates summary tables and LaTeX outputs.

Usage:
    python -m experiments.run_main_experiment \\
        --alphas 0.1,0.5,1.0 \\
        --methods fedavg,fedprox,perfedavg \\
        --seeds 42,123,456 \\
        --rounds 100 \\
        --clients 10 \\
        --model HybridResNetCNN
"""

import os
import sys
import argparse
import itertools
import json
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import PneumoniaMNISTLoader
from data.partitioner import (
    partition_non_iid_dirichlet,
    save_partition,
    plot_client_distribution,
    plot_alpha_comparison,
)
from data.transforms import get_train_transforms, get_eval_transforms
from models.utils import get_model
from federated.server import run_federated_training
from evaluation.fairness import compute_fairness_metrics, compute_per_client_metrics
from evaluation.adaptation import run_adaptation_experiment, plot_adaptation_curves
from experiments.config import ExperimentConfig
from utils.seed import seed_everything
from utils.device import get_device
from utils.logging_utils import get_logger


logger = get_logger(__name__, log_file="results/experiment.log")


def run_all_experiments(config: ExperimentConfig) -> pd.DataFrame:
    """Run all experiments defined by the configuration.
    
    Args:
        config: ExperimentConfig with all parameters.
    
    Returns:
        Summary DataFrame with results from all experiments.
    """
    device = get_device()
    logger.info(f"Using device: {device}")
    logger.info(f"Running experiments: {len(config.methods)} methods × "
                f"{len(config.alphas)} alphas × {len(config.seeds)} seeds = "
                f"{len(config.methods) * len(config.alphas) * len(config.seeds)} experiments")
    
    # Load data once
    data_loader = PneumoniaMNISTLoader(config.data_path)
    train_images, train_labels = data_loader.get_train_data()
    summary = data_loader.summary()
    logger.info(f"Dataset loaded: {summary}")
    
    # Generate alpha comparison visualization
    os.makedirs(os.path.join(config.results_dir, "figures"), exist_ok=True)
    plot_alpha_comparison(
        train_labels, config.alphas,
        num_clients=config.num_clients,
        save_path=os.path.join(config.results_dir, "figures", "alpha_comparison.png"),
    )
    
    all_results = []
    total = len(config.methods) * len(config.alphas) * len(config.seeds)
    exp_count = 0
    
    for alpha, seed, method in itertools.product(config.alphas, config.seeds, config.methods):
        exp_count += 1
        logger.info(f"\n{'='*60}")
        logger.info(f"Experiment {exp_count}/{total}: method={method}, alpha={alpha}, seed={seed}")
        logger.info(f"{'='*60}")
        
        try:
            # Set seed
            seed_everything(seed)
            
            # Create non-IID partition
            partition = partition_non_iid_dirichlet(
                train_labels, config.num_clients, alpha, seed
            )
            
            # Save partition
            save_partition(partition, train_labels, alpha, seed,
                          os.path.join(config.results_dir, "partitions"))
            
            # Visualize partition (only for first seed)
            if seed == config.seeds[0]:
                plot_client_distribution(
                    partition, train_labels,
                    save_path=os.path.join(
                        config.results_dir, "figures",
                        f"distribution_alpha{alpha}.png"
                    ),
                    alpha=alpha,
                )
            
            # Run federated training
            training_config = config.to_training_config()
            result = run_federated_training(
                method=method,
                model_name=config.model_name,
                data_loader=data_loader,
                partition=partition,
                num_rounds=config.num_rounds,
                config=training_config,
                results_dir=config.results_dir,
                log_every=config.log_every,
                checkpoint_every=config.checkpoint_every,
                seed=seed,
                alpha=alpha,
            )
            
            # Compute per-client fairness
            transform = get_eval_transforms()
            client_dataloaders = {}
            for cid, indices in partition.items():
                client_ds = data_loader.get_client_dataset(indices, transform)
                client_dataloaders[cid] = torch.utils.data.DataLoader(
                    client_ds, batch_size=32, shuffle=False
                )
            
            client_metrics = compute_per_client_metrics(
                result["global_model"], client_dataloaders, device
            )
            client_accuracies = {cid: m["accuracy"] for cid, m in client_metrics.items()}
            fairness = compute_fairness_metrics(client_accuracies)
            
            # Save per-client metrics
            exp_dir = result["exp_dir"]
            with open(os.path.join(exp_dir, "client_metrics.json"), 'w') as f:
                json.dump({str(k): v for k, v in client_metrics.items()}, f, indent=2)
            with open(os.path.join(exp_dir, "fairness_metrics.json"), 'w') as f:
                json.dump(fairness, f, indent=2)
            
            # Build summary row
            row = {
                "method": method,
                "alpha": alpha,
                "seed": seed,
                "model": config.model_name,
                "final_accuracy": result["final_accuracy"],
                "final_loss": result["final_loss"],
                **fairness,
                "total_comm_mb": result["communication"].get("total_communication_mb", 0),
                "rounds_to_90pct": result["communication"].get("rounds_to_90pct"),
            }
            all_results.append(row)
            
            logger.info(f"✅ Completed: accuracy={result['final_accuracy']:.4f}, "
                        f"worst_client={fairness['worst_client_acc']:.4f}, "
                        f"gini={fairness['gini_coefficient']:.4f}")
            
        except Exception as e:
            logger.error(f"❌ Failed: {e}", exc_info=True)
            all_results.append({
                "method": method, "alpha": alpha, "seed": seed,
                "model": config.model_name, "error": str(e),
            })
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(all_results)
    
    # Save summary
    os.makedirs(config.results_dir, exist_ok=True)
    summary_df.to_csv(os.path.join(config.results_dir, "summary_table.csv"), index=False)
    
    # Generate LaTeX table
    _generate_latex_table(summary_df, os.path.join(config.results_dir, "tables"))
    
    logger.info(f"\nAll experiments complete! Summary saved to {config.results_dir}/summary_table.csv")
    
    return summary_df


def _generate_latex_table(df: pd.DataFrame, save_dir: str) -> None:
    """Generate LaTeX-formatted results table.
    
    Args:
        df: Summary DataFrame.
        save_dir: Directory to save LaTeX file.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Aggregate across seeds: mean ± std
    numeric_cols = ["final_accuracy", "worst_client_acc", "gini_coefficient", "total_comm_mb"]
    available_cols = [c for c in numeric_cols if c in df.columns]
    
    if not available_cols:
        return
    
    grouped = df.groupby(["method", "alpha"])[available_cols]
    means = grouped.mean()
    stds = grouped.std()
    
    # Build LaTeX
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Federated Learning Method Comparison}",
        r"\label{tab:results}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Method & $\alpha$ & Accuracy & Worst-Client & Gini & Comm. (MB) \\",
        r"\midrule",
    ]
    
    for (method, alpha), row in means.iterrows():
        std_row = stds.loc[(method, alpha)]
        parts = [method, f"{alpha}"]
        
        for col in available_cols:
            if col in row.index:
                m = row[col]
                s = std_row[col] if col in std_row.index else 0
                if col == "total_comm_mb":
                    parts.append(f"{m:.0f}$\\pm${s:.0f}")
                else:
                    parts.append(f"{m:.3f}$\\pm${s:.3f}")
            else:
                parts.append("—")
        
        lines.append(" & ".join(parts) + r" \\")
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    
    latex_path = os.path.join(save_dir, "latex_table.tex")
    with open(latex_path, 'w') as f:
        f.write("\n".join(lines))


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run federated meta-learning experiments"
    )
    parser.add_argument("--config", type=str, default=None,
                       help="Path to YAML config file")
    parser.add_argument("--alphas", type=str, default="0.1,0.5,1.0,10.0",
                       help="Comma-separated alpha values")
    parser.add_argument("--methods", type=str, default="fedavg,fedprox,perfedavg",
                       help="Comma-separated method names")
    parser.add_argument("--seeds", type=str, default="42,123,456",
                       help="Comma-separated seed values")
    parser.add_argument("--rounds", type=int, default=100,
                       help="Number of federated rounds")
    parser.add_argument("--clients", type=int, default=10,
                       help="Number of federated clients")
    parser.add_argument("--model", type=str, default="HybridResNetCNN",
                       help="Model architecture")
    parser.add_argument("--data", type=str, default="data/pneumoniamnist.npz",
                       help="Path to dataset")
    parser.add_argument("--results-dir", type=str, default="results",
                       help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    import torch
    
    args = parse_args()
    
    if args.config:
        config = ExperimentConfig.from_yaml(args.config)
    else:
        config = ExperimentConfig(
            methods=args.methods.split(","),
            alphas=[float(a) for a in args.alphas.split(",")],
            seeds=[int(s) for s in args.seeds.split(",")],
            num_rounds=args.rounds,
            num_clients=args.clients,
            model_name=args.model,
            data_path=args.data,
            results_dir=args.results_dir,
        )
    
    results = run_all_experiments(config)
    print(f"\n{'='*60}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(results.to_string(index=False))
