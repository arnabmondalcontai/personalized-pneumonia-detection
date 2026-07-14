"""
Master script to run all experiments with progress tracking.

Modes:
    demo   — 2 experiments, ~10 min
    quick  — 6 experiments, ~1 hour
    full   — 36 experiments, ~6 hours

Usage:
    python run_all_experiments.py --mode demo
    python run_all_experiments.py --mode quick
    python run_all_experiments.py --mode full
"""

import argparse
import itertools
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    parser = argparse.ArgumentParser(description="Run all federated learning experiments")
    parser.add_argument(
        "--mode", type=str, default="demo",
        choices=["demo", "quick", "full"],
        help="Experiment mode: demo (fast), quick (moderate), full (publication)",
    )
    parser.add_argument(
        "--model", type=str, default="SimpleCNN",
        choices=["SimpleCNN", "HybridResNetCNN"],
        help="Model architecture (SimpleCNN is faster, HybridResNetCNN is more accurate)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    return parser.parse_args()


EXPERIMENT_CONFIGS = {
    "demo": {
        "alphas": [0.5],
        "methods": ["fedavg", "perfedavg"],
        "seeds": [42],
        "rounds": 20,
        "clients": 5,
        "local_epochs": 1,
        "description": "Quick demo — 2 experiments",
    },
    "quick": {
        "alphas": [0.1, 1.0],
        "methods": ["fedavg", "fedprox", "perfedavg"],
        "seeds": [42],
        "rounds": 50,
        "clients": 5,
        "local_epochs": 2,
        "description": "Quick validation — 6 experiments",
    },
    "full": {
        "alphas": [0.1, 0.5, 1.0, 10.0],
        "methods": ["fedavg", "fedprox", "perfedavg"],
        "seeds": [42, 123, 456],
        "rounds": 100,
        "clients": 10,
        "local_epochs": 5,
        "description": "Full publication suite — 36 experiments",
    },
}


def print_banner():
    print()
    print("╔═══════════════════════════════════════════════════════════╗")
    print("║   FEDERATED META-LEARNING EXPERIMENT SUITE               ║")
    print("║   Personalized Pneumonia Detection under Non-IID Data    ║")
    print("╚═══════════════════════════════════════════════════════════╝")
    print()


def estimate_time(n_experiments, rounds, model_name, clients):
    """Rough time estimate."""
    # SimpleCNN ~5s/round, HybridResNetCNN ~20s/round per client
    per_round = (5 if model_name == "SimpleCNN" else 20) * clients / 5
    total_min = n_experiments * rounds * per_round / 60
    return total_min


def main():
    print_banner()
    args = parse_args()
    config = EXPERIMENT_CONFIGS[args.mode]

    experiments = list(itertools.product(config["methods"], config["alphas"], config["seeds"]))
    n_total = len(experiments)

    est_min = estimate_time(n_total, config["rounds"], args.model, config["clients"])

    print(f"  Mode:           {args.mode}")
    print(f"  Description:    {config['description']}")
    print(f"  Model:          {args.model}")
    print(f"  Methods:        {config['methods']}")
    print(f"  Alphas:         {config['alphas']}")
    print(f"  Seeds:          {config['seeds']}")
    print(f"  Rounds:         {config['rounds']}")
    print(f"  Clients:        {config['clients']}")
    print(f"  Total runs:     {n_total}")
    print(f"  Est. time:      ~{est_min:.0f} min ({est_min/60:.1f} hours)")
    print()

    # Delegate to the existing experiment runner
    from experiments.config import ExperimentConfig
    from experiments.run_main_experiment import run_all_experiments

    exp_config = ExperimentConfig(
        methods=config["methods"],
        alphas=config["alphas"],
        seeds=config["seeds"],
        num_rounds=config["rounds"],
        num_clients=config["clients"],
        local_epochs=config["local_epochs"],
        model_name=args.model,
        data_path="data/pneumoniamnist.npz",
        results_dir="results",
    )

    start = time.time()
    results = run_all_experiments(exp_config)
    elapsed = time.time() - start

    print()
    print("═" * 60)
    print("  ALL EXPERIMENTS COMPLETE!")
    print("═" * 60)
    print()
    print(f"  Completed:    {len(results)} experiments")
    print(f"  Total time:   {elapsed/60:.1f} min ({elapsed/3600:.2f} hours)")
    print(f"  Results:      results/summary_table.csv")
    print(f"  Figures:      results/figures/")
    print(f"  LaTeX table:  results/tables/latex_table.tex")
    print()
    print("  Result Summary:")
    print("  " + "─" * 56)
    print(results.to_string(index=False))
    print()
    print("  Next steps:")
    print("    1. View dashboard:      streamlit run dashboard/app.py")
    print("    2. Statistical tests:   python -m analysis.statistical_tests")
    print("    3. Adaptation study:    python -m experiments.run_adaptation_study")
    print()


if __name__ == "__main__":
    main()
