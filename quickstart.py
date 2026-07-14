"""
Quick Start Script — Verify setup and run a minimal experiment.

Usage:
    python quickstart.py
"""

import sys
import os
import time
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent))


def check_environment():
    """Verify all dependencies and data are available."""
    print("\n" + "=" * 60)
    print("  ENVIRONMENT CHECK")
    print("=" * 60 + "\n")

    ok = True

    # Python
    print(f"  ✓ Python: {sys.version.split()[0]}")

    # PyTorch
    try:
        import torch
        device = "CUDA" if torch.cuda.is_available() else (
            "MPS" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "CPU"
        )
        print(f"  ✓ PyTorch: {torch.__version__} ({device})")
    except ImportError:
        print("  ✗ PyTorch not installed")
        ok = False

    # Other deps
    for pkg in ["numpy", "pandas", "sklearn", "matplotlib", "seaborn", "streamlit", "tqdm", "yaml"]:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "✓")
            print(f"  ✓ {pkg}: {ver}")
        except ImportError:
            print(f"  ✗ {pkg} not installed")
            ok = False

    # Dataset
    data_path = Path("data/pneumoniamnist.npz")
    if data_path.exists():
        import numpy as np
        d = np.load(str(data_path))
        total = sum(d[k].shape[0] for k in d if "images" in k)
        print(f"  ✓ Dataset: {data_path} ({total:,} total samples)")
    else:
        print(f"  ✗ Dataset NOT found at {data_path}")
        print("    → Place pneumoniamnist.npz in data/ folder")
        ok = False

    print()
    return ok


def run_quick_experiment():
    """Run a minimal experiment to verify the full pipeline."""
    import torch
    import numpy as np
    from data.loader import PneumoniaMNISTLoader
    from data.partitioner import partition_non_iid_dirichlet, plot_client_distribution
    from data.transforms import get_train_transforms, get_eval_transforms
    from models.utils import get_model, count_parameters
    from federated.client import FederatedClient
    from evaluation.metrics import evaluate_model
    from evaluation.fairness import compute_fairness_metrics, format_fairness_report
    from evaluation.communication import CommunicationTracker
    from utils.seed import seed_everything
    from utils.device import get_device

    print("=" * 60)
    print("  QUICK VERIFICATION EXPERIMENT")
    print("=" * 60)
    print()
    print("  Config: SimpleCNN | FedAvg | α=0.5 | 5 clients | 3 rounds")
    print()

    # Setup
    seed_everything(42)
    device = get_device()
    print(f"  Device: {device}")

    # Load data
    loader = PneumoniaMNISTLoader("data/pneumoniamnist.npz")
    _, train_labels = loader.get_train_data()
    print(f"  Dataset: {loader.summary()['train_size']:,} train samples")

    # Partition
    partition = partition_non_iid_dirichlet(train_labels, num_clients=5, alpha=0.5, seed=42)
    print(f"  Partitioned into {len(partition)} clients")

    for cid, idx in partition.items():
        n = int(np.sum(train_labels[idx] == 0))
        p = int(np.sum(train_labels[idx] == 1))
        print(f"    Client {cid}: {len(idx):>6,} samples  (Normal: {n:>5,}, Pneumonia: {p:>5,})")

    # Save partition visualization
    os.makedirs("results/figures", exist_ok=True)
    plot_client_distribution(
        partition, train_labels,
        save_path="results/figures/quickstart_partition.png",
        alpha=0.5,
    )
    print("  ✓ Partition plot → results/figures/quickstart_partition.png")

    # Model
    model = get_model("SimpleCNN")
    model.to(device)
    params = count_parameters(model)
    print(f"\n  Model: SimpleCNN — {params['trainable']:,} trainable params")

    # DataLoaders
    train_transform = get_train_transforms()
    eval_transform = get_eval_transforms()
    test_loader = loader.get_dataloader("test", batch_size=64, shuffle=False, transform=eval_transform)

    # Communication tracker
    comm_tracker = CommunicationTracker("SimpleCNN")

    # FedAvg training loop
    print()
    print("  " + "─" * 56)
    print(f"  {'Round':>5}  {'Accuracy':>10}  {'F1':>8}  {'AUC-ROC':>9}  {'Time':>7}")
    print("  " + "─" * 56)

    client_accs_last = {}

    for round_num in range(1, 4):
        t0 = time.time()
        global_params = [v.cpu().numpy() for v in model.state_dict().values()]

        client_results = []
        for cid, indices in partition.items():
            ds = loader.get_client_dataset(indices, train_transform)
            client = FederatedClient(
                client_id=cid, dataset=ds, model_name="SimpleCNN",
                method="fedavg", batch_size=64, local_epochs=1,
                learning_rate=0.001, device=device,
            )
            client.set_parameters(global_params)
            result = client.train()
            client_results.append(result)

        # Aggregate
        total_samples = sum(n for _, n, _ in client_results)
        aggregated = None
        for p, n, _ in client_results:
            w = n / total_samples
            aggregated = [a + pi * w for a, pi in zip(aggregated, p)] if aggregated else [pi * w for pi in p]

        state = model.state_dict()
        for key, val in zip(state.keys(), aggregated):
            state[key] = torch.tensor(val)
        model.load_state_dict(state)

        # Track communication
        comm_tracker.log_round(round_num, len(partition), model)

        # Evaluate
        metrics = evaluate_model(model, test_loader, device)
        comm_tracker.update_accuracy(round_num, metrics["accuracy"])
        elapsed = time.time() - t0

        print(f"  {round_num:>5}  {metrics['accuracy']:>10.4f}  {metrics['f1_score']:>8.4f}  "
              f"{metrics['auc_roc']:>9.4f}  {elapsed:>5.1f}s")

    # Final fairness
    print()
    print("  " + "─" * 56)

    # Per-client evaluation
    client_accs = {}
    for cid, indices in partition.items():
        ds = loader.get_client_dataset(indices, eval_transform)
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False)
        all_true, all_pred = [], []
        model.eval()
        with torch.no_grad():
            for imgs, labels in dl:
                imgs = imgs.to(device)
                out = model(imgs)
                preds = torch.argmax(out, dim=1)
                all_true.extend(labels.squeeze().numpy())
                all_pred.extend(preds.cpu().numpy())
        client_accs[cid] = float(np.mean(np.array(all_true) == np.array(all_pred)))

    fairness = compute_fairness_metrics(client_accs)
    print()
    print(format_fairness_report(fairness))

    # Communication summary
    comm_summary = comm_tracker.get_summary()
    print(f"  Communication: {comm_summary['total_communication_mb']:.1f} MB total")
    print()

    # Final
    print("=" * 60)
    print("  ✅ QUICKSTART VERIFICATION COMPLETE!")
    print("=" * 60)
    print()
    print("  Next steps:")
    print("    1. Full experiments:  python run_all_experiments.py --mode demo")
    print("    2. Interactive demo:  python demo.py")
    print("    3. Dashboard:         streamlit run dashboard/app.py")
    print()


if __name__ == "__main__":
    if check_environment():
        run_quick_experiment()
    else:
        print("  ✗ Environment check failed. Please resolve issues above.")
        sys.exit(1)
