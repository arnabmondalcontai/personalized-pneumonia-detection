---
title: Federated Meta-Learning Pneumonia Detection
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.28.0
app_file: dashboard/app.py
pinned: false
---

# Federated Meta-Learning for Personalized Pneumonia Detection

**Privacy-preserving medical AI** using federated meta-learning to train personalized models across decentralized hospitals with heterogeneous (non-IID) data distributions.

> Per-FedAvg vs FedAvg vs FedProx under Non-IID Hospital Data

---

## 🚀 Quick Start (5 minutes)

### 1. Setup Environment
```bash
# Linux / Mac
chmod +x setup.sh && ./setup.sh

# Windows
setup.bat
```

### 2. Verify Installation
```bash
python quickstart.py
```

### 3. Run Interactive Demo
```bash
python demo.py
```

### 4. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 📋 Full Usage Guide

### Running Experiments

| Mode | Command | Experiments | Est. Time |
|------|---------|-------------|-----------|
| **Demo** | `python run_all_experiments.py --mode demo` | 2 runs | ~10 min |
| **Quick** | `python run_all_experiments.py --mode quick` | 6 runs | ~1 hour |
| **Full** | `python run_all_experiments.py --mode full` | 36 runs | ~6 hours |

Use `--model SimpleCNN` (default) for speed, or `--model HybridResNetCNN` for best accuracy.

### Direct Experiment Runner (advanced)
```bash
python -m experiments.run_main_experiment \
    --methods fedavg,fedprox,perfedavg \
    --alphas 0.1,0.5,1.0 \
    --seeds 42,123,456 \
    --rounds 100 \
    --clients 10 \
    --model HybridResNetCNN
```

### Adaptation Speed Study
```bash
python -m experiments.run_adaptation_study \
    --alpha 0.5 --seed 42 \
    --methods fedavg,fedprox,perfedavg
```

### Statistical Analysis
```bash
python -m analysis.statistical_tests --results results/summary_table.csv
```

### Launch Dashboard
```bash
streamlit run dashboard/app.py
```

**Dashboard tabs:**
- 🏠 **Overview** — Dataset stats, method descriptions
- 📊 **Non-IID Distributions** — Visualize data heterogeneity per α
- 📈 **Training Results** — Convergence curves, accuracy comparison
- ⚖️ **Fairness Analysis** — Per-client metrics, Gini, worst-client
- 🔬 **Prediction** — Upload X-ray → instant pneumonia classification

---

## 🔬 Methods

| Method | Key Idea | Server Update |
|--------|----------|---------------|
| **FedAvg** | Weighted averaging | θ ← Σ(wᵢ · θᵢ) |
| **FedProx** | Proximal regularization | θ ← Σ(wᵢ · θᵢ), L += μ/2 ‖w-w₀‖² |
| **Per-FedAvg** | MAML meta-learning | θ₀ ← θ₀ − β · Σ(wᵢ · ∇meta_i) |

---

## 📊 Evaluation Metrics

- **Classification**: Accuracy, Precision, Recall, F1, AUC-ROC, Confusion Matrix
- **Fairness**: Gini coefficient, worst-client accuracy, accuracy std
- **Communication**: Per-round MB, rounds-to-accuracy threshold
- **Adaptation**: Few-shot fine-tuning speed (steps to target accuracy)
- **Statistical**: Paired t-tests, p-values, Cohen's d effect sizes

---

## 📁 Project Structure

```
├── config/                  # Hyperparameter configuration
│   └── default_config.yaml
├── data/                    # Data loading & partitioning
│   ├── loader.py            # PneumoniaMNIST loader
│   ├── partitioner.py       # Dirichlet non-IID splits
│   └── transforms.py        # Augmentation pipelines
├── models/                  # Neural network architectures
│   ├── hybrid_resnet_cnn.py # ResNet18 backbone (primary)
│   ├── simple_cnn.py        # Lightweight CNN baseline
│   └── utils.py             # Model factory
├── federated/               # FL strategies & orchestration
│   ├── strategies/
│   │   ├── fedavg.py        # Federated Averaging
│   │   ├── fedprox.py       # Federated Proximal
│   │   └── perfedavg.py     # Per-FedAvg (MAML)
│   ├── client.py            # Unified federated client
│   └── server.py            # Training loop orchestration
├── evaluation/              # Metrics & analysis
│   ├── metrics.py           # Standard ML metrics
│   ├── fairness.py          # Gini, worst-client, equity
│   ├── communication.py     # Communication tracker
│   └── adaptation.py        # Few-shot adaptation study
├── experiments/             # Experiment scripts
│   ├── config.py            # ExperimentConfig dataclass
│   ├── run_main_experiment.py
│   └── run_adaptation_study.py
├── analysis/                # Statistical validation
│   └── statistical_tests.py # t-tests, Cohen's d, LaTeX
├── visualization/           # Publication-quality plots
│   └── plots.py
├── dashboard/               # Interactive Streamlit UI
│   └── app.py               # Main dashboard (5 tabs)
├── utils/                   # Shared utilities
│   ├── seed.py, device.py, logging_utils.py, checkpointing.py
├── setup.sh / setup.bat     # Environment setup scripts
├── quickstart.py            # Quick verification script
├── run_all_experiments.py   # Master experiment runner
├── demo.py                  # Interactive feature demo
└── results/                 # Generated outputs (auto-created)
```

---

## 📄 Citation

```bibtex
@article{fedmeta-pneumonia,
  title={Personalized Federated Learning for Pneumonia Detection
         via Meta-Learning under Non-IID Hospital Data},
  year={2026}
}
```
