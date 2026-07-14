# Federated Meta-Learning for Personalized Pneumonia Detection — Complete Technical Deep Dive

---

## PART 1 — ORIENTATION (Basic)

### 1. What Does This Project Do?

This project implements a **federated meta-learning system** that trains neural networks to classify chest X-rays as either "Normal" or "Pneumonia" — without centralizing patient data. It simulates 10 hospitals (clients), each with a different, non-uniform (non-IID) distribution of training images, using the PneumoniaMNIST dataset (28×28 grayscale images). The system compares three federated learning algorithms — **FedAvg** (baseline), **FedProx** (regularized baseline), and **Per-FedAvg** (MAML-based meta-learning) — to determine which best achieves *personalized* models that adapt quickly to each hospital's unique patient population. It is designed to produce publication-ready results (tables, figures, statistical tests) for an academic research paper, and includes an interactive Streamlit dashboard for visualization and real-time X-ray classification.

---

### 2. Tech Stack

| Component | Technology | Why This Was Likely Chosen |
|---|---|---|
| **Language** | Python 3.8+ | De facto language for ML research; rich ecosystem |
| **Deep Learning** | PyTorch ≥2.0 | Dynamic computation graph needed for MAML inner loops; excellent autograd support |
| **Pretrained Models** | torchvision (ResNet18) | Provides ImageNet-pretrained backbone for transfer learning |
| **FL Framework** | Flower (flwr ≥1.5) | Listed in requirements but **not actually used in code** — simulation runs locally instead |
| **Dashboard** | Streamlit ≥1.28 | Fastest path from Python data to interactive web UI; no frontend skills required |
| **Data Science** | NumPy, Pandas, SciPy | Standard scientific Python stack for array ops, DataFrames, and statistical tests |
| **Metrics** | scikit-learn ≥1.3 | Provides F1, AUC-ROC, confusion matrix, classification report out of the box |
| **Visualization** | Matplotlib, Seaborn, Plotly | Publication-quality static plots (matplotlib/seaborn) + interactive charts (plotly) |
| **Configuration** | PyYAML | Human-readable YAML config files for experiment parameters |
| **Image Processing** | Pillow ≥10.0 | PIL Image conversion needed by torchvision transforms |
| **Progress Bars** | tqdm | User-friendly training progress display |
| **Dataset** | PneumoniaMNIST (.npz) | Pre-processed, lightweight (33MB), standardized medical imaging benchmark |

---

### 3. Folder/File Structure Map

```
project-root/
│
├── config/
│   └── default_config.yaml          # All hyperparameters in one YAML file
│
├── data/
│   ├── __init__.py                  # Re-exports key data loading functions
│   ├── loader.py                    # PneumoniaMNIST dataset class and loader
│   ├── partitioner.py               # Dirichlet non-IID splitting + visualization
│   ├── transforms.py                # Train/eval/inference image transform pipelines
│   └── pneumoniamnist.npz           # The actual dataset (33MB, binary)
│
├── models/
│   ├── __init__.py                  # Re-exports model classes
│   ├── hybrid_resnet_cnn.py         # ResNet18 backbone + custom classifier head (~11M params)
│   ├── simple_cnn.py                # Lightweight 3-layer CNN baseline (~1.2M params)
│   └── utils.py                     # Model factory function + size/parameter counting
│
├── federated/
│   ├── __init__.py                  # Re-exports FL classes
│   ├── client.py                    # Unified client supporting all 3 methods
│   ├── server.py                    # Training loop orchestration + strategy factory
│   └── strategies/
│       ├── __init__.py              # Re-exports strategy classes
│       ├── fedavg.py                # FedAvg: weighted average of model weights
│       ├── fedprox.py               # FedProx: FedAvg + proximal regularization term
│       └── perfedavg.py             # Per-FedAvg: FOMAML meta-learning strategy
│
├── evaluation/
│   ├── __init__.py                  # Re-exports evaluation functions
│   ├── metrics.py                   # Standard ML metrics (accuracy, F1, AUC, etc.)
│   ├── fairness.py                  # Gini coefficient, worst-client, equity metrics
│   ├── communication.py             # Communication cost tracking per round
│   └── adaptation.py                # Few-shot adaptation speed experiment
│
├── experiments/
│   ├── __init__.py                  # Package marker
│   ├── config.py                    # ExperimentConfig dataclass (all parameters)
│   ├── run_main_experiment.py       # Master experiment grid runner + LaTeX tables
│   └── run_adaptation_study.py      # Dedicated adaptation speed study runner
│
├── analysis/
│   ├── __init__.py                  # Package marker
│   └── statistical_tests.py         # Paired t-tests, Cohen's d, publication tables
│
├── visualization/
│   ├── __init__.py                  # Package marker
│   └── plots.py                     # Convergence curves, fairness bars, confusion matrices
│
├── dashboard/
│   ├── __init__.py                  # Package marker
│   ├── app.py                       # 5-tab Streamlit dashboard (438 lines)
│   ├── components/__init__.py       # Placeholder for reusable UI components
│   └── pages/__init__.py            # Placeholder for multi-page routing
│
├── utils/
│   ├── __init__.py                  # Re-exports utility functions
│   ├── seed.py                      # seed_everything() for reproducibility
│   ├── device.py                    # Auto-detects CUDA/MPS/CPU
│   ├── logging_utils.py             # Structured logger with file + console output
│   └── checkpointing.py            # Model save/load with metadata
│
├── results/                         # Auto-generated output directory
│   ├── experiments/                 # Per-experiment training histories + metrics
│   ├── checkpoints/                 # Model checkpoint .pth files
│   ├── figures/                     # Generated PNG plots
│   ├── tables/                      # LaTeX .tex files
│   ├── partitions/                  # Partition JSON files
│   ├── summary_table.csv            # Master results table
│   └── *.log                        # Training logs
│
├── quickstart.py                    # Quick verification that everything works
├── run_all_experiments.py           # Master runner with demo/quick/full modes
├── demo.py                          # 8-step interactive feature demo
├── generate_ppt.py                  # Auto-generates PowerPoint presentations
├── setup.sh / setup.bat             # Environment setup scripts
├── commands.txt                     # Quick reference commands
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

---

### 4. How to Run This Locally

```bash
# 1. Clone or navigate to the project
cd "/path/to/2 nd medical ai"

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify the dataset exists (should be pre-included)
ls data/pneumoniamnist.npz
# If missing: pip install medmnist && python -c "from medmnist import PneumoniaMNIST; PneumoniaMNIST(root='data', download=True)"

# 5. Verify installation
python quickstart.py

# 6. Run interactive demo
python demo.py

# 7. Run experiments (choose a mode)
python run_all_experiments.py --mode demo      # ~10 min, 2 experiments
python run_all_experiments.py --mode quick     # ~1 hour, 6 experiments
python run_all_experiments.py --mode full      # ~6 hours, 36 experiments

# 8. Launch interactive dashboard
streamlit run dashboard/app.py

# 9. Run statistical analysis
python -m analysis.statistical_tests --results results/summary_table.csv
```

**Environment Variables:** None required. All configuration is in `config/default_config.yaml` and CLI arguments.

**Hardware:** Automatically detects CUDA GPU > Apple MPS (Metal) > CPU. Training is feasible on CPU but slow (~5× with GPU).

---

## PART 2 — CORE CONCEPTS (Beginner → Intermediate)

### 5. Glossary of Non-Obvious Terms

| Term | Simple Explanation | Where It Appears |
|---|---|---|
| **Federated Learning (FL)** | Training ML models across multiple clients (hospitals) without sharing raw data. Each client trains locally, then sends model updates (not data) to a central server. | `federated/server.py`, `federated/client.py` |
| **Non-IID** | "Not Identically and Independently Distributed" — each hospital sees a different mix of Normal vs Pneumonia cases (e.g., one hospital mostly sees pneumonia, another mostly healthy patients). This is realistic but makes FL harder. | `data/partitioner.py`, `config/default_config.yaml` |
| **Dirichlet Distribution** | A probability distribution used to sample random proportions that sum to 1. With parameter α: low α → very uneven proportions (non-IID), high α → near-equal proportions (IID). | `data/partitioner.py` L54: `np.random.dirichlet([alpha] * num_clients)` |
| **α (alpha)** | The Dirichlet concentration parameter controlling heterogeneity. α=0.1 = extreme non-IID, α=10 = near-IID. | `config/default_config.yaml` L42 |
| **MAML (Model-Agnostic Meta-Learning)** | A meta-learning algorithm that trains a model to be a good *starting point* for fast adaptation. It learns a "meta-initialization" θ₀ that can be fine-tuned to a new task in just a few gradient steps. | `federated/strategies/perfedavg.py` |
| **FOMAML** | "First-Order MAML" — a computationally cheaper approximation of MAML that drops second-order gradient terms. Used because operations like `max_pool2d` are not doubly-differentiable. | `federated/strategies/perfedavg.py` L9, L145: `create_graph=False` |
| **Inner Loop / Outer Loop** | MAML terminology. *Inner loop*: adapt the model to a specific client's data via K gradient steps on a "support set." *Outer loop*: update the global model using the meta-gradient computed on a "query set." | `federated/strategies/perfedavg.py` L121–152 (inner), L154–177 (outer) |
| **Support Set / Query Set** | The client's data is split 80/20. Support set is used for inner-loop adaptation; query set evaluates how well the adapted model generalizes (the meta-objective). | `federated/strategies/perfedavg.py` L101–113 |
| **Meta-Gradient** | The gradient of the query-set loss w.r.t. the *initial* parameters θ₀ (before inner-loop adaptation). Tells the server how to update the meta-initialization. | `federated/strategies/perfedavg.py` L169–177 |
| **Proximal Term** | In FedProx, an L2 penalty `(μ/2) ‖w − w_global‖²` added to the loss to prevent client models from drifting too far from the global model. | `federated/strategies/fedprox.py` L60–77 |
| **Client Drift** | When non-IID data causes local models to diverge significantly from each other. FedProx's proximal term specifically addresses this. | `federated/strategies/fedprox.py` docstring |
| **Weighted Aggregation** | When averaging model updates, each client's contribution is weighted by the number of training samples it has: `weight_i = n_i / Σ(n_j)`. | `federated/strategies/fedavg.py` L123–132 |
| **Gini Coefficient** | A fairness metric from economics, adapted here to measure accuracy inequality across clients. 0 = perfect equality, 1 = maximum inequality. | `evaluation/fairness.py` L16–39 |
| **functional_call** | PyTorch utility that runs a forward pass on a model using *external* parameter tensors (not the model's own `.parameters()`). Essential for MAML's inner loop where parameters are updated outside the optimizer. | `federated/strategies/perfedavg.py` L22: `from torch.nn.utils.stateless import functional_call` |
| **Transfer Learning** | Using a model pretrained on ImageNet (natural images) and adapting it for medical X-rays. The HybridResNetCNN freezes early ResNet layers (generic features) and trains only later layers. | `models/hybrid_resnet_cnn.py` L43–46 |
| **Gradient Clipping** | Capping gradient magnitudes to prevent exploding gradients during training: `clip_grad_norm_(params, max_norm=1.0)`. | `federated/client.py` L134 |
| **Class Weights** | Giving higher loss weight to the minority class (Pneumonia gets weight 2.0 vs Normal's 1.0) to counter class imbalance. | `config/default_config.yaml` L30 |

---

### 6. Data Flow: Tracing a Single Training Round

Let's trace what happens during **one federated training round** of Per-FedAvg:

```
Entry Point: run_all_experiments.py main() (L90)
  └─→ experiments/run_main_experiment.py: run_all_experiments(config) (L52)
       └─→ federated/server.py: run_federated_training(...) (L82)
```

**Step-by-step inside `run_federated_training()`** ([server.py](file:///Users/arnabmondal/Desktop/2%20nd%20medical%20ai/federated/server.py)):

1. **Load Data** (L68–69 in `run_main_experiment.py`): `PneumoniaMNISTLoader` loads `data/pneumoniamnist.npz` → extracts `train_images`, `train_labels`, etc.

2. **Partition Data** (L96–98): `partition_non_iid_dirichlet()` in `data/partitioner.py` draws Dirichlet proportions, splits training indices among 10 clients.

3. **Create Clients** (L134–153 in `server.py`): For each client, `FederatedClient.__init__()` in `client.py` creates a `DataLoader` from its partition and initializes a local model.

4. **Create Strategy** (L127): `create_strategy("perfedavg", ...)` in `server.py` → instantiates `PerFedAvgStrategy` with the global model.

5. **Training Loop** — for each round (L170–221):
   - **5a. Get global params** (L174): `strategy.get_global_parameters()` → serializes `global_model.state_dict()` values to numpy arrays.
   - **5b. Distribute to clients** (L179): Each client calls `set_parameters(global_params)` → loads numpy arrays into its local model via `torch.tensor()`.
   - **5c. Client trains** (L180): `client.train()` dispatches to `_train_perfedavg()`:
     - Splits local data into support (80%) and query (20%) sets via `random_split()`.
     - **Inner loop** (5 steps): For each step, runs a forward pass using `functional_call()` with `fast_params`, computes loss on support batch, computes gradients via `torch.autograd.grad()` with `create_graph=False` (FOMAML), then updates `fast_params` via manual SGD.
     - **Meta-objective**: Evaluates the adapted model on the query set.
     - **Meta-gradient**: Calls `torch.autograd.grad()` on the query loss w.r.t. `fast_params` → these gradients are the meta-gradients.
     - Returns `(meta_gradients_as_numpy, dataset_size, metrics_dict)`.
   - **5d. Aggregate** (L184): `strategy.aggregate(client_results)` computes weighted average of meta-gradients, then updates global model: `θ ← θ − β × Σ(wᵢ × ∇_meta_i)`.
   - **5e. Evaluate** (L190): `strategy.evaluate(test_loader)` runs the global model on the test set → returns accuracy, loss.
   - **5f. Log & Checkpoint** (L198–221): Stores accuracy/loss in `history`, saves periodic checkpoints via `save_checkpoint()`.

6. **Post-Training** (L131–176 in `run_main_experiment.py`): Computes per-client fairness metrics, saves results to CSV/JSON, generates LaTeX tables.

---

### 7. Data Models / Schemas

#### 7a. Dataset Schema — PneumoniaMNIST (`.npz` file)
| Key | Shape | Type | Description |
|---|---|---|---|
| `train_images` | `(4708, 28, 28)` | `uint8` | Training X-ray images (grayscale) |
| `train_labels` | `(4708, 1)` | `int64` | 0=Normal, 1=Pneumonia |
| `val_images` | `(524, 28, 28)` | `uint8` | Validation images |
| `val_labels` | `(524, 1)` | `int64` | Validation labels |
| `test_images` | `(624, 28, 28)` | `uint8` | Test images |
| `test_labels` | `(624, 1)` | `int64` | Test labels |

#### 7b. ExperimentConfig Dataclass ([experiments/config.py](file:///Users/arnabmondal/Desktop/2%20nd%20medical%20ai/experiments/config.py))
```python
@dataclass
class ExperimentConfig:
    methods: List[str]          # ["fedavg", "fedprox", "perfedavg"]
    alphas: List[float]         # [0.1, 0.5, 1.0, 10.0]
    seeds: List[int]            # [42, 123, 456, 789, 999]
    num_rounds: int             # 100
    num_clients: int            # 10
    model_name: str             # "HybridResNetCNN" or "SimpleCNN"
    batch_size: int             # 32
    local_epochs: int           # 5
    learning_rate: float        # 0.001
    meta_lr: float              # 0.001 (server-side, Per-FedAvg)
    inner_lr: float             # 0.01  (client-side inner loop)
    inner_steps: int            # 5     (MAML K)
    fedprox_mu: float           # 0.01  (proximal coefficient)
    support_fraction: float     # 0.8
    class_weights: List[float]  # [1.0, 2.0]
    data_path: str              # "data/pneumoniamnist.npz"
    results_dir: str            # "results"
```

#### 7c. Partition Schema (JSON files in `results/partitions/`)
```json
{
  "alpha": 0.5,
  "seed": 42,
  "num_clients": 10,
  "total_samples": 4708,
  "client_distributions": {
    "client_0": {"Normal": 234, "Pneumonia": 45},
    "client_1": {"Normal": 100, "Pneumonia": 380},
    ...
  },
  "client_indices": {
    "0": [1502, 3201, 44, ...],
    "1": [200, 4001, 923, ...],
    ...
  }
}
```

#### 7d. Training History (CSV per experiment)
| Column | Type | Description |
|---|---|---|
| `round` | int | Communication round number |
| `accuracy` | float | Global test accuracy |
| `loss` | float | Global test loss |

#### 7e. Summary Table (`results/summary_table.csv`)
| Column | Description |
|---|---|
| `method` | fedavg, fedprox, or perfedavg |
| `alpha` | Dirichlet α value |
| `seed` | Random seed |
| `model` | Model architecture name |
| `final_accuracy` | Test accuracy at last round |
| `final_loss` | Test loss at last round |
| `mean_accuracy` | Mean accuracy across clients |
| `worst_client_acc` | Lowest per-client accuracy |
| `gini_coefficient` | Accuracy inequality measure |
| `total_comm_mb` | Total communication cost in MB |
| `rounds_to_90pct` | First round reaching 90% accuracy |

#### 7f. Checkpoint Schema (`.pth` files)
```python
{
    "model_state_dict": OrderedDict(...),  # Model weights
    "round_num": int,                       # Round at save time
    "metrics": {"accuracy": float, "loss": float},
}
```

---

## PART 3 — ARCHITECTURE (Intermediate → Advanced)

### 8. Architecture Diagram Description

```
┌──────────────────────────────────────────────────────────────────┐
│                      EXPERIMENT RUNNER                           │
│  run_all_experiments.py / experiments/run_main_experiment.py     │
│  Controls: methods × alphas × seeds grid                         │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                     FEDERATED SERVER                             │
│                    federated/server.py                            │
│  run_federated_training() orchestrates the FL simulation         │
│                                                                  │
│  ┌─────────────────────────────────┐                             │
│  │      STRATEGY (pluggable)       │                             │
│  │  ┌─────────┐ ┌────────┐ ┌─────────────┐                     │
│  │  │ FedAvg  │ │FedProx │ │PerFedAvg    │                     │
│  │  │(fedavg  │ │(fedprox│ │(perfedavg   │                     │
│  │  │  .py)   │ │  .py)  │ │   .py)      │                     │
│  │  └─────────┘ └────────┘ └─────────────┘                     │
│  └─────────────────────────────────┘                             │
│                                                                  │
│  For each round:                                                 │
│    1. Get global params from strategy                            │
│    2. Distribute to all clients                                  │
│    3. Collect client results (weights or gradients)              │
│    4. strategy.aggregate() → update global model                 │
│    5. strategy.evaluate() → test accuracy                        │
└──────────────────┬───────────────────────────────────────────────┘
                   │ distributes params / collects results
     ┌─────────────┼─────────────┬──────────── ... ──┐
     ▼             ▼             ▼                    ▼
┌─────────┐  ┌─────────┐  ┌─────────┐          ┌─────────┐
│Client 0 │  │Client 1 │  │Client 2 │   ...    │Client 9 │
│(Hospital│  │(Hospital│  │(Hospital│          │(Hospital│
│   0)    │  │   1)    │  │   2)    │          │   9)    │
└────┬────┘  └────┬────┘  └────┬────┘          └────┬────┘
     │             │             │                    │
     ▼             ▼             ▼                    ▼
  Local          Local         Local               Local
  Dataset        Dataset       Dataset             Dataset
  (non-IID       (non-IID     (non-IID             (non-IID
   partition)     partition)   partition)            partition)

                         ┌────────────────────────────┐
Data Pipeline:           │     data/loader.py          │
  .npz file ──────────►  │  PneumoniaMNISTLoader      │
                         │      │                      │
                         │      ▼                      │
                         │  data/partitioner.py        │
                         │  Dirichlet(α) split ──────► │ Per-client datasets
                         │      │                      │
                         │      ▼                      │
                         │  data/transforms.py         │
                         │  ToTensor → Normalize       │
                         └────────────────────────────┘

                         ┌────────────────────────────┐
Model Architectures:     │     models/utils.py         │
  get_model(name) ──►    │  ┌──────────────┐          │
                         │  │HybridResNet  │ ←── ResNet18 pretrained
                         │  │    CNN       │     + custom head
                         │  └──────────────┘          │
                         │  ┌──────────────┐          │
                         │  │  SimpleCNN   │ ←── 3-layer CNN from scratch
                         │  └──────────────┘          │
                         └────────────────────────────┘

                         ┌────────────────────────────┐
Post-Training:           │  evaluation/ + analysis/    │
  Results ──────────►    │  metrics, fairness, comm    │
                         │  adaptation speed           │
                         │  statistical_tests          │
                         │  ──────────────────────►    │
                         │  visualization/plots.py     │
                         │  ──────────────────────►    │
                         │  dashboard/app.py           │
                         └────────────────────────────┘
```

---

### 9. Design Patterns Actually Used

| Pattern | Where | Why It Matters |
|---|---|---|
| **Strategy Pattern** | `federated/strategies/` — `FedAvgStrategy`, `FedProxStrategy`, `PerFedAvgStrategy` all share the same interface (`get_global_parameters()`, `aggregate()`, `evaluate()`, `client_train()`). `server.py:create_strategy()` (L34–79) is the factory that selects the strategy by name. | Enables clean comparison of 3 FL methods with zero changes to the training loop in `server.py`. |
| **Factory Pattern** | `models/utils.py:get_model()` (L10–27) creates models by string name. `server.py:create_strategy()` (L34–79) creates strategies by method name. | Decouples object creation from usage; supports CLI-driven architecture selection. |
| **Template Method** | `FederatedClient.train()` (client.py L94–107) dispatches to `_train_fedavg()`, `_train_fedprox()`, or `_train_perfedavg()` based on `self.method`. The overall client lifecycle (set_params → train → return results) is fixed, but the training algorithm varies. | Allows one `FederatedClient` class to support all 3 methods without subclassing. |
| **Façade** | `PneumoniaMNISTLoader` (data/loader.py) hides `.npz` parsing behind a clean API. `CommunicationTracker` (evaluation/communication.py) hides round-by-round bookkeeping. | Simplifies client code by providing a single entry point for complex subsystems. |
| **Observer/Logger** | `CommunicationTracker.log_round()` accumulates metrics passively during training. The training loop calls it each round, and it builds up a complete communication log. | Separates metrics collection from training logic. |
| **Data Transfer Object (DTO)** | `ExperimentConfig` dataclass (experiments/config.py) bundles all experiment parameters into a single typed object with `to_training_config()` conversion. | Prevents parameter explosion in function signatures; enables YAML serialization. |
| **Stateless Functional Forward Pass** | Per-FedAvg uses `functional_call(model, params, (input,))` from `torch.nn.utils.stateless` to run forward passes with externally-managed parameter tensors. | Essential for MAML — the inner loop must update parameters without modifying the model's `.parameters()` in-place, preserving the computational graph for meta-gradient computation. |

---

### 10. Control Flow for the Most Complex Modules

#### 10a. Per-FedAvg Client Training: `_train_perfedavg()` ([client.py](file:///Users/arnabmondal/Desktop/2%20nd%20medical%20ai/federated/client.py) L192–282)

```
_train_perfedavg()
│
├── Get criterion (CrossEntropyLoss, optionally weighted)
│
├── Split dataset 80/20 → support_set, query_set
│   └── Guard: if query_size < 1, force query_size=1
│
├── Create theta_0: clone+detach all params, set requires_grad=True
│   (These are the "initial parameters" we want meta-gradients w.r.t.)
│
├── INNER LOOP (K=5 iterations):
│   ├── Get next batch from support_loader (wrap-around if exhausted)
│   ├── Forward pass: functional_call(model, fast_params, (data,))
│   │   └── Uses EXTERNAL params, not model's own .parameters()
│   ├── Compute loss on support batch
│   ├── Compute gradients: autograd.grad(loss, fast_params.values(),
│   │                                     create_graph=False)  ← FOMAML!
│   │   └── create_graph=False drops second-order terms
│   └── Manual SGD update: fast_params = {name: (p - lr*g).requires_grad_(True)}
│       └── .detach() before subtraction ensures first-order only
│
├── META-OBJECTIVE (query set):
│   ├── For each batch in query_loader:
│   │   ├── functional_call(model, fast_params, (data_q,))
│   │   └── Accumulate meta_loss
│   └── Average: meta_loss_avg = total / num_batches
│
├── META-GRADIENT COMPUTATION:
│   ├── autograd.grad(meta_loss_avg, fast_params.values())
│   │   └── Gradients of query loss w.r.t. ADAPTED params
│   │       (In FOMAML, this IS the meta-gradient approximation)
│   └── Map gradients back to model's named_parameters order
│
└── BUILD RESULT:
    ├── For each key in state_dict:
    │   ├── If it's a parameter: return meta-gradient as numpy
    │   └── If it's a buffer (e.g., BatchNorm stats): return zeros
    └── Return (gradients, dataset_size, metrics_dict)
```

#### 10b. Server Aggregation for Per-FedAvg: `aggregate()` ([perfedavg.py](file:///Users/arnabmondal/Desktop/2%20nd%20medical%20ai/federated/strategies/perfedavg.py) L197–223)

```
aggregate(client_results)
│
├── Compute total_samples = Σ(n_i) across all clients
│
├── WEIGHTED AVERAGE of meta-gradients:
│   ├── For each client (grads, num_samples, _):
│   │   ├── weight = num_samples / total_samples
│   │   └── avg_grads[j] += grads[j] * weight
│   └── Result: avg_grads = weighted mean of all meta-gradients
│
└── UPDATE global model:
    ├── θ_global ← θ_global − β × avg_grads
    │   (β = meta_lr = 0.001)
    └── Load updated state_dict into self.global_model
```

**Key difference from FedAvg/FedProx:** FedAvg aggregates *model weights* (replacement), while Per-FedAvg aggregates *gradients* (gradient descent on the meta-objective).

#### 10c. Experiment Grid Runner: `run_all_experiments()` ([run_main_experiment.py](file:///Users/arnabmondal/Desktop/2%20nd%20medical%20ai/experiments/run_main_experiment.py) L52–190)

```
run_all_experiments(config)
│
├── Load dataset once: PneumoniaMNISTLoader(config.data_path)
├── Generate alpha comparison plot
│
├── FOR (alpha, seed, method) in product(alphas, seeds, methods):
│   ├── seed_everything(seed) — set all RNG states
│   ├── partition_non_iid_dirichlet(labels, clients, alpha, seed)
│   ├── save_partition() → JSON
│   ├── plot_client_distribution() (first seed only)
│   │
│   ├── run_federated_training(method, model, data, partition, ...)
│   │   └── Returns {final_accuracy, history, communication, global_model, ...}
│   │
│   ├── Post-training per-client fairness evaluation:
│   │   ├── Create per-client DataLoaders from partition
│   │   ├── compute_per_client_metrics(global_model, loaders)
│   │   └── compute_fairness_metrics(client_accuracies)
│   │
│   ├── Save client_metrics.json, fairness_metrics.json
│   └── Append row to all_results
│
├── Build summary DataFrame
├── Save summary_table.csv
├── Generate LaTeX table
└── Return DataFrame
```

---

### 11. Concurrency / Async / Parallelism

**There is essentially none.** The entire system runs **synchronously and single-threaded**:

- **Client training** (L176–181 in `server.py`) loops over clients **sequentially** in a `for` loop. In a real FL system, clients would train in parallel on separate machines.
- **Data loading** uses `num_workers=0` (single-threaded) in all DataLoaders.
- **No multiprocessing** or threading is used anywhere.
- **`pin_memory=True`** is set on DataLoaders for potential GPU transfer speedup, but this is the only concurrency-adjacent optimization.

**What would break if you added parallelism:**
- `np.random.seed()` in `partitioner.py` uses global state — not thread-safe.
- `seed_everything()` sets global states (`torch.manual_seed`, `os.environ`, etc.) — concurrent calls would race.
- The `FederatedClient` objects share no state between them, so parallel client training would be safe if seeding were made thread-local.

---

### 12. Error Handling & Edge Cases

#### What IS Handled:
| Location | Handling |
|---|---|
| `data/loader.py` L64–65 | `FileNotFoundError` if `.npz` is missing |
| `data/loader.py` L111 | `ValueError` for invalid split names |
| `models/utils.py` L27 | `ValueError` for unknown model names |
| `server.py` L79 | `ValueError` for unknown FL method names |
| `partitioner.py` L107–109 | Query set size clamped to minimum 1 |
| `evaluation/metrics.py` L54–57 | `try/except ValueError` on `roc_auc_score` (single-class) |
| `evaluation/fairness.py` L33 | Gini handles empty arrays and zero-sum |
| `evaluation/fairness.py` L112–118 | Zero metrics returned for clients with no samples |
| `run_main_experiment.py` L171–176 | Broad `try/except Exception` catches experiment failures, logs error, continues |
| `checkpointing.py` L62 | `weights_only=False` in `torch.load` (security caveat but functional) |

#### What is NOT Handled (Fragile Spots):
| Issue | Location | Risk |
|---|---|---|
| **No validation on α ≤ 0** | `partitioner.py` L54 | `np.random.dirichlet` will throw with α ≤ 0 |
| **No GPU OOM handling** | All training loops | Large models + many clients can exhaust GPU memory silently |
| **No checkpoint resume** | `run_all_experiments.py` | `--resume` flag exists but is never implemented (L38) |
| **No NaN/Inf detection** | Training loops | Divergent training produces NaN losses silently |
| **No data validation** | `loader.py` | Corrupted `.npz` file would crash with cryptic numpy error |
| **No timeout** | Client training | Infinite loop possible if `support_loader` is empty and `inner_steps > 0` |
| **Global RNG state** | `partitioner.py` L42, `seed.py` | `np.random.seed()` is not thread-safe; concurrent experiments corrupt state |
| **Hardcoded class count** | Multiple files | Binary classification assumed everywhere — no multi-class generalization |
| **No input sanitization** | Dashboard `app.py` L95–97 | User-supplied paths used directly in `os.path.join` |

---

## PART 4 — DECISIONS & TRADE-OFFS (Advanced)

### 13. Major Design Decisions

#### Decision 1: Local Simulation vs. Distributed FL Framework
- **Chosen:** Pure local simulation with sequential client loop (`server.py` L178–181)
- **Alternative:** Use Flower (flwr) framework's built-in gRPC client-server architecture (flwr is in `requirements.txt` but never imported in core code)
- **Trade-off:** Simulation is simpler to debug and run on a single machine, but doesn't test network latency, partial participation, or client failures. Adequate for a research comparison paper.

#### Decision 2: FOMAML vs Full MAML
- **Chosen:** First-Order MAML (`create_graph=False` in `perfedavg.py` L145)
- **Alternative:** Full (second-order) MAML with `create_graph=True`
- **Trade-off:** FOMAML avoids computing Hessian-vector products, which (a) would fail through non-differentiable ops like `max_pool2d`, and (b) requires ~2× memory and compute. Research shows FOMAML performs comparably in practice.

#### Decision 3: ResNet18 with Frozen Early Layers
- **Chosen:** Freeze `conv1`, `bn1`, `layer1`, `layer2` of pretrained ResNet18 (`hybrid_resnet_cnn.py` L43–46)
- **Alternative:** (a) Train all layers from scratch, (b) Fine-tune all layers, (c) Use a smaller backbone
- **Trade-off:** Freezing reduces trainable parameters from ~11M to ~5M, speeds up training, and prevents overfitting on the small dataset (~4700 training images). But it means the early layers still use ImageNet features (natural images), which may not be optimal for X-rays.

#### Decision 4: SimpleCNN as Baseline
- **Chosen:** 3-layer CNN with ~1.2M parameters (`simple_cnn.py`)
- **Alternative:** Smaller (2-layer) or larger (VGG, DenseNet) architectures
- **Trade-off:** SimpleCNN is fast to train (good for "demo" mode) but has lower capacity. Serves as an ablation to show that architecture choice affects results.

#### Decision 5: Adam Optimizer (Not SGD)
- **Chosen:** `torch.optim.Adam` for FedAvg and FedProx client training (`client.py` L120, L150)
- **Alternative:** SGD (as in the original FedAvg paper)
- **Trade-off:** Adam converges faster with fewer rounds (important when communication is costly) but its per-parameter momentum states are local to each client and reset every round, potentially causing inconsistency. The adaptation experiment uses SGD (`adaptation.py` L93), which is appropriate for few-shot fine-tuning.

#### Decision 6: Weighted CrossEntropyLoss for Class Imbalance
- **Chosen:** `class_weights = [1.0, 2.0]` giving Pneumonia 2× the loss weight (`config/default_config.yaml` L30)
- **Alternative:** (a) Oversampling minority class, (b) Focal loss, (c) No weighting
- **Trade-off:** Simple to implement, directly addresses the Normal/Pneumonia imbalance in PneumoniaMNIST. But a fixed 2:1 ratio may not match the actual class ratio in every client's non-IID partition.

#### Decision 7: Gini Coefficient for Fairness
- **Chosen:** Gini coefficient + worst-client accuracy (`evaluation/fairness.py`)
- **Alternative:** (a) Jain's fairness index, (b) Coefficient of variation, (c) Min-max ratio
- **Trade-off:** Gini is intuitive (borrowed from economics), well-understood, and bounded [0,1]. Worst-client accuracy is the most conservative fairness guarantee.

---

### 14. Performance Characteristics

#### Computational Complexity Per Round:

| Method | Time Complexity Per Client | Dominant Operation |
|---|---|---|
| **FedAvg** | O(E × B × forward+backward) | E=5 epochs, B batches, standard backprop |
| **FedProx** | O(E × B × (forward+backward + P)) | Same as FedAvg + proximal term O(P) for P parameters |
| **Per-FedAvg** | O(K × forward+backward + Q × forward+backward) | K=5 inner steps + Q query batches; more expensive per round |

Where `E`=local_epochs, `B`=num_batches, `K`=inner_steps, `Q`=query_batches, `P`=num_parameters.

#### Communication Complexity:
- All methods transmit the **full model** each direction each round: `10 clients × model_size × 2 (up+down)` per round.
- HybridResNetCNN ≈ 44MB/round, SimpleCNN ≈ 5MB/round.
- Over 100 rounds: HybridResNetCNN ≈ 4.4GB total, SimpleCNN ≈ 500MB total.

#### Likely Bottlenecks:
1. **Sequential client training** — clients are processed one-by-one. With 10 clients × 5 epochs × 100 rounds = 5000 local training passes.
2. **`copy.deepcopy(global_model)`** in `create_client_model()` — allocates a full model copy per client per round.
3. **`functional_call` in Per-FedAvg** — stateless forward passes are slower than standard model calls due to parameter dict lookup overhead.
4. **Data loading single-threaded** — `num_workers=0` everywhere.

#### What Would Break First Under Scale:
- **GPU memory**: At 10 clients (sequential) with a single model copy, memory is fine. At 100+ clients, the accumulated gradient state in Per-FedAvg could exhaust memory.
- **Training time**: Full mode (36 experiments × 100 rounds) already takes ~6 hours. Scaling to 1000 rounds or larger models would be prohibitive without parallelism.
- **Dataset size**: PneumoniaMNIST is tiny (33MB, 28×28). Scaling to full-resolution CheXpert (224×224, 224K images) would require architectural changes and dramatically more compute.

---

### 15. Security Considerations

#### What's Protected:
- **Data never leaves the client** — the federated simulation preserves this property by design. Each client only accesses its assigned partition indices.
- **No network communication** — simulation runs locally, so there's no attack surface for network-based threats.

#### What's Exposed:
| Risk | Location | Impact |
|---|---|---|
| **Model weights transmitted in plaintext** | `get_global_parameters()`, `set_parameters()` | In a real deployment, model updates could be intercepted to reconstruct training data (model inversion attacks) |
| **No differential privacy** | All training loops | Meta-gradients can leak information about individual patients' X-rays |
| **`weights_only=False`** in `torch.load` | `checkpointing.py` L62 | Allows arbitrary code execution via malicious `.pth` files (pickle deserialization vulnerability) |
| **User-supplied paths in dashboard** | `dashboard/app.py` L95–97 | Path traversal possible through the `data_path` text input |
| **No authentication on dashboard** | `dashboard/app.py` | Anyone with network access can use the Streamlit dashboard |
| **Hardcoded server address** | `default_config.yaml` L20: `0.0.0.0:8080` | Binds to all interfaces; unused in simulation but concerning if FL were deployed |

#### What a Reviewer Would Flag:
1. **No privacy-preserving mechanisms** (differential privacy, secure aggregation) — critical for real medical data.
2. **No model verification** — clients could send poisoned gradients (Byzantine attacks).
3. **`torch.load` security** — should use `weights_only=True` with explicit allowed classes.

---

### 16. Known Limitations / Tech Debt

#### TODOs and Unfinished Features:
| Issue | Location | Details |
|---|---|---|
| `--resume` flag defined but never implemented | `run_all_experiments.py` L38 | `argparse` accepts `--resume` but no code uses it |
| Flower framework listed but unused | `requirements.txt` L3: `flwr>=1.5.0` | Dependency installed but never imported in production code |
| Empty component/page directories | `dashboard/components/__init__.py`, `dashboard/pages/__init__.py` | Placeholder for future multi-page dashboard refactoring |
| `generate_ppt.py` is standalone | Root level | Not integrated into the experiment pipeline |

#### Hardcoded Values:
| Value | Location | Should Be |
|---|---|---|
| `class_names = ["Normal", "Pneumonia"]` | 6+ files | Centralized in config |
| `max_norm=1.0` gradient clipping | `client.py` L134, L176 | Configurable hyperparameter |
| `num_workers=0` | All DataLoaders | Configurable, should be ≥2 for GPU training |
| `Normalize(mean=[0.5], std=[0.5])` | `transforms.py` | Could compute from actual dataset statistics |
| `batch_size=32` in `server.py` L131 | Hardcoded for test loader | Should use config value |

#### Code Smells:
| Smell | Location | Issue |
|---|---|---|
| Duplicated MAML implementation | `client.py` L192–282 AND `perfedavg.py` L70–195 | Two near-identical implementations of the same FOMAML algorithm |
| Mutable default arguments | `partitioner.py` L260, `adaptation.py` L27 | `alphas: List[float] = [0.1, ...]` — Python anti-pattern |
| Global RNG mutation | `partitioner.py` L42, `seed.py` | `np.random.seed()` pollutes global state; should use `np.random.default_rng()` |
| Dual method name casing | `visualization/plots.py` L29–36 | Color maps have both `"FedAvg"` and `"fedavg"` keys |
| Missing `__all__` | All `__init__.py` files | No explicit public API declaration |

#### Missing Tests:
**There are zero test files in this codebase.** No unit tests, integration tests, or validation scripts exist.

---

## PART 5 — DEFENSE PREP (Expert)

### 17. Hard Interview/Viva Questions with Model Answers

**Q1: Why did you choose FOMAML instead of full MAML, and what is the theoretical cost of this approximation?**

> Full MAML computes the meta-gradient as `∇θ₀ L_query(θ₀ − α∇θ₀ L_support(θ₀))`, which requires second-order derivatives (Hessian-vector products) through the inner loop computation graph. FOMAML drops these second-order terms by using `create_graph=False` in `torch.autograd.grad()` at `perfedavg.py` L145, and `.detach()` on inner-loop parameter updates at `client.py` L240. This means the meta-gradient is computed as if the inner-loop adapted parameters were constants, not functions of θ₀. The theoretical cost is that we lose curvature information — the meta-gradient becomes a biased approximation. However, Nichol et al. (2018) showed FOMAML performs nearly identically to full MAML in practice. Practically, full MAML would also fail here because `max_pool2d` in ResNet18 is not doubly-differentiable (no second derivatives through discrete argmax operations), as noted in the docstring at `perfedavg.py` L9–10.

**Q2: What exactly happens to BatchNorm running statistics during Per-FedAvg training? Is there a bug?**

> This is a subtle issue. The `functional_call()` approach at `client.py` L232 passes only `named_parameters()` (weights and biases), not buffers like `running_mean` and `running_var`. During the inner loop, the model uses its original BatchNorm statistics (from the global model), not updated ones from the support set. After the inner loop, the code at `client.py` L268–272 returns zeros for buffers (`np.zeros(tensor.shape)`) in the meta-gradient output. This means BatchNorm running statistics are effectively **not updated** by Per-FedAvg — they're carried over from FedAvg-style aggregation. This could degrade accuracy but isn't technically a bug — it's a known limitation of using `functional_call` with BatchNorm layers.

**Q3: Your FedProx proximal term computes `||w - w_global||²` over all parameters. Should it include non-trainable (frozen) parameters?**

> In `client.py` L170, the proximal term iterates over `self.model.parameters()` — this includes ALL parameters, even the frozen ResNet layers in HybridResNetCNN. Since frozen parameters have `requires_grad=False`, their contribution to the proximal loss is always exactly zero (they never change from `w_global`), so the computation is correct but wasteful. It would be more efficient to iterate only over `p for p in model.parameters() if p.requires_grad`. In `fedprox.py` L73–76, the standalone strategy version also iterates all parameters via `zip(local_model.parameters(), global_model.parameters())` — same issue.

**Q4: Your communication cost model assumes `clients × model_size × 2`. Is this accurate for Per-FedAvg?**

> No, and this is worth acknowledging. FedAvg and FedProx send **updated model weights** (full state_dict), so the "×2" (download global model + upload updated model) is correct. But Per-FedAvg sends **meta-gradients** (same shape as the model), not updated weights. The upload size is the same (gradients have the same dimensionality as weights), so the formula `clients × model_size × 2` happens to be correct in terms of bytes, but the semantics differ. If gradient compression or sparsification were applied, the asymmetry would matter. This is tracked in `evaluation/communication.py` L57.

**Q5: How does the Dirichlet partitioner handle the case where α is very small (e.g., 0.01)?**

> With α=0.01, `np.random.dirichlet([0.01] * 10)` produces extremely sparse vectors — most clients get near-zero proportion for each class. After splitting at L57–58 in `partitioner.py`, many clients may receive 0 samples for one or both classes. The `_ensure_min_samples()` function at L73–87 redistributes samples from the largest client to starving ones, but it transfers only one sample at a time (O(n²) worst case). If 10 clients each need 10 minimum samples but the data has heavy class skew, some clients may end up with all samples of one class. There's no validation that α > 0 — if α ≤ 0, `np.random.dirichlet` would throw a ValueError.

**Q6: You're using `torch.nn.utils.stateless.functional_call`. What happens if the model has layers with side effects (like Dropout)?**

> `functional_call()` at `perfedavg.py` L137 and `client.py` L232 calls the model's `forward()` method with external parameters. Dropout operates based on `model.training` mode, not on the parameters passed. Since the model is not explicitly set to `train()` or `eval()` in the Per-FedAvg inner loop (the `self.model` retains whatever mode it was in), Dropout may or may not be active. In `client.py`, no explicit `self.model.train()` is called before `_train_perfedavg()`, unlike `_train_fedavg()` (L118). This is a potential bug — Dropout should be active during inner-loop training for regularization.

**Q7: Why do FedAvg and FedProx aggregate by weighted average of weights, while Per-FedAvg does gradient descent?**

> FedAvg (L114–138 in `fedavg.py`) replaces the global model with `θ_new = Σ(w_i × θ_i)` — this is equivalent to averaging the local model weights. Per-FedAvg (L197–223 in `perfedavg.py`) instead does `θ_new = θ_old − β × Σ(w_i × g_i)` — gradient descent on the meta-objective. The reason is that FedAvg clients return *updated weights* (the result of local training), while Per-FedAvg clients return *meta-gradients* (the direction to move the meta-initialization). Averaging weights makes sense when you want a consensus model. Gradient descent makes sense when you want to optimize a meta-objective (the ability to quickly adapt).

**Q8: What's the impact of using `random_split()` inside Per-FedAvg's `_train_perfedavg()` every single round?**

> `random_split()` at `client.py` L207 creates a NEW random 80/20 support/query split every training round. This means the same client sees different support/query partitions each round. This introduces **variance** into the meta-gradient estimate — which is actually desirable! It acts as a form of data augmentation for the meta-learning objective. However, it also means results are not perfectly reproducible across rounds even with the same seed, because `random_split` uses PyTorch's RNG (controlled by `torch.manual_seed` in `seed_everything()`). If you wanted deterministic splits, you'd need to pre-compute them.

**Q9: The code freezes conv1, bn1, layer1, and layer2 of ResNet18. But conv1 was replaced with a 1-channel version. Doesn't freezing a randomly-initialized conv1 hurt performance?**

> Excellent catch. At `hybrid_resnet_cnn.py` L34–36, `conv1` is replaced with a new `Conv2d(1, 64, ...)` to accept grayscale input. The original pretrained `conv1` expected 3-channel RGB input. But at L45, the code freezes `conv1` (`if 'conv1' in name: param.requires_grad = False`). This means the **newly created, randomly-initialized** conv1 is frozen and never trained! This is likely a bug — the code probably intended to only freeze the pretrained layers, but `conv1` was replaced *before* the freezing loop. The network must learn everything through layers 3–4 and the classifier head, with a random (and fixed) first convolution layer projecting grayscale to 64 channels.

**Q10: How would you defend the choice of 28×28 images for pneumonia detection? Isn't that too small for medical diagnosis?**

> PneumoniaMNIST is a standardized benchmark derived from the larger PneumoniaMNIST dataset (originally 1024×1024 chest X-rays, downsampled to 28×28). At 28×28 resolution, fine-grained features like infiltrates, consolidation patterns, or air bronchograms are lost. The choice is purely pragmatic: (a) it keeps experiments fast (training completes in minutes, not hours), (b) it's a widely used benchmark allowing comparison with other papers, and (c) the focus of this paper is the *federated meta-learning methodology*, not state-of-the-art pneumonia detection accuracy. For clinical deployment, you would need full-resolution images.

**Q11: Your `run_all_experiments()` iterates as `product(alphas, seeds, methods)`. Does the iteration order matter?**

> Yes, subtly. At `run_main_experiment.py` L85, the product is `(alpha, seed, method)`. Since `seed_everything(seed)` is called at L93 *inside* the loop, each experiment starts with the same seed regardless of what happened before. However, `partition_non_iid_dirichlet()` at L96 uses `np.random.seed(seed)` internally, which means the partition is deterministic per (alpha, seed) pair. The issue is that if an experiment *fails* (caught at L171), the global RNG state is left in an unknown position, potentially affecting subsequent experiments that share the same seed but different alpha/method. The `seed_everything(seed)` at L93 mitigates this by resetting all RNG states at the start of each experiment.

**Q12: You compute `meta_loss_total += criterion(output_q, target_q)` by accumulating tensor operations. Is there a memory risk?**

> At `client.py` L253, `meta_loss_total` accumulates PyTorch tensors with gradient tracking enabled (required for computing meta-gradients). Each query batch's loss is added to a computation graph that grows linearly with the number of query batches. For the PneumoniaMNIST dataset with ~1000 query samples per client at batch_size=32, this means ~31 loss tensors in the graph — manageable. But if scaled to a large dataset with thousands of query batches, this could cause OOM. A safer approach would be to accumulate scalar `.item()` values for logging and compute the meta-gradient on the last batch only, or use gradient accumulation.

**Q13: What happens if all clients have the same number of samples? Does weighted aggregation change?**

> If all clients have `n` samples, `weight_i = n / (10n) = 0.1` for all clients — the weighted average becomes a simple average. In `fedavg.py` L128, `weight = num_samples / total_samples` would be `1/10` for all clients. Weighted aggregation only differs from simple averaging when client dataset sizes are unequal, which happens frequently with Dirichlet partitioning (especially at low α where some clients get many more samples than others).

**Q14: The code uses `Adam` optimizer for FedAvg/FedProx local training. How does Adam's state interact with federated rounds?**

> In `client.py` L120 and L150, a *new* `torch.optim.Adam` optimizer is created every time `_train_fedavg()` or `_train_fedprox()` is called. This means Adam's momentum terms (`m` and `v`) are reset to zero each round. The model effectively gets `local_epochs` steps of "cold-start" Adam each round, which is closer to SGD with adaptive learning rates than to true Adam with accumulated statistics. This is a known limitation of naive federated Adam — techniques like FedAdam (Reddi et al., 2021) maintain server-side momentum to address this.

**Q15: Your statistical tests use `stats.ttest_rel` (paired t-test). When is this appropriate vs. a regular t-test?**

> At `statistical_tests.py` L141–143, the paired t-test is used because each (alpha, seed) combination creates a matched pair — the *same* data partition is used for both Per-FedAvg and the baseline. This pairing reduces variance from the partition randomness. The paired design is correct: we're testing whether Per-FedAvg consistently outperforms FedAvg on the *same* data splits, not on independent samples. An unpaired test would be overly conservative and might miss real differences. At L132–137, the code truncates to `min_len` samples when seed counts differ — this is a reasonable safeguard but technically violates the pairing assumption if the seeds don't match 1:1.

---

### 18. Extension Roadmap: 5 Next Features

#### Extension 1: Differential Privacy (DP)
- **What:** Add per-client gradient clipping and Gaussian noise injection for (ε, δ)-differential privacy.
- **Files to touch:** `federated/client.py` (add DP-SGD), `federated/strategies/perfedavg.py` (clip meta-gradients), `experiments/config.py` (add `epsilon`, `delta`, `clip_bound` parameters), `config/default_config.yaml`.
- **Effort:** Medium. PyTorch's `opacus` library could accelerate this.

#### Extension 2: Partial Client Participation
- **What:** Each round, randomly select a fraction of clients (e.g., 30%) instead of all 10. Tests robustness to client dropout.
- **Files to touch:** `federated/server.py` L136–153 (add client selection logic using `fraction_fit` from config, which already exists at L17 of `default_config.yaml` but is unused), `evaluation/communication.py` (adjust per-round cost formula).
- **Effort:** Low. The config already has `fraction_fit: 1.0`.

#### Extension 3: Full-Resolution X-ray Support
- **What:** Replace PneumoniaMNIST (28×28) with CheXpert or NIH ChestX-ray14 (224×224).
- **Files to touch:** `data/loader.py` (new loader class), `data/transforms.py` (add 224×224 augmentation pipeline), `models/hybrid_resnet_cnn.py` (remove hardcoded 28×28 assumptions), `config/default_config.yaml` (update `image_size`, `channels`).
- **Effort:** High. Would also need to handle multi-label classification (CheXpert has 14 conditions).

#### Extension 4: Gradient Compression
- **What:** Reduce communication cost by sparsifying or quantizing model updates before transmission.
- **Files to touch:** `federated/client.py` (add compression to `get_parameters()` / return values), `federated/strategies/*.py` (decompress before aggregation), `evaluation/communication.py` (measure compressed size).
- **Effort:** Medium. Top-K sparsification or random sparsification are simplest.

#### Extension 5: FedBN (Federated Batch Normalization)
- **What:** Keep BatchNorm statistics local to each client (don't aggregate them) while sharing all other parameters. Addresses domain shift between hospitals.
- **Files to touch:** `federated/strategies/*.py` (exclude BN params from aggregation), `federated/client.py` (maintain local BN state across rounds), `federated/server.py`.
- **Effort:** Low-Medium. Requires distinguishing BN parameters from other parameters during aggregation.

---

### 19. Executive Summary

This project implements and comparatively evaluates three federated learning algorithms — FedAvg, FedProx, and Per-FedAvg (MAML-based meta-learning) — for privacy-preserving pneumonia detection from chest X-rays. Using the PneumoniaMNIST benchmark dataset distributed across 10 simulated hospitals with Dirichlet-controlled non-IID heterogeneity, the system trains two model architectures (a pretrained ResNet18 hybrid and a lightweight 3-layer CNN) over 100 communication rounds.

The codebase is a complete research pipeline: from data partitioning and federated training simulation, through per-client fairness evaluation (Gini coefficient, worst-client accuracy), communication cost tracking, and few-shot adaptation speed analysis, to publication-ready outputs (LaTeX tables with significance markers, 300-DPI convergence plots, paired t-tests with Cohen's d effect sizes). An interactive Streamlit dashboard provides real-time visualization of all results and a live X-ray classification endpoint.

The core technical contribution is the Per-FedAvg implementation using first-order MAML (FOMAML), which trains a meta-initialization that rapidly adapts to each hospital's unique data distribution. Key technical highlights include stateless functional forward passes for MAML inner loops, proximal regularization for client drift mitigation, and comprehensive fairness analysis across heterogeneous clients.

The project is implemented in ~4,500 lines of Python across 30+ files, using PyTorch for deep learning, scikit-learn for metrics, and matplotlib/seaborn for visualization. It includes no external deployment dependencies and runs entirely on a single machine, making it suitable for academic reproduction.

**Limitations:** No unit tests, frozen randomly-initialized conv1 layer in the HybridResNetCNN architecture, duplicated MAML implementation between `client.py` and `perfedavg.py`, sequential (non-parallel) client training, global RNG state mutation, and no privacy-preserving mechanisms.
