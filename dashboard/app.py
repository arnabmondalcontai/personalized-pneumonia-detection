"""Interactive Streamlit Dashboard for Federated Meta-Learning Results.

Provides 5 tabs:
  1. Overview — Dataset summary + method descriptions
  2. Non-IID Distributions — Visualize data heterogeneity per alpha
  3. Training Results — Convergence curves + accuracy comparison
  4. Fairness Analysis — Per-client metrics, Gini, worst-client
  5. Prediction — Upload X-ray for real-time pneumonia prediction

Run:
    streamlit run dashboard/app.py
"""

import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from PIL import Image

# Add project root to path
PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from data.loader import PneumoniaMNISTLoader
from data.transforms import get_inference_transforms, get_eval_transforms
from models.utils import get_model
from utils.device import get_device
from utils.checkpointing import load_checkpoint
from evaluation.metrics import compute_metrics


# ──────────────── Page Config ────────────────
st.set_page_config(
    page_title="Federated Meta-Learning Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4CAF50, #2196F3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle {
        color: #888;
        font-size: 1.0rem;
        margin-top: -10px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #333;
    }
    .method-tag {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────── Sidebar ────────────────
st.sidebar.markdown('<p class="main-title">🏥 FedMeta</p>', unsafe_allow_html=True)
st.sidebar.markdown('<p class="subtitle">Personalized Pneumonia Detection</p>', unsafe_allow_html=True)
st.sidebar.markdown("---")

tab_selection = st.sidebar.radio(
    "📑 Navigation",
    ["🏠 Overview", "📊 Non-IID Distributions", "📈 Training Results",
     "⚖️ Fairness Analysis", "🔬 Prediction"],
    index=0,
)

# Settings
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Settings")
data_path = st.sidebar.text_input("Dataset Path", "data/pneumoniamnist.npz")
results_dir = st.sidebar.text_input("Results Directory", "results")
model_name = st.sidebar.selectbox("Model", ["HybridResNetCNN", "SimpleCNN"])


# ──────────────── Helper Functions ────────────────

@st.cache_data
def load_data_summary(path):
    try:
        loader = PneumoniaMNISTLoader(os.path.join(PROJECT_ROOT, path))
        return loader.summary()
    except Exception as e:
        return {"error": str(e)}

@st.cache_data
def load_summary_table(rdir):
    csv_path = os.path.join(PROJECT_ROOT, rdir, "summary_table.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

def load_training_history(rdir, method, alpha, seed):
    csv_path = os.path.join(
        PROJECT_ROOT, rdir, "experiments",
        f"{method}_alpha{alpha}_seed{seed}",
        "training_history.csv"
    )
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


# ──────────────── Tab 1: Overview ────────────────
if tab_selection == "🏠 Overview":
    st.markdown('<h1 class="main-title">Federated Meta-Learning for Personalized Pneumonia Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Per-FedAvg vs FedAvg vs FedProx under Non-IID Hospital Data</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Dataset summary
    summary = load_data_summary(data_path)
    
    if "error" not in summary:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📚 Training Samples", f"{summary['train_size']:,}")
        col2.metric("🔍 Validation Samples", f"{summary['val_size']:,}")
        col3.metric("🧪 Test Samples", f"{summary['test_size']:,}")
        col4.metric("🏷️ Classes", summary['num_classes'])
        
        st.markdown("### Class Distribution (Training Set)")
        dist = summary.get("class_distribution_train", {})
        if dist:
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = ['#4CAF50', '#FF6F61']
            bars = ax.bar(dist.keys(), dist.values(), color=colors, edgecolor='white')
            ax.set_ylabel("Count")
            for bar, val in zip(bars, dist.values()):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                       str(val), ha='center', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
    else:
        st.error(f"Failed to load dataset: {summary['error']}")
    
    # Method descriptions
    st.markdown("---")
    st.markdown("### 🔬 Methods Compared")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 🔵 FedAvg")
        st.markdown("""
        **Standard Federated Averaging**
        - Clients train locally with SGD/Adam
        - Server: weighted average of model weights
        - *Baseline method*
        """)
    
    with col2:
        st.markdown("#### 🟠 FedProx")
        st.markdown("""
        **Federated Proximal**
        - Adds proximal term: `μ/2 ||w - w_global||²`
        - Prevents client drift in non-IID settings
        - *Regularization baseline*
        """)
    
    with col3:
        st.markdown("#### 🟢 Per-FedAvg")
        st.markdown("""
        **Personalized FedAvg (Meta-Learning)**
        - MAML-based inner loop adaptation
        - Global model = meta-initialization θ₀
        - Server updates with meta-gradients
        - *Our proposed approach*
        """)


# ──────────────── Tab 2: Non-IID Distributions ────────────────
elif tab_selection == "📊 Non-IID Distributions":
    st.markdown("## 📊 Non-IID Data Distribution Analysis")
    st.markdown("Visualizing how Dirichlet α controls data heterogeneity across simulated hospitals.")
    st.markdown("---")
    
    # Check for pre-generated figures
    alpha_comp_path = os.path.join(PROJECT_ROOT, results_dir, "figures", "alpha_comparison.png")
    if os.path.exists(alpha_comp_path):
        st.image(alpha_comp_path, caption="Effect of Dirichlet α on Data Heterogeneity", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### Per-Alpha Distribution Details")
    
    alpha_val = st.selectbox("Select α value:", [0.1, 0.5, 1.0, 10.0])
    dist_path = os.path.join(PROJECT_ROOT, results_dir, "figures", f"distribution_alpha{alpha_val}.png")
    
    if os.path.exists(dist_path):
        st.image(dist_path, use_container_width=True)
    else:
        st.info("Run experiments to generate distribution plots.")
    
    # Show partition JSON stats
    partition_dir = os.path.join(PROJECT_ROOT, results_dir, "partitions")
    if os.path.exists(partition_dir):
        partition_files = [f for f in os.listdir(partition_dir) if f.endswith('.json')]
        if partition_files:
            sel_file = st.selectbox("Partition file:", partition_files)
            with open(os.path.join(partition_dir, sel_file), 'r') as f:
                part_data = json.load(f)
            
            st.json({k: v for k, v in part_data.items() if k != "client_indices"})


# ──────────────── Tab 3: Training Results ────────────────
elif tab_selection == "📈 Training Results":
    st.markdown("## 📈 Training Results & Convergence")
    st.markdown("---")
    
    summary_df = load_summary_table(results_dir)
    
    if summary_df is not None and not summary_df.empty:
        # Summary metrics
        st.markdown("### Overall Summary")
        
        pivot = summary_df.groupby("method")["final_accuracy"].agg(["mean", "std", "count"]).reset_index()
        pivot.columns = ["Method", "Mean Accuracy", "Std", "N Experiments"]
        pivot["Method"] = pivot["Method"].map({"fedavg": "FedAvg", "fedprox": "FedProx", "perfedavg": "Per-FedAvg"}).fillna(pivot["Method"])
        st.dataframe(pivot.style.format({"Mean Accuracy": "{:.4f}", "Std": "{:.4f}"}), use_container_width=True)
        
        # Convergence plot
        st.markdown("### Convergence Curves")
        conv_path = os.path.join(PROJECT_ROOT, results_dir, "figures", "convergence_curves.png")
        if os.path.exists(conv_path):
            st.image(conv_path, use_container_width=True)
        else:
            # Interactive convergence plot
            alpha = st.selectbox("Alpha:", sorted(summary_df["alpha"].unique()), index=0)
            seed_val = st.selectbox("Seed:", sorted(summary_df["seed"].unique()), index=0)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            method_colors = {"fedavg": "#2196F3", "fedprox": "#FF9800", "perfedavg": "#4CAF50"}
            method_labels = {"fedavg": "FedAvg", "fedprox": "FedProx", "perfedavg": "Per-FedAvg"}
            
            for method in summary_df["method"].unique():
                hist = load_training_history(results_dir, method, alpha, seed_val)
                if hist is not None:
                    ax.plot(hist["round"], hist["accuracy"],
                           label=method_labels.get(method, method),
                           color=method_colors.get(method, "#666"),
                           linewidth=2)
            
            ax.set_xlabel("Communication Round")
            ax.set_ylabel("Test Accuracy")
            ax.set_title(f"Convergence (α={alpha}, seed={seed_val})")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        # Summary table per alpha
        st.markdown("### Results by Heterogeneity Level")
        detailed = summary_df.groupby(["method", "alpha"]).agg(
            accuracy_mean=("final_accuracy", "mean"),
            accuracy_std=("final_accuracy", "std"),
        ).reset_index()
        detailed["Accuracy"] = detailed.apply(
            lambda r: f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}", axis=1
        )
        st.dataframe(detailed[["method", "alpha", "Accuracy"]], use_container_width=True)
    
    else:
        st.info("No results found. Run experiments first with:\n\n"
                "```bash\npython -m experiments.run_main_experiment\n```")


# ──────────────── Tab 4: Fairness Analysis ────────────────
elif tab_selection == "⚖️ Fairness Analysis":
    st.markdown("## ⚖️ Fairness & Equity Analysis")
    st.markdown("Evaluating performance equity across simulated hospitals.")
    st.markdown("---")
    
    summary_df = load_summary_table(results_dir)
    
    if summary_df is not None and "gini_coefficient" in summary_df.columns:
        # Fairness overview
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Gini Coefficient (Lower = Fairer)")
            gini_df = summary_df.groupby("method")["gini_coefficient"].agg(["mean", "std"]).reset_index()
            gini_df.columns = ["Method", "Mean Gini", "Std"]
            gini_df["Method"] = gini_df["Method"].map({"fedavg": "FedAvg", "fedprox": "FedProx", "perfedavg": "Per-FedAvg"}).fillna(gini_df["Method"])
            st.dataframe(gini_df.style.format({"Mean Gini": "{:.4f}", "Std": "{:.4f}"}), use_container_width=True)
        
        with col2:
            st.markdown("### Worst-Client Accuracy (Higher = Better)")
            if "worst_client_acc" in summary_df.columns:
                wc_df = summary_df.groupby("method")["worst_client_acc"].agg(["mean", "std"]).reset_index()
                wc_df.columns = ["Method", "Mean Worst-Client", "Std"]
                wc_df["Method"] = wc_df["Method"].map({"fedavg": "FedAvg", "fedprox": "FedProx", "perfedavg": "Per-FedAvg"}).fillna(wc_df["Method"])
                st.dataframe(wc_df.style.format({"Mean Worst-Client": "{:.4f}", "Std": "{:.4f}"}), use_container_width=True)
        
        # Fairness comparison figure
        fairness_fig_path = os.path.join(PROJECT_ROOT, results_dir, "figures", "fairness_comparison.png")
        if os.path.exists(fairness_fig_path):
            st.image(fairness_fig_path, use_container_width=True)
        
        # Per-client detailed view
        st.markdown("---")
        st.markdown("### Per-Client Detailed Metrics")
        
        alpha = st.selectbox("Alpha:", sorted(summary_df["alpha"].unique()), key="fairness_alpha")
        seed_val = st.selectbox("Seed:", sorted(summary_df["seed"].unique()), key="fairness_seed")
        
        for method in ["fedavg", "fedprox", "perfedavg"]:
            client_path = os.path.join(
                PROJECT_ROOT, results_dir, "experiments",
                f"{method}_alpha{alpha}_seed{seed_val}",
                "client_metrics.json"
            )
            if os.path.exists(client_path):
                with open(client_path, 'r') as f:
                    client_metrics = json.load(f)
                
                method_label = {"fedavg": "FedAvg", "fedprox": "FedProx", "perfedavg": "Per-FedAvg"}.get(method, method)
                st.markdown(f"**{method_label}**")
                cm_df = pd.DataFrame(client_metrics).T
                st.dataframe(cm_df.style.format("{:.4f}"), use_container_width=True)
    
    else:
        st.info("No fairness data found. Run experiments first.")


# ──────────────── Tab 5: Prediction ────────────────
elif tab_selection == "🔬 Prediction":
    st.markdown("## 🔬 Real-Time Pneumonia Prediction")
    st.markdown("Upload a chest X-ray image for classification.")
    st.markdown("---")
    
    # Model selection
    col1, col2 = st.columns([1, 2])
    
    with col1:
        method = st.selectbox("Model Source:", ["perfedavg", "fedavg", "fedprox"], key="pred_method")
        alpha_pred = st.selectbox("Training Alpha:", [0.1, 0.5, 1.0, 10.0], index=1, key="pred_alpha")
        seed_pred = st.number_input("Seed:", value=42, key="pred_seed")
    
    with col2:
        uploaded_file = st.file_uploader(
            "Upload Chest X-ray",
            type=["png", "jpg", "jpeg", "bmp"],
            help="Upload a grayscale or RGB chest X-ray image."
        )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width=300)
        
        # Load model
        ckpt_path = os.path.join(
            PROJECT_ROOT, results_dir, "checkpoints",
            f"{method}_alpha{alpha_pred}_seed{int(seed_pred)}_final.pth"
        )
        
        if os.path.exists(ckpt_path):
            device = get_device()
            model = get_model(model_name)
            model.to(device)
            load_checkpoint(model, ckpt_path, device)
            model.eval()
            
            # Preprocess
            transform = get_inference_transforms()
            img_tensor = transform(image).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                output = model(img_tensor)
                probs = torch.softmax(output, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()
            
            class_names = ["Normal", "Pneumonia"]
            confidence = probs[0][pred_class].item()
            
            st.markdown("---")
            
            if pred_class == 1:
                st.error(f"### 🫁 Prediction: **{class_names[pred_class]}**")
            else:
                st.success(f"### ✅ Prediction: **{class_names[pred_class]}**")
            
            st.metric("Confidence", f"{confidence:.1%}")
            
            # Show probabilities
            fig, ax = plt.subplots(figsize=(6, 2))
            colors = ['#4CAF50' if i != pred_class else '#FF6F61' if pred_class == 1 else '#4CAF50'
                      for i in range(2)]
            bars = ax.barh(class_names, probs[0].cpu().numpy(), color=colors, edgecolor='white')
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probability")
            for bar, p in zip(bars, probs[0].cpu().numpy()):
                ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                       f"{p:.3f}", va='center')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        else:
            st.warning(f"Checkpoint not found: `{ckpt_path}`\n\n"
                      "Please run experiments first.")


# ──────────────── Footer ────────────────
st.sidebar.markdown("---")
st.sidebar.markdown(
    "<div style='text-align:center; color:#888; font-size:0.8rem;'>"
    "Built with ❤️ using Streamlit<br>"
    "Federated Meta-Learning v1.0"
    "</div>",
    unsafe_allow_html=True,
)
