#!/bin/bash

echo "╔══════════════════════════════════════════════════╗"
echo "║  Federated Meta-Learning Project Setup           ║"
echo "║  Personalized Pneumonia Detection                ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# Create virtual environment
echo "▸ Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate
echo "  ✓ Virtual environment created and activated"

# Upgrade pip
pip install --upgrade pip --quiet

# Install dependencies
echo "▸ Installing dependencies..."
pip install -r requirements.txt --quiet
echo "  ✓ Dependencies installed"

# Create necessary directories
echo "▸ Creating project directories..."
mkdir -p data
mkdir -p results/experiments
mkdir -p results/partitions
mkdir -p results/checkpoints
mkdir -p results/figures
mkdir -p results/tables
mkdir -p logs
echo "  ✓ Directories created"

# Check for dataset
echo ""
echo "▸ Checking for dataset..."
if [ -f "data/pneumoniamnist.npz" ]; then
    echo "  ✓ Dataset found: data/pneumoniamnist.npz"
    python3 -c "
import numpy as np
d = np.load('data/pneumoniamnist.npz')
print(f'    Train: {d[\"train_images\"].shape[0]:,} samples')
print(f'    Val:   {d[\"val_images\"].shape[0]:,} samples')
print(f'    Test:  {d[\"test_images\"].shape[0]:,} samples')
print(f'    Shape: {d[\"train_images\"].shape[1]}×{d[\"train_images\"].shape[2]} grayscale')
"
else
    echo "  ✗ Dataset not found!"
    echo "    Please place pneumoniamnist.npz in data/ folder"
    echo "    Download: pip install medmnist && python -c \"from medmnist import PneumoniaMNIST; PneumoniaMNIST(root='data', download=True)\""
fi

# Verify PyTorch device
echo ""
echo "▸ Checking compute device..."
python3 -c "
import torch
if torch.cuda.is_available():
    print(f'  ✓ CUDA available: {torch.cuda.get_device_name(0)}')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('  ✓ Apple MPS (Metal) available')
else:
    print('  ⚠ CPU only — training will be slower')
print(f'  PyTorch version: {torch.__version__}')
"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║  Setup complete!                                 ║"
echo "║                                                  ║"
echo "║  Activate environment:                           ║"
echo "║    source venv/bin/activate                      ║"
echo "║                                                  ║"
echo "║  Quick start:                                    ║"
echo "║    python quickstart.py                          ║"
echo "║                                                  ║"
echo "║  Run demo:                                       ║"
echo "║    python demo.py                                ║"
echo "║                                                  ║"
echo "║  Launch dashboard:                               ║"
echo "║    streamlit run dashboard/app.py                ║"
echo "╚══════════════════════════════════════════════════╝"
