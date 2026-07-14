"""Model factory and utility functions."""

import io
from typing import Optional

import torch
import torch.nn as nn


def get_model(name: str = "HybridResNetCNN", num_classes: int = 2) -> nn.Module:
    """Factory function to create model by name.
    
    Args:
        name: Model name ('HybridResNetCNN' or 'SimpleCNN').
        num_classes: Number of output classes.
    
    Returns:
        Instantiated PyTorch model.
    """
    if name == "HybridResNetCNN":
        from models.hybrid_resnet_cnn import HybridResNetCNN
        return HybridResNetCNN(num_classes=num_classes)
    elif name == "SimpleCNN":
        from models.simple_cnn import SimpleCNN
        return SimpleCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {name}. Choose 'HybridResNetCNN' or 'SimpleCNN'.")


def get_model_size_mb(model: nn.Module) -> float:
    """Calculate model size in megabytes.
    
    Uses torch.save to BytesIO to get accurate serialized size.
    
    Args:
        model: PyTorch model.
    
    Returns:
        Model size in MB.
    """
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    size_bytes = buffer.tell()
    return size_bytes / (1024 * 1024)


def count_parameters(model: nn.Module) -> dict:
    """Count model parameters.
    
    Args:
        model: PyTorch model.
    
    Returns:
        Dict with total, trainable, and frozen parameter counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }
