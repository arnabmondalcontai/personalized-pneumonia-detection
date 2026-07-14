"""Model checkpointing utilities."""

import os
from typing import Optional, Dict, Any

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    save_path: str,
    round_num: Optional[int] = None,
    metrics: Optional[Dict[str, Any]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> str:
    """Save model checkpoint with optional metadata.
    
    Args:
        model: PyTorch model to save.
        save_path: File path for the checkpoint.
        round_num: Current federated round number.
        metrics: Dictionary of metrics to save alongside.
        optimizer: Optional optimizer state to save.
    
    Returns:
        Absolute path to saved checkpoint.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "round_num": round_num,
        "metrics": metrics or {},
    }
    
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    
    torch.save(checkpoint, save_path)
    return os.path.abspath(save_path)


def load_checkpoint(
    model: nn.Module,
    load_path: str,
    device: Optional[torch.device] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, Any]:
    """Load model checkpoint.
    
    Args:
        model: PyTorch model to load weights into.
        load_path: Path to checkpoint file.
        device: Device to map tensors to.
        optimizer: Optional optimizer to restore state.
    
    Returns:
        Dictionary with round_num and metrics from checkpoint.
    """
    map_location = device if device else "cpu"
    checkpoint = torch.load(load_path, map_location=map_location, weights_only=False)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    return {
        "round_num": checkpoint.get("round_num"),
        "metrics": checkpoint.get("metrics", {}),
    }
