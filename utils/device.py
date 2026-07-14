"""Device management utilities."""

import torch


def get_device() -> torch.device:
    """Get the best available compute device.
    
    Returns:
        torch.device for CUDA, MPS (Apple Silicon), or CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
