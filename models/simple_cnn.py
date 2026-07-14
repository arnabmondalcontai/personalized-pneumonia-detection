"""SimpleCNN: Lightweight baseline CNN for pneumonia detection.

Serves as an experimental baseline to compare against HybridResNetCNN.

Parameters: ~1.2M
Input: (batch, 1, 28, 28) grayscale chest X-rays
Output: (batch, 2) logits for [Normal, Pneumonia]
"""

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Lightweight 3-layer CNN baseline model.
    
    Architecture:
        Conv1: 1→32, 3×3, ReLU, MaxPool2d(2)
        Conv2: 32→64, 3×3, ReLU, MaxPool2d(2)  
        Conv3: 64→128, 3×3, ReLU, MaxPool2d(2)
        Flatten → FC1: flattened→256, ReLU, Dropout(0.5)
        FC2: 256 → num_classes
    """
    
    def __init__(self, num_classes: int = 2):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        # For 28x28 input: after 3 MaxPool2d(2) → 3x3 feature maps
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        
        # For explainability hooks
        self.activations = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 1, 28, 28).
        
        Returns:
            Logits of shape (batch, num_classes).
        """
        features = self.features(x)
        self.activations = features.clone().detach()
        out = self.classifier(features)
        return out
    
    def get_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())
