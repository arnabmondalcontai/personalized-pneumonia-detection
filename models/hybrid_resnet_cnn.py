"""HybridResNetCNN: ResNet18 backbone with custom classifier head.

Primary model for federated meta-learning pneumonia detection.
Uses pretrained ResNet18 features with a frozen early-layer backbone
and a trainable lightweight classification head.

Parameters: ~11M total, ~5M trainable
Input: (batch, 1, 28, 28) grayscale chest X-rays
Output: (batch, 2) logits for [Normal, Pneumonia]
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class HybridResNetCNN(nn.Module):
    """ResNet18-based hybrid model for grayscale medical image classification.
    
    Architecture:
        - Modified ResNet18 backbone (conv1 adjusted for 1-channel input)
        - Frozen layers 1-2 (transfer learning from ImageNet features)
        - Trainable layers 3-4 (domain adaptation)
        - Custom classifier: Linear(512→256) → ReLU → Dropout → Linear(256→2)
    """
    
    def __init__(self, num_classes: int = 2, freeze_backbone: bool = True):
        super().__init__()
        
        # Load pretrained ResNet18
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        
        # Modify first conv for grayscale input (1 channel instead of 3)
        self.backbone.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        
        # Remove original FC layer
        num_features = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Identity()
        
        # Freeze early layers if requested (transfer learning)
        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if 'layer1' in name or 'layer2' in name or 'bn1' in name or 'conv1' in name:
                    param.requires_grad = False
        
        # Custom classification head
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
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
        features = self.backbone(x)
        self.activations = features.clone().detach()
        out = self.head(features)
        return out
    
    def get_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())
