"""FedProx: Federated Proximal strategy.

Adds a proximal regularization term to the client loss to prevent
excessive client drift in non-IID settings:
    L = CrossEntropy + (μ/2) * ||w - w_global||²

Reference: Li et al. "Federated Optimization in Heterogeneous Networks"
(MLSys 2020)
"""

from typing import Dict, List, Optional, Tuple
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class FedProxStrategy:
    """FedProx with proximal regularization term.
    
    Identical to FedAvg except the client loss includes a proximal term
    that penalizes large deviations from the global model.
    
    Args:
        global_model: Initial global model.
        learning_rate: Client-side learning rate.
        local_epochs: Number of local training epochs per round.
        mu: Proximal term coefficient. Higher = more regularization.
        device: Compute device.
    """
    
    def __init__(
        self,
        global_model: nn.Module,
        learning_rate: float = 0.001,
        local_epochs: int = 5,
        mu: float = 0.01,
        device: torch.device = None,
    ):
        self.global_model = global_model
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.mu = mu
        self.device = device or torch.device("cpu")
        self.global_model.to(self.device)
    
    @property
    def name(self) -> str:
        return "FedProx"
    
    def get_global_parameters(self) -> List[np.ndarray]:
        """Get global model parameters as numpy arrays."""
        return [
            val.cpu().numpy()
            for val in self.global_model.state_dict().values()
        ]
    
    def _proximal_term(
        self, local_model: nn.Module, global_model: nn.Module
    ) -> torch.Tensor:
        """Compute proximal regularization: (μ/2) * ||w_local - w_global||².
        
        Args:
            local_model: Current local model being trained.
            global_model: Snapshot of global model from start of round.
        
        Returns:
            Scalar proximal loss term.
        """
        prox_loss = torch.tensor(0.0, device=self.device)
        for local_p, global_p in zip(
            local_model.parameters(), global_model.parameters()
        ):
            prox_loss += torch.sum((local_p - global_p.detach()) ** 2)
        return (self.mu / 2.0) * prox_loss
    
    def client_train(
        self,
        client_model: nn.Module,
        train_loader: DataLoader,
        class_weights: Optional[List[float]] = None,
    ) -> Tuple[List[np.ndarray], int, Dict]:
        """Train model on a client's data with FedProx proximal term.
        
        Args:
            client_model: Model pre-loaded with global params.
            train_loader: Client's local training data.
            class_weights: Optional class weights for imbalanced data.
        
        Returns:
            Tuple of (updated parameters, num_samples, metrics dict).
        """
        client_model.to(self.device)
        client_model.train()
        
        # Keep a frozen copy of the global model for proximal term
        global_copy = copy.deepcopy(client_model)
        global_copy.eval()
        for p in global_copy.parameters():
            p.requires_grad = False
        
        # Loss function
        if class_weights:
            weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss()
        
        optimizer = torch.optim.Adam(
            client_model.parameters(), lr=self.learning_rate
        )
        
        total_loss = 0.0
        total_prox = 0.0
        num_batches = 0
        
        for epoch in range(self.local_epochs):
            for images, labels in train_loader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                
                optimizer.zero_grad()
                outputs = client_model(images)
                
                # CE loss + proximal term
                ce_loss = criterion(outputs, labels)
                prox_loss = self._proximal_term(client_model, global_copy)
                loss = ce_loss + prox_loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(client_model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += ce_loss.item()
                total_prox += prox_loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        avg_prox = total_prox / max(num_batches, 1)
        
        updated_params = [
            val.cpu().numpy()
            for val in client_model.state_dict().values()
        ]
        
        return updated_params, len(train_loader.dataset), {
            "loss": avg_loss,
            "proximal_loss": avg_prox,
        }
    
    def aggregate(
        self,
        client_results: List[Tuple[List[np.ndarray], int, Dict]],
    ) -> None:
        """Aggregate client parameters using weighted average (same as FedAvg).
        
        Args:
            client_results: List of (parameters, num_samples, metrics) from clients.
        """
        total_samples = sum(num for _, num, _ in client_results)
        
        aggregated = None
        for params, num_samples, _ in client_results:
            weight = num_samples / total_samples
            if aggregated is None:
                aggregated = [p * weight for p in params]
            else:
                aggregated = [a + p * weight for a, p in zip(aggregated, params)]
        
        state_dict = self.global_model.state_dict()
        for key, new_val in zip(state_dict.keys(), aggregated):
            state_dict[key] = torch.tensor(new_val)
        self.global_model.load_state_dict(state_dict)
    
    def evaluate(
        self,
        test_loader: DataLoader,
    ) -> Dict[str, float]:
        """Evaluate global model on test data."""
        self.global_model.to(self.device)
        self.global_model.eval()
        
        correct = 0
        total = 0
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                
                outputs = self.global_model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * images.size(0)
                
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / max(total, 1)
        avg_loss = total_loss / max(total, 1)
        
        return {"accuracy": accuracy, "loss": avg_loss}
    
    def create_client_model(self) -> nn.Module:
        """Create a client model pre-loaded with global parameters."""
        return copy.deepcopy(self.global_model)
