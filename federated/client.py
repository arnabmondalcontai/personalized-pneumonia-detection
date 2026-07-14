"""Unified Flower-compatible federated client.

Supports all three methods (FedAvg, FedProx, Per-FedAvg) through
configuration-based method selection. Handles local training,
evaluation, and parameter exchange with the server.
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from models.utils import get_model
from data.transforms import get_train_transforms
from utils.device import get_device


class FederatedClient:
    """Unified federated client supporting FedAvg, FedProx, and Per-FedAvg.
    
    Args:
        client_id: Unique client identifier.
        dataset: Client's local training dataset.
        model_name: Model architecture name.
        method: Training method ('fedavg', 'fedprox', 'perfedavg').
        batch_size: Training batch size.
        local_epochs: Number of local training epochs (FedAvg/FedProx).
        learning_rate: Local learning rate.
        class_weights: Optional loss weights for class imbalance.
        fedprox_mu: Proximal term coefficient for FedProx.
        inner_steps: MAML inner loop steps for Per-FedAvg.
        inner_lr: MAML inner learning rate for Per-FedAvg.
        support_fraction: Support set fraction for Per-FedAvg.
        device: Compute device.
    """
    
    def __init__(
        self,
        client_id: int,
        dataset: Dataset,
        model_name: str = "HybridResNetCNN",
        method: str = "fedavg",
        batch_size: int = 32,
        local_epochs: int = 5,
        learning_rate: float = 0.001,
        class_weights: Optional[List[float]] = None,
        fedprox_mu: float = 0.01,
        inner_steps: int = 5,
        inner_lr: float = 0.01,
        support_fraction: float = 0.8,
        device: torch.device = None,
    ):
        self.client_id = client_id
        self.dataset = dataset
        self.model_name = model_name
        self.method = method.lower()
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.class_weights = class_weights
        self.fedprox_mu = fedprox_mu
        self.inner_steps = inner_steps
        self.inner_lr = inner_lr
        self.support_fraction = support_fraction
        self.device = device or get_device()
        
        # Create data loader
        self.train_loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, pin_memory=True
        )
        
        # Initialize model
        self.model = get_model(model_name)
        self.model.to(self.device)
    
    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Load parameters into the model.
        
        Args:
            parameters: List of numpy arrays matching state_dict order.
        """
        state_dict = self.model.state_dict()
        for (key, _), param in zip(state_dict.items(), parameters):
            state_dict[key] = torch.tensor(param).to(self.device)
        self.model.load_state_dict(state_dict)
    
    def get_parameters(self) -> List[np.ndarray]:
        """Get model parameters as numpy arrays."""
        return [val.cpu().numpy() for val in self.model.state_dict().values()]
    
    def train(self) -> Tuple[List[np.ndarray], int, Dict]:
        """Train the model using the configured method.
        
        Returns:
            Tuple of (parameters_or_gradients, num_samples, metrics).
        """
        if self.method == "fedavg":
            return self._train_fedavg()
        elif self.method == "fedprox":
            return self._train_fedprox()
        elif self.method == "perfedavg":
            return self._train_perfedavg()
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _get_criterion(self) -> nn.Module:
        """Get loss function with optional class weighting."""
        if self.class_weights:
            weights = torch.tensor(self.class_weights, dtype=torch.float32).to(self.device)
            return nn.CrossEntropyLoss(weight=weights)
        return nn.CrossEntropyLoss()
    
    def _train_fedavg(self) -> Tuple[List[np.ndarray], int, Dict]:
        """Standard FedAvg local training."""
        self.model.train()
        criterion = self._get_criterion()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(self.local_epochs):
            for images, labels in self.train_loader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
        
        return (
            self.get_parameters(),
            len(self.dataset),
            {"loss": total_loss / max(num_batches, 1)},
        )
    
    def _train_fedprox(self) -> Tuple[List[np.ndarray], int, Dict]:
        """FedProx training with proximal term."""
        self.model.train()
        criterion = self._get_criterion()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Frozen copy of global model for proximal term
        global_params = [p.clone().detach() for p in self.model.parameters()]
        
        total_loss = 0.0
        total_prox = 0.0
        num_batches = 0
        
        for epoch in range(self.local_epochs):
            for images, labels in self.train_loader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                ce_loss = criterion(outputs, labels)
                
                # Proximal term
                prox_loss = torch.tensor(0.0, device=self.device)
                for local_p, global_p in zip(self.model.parameters(), global_params):
                    prox_loss += torch.sum((local_p - global_p) ** 2)
                prox_loss = (self.fedprox_mu / 2.0) * prox_loss
                
                loss = ce_loss + prox_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += ce_loss.item()
                total_prox += prox_loss.item()
                num_batches += 1
        
        return (
            self.get_parameters(),
            len(self.dataset),
            {
                "loss": total_loss / max(num_batches, 1),
                "proximal_loss": total_prox / max(num_batches, 1),
            },
        )
    
    def _train_perfedavg(self) -> Tuple[List[np.ndarray], int, Dict]:
        """Per-FedAvg MAML inner loop and meta-gradient computation."""
        from torch.nn.utils.stateless import functional_call
        from torch.utils.data import random_split
        
        criterion = self._get_criterion()
        
        # Split into support/query
        total = len(self.dataset)
        support_size = int(self.support_fraction * total)
        query_size = total - support_size
        if query_size < 1:
            query_size = 1
            support_size = total - 1
        
        support_set, query_set = random_split(self.dataset, [support_size, query_size])
        support_loader = DataLoader(support_set, batch_size=self.batch_size, shuffle=True)
        query_loader = DataLoader(query_set, batch_size=self.batch_size, shuffle=False)
        
        # θ₀ — differentiable copy of initial parameters
        theta_0 = {
            name: param.clone().detach().requires_grad_(True)
            for name, param in self.model.named_parameters()
        }
        
        # Inner loop: adapt on support set
        fast_params = dict(theta_0)
        support_iter = iter(support_loader)
        inner_losses = []
        
        for step in range(self.inner_steps):
            try:
                data, target = next(support_iter)
            except StopIteration:
                support_iter = iter(support_loader)
                data, target = next(support_iter)
            
            data = data.to(self.device)
            target = target.squeeze().long().to(self.device)
            
            output = functional_call(self.model, fast_params, (data,))
            loss = criterion(output, target)
            inner_losses.append(loss.item())
            
            # FOMAML: first-order approximation avoids second-order
            # derivatives through non-differentiable ops (max_pool2d)
            grads = torch.autograd.grad(loss, fast_params.values(), create_graph=False)
            fast_params = {
                name: (param.detach() - self.inner_lr * grad.detach()).requires_grad_(True)
                for (name, param), grad in zip(fast_params.items(), grads)
            }
        
        # Meta-objective on query set
        meta_loss_total = 0.0
        num_query_batches = 0
        
        for data_q, target_q in query_loader:
            data_q = data_q.to(self.device)
            target_q = target_q.squeeze().long().to(self.device)
            
            output_q = functional_call(self.model, fast_params, (data_q,))
            meta_loss_total += criterion(output_q, target_q)
            num_query_batches += 1
        
        meta_loss_avg = meta_loss_total / max(num_query_batches, 1)
        
        # Meta-gradients w.r.t. adapted params (FOMAML first-order)
        meta_grads = torch.autograd.grad(meta_loss_avg, fast_params.values())
        grads_dict = {
            name: grad for (name, _), grad in zip(
                self.model.named_parameters(), meta_grads
            )
        }
        
        # Build result matching state_dict shape
        results = []
        for name, tensor in self.model.state_dict().items():
            if name in grads_dict:
                results.append(grads_dict[name].detach().cpu().numpy())
            else:
                results.append(np.zeros(tensor.shape, dtype=np.float32))
        
        return (
            results,
            len(self.dataset),
            {
                "meta_loss": meta_loss_avg.item(),
                "inner_loss_start": inner_losses[0] if inner_losses else 0.0,
                "inner_loss_end": inner_losses[-1] if inner_losses else 0.0,
            },
        )
    
    def evaluate(
        self, test_loader: DataLoader
    ) -> Dict[str, float]:
        """Evaluate model on given test data.
        
        Args:
            test_loader: Test set DataLoader.
        
        Returns:
            Dictionary with accuracy and loss.
        """
        self.model.eval()
        correct = 0
        total = 0
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * images.size(0)
                
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        return {
            "accuracy": correct / max(total, 1),
            "loss": total_loss / max(total, 1),
        }
