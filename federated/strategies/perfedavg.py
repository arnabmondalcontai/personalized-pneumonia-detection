"""Per-FedAvg: Personalized Federated Averaging via Meta-Learning.

Implements first-order MAML (FOMAML) within federated learning:
  1. Clients receive global model as meta-initialization θ₀
  2. Inner loop: adapt θ₀ on support set for K steps → θ_local  
  3. Compute meta-gradient: ∇L_query(θ_local) w.r.t. θ₀
  4. Server aggregates meta-gradients and updates: θ₀ ← θ₀ - β * ∇_meta

Uses first-order approximation (FOMAML) to avoid second-order derivatives
through non-differentiable ops like max_pool2d in ResNet architectures.

Reference: Fallah et al. "Personalized Federated Learning with Moreau
Envelopes" (NeurIPS 2020)
"""

from typing import Dict, List, Optional, Tuple
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.stateless import functional_call
from torch.utils.data import DataLoader, random_split


class PerFedAvgStrategy:
    """Per-FedAvg with MAML inner loop for personalization.
    
    Key difference from FedAvg: clients send meta-gradients instead of
    updated model weights. The server updates the meta-initialization
    using these aggregated gradients.
    
    Args:
        global_model: Initial meta-initialization model.
        meta_lr: Server-side meta learning rate (β).
        inner_lr: Client-side inner loop learning rate (α).
        inner_steps: Number of inner adaptation steps (K).
        support_fraction: Fraction of client data used as support set.
        device: Compute device.
    """
    
    def __init__(
        self,
        global_model: nn.Module,
        meta_lr: float = 0.001,
        inner_lr: float = 0.01,
        inner_steps: int = 5,
        support_fraction: float = 0.8,
        device: torch.device = None,
    ):
        self.global_model = global_model
        self.meta_lr = meta_lr
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.support_fraction = support_fraction
        self.device = device or torch.device("cpu")
        self.global_model.to(self.device)
    
    @property
    def name(self) -> str:
        return "Per-FedAvg"
    
    def get_global_parameters(self) -> List[np.ndarray]:
        """Get global model parameters as numpy arrays."""
        return [
            val.cpu().numpy()
            for val in self.global_model.state_dict().values()
        ]
    
    def client_train(
        self,
        client_model: nn.Module,
        train_loader: DataLoader,
        class_weights: Optional[List[float]] = None,
    ) -> Tuple[List[np.ndarray], int, Dict]:
        """Run MAML inner loop and compute meta-gradients.
        
        Steps:
            1. Split local data into support (80%) and query (20%) sets
            2. Inner loop: adapt on support set for K gradient steps
            3. Compute meta-gradient on query set w.r.t. initial params θ₀
            4. Return meta-gradients (not updated weights)
        
        Args:
            client_model: Model pre-loaded with global params (θ₀).
            train_loader: Client's full local training data.
            class_weights: Optional class weights for imbalanced data.
        
        Returns:
            Tuple of (meta_gradients, num_samples, metrics dict).
        """
        client_model.to(self.device)
        
        # Loss function
        if class_weights:
            weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss()
        
        # Split client data into support and query sets
        dataset = train_loader.dataset
        total = len(dataset)
        support_size = int(self.support_fraction * total)
        query_size = total - support_size
        
        if query_size < 1:
            query_size = 1
            support_size = total - 1
        
        support_set, query_set = random_split(dataset, [support_size, query_size])
        support_loader = DataLoader(support_set, batch_size=train_loader.batch_size, shuffle=True)
        query_loader = DataLoader(query_set, batch_size=train_loader.batch_size, shuffle=False)
        
        # Step 1: Create differentiable copy of initial params (θ₀)
        theta_0 = {
            name: param.clone().detach().requires_grad_(True)
            for name, param in client_model.named_parameters()
        }
        
        # Step 2: Inner loop — adapt on support set
        fast_params = dict(theta_0)  # shallow copy of dict, tensors are shared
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
            
            # Functional forward pass (stateless)
            output = functional_call(client_model, fast_params, (data,))
            loss = criterion(output, target)
            inner_losses.append(loss.item())
            
            # Compute gradients w.r.t. current fast_params
            # Use FOMAML (first-order) to avoid second-order derivatives
            # through non-differentiable ops like max_pool2d
            grads = torch.autograd.grad(
                loss, fast_params.values(), create_graph=False
            )
            
            # SGD update on fast_params (detach to stay first-order)
            fast_params = {
                name: (param - self.inner_lr * grad.detach()).requires_grad_(True)
                for (name, param), grad in zip(fast_params.items(), grads)
            }
        
        # Step 3: Meta-objective — evaluate adapted model on query set
        meta_loss_total = 0.0
        num_query_batches = 0
        
        for data_q, target_q in query_loader:
            data_q = data_q.to(self.device)
            target_q = target_q.squeeze().long().to(self.device)
            
            output_q = functional_call(client_model, fast_params, (data_q,))
            meta_loss = criterion(output_q, target_q)
            meta_loss_total += meta_loss
            num_query_batches += 1
        
        meta_loss_avg = meta_loss_total / max(num_query_batches, 1)
        
        # Step 4: Compute meta-gradients: d(meta_loss) / d(fast_params)
        # In FOMAML, we compute gradients w.r.t. adapted params directly
        meta_grads = torch.autograd.grad(meta_loss_avg, fast_params.values())
        
        grads_dict = {
            name: grad for (name, _), grad in zip(
                client_model.named_parameters(), meta_grads
            )
        }
        
        # Build result list matching state_dict shape
        # Parameters get meta-gradients, buffers get zeros
        results = []
        for name, tensor in client_model.state_dict().items():
            if name in grads_dict:
                results.append(grads_dict[name].detach().cpu().numpy())
            else:
                # Buffer (e.g., BatchNorm running stats): zero gradient
                results.append(np.zeros(tensor.shape, dtype=np.float32))
        
        metrics = {
            "meta_loss": meta_loss_avg.item(),
            "inner_loss_start": inner_losses[0] if inner_losses else 0.0,
            "inner_loss_end": inner_losses[-1] if inner_losses else 0.0,
        }
        
        return results, len(dataset), metrics
    
    def aggregate(
        self,
        client_results: List[Tuple[List[np.ndarray], int, Dict]],
    ) -> None:
        """Aggregate meta-gradients and update meta-initialization.
        
        θ_global ← θ_global - β * Σ(w_i * meta_grad_i)
        
        Args:
            client_results: List of (meta_gradients, num_samples, metrics).
        """
        total_samples = sum(num for _, num, _ in client_results)
        
        # Weighted average of meta-gradients
        avg_grads = None
        for grads, num_samples, _ in client_results:
            weight = num_samples / total_samples
            if avg_grads is None:
                avg_grads = [g * weight for g in grads]
            else:
                avg_grads = [a + g * weight for a, g in zip(avg_grads, grads)]
        
        # Update global parameters: θ ← θ - β * aggregated_gradient
        state_dict = self.global_model.state_dict()
        for key, grad in zip(state_dict.keys(), avg_grads):
            state_dict[key] = state_dict[key] - self.meta_lr * torch.tensor(grad, device=state_dict[key].device)
        self.global_model.load_state_dict(state_dict)
    
    def evaluate(
        self,
        test_loader: DataLoader,
    ) -> Dict[str, float]:
        """Evaluate global model on test data (without adaptation)."""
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
