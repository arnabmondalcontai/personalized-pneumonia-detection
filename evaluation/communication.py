"""Communication efficiency tracking for federated learning.

Tracks model transmission costs per round, cumulative communication,
and rounds-to-accuracy thresholds for comparing methods.
"""

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.utils import get_model_size_mb


class CommunicationTracker:
    """Track communication costs during federated training.
    
    For each round, records:
        - Number of participating clients
        - Model size transmitted
        - Per-round communication: num_clients × model_size × 2 (up + down)
        - Cumulative total
        - Current accuracy at that round
    
    Args:
        model_name: Name of the model architecture.
    """
    
    def __init__(self, model_name: str = "HybridResNetCNN"):
        self.model_name = model_name
        self.logs: List[Dict] = []
        self.cumulative_mb: float = 0.0
        self.model_size_mb: Optional[float] = None
        self.accuracy_history: Dict[int, float] = {}
    
    def log_round(
        self,
        round_num: int,
        num_active_clients: int,
        model: nn.Module,
    ) -> None:
        """Log communication for a single federated round.
        
        Args:
            round_num: Current round number.
            num_active_clients: Number of clients participating.
            model: Model being transmitted.
        """
        # Cache model size (it doesn't change between rounds)
        if self.model_size_mb is None:
            self.model_size_mb = get_model_size_mb(model)
        
        # Each client downloads global model + uploads updated model/gradients
        round_comm_mb = num_active_clients * self.model_size_mb * 2
        self.cumulative_mb += round_comm_mb
        
        self.logs.append({
            "round": round_num,
            "num_clients": num_active_clients,
            "model_size_mb": self.model_size_mb,
            "round_communication_mb": round_comm_mb,
            "cumulative_communication_mb": self.cumulative_mb,
        })
    
    def update_accuracy(self, round_num: int, accuracy: float) -> None:
        """Record accuracy at a given round for convergence analysis.
        
        Args:
            round_num: Round number.
            accuracy: Accuracy achieved at this round.
        """
        self.accuracy_history[round_num] = accuracy
        
        # Update the matching log entry
        for log in self.logs:
            if log["round"] == round_num:
                log["accuracy"] = accuracy
                break
    
    def get_total_communication(self) -> float:
        """Get total communication cost in MB."""
        return self.cumulative_mb
    
    def get_rounds_to_accuracy(self, target_acc: float) -> Optional[int]:
        """Find the first round where accuracy reaches a target.
        
        Args:
            target_acc: Target accuracy threshold (e.g., 0.90).
        
        Returns:
            Round number, or None if target never reached.
        """
        for round_num in sorted(self.accuracy_history.keys()):
            if self.accuracy_history[round_num] >= target_acc:
                return round_num
        return None
    
    def get_communication_at_accuracy(self, target_acc: float) -> Optional[float]:
        """Get cumulative MB transferred when accuracy reaches a target.
        
        Args:
            target_acc: Target accuracy threshold.
        
        Returns:
            Cumulative MB at that round, or None if target never reached.
        """
        target_round = self.get_rounds_to_accuracy(target_acc)
        if target_round is None:
            return None
        
        for log in self.logs:
            if log["round"] == target_round:
                return log["cumulative_communication_mb"]
        return None
    
    def get_summary(self) -> Dict:
        """Get a summary of communication efficiency.
        
        Returns:
            Dictionary with key communication metrics.
        """
        summary = {
            "model_size_mb": self.model_size_mb,
            "total_communication_mb": self.cumulative_mb,
            "total_rounds": len(self.logs),
        }
        
        for target in [0.70, 0.80, 0.90]:
            key = f"rounds_to_{int(target*100)}pct"
            summary[key] = self.get_rounds_to_accuracy(target)
            summary[f"mb_to_{int(target*100)}pct"] = self.get_communication_at_accuracy(target)
        
        if self.accuracy_history:
            summary["final_accuracy"] = max(self.accuracy_history.values())
        
        return summary
    
    def save_log(self, filepath: str, method: str = "") -> str:
        """Save communication log to CSV.
        
        Args:
            filepath: Output file path.
            method: Method name to include in the log.
        
        Returns:
            Path to saved file.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        df = pd.DataFrame(self.logs)
        if method:
            df.insert(0, "method", method)
        
        df.to_csv(filepath, index=False)
        return filepath


def compare_communication_efficiency(
    method_trackers: Dict[str, CommunicationTracker],
) -> pd.DataFrame:
    """Compare communication efficiency across methods.
    
    Args:
        method_trackers: Dict mapping method name -> CommunicationTracker.
    
    Returns:
        DataFrame with comparison metrics per method.
    """
    rows = []
    for method_name, tracker in method_trackers.items():
        summary = tracker.get_summary()
        row = {
            "method": method_name,
            "model_size_mb": summary.get("model_size_mb", 0),
            "total_communication_mb": summary.get("total_communication_mb", 0),
            "total_rounds": summary.get("total_rounds", 0),
            "rounds_to_70pct": summary.get("rounds_to_70pct"),
            "rounds_to_80pct": summary.get("rounds_to_80pct"),
            "rounds_to_90pct": summary.get("rounds_to_90pct"),
            "mb_to_70pct": summary.get("mb_to_70pct"),
            "mb_to_80pct": summary.get("mb_to_80pct"),
            "mb_to_90pct": summary.get("mb_to_90pct"),
            "final_accuracy": summary.get("final_accuracy"),
        }
        rows.append(row)
    
    return pd.DataFrame(rows)
