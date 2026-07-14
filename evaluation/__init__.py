"""Evaluation modules: metrics, fairness, communication, adaptation."""

from evaluation.metrics import compute_metrics
from evaluation.fairness import compute_fairness_metrics, compute_gini_coefficient
from evaluation.communication import CommunicationTracker
