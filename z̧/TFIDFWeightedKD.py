"""
TF*IDF Weighted Knowledge Distillation
Optimized for A100 GPU - Compatible with RepDistiller framework
"""

from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os


class TFIDFWeightedKD(nn.Module):
    """
    TF*IDF Weighted Knowledge Distillation

    Applies difficulty-aware weights to standard KD loss based on pre-computed TF*IDF scores.
    Optimized for GPU training with register_buffer for automatic device management.

    Args:
        tfidf_csv_path: Path to CSV containing image_id and tfidf_score columns
        alpha: Weight scaling factor (higher = more emphasis on hard examples)
        temperature: Temperature for KD (default: 4)
        min_weight: Minimum weight for easy examples (prevents zero weight)
    """
    def __init__(self, tfidf_csv_path='cifar100_tfidf_uncertainty_scores.csv',
                 alpha=1.0, temperature=4.0, min_weight=1.0):
        super(TFIDFWeightedKD, self).__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.min_weight = min_weight

        # Load TF*IDF scores
        if not os.path.exists(tfidf_csv_path):
            raise FileNotFoundError(
                f"TF*IDF scores not found at {tfidf_csv_path}. "
                f"Please generate scores first."
            )
        
        print(f"Loading TF*IDF scores from {tfidf_csv_path}")
        df = pd.read_csv(tfidf_csv_path)

        # Extract scores and normalize
        tfidf_scores = torch.FloatTensor(df['tfidf_score'].values)
        max_tfidf = tfidf_scores.max()

        # Pre-compute weights: weight = min_weight + alpha * (tfidf / max_tfidf)
        normalized_scores = tfidf_scores / (max_tfidf + 1e-8)
        weights = min_weight + alpha * normalized_scores
        
        # Register as buffer so it automatically moves with model to GPU
        # This is more efficient than moving per batch
        self.register_buffer('weights', weights)
        
        print(f"TF*IDF KD initialized:")
        print(f"  Alpha: {alpha}")
        print(f"  Temperature: {temperature}")
        print(f"  Weight range: [{self.weights.min():.3f}, {self.weights.max():.3f}]")
        print(f"  Mean weight: {self.weights.mean():.3f}")
        print(f"  Weights will be moved to GPU automatically")

    def forward(self, y_s, y_t, idx=None):
        """
        Optimized forward pass for A100 GPU
        
        Args:
            y_s: Student logits [batch_size, num_classes]
            y_t: Teacher logits [batch_size, num_classes]
            idx: Sample indices [batch_size] - required for weighted loss

        Returns:
            loss: Weighted KD loss
        """
        if idx is None:
            raise ValueError("Sample indices (idx) required for TF*IDF weighting")
        
        # Index weights - both weights and idx are now on same device (GPU)
        batch_weights = self.weights[idx]

        # Compute soft targets with temperature scaling
        p_s = F.log_softmax(y_s / self.temperature, dim=1)
        p_t = F.softmax(y_t / self.temperature, dim=1)

        # KL divergence per sample (no reduction yet)
        kl_div = F.kl_div(p_s, p_t, reduction='none').sum(dim=1)

        # Apply sample-specific weights and reduce
        weighted_loss = (batch_weights * kl_div).mean()

        # Scale by temperature^2 (standard KD practice)
        loss = weighted_loss * (self.temperature ** 2)

        return loss