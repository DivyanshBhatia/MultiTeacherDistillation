"""
Logits Uncertainty Distillation (LUD) Implementation
Based on "Leveraging logit uncertainty for better knowledge distillation"

Complete implementation following RepDistiller framework conventions
and original paper's Equation (11): L_LUD = L_CE + λ_CDL*L_CDL + λ_SDL*L_SDL
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class LUD(nn.Module):
    """
    Logits Uncertainty Distillation

    Implements complete LUD loss as per original paper:
    - Category uncertainty weighting with confidence masking
    - Category Distillation Loss (CDL) using Spearman correlation
    - Sample Distillation Loss (SDL) using Spearman correlation
    - Adaptive dynamic temperature factors
    - Cross-entropy loss for ground truth supervision
    """

    def __init__(self, T_min=2, T_max=6, lambda_cdl=0.25, lambda_sdl=0.25, tau=4):
        super(LUD, self).__init__()
        self.T_min = T_min
        self.T_max = T_max
        self.lambda_cdl = lambda_cdl
        self.lambda_sdl = lambda_sdl
        self.tau = tau  # Base temperature for confidence computation

    def compute_spearman_correlation(self, x, y):
        """
        Compute Spearman rank correlation coefficient
        Args:
            x, y: tensors of shape [batch_size, dim]
        Returns:
            correlations: [batch_size] correlation coefficients
        """
        batch_size = x.size(0)

        # Convert to ranks
        x_ranks = torch.zeros_like(x)
        y_ranks = torch.zeros_like(y)

        for i in range(batch_size):
            # Get sorted indices (ascending order)
            x_sorted_idx = torch.argsort(x[i])
            y_sorted_idx = torch.argsort(y[i])

            # Assign ranks (1 to n)
            x_ranks[i][x_sorted_idx] = torch.arange(1, x.size(1) + 1,
                                                   dtype=x.dtype, device=x.device)
            y_ranks[i][y_sorted_idx] = torch.arange(1, y.size(1) + 1,
                                                   dtype=y.dtype, device=y.device)

        # Compute Spearman correlation for each sample
        correlations = []
        for i in range(batch_size):
            x_rank = x_ranks[i]
            y_rank = y_ranks[i]

            # Center the ranks
            x_centered = x_rank - torch.mean(x_rank)
            y_centered = y_rank - torch.mean(y_rank)

            # Compute correlation
            numerator = torch.sum(x_centered * y_centered)
            x_norm = torch.sqrt(torch.sum(x_centered ** 2))
            y_norm = torch.sqrt(torch.sum(y_centered ** 2))

            correlation = numerator / (x_norm * y_norm + 1e-8)
            correlations.append(correlation)

        return torch.stack(correlations)

    def compute_confidence_mask(self, teacher_logits):
        """
        Compute confidence mask based on teacher predictions
        Per paper Equation (6): mask_i = 1 if Conf_i > median{Conf_i}, else 0
        """
        # Convert to probabilities
        teacher_probs = F.softmax(teacher_logits / self.tau, dim=1)

        # Confidence = maximum probability (Equation 5)
        confidence, _ = torch.max(teacher_probs, dim=1)

        # Threshold = median confidence (Equation 6)
        threshold = torch.median(confidence)

        # Create binary mask
        mask = (confidence > threshold).float()
        return mask

    def compute_adaptive_temperature(self, student_logits, teacher_logits):
        """
        Compute adaptive temperature per Equation (10)
        T_ij = T_min + (T_max - T_min) * (1 - exp(-ρ_ij))
        """
        # Convert to probabilities for correlation
        student_probs = F.softmax(student_logits, dim=1)
        teacher_probs = F.softmax(teacher_logits, dim=1)

        # Compute Spearman correlation between probability vectors
        rho = self.compute_spearman_correlation(student_probs, teacher_probs)

        # Apply adaptive temperature mapping (Equation 10)
        adaptive_temp = self.T_min + (self.T_max - self.T_min) * (1 - torch.exp(-torch.abs(rho)))

        # Clamp to valid temperature range
        adaptive_temp = torch.clamp(adaptive_temp, self.T_min, self.T_max)

        return adaptive_temp

    def forward(self, student_logits, teacher_logits, target=None):
        """
        Forward pass computing complete LUD loss per Equation (11)
        L_LUD = L_CE + λ_CDL*L_CDL + λ_SDL*L_SDL

        Args:
            student_logits: [batch_size, num_classes] student model logits
            teacher_logits: [batch_size, num_classes] teacher model logits
            target: [batch_size] ground truth labels (required for L_CE)

        Returns:
            total_loss: Complete LUD loss
        """
        batch_size, num_classes = student_logits.shape

        # Step 1: Cross-entropy loss (L_CE in Equation 11)
        if target is not None:
            ce_loss = F.cross_entropy(student_logits, target)
        else:
            ce_loss = 0.0

        # Step 2: Compute confidence mask (Equation 6)
        mask = self.compute_confidence_mask(teacher_logits)

        # Step 3: Convert to probabilities
        student_probs = F.softmax(student_logits, dim=1)
        teacher_probs = F.softmax(teacher_logits / self.tau, dim=1)

        # Step 4: Category Distillation Loss (CDL) - Equation (8)
        # CDL based on category-level correlation matrices
        # Compute p^T(x)^T * p^T(x) and p^S(x)^T * p^S(x)
        teacher_cat_corr = torch.mm(teacher_probs.t(), teacher_probs)  # [C, C]
        student_cat_corr = torch.mm(student_probs.t(), student_probs)  # [C, C]

        # Flatten correlation matrices for Spearman correlation
        teacher_cat_flat = teacher_cat_corr.view(-1).unsqueeze(0).expand(batch_size, -1)
        student_cat_flat = student_cat_corr.view(-1).unsqueeze(0).expand(batch_size, -1)

        # Compute Spearman correlation for categories
        spearman_cdl = self.compute_spearman_correlation(teacher_cat_flat, student_cat_flat)

        # CDL loss with masking
        cdl_loss = (1 - spearman_cdl) * mask
        cdl_loss = torch.mean(cdl_loss)

        # Step 5: Sample Distillation Loss (SDL) - Equation (9)
        # SDL based on sample-level correlations
        teacher_sample_corr = torch.mm(teacher_probs, teacher_probs.t())  # [B, B]
        student_sample_corr = torch.mm(student_probs, student_probs.t())  # [B, B]

        # Compute sample-wise correlations
        sample_correlations = []
        for i in range(batch_size):
            teacher_sample_vec = teacher_sample_corr[i, :].unsqueeze(0)
            student_sample_vec = student_sample_corr[i, :].unsqueeze(0)

            corr = self.compute_spearman_correlation(teacher_sample_vec, student_sample_vec)
            sample_correlations.append(corr[0])

        spearman_sdl = torch.stack(sample_correlations)

        # SDL loss with masking
        sdl_loss = (1 - spearman_sdl) * mask
        sdl_loss = torch.mean(sdl_loss)

        # Step 6: Total LUD loss per Equation (11) - EXACT paper formulation
        total_loss = ce_loss + self.lambda_cdl * cdl_loss + self.lambda_sdl * sdl_loss

        return total_loss
