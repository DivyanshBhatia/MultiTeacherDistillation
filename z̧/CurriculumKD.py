"""
TF*IDF Curriculum Knowledge Distillation for RepDistiller
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np


class TFIDFCurriculumKD(nn.Module):
    """Two-stage curriculum based on TF*IDF difficulty scores"""

    def __init__(self, tfidf_csv_path, total_epochs=240,
                 curriculum_schedule='two_stage', stage1_ratio=0.75,
                 easy_percentile=90, temperature=4.0):
        super(TFIDFCurriculumKD, self).__init__()

        self.total_epochs = total_epochs
        self.curriculum_schedule = curriculum_schedule
        self.stage1_epochs = int(total_epochs * stage1_ratio)
        self.temperature = temperature
        self.current_epoch = 0

        # Load TF*IDF scores
        print(f"Loading TF*IDF scores from {tfidf_csv_path}")
        df = pd.read_csv(tfidf_csv_path)
        self.tfidf_scores = torch.FloatTensor(df['tfidf_score'].values)

        # Compute difficulty threshold
        self.easy_threshold = torch.quantile(self.tfidf_scores, easy_percentile / 100.0)

        print(f"Curriculum KD: Stage1={self.stage1_epochs}/{total_epochs}, "
              f"Easy threshold (p{easy_percentile})={self.easy_threshold:.6f}")

    def set_epoch(self, epoch):
        """Called at the start of each epoch"""
        self.current_epoch = epoch

    def forward(self, y_s, y_t, target=None, index=None):
        """
        Args:
            y_s: Student logits
            y_t: Teacher logits
            target: Ground truth labels (not used, for interface compatibility)
            index: Sample indices
        """
        # Get curriculum mask
        if index is not None:
            batch_tfidf = self.tfidf_scores[index.cpu()].to(y_s.device)

            if self.current_epoch < self.stage1_epochs:
                # Stage 1: Only easy examples
                mask = (batch_tfidf <= self.easy_threshold).float()
            else:
                # Stage 2: All examples
                mask = torch.ones_like(batch_tfidf)

            # If no samples pass curriculum, use all samples
            if mask.sum() == 0:
                mask = torch.ones_like(batch_tfidf)
        else:
            # No indices provided, use all samples
            mask = torch.ones(y_s.size(0), device=y_s.device)

        # Standard KL divergence
        p_s = F.log_softmax(y_s / self.temperature, dim=1)
        p_t = F.softmax(y_t / self.temperature, dim=1)
        kl_div = F.kl_div(p_s, p_t, reduction='none').sum(dim=1)

        # Apply curriculum mask
        masked_loss = (mask * kl_div).sum() / (mask.sum() + 1e-8)

        # Temperature scaling
        loss = masked_loss * (self.temperature ** 2)

        return loss
