"""
Uncertainty-Aware Knowledge Distillation (UAKD)
Implementation compatible with RepDistiller framework
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class UncertaintyEstimator(nn.Module):
    """
    Uncertainty estimation using Monte Carlo Dropout
    """
    def __init__(self, model, method='mc_dropout', n_samples=10):
        super(UncertaintyEstimator, self).__init__()
        self.model = model
        self.method = method
        self.n_samples = n_samples

    def enable_dropout(self):
        """Enable dropout for MC sampling"""
        for m in self.model.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()

    def forward(self, x):
        """
        Compute predictive uncertainty
        Returns: predictions, epistemic_uncertainty, aleatoric_uncertainty, total_uncertainty
        """
        if self.method == 'mc_dropout':
            return self._mc_dropout_uncertainty(x)
        else:
            raise NotImplementedError(f"Method {self.method} not implemented")

    def _mc_dropout_uncertainty(self, x):
        """Monte Carlo Dropout uncertainty estimation"""
        # Store original training state
        original_training = self.model.training

        # Set model to train mode for MC sampling
        self.model.train()
        self.enable_dropout()

        predictions = []
        logits_list = []

        with torch.no_grad():
            for _ in range(self.n_samples):
                logits = self.model(x)
                logits_list.append(logits)
                predictions.append(F.softmax(logits, dim=1))

        # Restore original training state
        self.model.train(original_training)

        # Stack predictions
        predictions = torch.stack(predictions, dim=0)  # [n_samples, batch_size, n_classes]
        logits_stack = torch.stack(logits_list, dim=0)

        # Compute mean prediction
        mean_pred = torch.mean(predictions, dim=0)

        # Compute uncertainties
        # Epistemic uncertainty (model uncertainty)
        epistemic_unc = self._entropy(mean_pred)

        # Aleatoric uncertainty (data uncertainty)
        aleatoric_unc = torch.mean(torch.stack([self._entropy(pred) for pred in predictions], dim=0), dim=0)

        # Total uncertainty
        total_unc = epistemic_unc + aleatoric_unc

        # Return mean logits for consistency
        mean_logits = torch.mean(logits_stack, dim=0)

        return mean_logits, epistemic_unc, aleatoric_unc, total_unc

    def _entropy(self, probs):
        """Compute entropy for uncertainty estimation"""
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        return -torch.sum(probs * torch.log(probs + eps), dim=1)


class UncertaintyWeighting(nn.Module):
    """
    Uncertainty-based weighting functions
    """
    def __init__(self, weighting_type='exponential', beta=1.0, gamma=1.0, threshold=1.0):
        super(UncertaintyWeighting, self).__init__()
        self.weighting_type = weighting_type
        self.beta = beta
        self.gamma = gamma
        self.threshold = threshold

    def forward(self, total_unc, epistemic_unc=None, aleatoric_unc=None):
        """Compute uncertainty-based weights"""
        if self.weighting_type == 'exponential':
            return torch.exp(-self.beta * total_unc)
        elif self.weighting_type == 'sigmoid':
            return torch.sigmoid(-self.gamma * (total_unc - self.threshold))
        elif self.weighting_type == 'adaptive':
            # Multi-component weighting
            if epistemic_unc is None or aleatoric_unc is None:
                raise ValueError("Epistemic and aleatoric uncertainties required for adaptive weighting")
            w_epi = torch.exp(-self.beta * epistemic_unc)
            w_ale = torch.exp(-self.beta * aleatoric_unc)
            return 0.5 * w_epi + 0.5 * w_ale
        else:
            raise NotImplementedError(f"Weighting type {self.weighting_type} not implemented")


class AdaptiveTemperature(nn.Module):
    """
    Adaptive temperature scaling based on uncertainty
    """
    def __init__(self, base_temperature=4.0, eta=1.0, temp_type='linear'):
        super(AdaptiveTemperature, self).__init__()
        self.base_temperature = base_temperature
        self.eta = eta
        self.temp_type = temp_type

    def forward(self, uncertainty):
        """Compute adaptive temperature"""
        if self.temp_type == 'linear':
            return self.base_temperature + self.eta * uncertainty
        elif self.temp_type == 'log':
            return self.base_temperature + self.eta * torch.log(1 + uncertainty)
        elif self.temp_type == 'power':
            return self.base_temperature + self.eta * torch.pow(uncertainty, 0.5)
        else:
            raise NotImplementedError(f"Temperature type {self.temp_type} not implemented")


class UAKD(nn.Module):
    """
    Uncertainty-Aware Knowledge Distillation
    """
    def __init__(self, teacher_model, opt):
        super(UAKD, self).__init__()

        # Store teacher model
        self.teacher_model = teacher_model

        # Uncertainty estimation
        self.uncertainty_estimator = UncertaintyEstimator(
            teacher_model,
            method=getattr(opt, 'uncertainty_method', 'mc_dropout'),
            n_samples=getattr(opt, 'mc_samples', 10)
        )

        # Uncertainty weighting
        self.weighting_fn = UncertaintyWeighting(
            weighting_type=getattr(opt, 'weighting_type', 'exponential'),
            beta=getattr(opt, 'uncertainty_beta', 1.0),
            gamma=getattr(opt, 'uncertainty_gamma', 1.0),
            threshold=getattr(opt, 'uncertainty_threshold', 1.0)
        )

        # Adaptive temperature
        self.adaptive_temp = AdaptiveTemperature(
            base_temperature=getattr(opt, 'base_temperature', 4.0),
            eta=getattr(opt, 'eta', 1.0),
            temp_type=getattr(opt, 'temp_type', 'linear')
        )

        # Hyperparameters
        self.alpha_ce = getattr(opt, 'alpha_ce', 1.0)  # Cross-entropy weight
        self.alpha_kd = getattr(opt, 'alpha_kd', 1.0)  # KD weight
        self.alpha_cal = getattr(opt, 'alpha_cal', 0.1)  # Calibration weight
        self.use_selective = getattr(opt, 'use_selective', False)
        self.confidence_threshold = getattr(opt, 'confidence_threshold', 0.8)

    def forward(self, f_s, f_t, target, index=None, input_data=None):
        """
        Forward pass for UAKD loss computation

        Args:
            f_s: Student logits
            f_t: Teacher logits (not used directly, we recompute with uncertainty)
            target: Ground truth labels
            index: Sample indices (optional)
            input_data: Original input data for uncertainty estimation
        """
        # Get teacher predictions with uncertainty
        if input_data is not None:
            with torch.no_grad():
                teacher_logits, epistemic_unc, aleatoric_unc, total_unc = \
                    self.uncertainty_estimator(input_data)
        else:
            # Fallback: use teacher logits directly without uncertainty
            teacher_logits = f_t
            epistemic_unc = torch.ones(f_t.size(0)).to(f_t.device)
            aleatoric_unc = torch.ones(f_t.size(0)).to(f_t.device)
            total_unc = epistemic_unc + aleatoric_unc

        # Compute uncertainty-based weights
        weights = self.weighting_fn(total_unc, epistemic_unc, aleatoric_unc)

        # Compute adaptive temperature
        adaptive_temps = self.adaptive_temp(total_unc)

        # Task loss (Cross-entropy)
        loss_ce = F.cross_entropy(f_s, target)

        # Uncertainty-weighted KD loss
        loss_kd = self._compute_uncertainty_kd_loss(
            f_s, teacher_logits, weights, adaptive_temps
        )

        # Calibration loss (optional)
        loss_cal = self._compute_calibration_loss(f_s, teacher_logits, weights)

        # Selective knowledge transfer (optional)
        if self.use_selective:
            selection_mask = self._compute_selection_mask(
                teacher_logits, total_unc
            )
            loss_kd = loss_kd * selection_mask
            loss_cal = loss_cal * selection_mask

        # Combine losses
        total_loss = (self.alpha_ce * loss_ce +
                     self.alpha_kd * loss_kd.mean() +
                     self.alpha_cal * loss_cal.mean())

        return total_loss

    def _compute_uncertainty_kd_loss(self, student_logits, teacher_logits, weights, temps):
        """Compute uncertainty-weighted KD loss"""
        batch_size = student_logits.size(0)
        kd_losses = []

        for i in range(batch_size):
            temp = temps[i].item()
            weight = weights[i].item()

            # Apply temperature scaling
            s_soft = F.softmax(student_logits[i:i+1] / temp, dim=1)
            t_soft = F.softmax(teacher_logits[i:i+1] / temp, dim=1)

            # KL divergence loss
            kl_loss = F.kl_div(
                F.log_softmax(student_logits[i:i+1] / temp, dim=1),
                t_soft,
                reduction='batchmean'
            )

            # Weight by uncertainty and temperature
            weighted_loss = weight * (temp ** 2) * kl_loss
            kd_losses.append(weighted_loss)

        return torch.stack(kd_losses)

    def _compute_calibration_loss(self, student_logits, teacher_logits, weights):
        """Compute calibration loss"""
        # Simple MSE between softmax outputs
        s_probs = F.softmax(student_logits, dim=1)
        t_probs = F.softmax(teacher_logits, dim=1)

        cal_loss = F.mse_loss(s_probs, t_probs, reduction='none').sum(dim=1)

        # Weight by uncertainty
        weighted_cal_loss = weights * cal_loss

        return weighted_cal_loss

    def _compute_selection_mask(self, teacher_logits, total_unc):
        """Compute selection mask for selective knowledge transfer"""
        # Get teacher confidence
        teacher_probs = F.softmax(teacher_logits, dim=1)
        max_confidence, _ = torch.max(teacher_probs, dim=1)

        # Create selection criteria
        confidence_mask = max_confidence > self.confidence_threshold
        uncertainty_mask = total_unc < torch.median(total_unc)  # Below median uncertainty

        # Combine masks
        selection_mask = (confidence_mask & uncertainty_mask).float()

        return selection_mask


class UAKDConfig:
    """Configuration class for UAKD hyperparameters"""
    def __init__(self):
        # Uncertainty estimation
        self.uncertainty_method = 'mc_dropout'
        self.mc_samples = 10

        # Weighting function
        self.weighting_type = 'exponential'  # 'exponential', 'sigmoid', 'adaptive'
        self.uncertainty_beta = 1.0
        self.uncertainty_gamma = 1.0
        self.uncertainty_threshold = 1.0

        # Adaptive temperature
        self.base_temperature = 4.0
        self.eta = 1.0
        self.temp_type = 'linear'  # 'linear', 'log', 'power'

        # Loss weights
        self.alpha_ce = 1.0
        self.alpha_kd = 1.0
        self.alpha_cal = 0.1

        # Selective transfer
        self.use_selective = False
        self.confidence_threshold = 0.8
