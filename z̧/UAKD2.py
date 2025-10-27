"""
Fixed Uncertainty-Aware Knowledge Distillation (UAKD)
Corrected uncertainty estimation and proper MC Dropout implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional

class UAKDConfig:
    """Configuration class for UAKD hyperparameters"""
    def __init__(self):
        # Uncertainty estimation
        self.uncertainty_method = 'mc_dropout'
        self.mc_samples = 12
        self.debug_mode = True

        # Weighting function
        self.weighting_type = 'exponential'
        self.uncertainty_beta = 1.2
        self.uncertainty_gamma = 1.0
        self.uncertainty_threshold = 1.0

        # Adaptive temperature
        self.base_temperature = 4.0
        self.eta = 1.5
        self.temp_type = 'linear'

        # Loss weights
        self.alpha_ce = 1.0
        self.alpha_kd = 1.0
        self.alpha_cal = 0.05

        # Selective transfer
        self.use_selective = True
        self.confidence_threshold = 0.8
class UncertaintyEstimator(nn.Module):
    """
    FIXED: Proper uncertainty estimation using Monte Carlo Dropout
    """
    def __init__(self, model, method='mc_dropout', n_samples=12):
        super(UncertaintyEstimator, self).__init__()
        self.model = model
        self.method = method
        self.n_samples = n_samples
        self.debug_mode = True

        # CRITICAL FIX: Add dropout layers if model doesn't have them
        self.dropout_injected = self._inject_dropout_if_needed()

    def _inject_dropout_if_needed(self):
        """Inject dropout layers if the model doesn't have any"""
        has_dropout = any('dropout' in name.lower() for name, _ in self.model.named_modules())

        if not has_dropout:
            print("WARNING: Teacher model has no dropout layers. Injecting dropout for uncertainty estimation.")
            # Add dropout to specific layer types
            injected = False
            for name, module in self.model.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    # Wrap the module with dropout
                    parent = self.model
                    names = name.split('.')
                    for n in names[:-1]:
                        parent = getattr(parent, n)

                    original_module = getattr(parent, names[-1])

                    # Create a sequential block with dropout
                    if isinstance(original_module, nn.Linear):
                        new_module = nn.Sequential(
                            original_module,
                            nn.Dropout(p=0.1)  # Conservative dropout rate
                        )
                    elif isinstance(original_module, nn.Conv2d):
                        new_module = nn.Sequential(
                            original_module,
                            nn.Dropout2d(p=0.05)  # Lower rate for conv layers
                        )

                    setattr(parent, names[-1], new_module)
                    injected = True
                    if self.debug_mode:
                        print(f"Injected dropout after {name}")

                    # Only inject a few dropout layers to avoid over-regularization
                    if injected and 'fc' in name.lower():  # Stop after FC layers
                        break

            return injected
        else:
            if self.debug_mode:
                dropout_layers = [name for name, _ in self.model.named_modules() if 'dropout' in name.lower()]
                print(f"Found existing dropout layers: {dropout_layers}")
            return False

    def enable_dropout_only(self):
        """Enable only dropout layers while keeping BatchNorm in eval mode"""
        for module in self.model.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module.train()
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                module.eval()
            # For Sequential modules containing dropout, handle appropriately
            elif isinstance(module, nn.Sequential):
                for submodule in module:
                    if isinstance(submodule, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                        submodule.train()
                    elif isinstance(submodule, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                        submodule.eval()

    def forward(self, x):
        """
        FIXED: Proper uncertainty computation with working MC Dropout
        """
        if self.method == 'mc_dropout':
            return self._mc_dropout_uncertainty_fixed(x)
        else:
            raise NotImplementedError(f"Method {self.method} not implemented")

    def _mc_dropout_uncertainty_fixed(self, x):
        """FIXED: MC dropout uncertainty estimation that actually works"""
        original_training = self.model.training

        # CRITICAL: Set model to train mode and enable dropouts
        self.model.train()
        self.enable_dropout_only()

        predictions = []
        logits_list = []

        # Test if dropout is actually working
        test_outputs = []
        with torch.no_grad():
            for i in range(3):  # Quick test
                test_out = self.model(x[:1])  # Single sample test
                test_outputs.append(test_out)

        # Check if outputs are actually different
        if len(test_outputs) > 1:
            output_std = torch.stack(test_outputs).std(dim=0).mean().item()
            if output_std < 1e-6:
                print(f"WARNING: MC Dropout not working properly. Output std: {output_std}")
                print("Falling back to gradient-based uncertainty estimation")
                return self._gradient_based_uncertainty_fallback(x)

        # Actual MC sampling
        with torch.no_grad():
            for i in range(self.n_samples):
                logits = self.model(x)
                logits_list.append(logits.clone())
                predictions.append(F.softmax(logits, dim=1).clone())

        # Restore original training state
        self.model.train(original_training)

        if len(predictions) == 0:
            raise RuntimeError("No valid MC samples generated")

        # Stack predictions
        predictions = torch.stack(predictions, dim=0)  # [n_samples, batch_size, n_classes]
        logits_stack = torch.stack(logits_list, dim=0)

        # Compute mean prediction and logits
        mean_pred = torch.mean(predictions, dim=0)
        mean_logits = torch.mean(logits_stack, dim=0)

        # FIXED: Proper uncertainty decomposition
        # Total uncertainty: entropy of mean prediction
        total_unc = self._entropy(mean_pred)

        # Aleatoric uncertainty: expected entropy of individual predictions
        individual_entropies = torch.stack([self._entropy(pred) for pred in predictions], dim=0)
        aleatoric_unc = torch.mean(individual_entropies, dim=0)

        # Epistemic uncertainty: total uncertainty minus aleatoric uncertainty
        epistemic_unc = total_unc - aleatoric_unc

        # Ensure non-negative epistemic uncertainty
        epistemic_unc = torch.clamp(epistemic_unc, min=0.0)

        # Verify uncertainty computation is working
        if self.debug_mode and torch.rand(1) < 0.01:
            pred_var = torch.var(predictions, dim=0).mean(dim=1).mean().item()
            print(f"MC Stats - Prediction variance: {pred_var:.6f}, "
                  f"Total unc: {total_unc.mean():.4f}, "
                  f"Epistemic: {epistemic_unc.mean():.4f}, "
                  f"Aleatoric: {aleatoric_unc.mean():.4f}")

        return mean_logits, epistemic_unc, aleatoric_unc, total_unc

    def _gradient_based_uncertainty_fallback(self, x):
        """Fallback uncertainty estimation using gradients"""
        x_grad = x.clone().detach().requires_grad_(True)

        # Forward pass
        logits = self.model(x_grad)
        probs = F.softmax(logits, dim=1)

        # Compute gradients for uncertainty estimation
        grad_uncertainty = torch.zeros(x.size(0), device=x.device)

        try:
            for i in range(min(logits.size(1), 5)):  # Limit classes to avoid memory issues
                if x_grad.grad is not None:
                    x_grad.grad.zero_()

                class_output = logits[:, i].sum()
                grad = torch.autograd.grad(class_output, x_grad,
                                         retain_graph=True, create_graph=False)[0]
                grad_norm = grad.view(grad.size(0), -1).norm(dim=1)
                grad_uncertainty += grad_norm
        except Exception as e:
            print(f"Gradient computation failed: {e}")
            # Ultimate fallback: use prediction entropy
            grad_uncertainty = self._entropy(probs)

        entropy_unc = self._entropy(probs)

        # Return in expected format
        return logits.detach(), grad_uncertainty * 0.5, entropy_unc * 0.5, entropy_unc

    def _entropy(self, probs):
        """Compute entropy with numerical stability"""
        eps = 1e-8
        return -torch.sum(probs * torch.log(probs + eps), dim=1)


class UncertaintyWeighting(nn.Module):
    """
    Enhanced uncertainty-based weighting functions
    """
    def __init__(self, weighting_type='exponential', beta=1.2, gamma=1.0, threshold=1.0):
        super(UncertaintyWeighting, self).__init__()
        self.weighting_type = weighting_type
        self.beta = beta
        self.gamma = gamma
        self.threshold = threshold

    def forward(self, total_unc, epistemic_unc=None, aleatoric_unc=None):
        """Compute uncertainty-based weights"""
        if self.weighting_type == 'exponential':
            weights = torch.exp(-self.beta * torch.clamp(total_unc, 0.0, 5.0))

        elif self.weighting_type == 'sigmoid':
            weights = torch.sigmoid(-self.gamma * (total_unc - self.threshold))

        elif self.weighting_type == 'adaptive':
            if epistemic_unc is None or aleatoric_unc is None:
                raise ValueError("Epistemic and aleatoric uncertainties required")

            # Weight epistemic uncertainty more heavily
            w_epi = torch.exp(-self.beta * torch.clamp(epistemic_unc, 0.0, 3.0))
            w_ale = torch.exp(-self.beta * 0.5 * torch.clamp(aleatoric_unc, 0.0, 3.0))
            weights = 0.7 * w_epi + 0.3 * w_ale

        else:
            raise NotImplementedError(f"Weighting type {self.weighting_type} not implemented")

        # Ensure reasonable weight range
        return torch.clamp(weights, 0.01, 1.0)


class AdaptiveTemperature(nn.Module):
    """
    Adaptive temperature scaling based on uncertainty
    """
    def __init__(self, base_temperature=4.0, eta=1.5, temp_type='linear'):
        super(AdaptiveTemperature, self).__init__()
        self.base_temperature = base_temperature
        self.eta = eta
        self.temp_type = temp_type

    def forward(self, uncertainty):
        """Compute adaptive temperature"""
        if self.temp_type == 'linear':
            temps = self.base_temperature + self.eta * uncertainty
        elif self.temp_type == 'log':
            temps = self.base_temperature + self.eta * torch.log(1 + uncertainty)
        elif self.temp_type == 'power':
            temps = self.base_temperature + self.eta * torch.pow(torch.clamp(uncertainty, 0.0, 5.0), 0.5)
        else:
            raise NotImplementedError(f"Temperature type {self.temp_type} not implemented")

        return torch.clamp(temps, 1.0, 10.0)


class UAKD(nn.Module):
    """
    FIXED: Uncertainty-Aware Knowledge Distillation with proper uncertainty estimation
    """
    def __init__(self, teacher_model, opt):
        super(UAKD, self).__init__()

        self.teacher_model = teacher_model
        self.debug_mode = getattr(opt, 'debug_mode', True)
        self.batch_count = 0

        # FIXED: Proper uncertainty estimation
        self.uncertainty_estimator = UncertaintyEstimator(
            teacher_model,
            method=getattr(opt, 'uncertainty_method', 'mc_dropout'),
            n_samples=getattr(opt, 'mc_samples', 12)
        )

        self.weighting_fn = UncertaintyWeighting(
            weighting_type=getattr(opt, 'weighting_type', 'exponential'),
            beta=getattr(opt, 'uncertainty_beta', 1.2),
            gamma=getattr(opt, 'uncertainty_gamma', 1.0),
            threshold=getattr(opt, 'uncertainty_threshold', 1.0)
        )

        self.adaptive_temp = AdaptiveTemperature(
            base_temperature=getattr(opt, 'base_temperature', 4.0),
            eta=getattr(opt, 'eta', 1.5),
            temp_type=getattr(opt, 'temp_type', 'linear')
        )

        # Hyperparameters
        self.alpha_ce = getattr(opt, 'alpha_ce', 1.0)
        self.alpha_kd = getattr(opt, 'alpha_kd', 1.0)
        self.alpha_cal = getattr(opt, 'alpha_cal', 0.05)
        self.use_selective = getattr(opt, 'use_selective', True)
        self.confidence_threshold = getattr(opt, 'confidence_threshold', 0.8)

    def forward(self, f_s, f_t, target, index=None, input_data=None):
        """
        FIXED: Forward pass with guaranteed uncertainty computation
        """
        self.batch_count += 1
        batch_size = f_s.size(0)

        # ALWAYS compute uncertainty from input data
        uncertainty_computed = False

        if input_data is not None:
            try:
                with torch.no_grad():
                    teacher_logits, epistemic_unc, aleatoric_unc, total_unc = \
                        self.uncertainty_estimator(input_data)
                uncertainty_computed = True

                # Verify uncertainty values are reasonable
                if epistemic_unc.mean() < 1e-6:
                    print(f"WARNING: Very low epistemic uncertainty: {epistemic_unc.mean():.8f}")

            except Exception as e:
                print(f"Uncertainty computation failed: {e}")
                uncertainty_computed = False

        # Fallback if uncertainty computation failed
        if not uncertainty_computed:
            teacher_logits = f_t
            teacher_probs = F.softmax(f_t, dim=1)
            # Use prediction entropy as uncertainty proxy
            total_unc = -torch.sum(teacher_probs * torch.log(teacher_probs + 1e-8), dim=1)
            epistemic_unc = total_unc * 0.6  # Assume most uncertainty is epistemic
            aleatoric_unc = total_unc * 0.4

            if self.debug_mode and self.batch_count % 100 == 0:
                print(f"Using entropy-based uncertainty fallback")

        # Rest of the computation remains the same
        teacher_probs = F.softmax(teacher_logits, dim=1)
        teacher_confidence, _ = torch.max(teacher_probs, dim=1)

        weights = self.weighting_fn(total_unc, epistemic_unc, aleatoric_unc)
        adaptive_temps = self.adaptive_temp(total_unc)

        loss_ce = F.cross_entropy(f_s, target)
        loss_kd = self._compute_uncertainty_kd_loss_vectorized(
            f_s, teacher_logits, weights, adaptive_temps
        )
        loss_cal = self._compute_calibration_loss(f_s, teacher_logits, weights)

        #if self.use_selective:
        selection_mask = self._compute_selection_mask(
            teacher_logits, total_unc, teacher_confidence
        )
        loss_kd = loss_kd * selection_mask
        loss_cal = loss_cal * selection_mask
        #else:
            #selection_mask = torch.ones_like(weights)

        total_loss = (self.alpha_ce * loss_ce +
                     self.alpha_kd * loss_kd.mean() +
                     self.alpha_cal * loss_cal.mean())

        # Enhanced debugging
        if self.debug_mode and self.batch_count % 200 == 0:
            print(f"\nBatch {self.batch_count} - FIXED Implementation:")
            print(f"  Uncertainty computed: {uncertainty_computed}")
            print(f"  Epistemic unc: {epistemic_unc.mean():.6f} ± {epistemic_unc.std():.6f}")
            print(f"  Aleatoric unc: {aleatoric_unc.mean():.6f} ± {aleatoric_unc.std():.6f}")
            print(f"  Total unc: {total_unc.mean():.6f} ± {total_unc.std():.6f}")
            print(f"  Weight range: [{weights.min():.4f}, {weights.max():.4f}]")
            print(f"  Temp range: [{adaptive_temps.min():.4f}, {adaptive_temps.max():.4f}]")
            print(f"  Selection rate: {selection_mask.mean():.4f}")
            print(f"  Loss - CE: {loss_ce.item():.4f}, KD: {loss_kd.mean().item():.4f}, Cal: {loss_cal.mean().item():.4f}")

        return total_loss

    def _compute_uncertainty_kd_loss_vectorized(self, student_logits, teacher_logits, weights, temps):
        """Vectorized uncertainty-weighted KD loss"""
        temps_expanded = temps.unsqueeze(1)
        s_log_probs = F.log_softmax(student_logits / temps_expanded, dim=1)
        t_probs = F.softmax(teacher_logits / temps_expanded, dim=1)
        kl_losses = F.kl_div(s_log_probs, t_probs, reduction='none').sum(dim=1)
        return weights * (temps ** 2) * kl_losses

    def _compute_calibration_loss(self, student_logits, teacher_logits, weights):
        """Enhanced calibration loss"""
        s_probs = F.softmax(student_logits, dim=1)
        t_probs = F.softmax(teacher_logits, dim=1)
        cal_loss = F.mse_loss(s_probs, t_probs, reduction='none').sum(dim=1)
        return weights * cal_loss

    def _compute_selection_mask(self, teacher_logits, total_unc, teacher_confidence):
        """Selection mask for knowledge transfer"""
        confidence_mask = teacher_confidence > self.confidence_threshold
        #uncertainty_mask = total_unc < torch.quantile(total_unc, 0.7)
        #selection_mask = (confidence_mask & uncertainty_mask).float()

        confidence_mask = teacher_confidence > self.confidence_threshold
        uncertainty_threshold = torch.quantile(total_unc, 0.7)
        uncertainty_mask = total_unc < uncertainty_threshold
        #selection_mask = (confidence_mask | uncertainty_mask).float()

        # DEBUG: Print actual values
        #print(f"Confidence > {self.confidence_threshold}: {confidence_mask.float().mean():.4f}")
        #print(f"Uncertainty < {uncertainty_threshold:.4f}: {uncertainty_mask.float().mean():.4f}")
        #print(f"Teacher conf range: [{teacher_confidence.min():.4f}, {teacher_confidence.max():.4f}]")
        #print(f"Uncertainty range: [{total_unc.min():.4f}, {total_unc.max():.4f}]")

        selection_mask = (confidence_mask & uncertainty_mask).float()
        #print(f"Combined mask rate: {selection_mask.mean():.4f}")

        # Ensure minimum selection rate
        if selection_mask.mean() < 0.3:
            _, top_indices = torch.topk(teacher_confidence,
                                      max(1, int(len(teacher_confidence) * 0.3)))
            fallback_mask = torch.zeros_like(selection_mask)
            fallback_mask[top_indices] = 1.0
            selection_mask = fallback_mask

        return selection_mask


# Usage with the fixed implementation
def create_fixed_uakd_model(teacher_model, **kwargs):
    """Create UAKD model with fixed uncertainty estimation"""
    class FixedConfig:
        def __init__(self):
            self.uncertainty_method = 'mc_dropout'
            self.mc_samples = 12
            self.debug_mode = True
            self.weighting_type = 'exponential'
            self.uncertainty_beta = 1.2
            self.base_temperature = 4.0
            self.eta = 1.5
            self.alpha_ce = 1.0
            self.alpha_kd = 1.0
            self.alpha_cal = 0.05
            self.use_selective = True
            self.confidence_threshold = 0.8

    config = FixedConfig()
    for key, value in kwargs.items():
        setattr(config, key, value)

    return UAKD(teacher_model, config)
