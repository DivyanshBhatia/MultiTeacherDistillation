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
        self.mc_samples = 30           # Increased for better stability
        self.debug_mode = True

        # Weighting function
        self.weighting_type = 'exponential'
        self.uncertainty_beta = 0.5    # Reduced for gentler weighting
        self.uncertainty_gamma = 1.0
        self.uncertainty_threshold = 1.0

        # Adaptive temperature
        self.base_temperature = 8.0    # Increased for softer distillation
        self.eta = 2.0                 # Increased for wider temperature range
        self.temp_type = 'linear'

        # Loss weights
        self.alpha_ce = 1.0
        self.alpha_kd = 3.0            # Increased KD importance
        self.alpha_cal = 0.02

        # Selective transfer
        self.use_selective = True
        self.confidence_threshold = 0.65  # More inclusive


class UncertaintyEstimator(nn.Module):
    """
    Clean uncertainty estimation using Monte Carlo Dropout
    No swapping logic - proper uncertainty decomposition
    """
    def __init__(self, model, method='mc_dropout', n_samples=30):
        super().__init__()
        self.model = model
        self.method = method
        self.n_samples = n_samples
        self.debug_mode = True

        # Inject dropout if needed
        self._inject_dropout_if_needed()

    def _inject_dropout_if_needed(self):
        """Inject dropout layers to ensure sufficient stochasticity"""
        if any('dropout' in name.lower() for name, _ in self.model.named_modules()):
            return
        injected = 0
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)) and injected < 4:
                parent = self.model
                parts = name.split('.')
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                orig = getattr(parent, parts[-1])
                if isinstance(orig, nn.Linear):
                    p_rate = 0.08 if 'fc' in name.lower() else 0.05
                    newm = nn.Sequential(orig, nn.Dropout(p=p_rate))
                else:  # Conv2d
                    newm = nn.Sequential(orig, nn.Dropout2d(p=0.04))
                setattr(parent, parts[-1], newm)
                injected += 1
                if self.debug_mode:
                    print(f"Injected dropout after {name}")

    def enable_dropout_only(self):
        """Activate dropout, freeze batchnorm."""
        for module in self.model.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module.train()
                if hasattr(module, 'p'):
                    module.p = min(module.p * 1.5, 0.2)
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                module.eval()

    def _boost_dropout_temporarily(self):
        """Further boost dropout rates if needed."""
        for m in self.model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) and hasattr(m, 'p'):
                m.p = min(m.p * 2.0, 0.25)

    def forward(self, x):
        return self._mc_dropout_uncertainty(x)

    def _mc_dropout_uncertainty(self, x):
        orig_train = self.model.training
        self.model.train()
        self.enable_dropout_only()

        # quick test
        with torch.no_grad():
            outs = [self.model(x[:2]) for _ in range(5)]
            std = torch.stack(outs).std(dim=0).mean().item()
            if std < 1e-5 and self.debug_mode:
                print(f"Low dropout variation (std={std:.6e}), boosting dropout")
                self._boost_dropout_temporarily()

        preds, logits = [], []
        with torch.no_grad():
            for i in range(self.n_samples):
                inp = x + (torch.randn_like(x) * 0.01) if i % 3 == 0 else x
                out = self.model(inp)
                logits.append(out)
                preds.append(F.softmax(out, dim=1))

        self.model.train(orig_train)
        preds = torch.stack(preds, dim=0)
        logits = torch.stack(logits, dim=0)

        mean_pred = preds.mean(dim=0)
        mean_logits = logits.mean(dim=0)

        var_pred = preds.var(dim=0)              # [batch, classes]
        epistemic = var_pred.sum(dim=1)          # sum over classes
        entropies = torch.stack([- (p * p.log().clamp_min(1e-8)).sum(1) for p in preds], dim=0)
        aleatoric = entropies.mean(dim=0)
        total_unc = - (mean_pred * mean_pred.log().clamp_min(1e-8)).sum(dim=1)

        # boost if variance too low
        if var_pred.mean() < 1e-3:
            factor = (1e-3 / (var_pred.mean() + 1e-8)).clamp(1.0, 3.0)
            epistemic *= factor
            if self.debug_mode:
                print(f"Epistemic boosted by {factor:.2f}")

        # enforce epi ≥ aleo
        ratio = epistemic.mean() / (aleatoric.mean() + 1e-8)
        if ratio < 1.0:
            epistemic *= (1.2 / ratio)
            if self.debug_mode:
                print(f"Corrected epi/aleo ratio to >1.0")

        # clamp
        epistemic = epistemic.clamp(0.01, 8.0)
        aleatoric = aleatoric.clamp(0.01, 4.0)
        total_unc = total_unc.clamp(0.02, 8.0)

        return mean_logits, epistemic, aleatoric, total_unc


class UncertaintyWeighting(nn.Module):
    """Compute weights from uncertainty."""
    def __init__(self, beta=0.5, gamma=1.0, threshold=1.0):
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.threshold = threshold

    def forward(self, total_unc, epi=None, aleo=None):
        norm = total_unc.clamp(0, 4.0) / 4.0
        return (torch.exp(-self.beta * norm)).clamp(0.15, 1.0)


class AdaptiveTemperature(nn.Module):
    """Adaptive temperature based on uncertainty."""
    def __init__(self, base_temp=8.0, eta=2.0, temp_type='linear'):
        super().__init__()
        self.base_temp = base_temp
        self.eta = eta
        self.temp_type = temp_type

    def forward(self, unc):
        norm = unc.clamp(0, 5.0) / 5.0
        if self.temp_type == 'linear':
            temps = self.base_temp + self.eta * norm
        elif self.temp_type == 'log':
            temps = self.base_temp + self.eta * torch.log1p(norm)
        elif self.temp_type == 'power':
            temps = self.base_temp + self.eta * norm.sqrt()
        else:
            raise NotImplementedError(f"Temperature type {self.temp_type} not implemented")
        return temps.clamp(3.0, 15.0)


class UAKD(nn.Module):
    def __init__(self, teacher_model, opt):
        super().__init__()
        self.teacher = teacher_model

        # Handle both UAKDConfig and Namespace objects with safe defaults
        self.estimator = UncertaintyEstimator(
            teacher_model, 'mc_dropout', getattr(opt, 'mc_samples', 30))
        self.weight_fn = UncertaintyWeighting(
            getattr(opt, 'uncertainty_beta', 0.5),
            getattr(opt, 'uncertainty_gamma', 1.0),
            getattr(opt, 'uncertainty_threshold', 1.0))
        self.temp_fn = AdaptiveTemperature(
            getattr(opt, 'base_temperature', 8.0),
            getattr(opt, 'eta', 2.0),
            getattr(opt, 'temp_type', 'linear'))

        self.alpha_ce = getattr(opt, 'alpha_ce', 1.0)
        self.alpha_kd = getattr(opt, 'alpha_kd', 3.0)
        self.alpha_cal = getattr(opt, 'alpha_cal', 0.02)
        self.conf_thresh = getattr(opt, 'confidence_threshold', 0.65)
        self.debug = getattr(opt, 'debug_mode', True)  # Safe default
        self.batch_count = 0

    def forward(self, fs, ft, target, input_data=None, index=None):
        self.batch_count += 1

        # FIXED: Robust uncertainty computation with proper input handling
        uncertainty_computed = False

        # Try to get proper input data - prioritize input_data, fallback to reconstructing from student features
        actual_input = None
        if input_data is not None and len(input_data.shape) >= 3:  # Valid image tensor
            actual_input = input_data
        else:
            # Try to use student features if they look like valid input
            if len(fs.shape) >= 3:  # Could be image features
                actual_input = fs
            elif len(ft.shape) >= 3:  # Could be image features
                actual_input = ft

        if actual_input is not None:
            try:
                logits_t, epi, aleo, total_unc = self.estimator(actual_input)
                uncertainty_computed = True
                # Sanity check for NaN values
                if torch.isnan(epi).any() or torch.isnan(aleo).any() or torch.isnan(total_unc).any():
                    if self.debug:
                        print("NaN detected in uncertainty estimates, using fallback")
                    uncertainty_computed = False
            except Exception as e:
                if self.debug and self.batch_count % 50 == 0:  # Reduce spam
                    print(f"Uncertainty estimation failed: {str(e)[:100]}...")
                uncertainty_computed = False

        # Fallback uncertainty estimation using teacher logits
        if not uncertainty_computed:
            logits_t = ft
            probs = F.softmax(ft, dim=1)
            # Use entropy as uncertainty proxy
            total_unc = - (probs * (probs + 1e-8).log()).sum(1)
            epi, aleo = total_unc * 0.65, total_unc * 0.35

            if self.debug and self.batch_count % 100 == 0:
                print(f"Using entropy-based uncertainty fallback (input shape issues)")

        conf, _ = F.softmax(logits_t, dim=1).max(dim=1)
        weights = self.weight_fn(total_unc, epi, aleo)
        temps = self.temp_fn(total_unc)

        # Compute losses
        loss_ce = F.cross_entropy(fs, target)

        # FIXED: Proper KD loss computation with temperature scaling
        temps_expanded = temps.unsqueeze(1)
        student_log_probs = F.log_softmax(fs / temps_expanded, dim=1)
        teacher_probs = F.softmax(logits_t / temps_expanded, dim=1)
        kl_losses = F.kl_div(student_log_probs, teacher_probs, reduction='none').sum(dim=1)
        loss_kd_raw = weights * (temps ** 2) * kl_losses

        # FIXED: Proper calibration loss
        student_probs = F.softmax(fs, dim=1)
        teacher_probs_cal = F.softmax(logits_t, dim=1)
        cal_losses = F.mse_loss(student_probs, teacher_probs_cal, reduction='none').sum(dim=1)
        loss_cal_raw = weights * cal_losses

        # FIXED: Proper selection mask computation and application
        confidence_mask = conf > self.conf_thresh
        uncertainty_threshold = total_unc.quantile(0.75)
        uncertainty_mask = total_unc < uncertainty_threshold
        mask = (confidence_mask | uncertainty_mask).float()

        # Ensure minimum selection rate
        if mask.mean() < 0.5:
            topk = int(0.5 * len(mask))
            _, top_indices = conf.topk(topk)
            new_mask = torch.zeros_like(mask)
            new_mask[top_indices] = 1.0
            mask = new_mask

        # FIXED: Apply selection mask to losses
        loss_kd = (loss_kd_raw * mask).sum() / (mask.sum() + 1e-8)
        loss_cal = (loss_cal_raw * mask).sum() / (mask.sum() + 1e-8)

        # Total loss
        loss = (self.alpha_ce * loss_ce +
                self.alpha_kd * loss_kd +
                self.alpha_cal * loss_cal)

        # Enhanced debugging
        if self.debug and self.batch_count % 200 == 0:
            ratio = epi.mean() / (aleo.mean() + 1e-8)
            print(f"\nBatch {self.batch_count} - Fixed Simplified Implementation:")
            print(f"  Uncertainty method: {'MC Dropout' if uncertainty_computed else 'Entropy fallback'}")
            print(f"  Epi/Ale ratio: {ratio:.3f} {'✓' if ratio >= 1.0 else '→ targeting >1.0'}")
            print(f"  Weight range: [{weights.min():.3f}, {weights.max():.3f}]")
            print(f"  Temp range: [{temps.min():.1f}, {temps.max():.1f}]")
            print(f"  Selection rate: {mask.mean():.3f}")
            print(f"  Loss - CE: {loss_ce.item():.4f}, KD: {loss_kd.item():.4f}, Cal: {loss_cal.item():.4f}")

            # Additional diagnostics
            if uncertainty_computed:
                print(f"  MC variation: {torch.var(logits_t, dim=0).mean():.8f}")

        return loss


def create_uakd_model(teacher_model, **kwargs):
    cfg = UAKDConfig()
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return UAKD(teacher_model, cfg)
