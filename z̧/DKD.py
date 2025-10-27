"""
DKD (Decoupled Knowledge Distillation) Loss for RepDistiller
Integrates DKD from mdistiller into RepDistiller framework
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DKDLoss(nn.Module):
    """Decoupled Knowledge Distillation Loss - FIXED"""

    def __init__(self, alpha=1.0, beta=8.0, temperature=4.0, warmup=20):
        super(DKDLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature
        self.warmup = warmup

    def forward(self, logits_student, logits_teacher, target, epoch=1):
        gt_mask = self._get_gt_mask(logits_student, target)
        other_mask = self._get_other_mask(logits_student, target)

        # TCKD - uses cat_mask to create 2D distributions
        pred_student = F.softmax(logits_student / self.temperature, dim=1)
        pred_teacher = F.softmax(logits_teacher / self.temperature, dim=1)
        pred_student = cat_mask(pred_student, gt_mask, other_mask)
        pred_teacher = cat_mask(pred_teacher, gt_mask, other_mask)
        log_pred_student = torch.log(pred_student)

        tckd_loss = (
            F.kl_div(log_pred_student, pred_teacher, reduction='batchmean')
            * (self.temperature**2)
        )

        # NCKD - operates on FULL C-dimensional distributions (NO cat_mask!)
        pred_teacher_part2 = F.softmax(
            logits_teacher / self.temperature - 1000.0 * gt_mask, dim=1
        )
        log_pred_student_part2 = F.log_softmax(
            logits_student / self.temperature - 1000.0 * gt_mask, dim=1
        )

        nckd_loss = (
            F.kl_div(log_pred_student_part2, pred_teacher_part2, reduction='batchmean')
            * (self.temperature**2)
        )

        warmup_factor = min(1.0, epoch / self.warmup) if self.warmup > 0 else 1.0

        return (self.alpha * tckd_loss + self.beta * nckd_loss) * warmup_factor

    def _get_gt_mask(self, logits, target):
        target = target.reshape(-1)
        return torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1).bool()

    def _get_other_mask(self, logits, target):
        target = target.reshape(-1)
        return torch.ones_like(logits).scatter_(1, target.unsqueeze(1), 0).bool()


def cat_mask(t, mask1, mask2):
    """Helper function for DKD"""
    t1 = (t * mask1).sum(dim=1, keepdim=True)
    t2 = (t * mask2).sum(dim=1, keepdim=True)
    rt = torch.cat([t1, t2], dim=1)
    return rt
    
class DistillKL(nn.Module):
    """Standard KL divergence for knowledge distillation"""

    def __init__(self, temperature=4.0):
        super(DistillKL, self).__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, y_s, y_t):
        p_s = F.log_softmax(y_s / self.temperature, dim=1)
        p_t = F.softmax(y_t / self.temperature, dim=1)
        loss = self.kl_div(p_s, p_t) * (self.temperature ** 2)
        return loss


class CombinedDistillationLoss(nn.Module):
    """
    Combined loss for RepDistiller with DKD
    Combines cross-entropy, KD, and DKD losses
    """

    def __init__(self,
                 cls_weight=1.0,
                 kd_weight=0.0,
                 dkd_weight=1.0,
                 temperature=4.0,
                 dkd_alpha=1.0,
                 dkd_beta=8.0,
                 warmup=20):
        """
        Args:
            cls_weight: weight for classification loss (CE)
            kd_weight: weight for standard KD loss
            dkd_weight: weight for DKD loss
            temperature: temperature for distillation
            dkd_alpha: alpha parameter for DKD
            dkd_beta: beta parameter for DKD
            warmup: warmup epochs
        """
        super(CombinedDistillationLoss, self).__init__()
        self.cls_weight = cls_weight
        self.kd_weight = kd_weight
        self.dkd_weight = dkd_weight

        self.ce_loss = nn.CrossEntropyLoss()
        self.kd_loss = DistillKL(temperature=temperature)
        self.dkd_loss = DKDLoss(alpha=dkd_alpha, beta=dkd_beta,
                                temperature=temperature, warmup=warmup)

    def forward(self, logits_student, logits_teacher, target, epoch=None):
        """
        Args:
            logits_student: student model logits
            logits_teacher: teacher model logits
            target: ground truth labels
            epoch: current epoch for warmup

        Returns:
            loss: combined loss value
            loss_dict: dictionary with individual loss components
        """
        # Classification loss
        loss_cls = self.ce_loss(logits_student, target)

        # KD loss
        loss_kd = 0
        if self.kd_weight > 0:
            loss_kd = self.kd_loss(logits_student, logits_teacher)

        # DKD loss
        loss_dkd = 0
        if self.dkd_weight > 0:
            loss_dkd = self.dkd_loss(logits_student, logits_teacher, target, epoch)

        # Combined loss
        loss = (self.cls_weight * loss_cls +
                self.kd_weight * loss_kd +
                self.dkd_weight * loss_dkd)

        loss_dict = {
            'loss': loss.item(),
            'loss_cls': loss_cls.item(),
            'loss_kd': loss_kd.item() if isinstance(loss_kd, torch.Tensor) else loss_kd,
            'loss_dkd': loss_dkd.item() if isinstance(loss_dkd, torch.Tensor) else loss_dkd,
        }

        return loss, loss_dict


# Example usage
if __name__ == '__main__':
    # Test the DKD loss
    batch_size = 32
    num_classes = 100

    logits_student = torch.randn(batch_size, num_classes)
    logits_teacher = torch.randn(batch_size, num_classes)
    target = torch.randint(0, num_classes, (batch_size,))

    # Test DKD loss
    dkd_criterion = DKDLoss(alpha=1.0, beta=8.0, temperature=4.0)
    loss = dkd_criterion(logits_student, logits_teacher, target, epoch=10)
    print(f"DKD Loss: {loss.item():.4f}")

    # Test combined loss
    combined_criterion = CombinedDistillationLoss(
        cls_weight=1.0, kd_weight=0.0, dkd_weight=1.0, temperature=4.0
    )
    loss, loss_dict = combined_criterion(logits_student, logits_teacher, target, epoch=10)
    print(f"\nCombined Loss: {loss.item():.4f}")
    print(f"Loss Dict: {loss_dict}")
