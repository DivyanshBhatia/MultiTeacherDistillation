"""
Multi-Teacher Knowledge Distillation with Ensemble Baselines
Includes:
- Three-Phase Curriculum (A7): Curriculum → Best Teacher → Pareto-Optimal
- Average Ensemble
- Weighted Ensemble (by Accuracy)
- Weighted Ensemble (by Size Distance)
"""

from __future__ import print_function

import os
import argparse
import socket
import time
import numpy as np

import tensorboard_logger as tb_logger
import torch
import torch.optim as optim
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F

from models import model_dict
from models.util import Embed, ConvReg, LinearEmbed
from models.util import Connector, Translator, Paraphraser

from dataset.cifar100 import get_cifar100_dataloaders, get_cifar100_dataloaders_sample
# Fixed import for ImageNet
from dataset.imagenet import get_imagenet_dataloader, get_dataloader_sample

from helper.util import adjust_learning_rate
from helper.loops import validate
from helper.pretrain import init

from distiller_zoo import DistillKL, HintLoss, Attention, Similarity, Correlation, VIDLoss, RKDLoss
from distiller_zoo import PKT, ABLoss, FactorTransfer, KDSVD, FSP, NSTLoss
from crd.criterion import CRDLoss

import random


# ============================================================================
# UTILITY CLASSES
# ============================================================================

class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


# ============================================================================
# MULTI-TEACHER SELF-AWARE KD (Your A7 Method)
# ============================================================================

class MultiTeacherSelfAwareKD(nn.Module):
    """
    Stabilized Multi-Teacher Self-Aware KD with adaptive temperature
    """
    def __init__(self, base_temperature=4.0, min_temp=2.0, max_temp=6.0, window_size=10):
        super(MultiTeacherSelfAwareKD, self).__init__()
        self.base_temperature = base_temperature
        self.current_temperature = base_temperature
        self.min_temp = min_temp
        self.max_temp = max_temp

        # Track recent progress with rolling window
        self.recent_accs = []
        self.window_size = window_size
        self.averaging_window = min(3, window_size)
        self.ema_student_acc = None
        self.ema_decay = 0.9

        # Track both recent and global best
        self.global_best = 0
        self.teacher_acc = None

        # For diagnostics
        self.last_components = {}

    def forward(self, logit_s, logit_t):
        """Standard KD loss with adaptive temperature"""
        T = self.current_temperature
        p_s = F.log_softmax(logit_s / T, dim=1)
        p_t = F.softmax(logit_t / T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='batchmean') * (T * T)
        return loss

    def update_temperature(self, current_acc, epoch, total_epochs,
                          teacher_changed=False, teacher_acc=None):
        """Stabilized adaptive temperature with reduced oscillation"""

        # Convert to float if tensor
        if teacher_acc is not None and isinstance(teacher_acc, torch.Tensor):
            teacher_acc = teacher_acc.cpu().item()
        if isinstance(current_acc, torch.Tensor):
            current_acc = current_acc.cpu().item()

        # Initialize or reset on teacher change
        if teacher_changed or self.ema_student_acc is None:
            self.ema_student_acc = current_acc
            self.teacher_acc = teacher_acc if teacher_acc is not None else 80.0
            self.recent_accs = [current_acc]
            self.global_best = current_acc
            self.current_temperature = self.base_temperature
            self.last_components = {
                'gap_base_temp': self.base_temperature,
                'schedule_bias': 0.0,
                'dynamics_adjustment': 0.0,
                'overfitting_penalty': 0.0
            }
            return self.current_temperature

        # Update recent accuracy window
        self.recent_accs.append(current_acc)
        if len(self.recent_accs) > self.window_size:
            self.recent_accs.pop(0)

        # Track both recent and global best
        recent_best = max(self.recent_accs)
        if current_acc > self.global_best:
            self.global_best = current_acc

        # Update EMA of student accuracy
        prev_ema = self.ema_student_acc
        self.ema_student_acc = self.ema_decay * self.ema_student_acc + \
                               (1 - self.ema_decay) * current_acc

        # Calculate learning velocity (smoothed improvement)
        learning_velocity = self.ema_student_acc - prev_ema

        # === Component 1: Gentle schedule bias ===
        progress = epoch / total_epochs
        schedule_bias = -0.3 * progress

        # === Component 2: Simplified U-shaped mapping (PRIMARY) ===
        if self.teacher_acc is not None and self.teacher_acc > 1e-6:
            knowledge_gap = self.teacher_acc - self.ema_student_acc
            relative_gap = knowledge_gap / self.teacher_acc

            # Simplified 4-region U-shape
            if relative_gap > 0.4:
                gap_base_temp = 4.5
            elif relative_gap > 0.15:
                gap_base_temp = 3.5
            elif relative_gap > 0.05:
                gap_base_temp = 3.0
            else:
                gap_base_temp = 4.0
        else:
            gap_base_temp = self.base_temperature

        # === Component 3: Stabilized learning dynamics ===
        if len(self.recent_accs) >= self.averaging_window:
            recent_avg = np.mean(self.recent_accs[-self.averaging_window:])
            improvement_from_recent_best = recent_avg - recent_best
        else:
            improvement_from_recent_best = current_acc - recent_best

        if improvement_from_recent_best > 0.5:
            dynamics_adjustment = -0.15
        elif improvement_from_recent_best > 0.2:
            dynamics_adjustment = -0.10
        elif improvement_from_recent_best > 0:
            dynamics_adjustment = -0.05
        elif improvement_from_recent_best >= -0.2:
            if learning_velocity > 0.15:
                dynamics_adjustment = -0.05
            elif learning_velocity < -0.15:
                dynamics_adjustment = 0.10
            else:
                dynamics_adjustment = 0.02
        elif improvement_from_recent_best >= -0.5:
            dynamics_adjustment = 0.15
        else:
            dynamics_adjustment = 0.20

        # === Component 4: Overfitting detector ===
        global_decline = self.global_best - current_acc

        if global_decline > 3.0:
            overfitting_penalty = 0.20
        elif global_decline > 2.0:
            overfitting_penalty = 0.10
        elif global_decline > 1.0:
            overfitting_penalty = 0.05
        else:
            overfitting_penalty = 0.0

        # === Combine all components ===
        target_temp = gap_base_temp + schedule_bias + dynamics_adjustment + overfitting_penalty

        # Store for diagnostics
        self.last_components = {
            'gap_base_temp': gap_base_temp,
            'schedule_bias': schedule_bias,
            'dynamics_adjustment': dynamics_adjustment,
            'overfitting_penalty': overfitting_penalty,
            'target_temp_raw': target_temp
        }

        # Rate limiting: prevent wild swings
        max_temp_change = 0.25
        temp_delta = target_temp - self.current_temperature
        temp_delta = np.clip(temp_delta, -max_temp_change, max_temp_change)

        # High momentum for stability
        if improvement_from_recent_best < -0.5:
            momentum = 0.85
        else:
            momentum = 0.75

        # Smooth transition
        self.current_temperature = momentum * self.current_temperature + (1 - momentum) * target_temp

        # Clip to valid range
        self.current_temperature = np.clip(
            self.current_temperature,
            self.min_temp,
            self.max_temp
        )

        return self.current_temperature

    def get_diagnostics(self):
        """Return comprehensive diagnostic info for logging"""
        recent_best = max(self.recent_accs) if len(self.recent_accs) > 0 else 0

        if len(self.recent_accs) >= self.averaging_window:
            recent_avg = np.mean(self.recent_accs[-self.averaging_window:])
            improvement_from_recent_best = recent_avg - recent_best
        else:
            improvement_from_recent_best = self.recent_accs[-1] - recent_best if len(self.recent_accs) > 0 else 0

        global_decline = self.global_best - self.recent_accs[-1] if len(self.recent_accs) > 0 else 0

        relative_gap = 0
        if self.teacher_acc is not None and self.ema_student_acc is not None and self.teacher_acc > 1e-6:
            knowledge_gap = self.teacher_acc - self.ema_student_acc
            relative_gap = knowledge_gap / self.teacher_acc

        diag = {
            'temperature': self.current_temperature,
            'ema_acc': self.ema_student_acc if self.ema_student_acc is not None else 0,
            'recent_best': recent_best,
            'global_best': self.global_best,
            'teacher_acc': self.teacher_acc if self.teacher_acc is not None else 0,
            'gap': (self.teacher_acc - self.ema_student_acc) if (self.teacher_acc is not None and self.ema_student_acc is not None) else 0,
            'relative_gap': relative_gap,
            'improvement_from_recent_best': improvement_from_recent_best,
            'global_decline': global_decline,
            'window_size': len(self.recent_accs)
        }

        diag.update(self.last_components)

        return diag


# ============================================================================
# ENSEMBLE BASELINE CLASSES
# ============================================================================

class AverageEnsembleKD(nn.Module):
    """
    Average Ensemble Baseline
    All teachers contribute equally at every training step
    """
    def __init__(self, teachers, temperature=3.0):
        super(AverageEnsembleKD, self).__init__()
        self.teachers = teachers
        self.temperature = temperature
        self.current_temperature = temperature  # For compatibility with logging

        # Freeze all teachers
        for teacher in self.teachers:
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False

        print(f'\n==> Average Ensemble Baseline:')
        print(f'  Using {len(teachers)} teachers with equal weights (1/{len(teachers)} each)')
        print(f'  Temperature: {temperature}')

    def forward(self, logit_s, logit_t=None, input_for_teachers=None):
        """
        Args:
            logit_s: student logits
            logit_t: unused (for compatibility)
            input_for_teachers: input tensor to get teacher outputs
        """
        if input_for_teachers is None:
            raise ValueError("Average Ensemble requires input_for_teachers")

        # Get all teacher outputs
        teacher_logits_list = []
        with torch.no_grad():
            for teacher in self.teachers:
                # Get only logits (not features)
                if hasattr(teacher, 'forward'):
                    teacher_output = teacher(input_for_teachers)
                    # Handle both (feat, logit) and logit-only returns
                    if isinstance(teacher_output, tuple):
                        teacher_logits = teacher_output[1]  # Get logits from (feat, logit)
                    else:
                        teacher_logits = teacher_output
                else:
                    teacher_logits = teacher(input_for_teachers)
                teacher_logits_list.append(teacher_logits)

        # Average ensemble
        avg_teacher_logits = torch.stack(teacher_logits_list).mean(dim=0)

        # Standard KD loss
        T = self.temperature
        p_s = F.log_softmax(logit_s / T, dim=1)
        p_t = F.softmax(avg_teacher_logits / T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='batchmean') * (T * T)

        return loss


class WeightedEnsembleByAccuracy(nn.Module):
    """
    Weighted Ensemble by Teacher Accuracy
    Better teachers have more influence
    """
    def __init__(self, teachers, teacher_accuracies, temperature=3.0):
        super(WeightedEnsembleByAccuracy, self).__init__()
        self.teachers = teachers
        self.temperature = temperature
        self.current_temperature = temperature

        # Normalize accuracies to weights
        accuracies = torch.tensor(teacher_accuracies, dtype=torch.float32)
        self.weights = accuracies / accuracies.sum()

        # Freeze all teachers
        for teacher in self.teachers:
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False

        print(f'\n==> Weighted Ensemble Baseline (by Accuracy):')
        print(f'  Teacher weights (higher accuracy = higher weight):')
        for i, (w, acc) in enumerate(zip(self.weights, teacher_accuracies)):
            print(f'    Teacher {i}: weight={w:.3f} (acc={acc:.2f}%)')
        print(f'  Temperature: {temperature}')

    def forward(self, logit_s, logit_t=None, input_for_teachers=None):
        if input_for_teachers is None:
            raise ValueError("Weighted Ensemble requires input_for_teachers")

        # Get all teacher outputs
        teacher_logits_list = []
        with torch.no_grad():
            for teacher in self.teachers:
                teacher_output = teacher(input_for_teachers)
                if isinstance(teacher_output, tuple):
                    teacher_logits = teacher_output[1]
                else:
                    teacher_logits = teacher_output
                teacher_logits_list.append(teacher_logits)

        # Weighted average by accuracy
        weighted_logits = sum(
            w.item() * logits for w, logits in zip(self.weights, teacher_logits_list)
        )

        # Standard KD loss
        T = self.temperature
        p_s = F.log_softmax(logit_s / T, dim=1)
        p_t = F.softmax(weighted_logits / T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='batchmean') * (T * T)

        return loss


class WeightedEnsembleBySizeDistance(nn.Module):
    """
    Weighted Ensemble by Parameter Distance
    Teachers closer in size to student have more influence
    """
    def __init__(self, teachers, teacher_sizes, student_size, temperature=3.0):
        super(WeightedEnsembleBySizeDistance, self).__init__()
        self.teachers = teachers
        self.temperature = temperature
        self.current_temperature = temperature

        # Calculate inverse distance weights
        sizes = torch.tensor(teacher_sizes, dtype=torch.float32)
        student_sz = torch.tensor(student_size, dtype=torch.float32)

        # Distance in parameter space (in millions)
        distances = torch.abs(sizes - student_sz)

        # Inverse distance (closer = higher weight)
        inv_distances = 1.0 / (distances + 0.1)  # +0.1 to avoid division by zero

        # Normalize to sum to 1
        self.weights = inv_distances / inv_distances.sum()

        # Freeze all teachers
        for teacher in self.teachers:
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False

        print(f'\n==> Weighted Ensemble Baseline (by Size Distance):')
        print(f'  Student size: {student_size:.2f}M params')
        print(f'  Teacher weights (closer size = higher weight):')
        for i, (w, size, dist) in enumerate(zip(self.weights, teacher_sizes, distances)):
            print(f'    Teacher {i}: weight={w:.3f} (size={size:.2f}M, dist={dist:.2f}M)')
        print(f'  Temperature: {temperature}')

    def forward(self, logit_s, logit_t=None, input_for_teachers=None):
        if input_for_teachers is None:
            raise ValueError("Weighted Ensemble requires input_for_teachers")

        # Get all teacher outputs
        teacher_logits_list = []
        with torch.no_grad():
            for teacher in self.teachers:
                teacher_output = teacher(input_for_teachers)
                if isinstance(teacher_output, tuple):
                    teacher_logits = teacher_output[1]
                else:
                    teacher_logits = teacher_output
                teacher_logits_list.append(teacher_logits)

        # Weighted average by size proximity
        weighted_logits = sum(
            w.item() * logits for w, logits in zip(self.weights, teacher_logits_list)
        )

        # Standard KD loss
        T = self.temperature
        p_s = F.log_softmax(logit_s / T, dim=1)
        p_t = F.softmax(weighted_logits / T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='batchmean') * (T * T)

        return loss


# ============================================================================
# MULTI-TEACHER MANAGER
# ============================================================================

class MultiTeacherManager:
    """Manages multiple teachers with three-phase curriculum"""

    def __init__(self, teacher_paths, n_cls):
        self.teachers = []
        self.teacher_names = []
        self.teacher_accuracies = []
        self.teacher_params = []
        self.schedule = []
        self.phase_boundaries = {}
        self.phase3_teacher_locked = False
        self.phase3_teacher_idx = None

        for path in teacher_paths:
            teacher_name = self.get_teacher_name(path)
            teacher = self.load_teacher(path, teacher_name, n_cls)
            self.teachers.append(teacher)
            self.teacher_names.append(teacher_name)

            # Count parameters
            n_params = sum(p.numel() for p in teacher.parameters())
            self.teacher_params.append(n_params)

            print(f'Loaded teacher: {teacher_name} from {path} ({n_params/1e6:.2f}M params)')

    @staticmethod
    def get_teacher_name(model_path):
        """Parse teacher name from path"""
        segments = model_path.split('/')[-2].split('_')
        if segments[0] != 'wrn':
            return segments[0]
        else:
            return segments[0] + '_' + segments[1] + '_' + segments[2]

    def load_teacher(self, model_path, model_name, n_cls):
        """Load a single teacher model"""
        print(f'==> loading teacher model: {model_name}')
        model = model_dict[model_name](num_classes=n_cls)
        checkpoint = torch.load(model_path, weights_only=False)
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
        print('==> done')
        return model

    def evaluate_teachers(self, val_loader, criterion, opt):
        """Evaluate all teachers on validation set"""
        print('\n==> Evaluating all teachers...')
        self.teacher_accuracies = []

        for i, teacher in enumerate(self.teachers):
            if torch.cuda.is_available():
                teacher = teacher.cuda()
            acc, _, _ = validate(val_loader, teacher, criterion, opt)

            if isinstance(acc, torch.Tensor):
                acc = acc.cpu().item()

            self.teacher_accuracies.append(acc)
            print(f'Teacher {i} ({self.teacher_names[i]}): {acc:.2f}% | {self.teacher_params[i]/1e6:.2f}M params')

        return self.teacher_accuracies

    def find_pareto_optimal_teacher(self, student_acc=None):
        """
        Find Pareto-optimal teacher based on proximity to student on Pareto curve
        """
        if student_acc is not None and isinstance(student_acc, torch.Tensor):
            student_acc = student_acc.cpu().item()
        accuracies = np.array(self.teacher_accuracies)
        params = np.array(self.teacher_params)

        # Get best teacher index (used in Phase 2)
        best_idx = np.argmax(accuracies)

        if student_acc is not None:
            # Dynamic selection based on student accuracy at end of Phase 2
            print(f'\n==> Dynamic Pareto-Optimal Teacher Selection (Phase 3):')
            print(f'Student accuracy at end of Phase 2: {student_acc:.2f}%')

            # Find teachers with higher accuracy than student
            better_teachers = accuracies > student_acc

            if not np.any(better_teachers):
                print(f'Student exceeds all teachers! Using best teacher for Phase 3.')
                return best_idx

            # Calculate Pareto frontier
            pareto_mask = np.ones(len(accuracies), dtype=bool)
            for i in range(len(accuracies)):
                for j in range(len(accuracies)):
                    if i != j:
                        if accuracies[j] > accuracies[i] and params[j] < params[i]:
                            pareto_mask[i] = False
                            break

            # Filter to teachers that: (1) beat student, (2) on Pareto frontier, (3) not best teacher
            candidates = better_teachers & pareto_mask
            candidates[best_idx] = False

            if not np.any(candidates):
                candidates = better_teachers.copy()
                candidates[best_idx] = False

            if not np.any(candidates):
                print(f'No suitable candidates. Using best teacher for Phase 3.')
                return best_idx

            # Among candidates, find the one nearest to student accuracy
            candidate_indices = np.where(candidates)[0]
            acc_distances = np.abs(accuracies[candidate_indices] - student_acc)
            nearest_idx = candidate_indices[np.argmin(acc_distances)]

            print(f'\nPareto Frontier Teachers (better than student):')
            for i in candidate_indices:
                marker = ' [SELECTED]' if i == nearest_idx else ''
                print(f'  {self.teacher_names[i]}: {accuracies[i]:.2f}%, '
                      f'{params[i]/1e6:.2f}M params, '
                      f'gap from student: {accuracies[i]-student_acc:.2f}%{marker}')

            print(f'\nPhase 3 Teacher: {self.teacher_names[nearest_idx]} '
                  f'({accuracies[nearest_idx]:.2f}%, {params[nearest_idx]/1e6:.2f}M params)')
            print(f'Rationale: Nearest Pareto-optimal teacher above student accuracy')

            return nearest_idx

        else:
            # Initial selection (fallback)
            acc_norm = (accuracies - accuracies.min()) / (accuracies.max() - accuracies.min() + 1e-8)
            params_norm = (params - params.min()) / (params.max() - params.min() + 1e-8)
            efficiency_scores = acc_norm / (params_norm + 0.1)

            efficiency_scores_copy = efficiency_scores.copy()
            efficiency_scores_copy[best_idx] = -np.inf
            pareto_idx = np.argmax(efficiency_scores_copy)

            print(f'\n==> Initial Pareto-Optimal Teacher Selection:')
            print(f'Phase 3 Teacher (tentative): {self.teacher_names[pareto_idx]} '
                  f'({accuracies[pareto_idx]:.2f}%, {params[pareto_idx]/1e6:.2f}M params)')

            return pareto_idx

    def create_three_phase_schedule(self, total_epochs, split_ratio_1=0.6, split_ratio_2=0.25):
        """Create three-phase curriculum schedule"""
        if not self.teacher_accuracies:
            raise ValueError("Teachers not evaluated yet!")

        if split_ratio_1 + split_ratio_2 >= 1.0:
            raise ValueError(f"split_ratio_1 + split_ratio_2 must be < 1.0")

        # Calculate phase boundaries
        phase1_epochs = int(total_epochs * split_ratio_1)
        phase2_epochs = int(total_epochs * split_ratio_2)
        phase3_epochs = total_epochs - phase1_epochs - phase2_epochs

        self.phase_boundaries = {
            'phase1_end': phase1_epochs,
            'phase2_end': phase1_epochs + phase2_epochs,
            'phase3_end': total_epochs
        }

        accuracies = np.array(self.teacher_accuracies)

        # Phase 1: Curriculum (weakest to strongest)
        sorted_indices = np.argsort(accuracies)
        sorted_accuracies = accuracies[sorted_indices]
        normalized = sorted_accuracies / sorted_accuracies.sum()
        epoch_allocation = (normalized * phase1_epochs).astype(int)

        # Handle rounding
        diff = phase1_epochs - epoch_allocation.sum()
        if diff > 0:
            for i in range(min(diff, len(epoch_allocation))):
                epoch_allocation[i] += 1
        elif diff < 0:
            for i in range(len(epoch_allocation)-1, max(len(epoch_allocation)+diff-1, -1), -1):
                if epoch_allocation[i] > 0:
                    epoch_allocation[i] -= 1

        # Create schedule
        self.schedule = []
        for i, num_epochs in enumerate(epoch_allocation):
            teacher_idx = sorted_indices[i]
            self.schedule.extend([teacher_idx] * num_epochs)

        # Phase 2: Best teacher
        best_idx = np.argmax(accuracies)
        self.schedule.extend([best_idx] * phase2_epochs)

        # Phase 3: Tentative Pareto teacher
        tentative_pareto_idx = self.find_pareto_optimal_teacher(student_acc=None)
        self.schedule.extend([tentative_pareto_idx] * phase3_epochs)
        self.phase3_teacher_locked = False

        # Print schedule
        print('\n' + '='*80)
        print('THREE-PHASE CURRICULUM SCHEDULE')
        print('='*80)
        print(f'\nPhase 1 (Epochs 1-{phase1_epochs}): Curriculum Learning')
        for i, num_epochs in enumerate(epoch_allocation):
            teacher_idx = sorted_indices[i]
            if num_epochs > 0:
                print(f'  Teacher {teacher_idx} ({self.teacher_names[teacher_idx]}): '
                      f'{num_epochs} epochs ({accuracies[teacher_idx]:.2f}%)')
        print(f'\nPhase 2 (Epochs {phase1_epochs+1}-{phase1_epochs+phase2_epochs}): Best Teacher')
        print(f'  Teacher {best_idx} ({self.teacher_names[best_idx]}): {phase2_epochs} epochs')
        print(f'\nPhase 3 (Epochs {phase1_epochs+phase2_epochs+1}-{total_epochs}): Pareto-Optimal (DYNAMIC)')
        print(f'  Tentative: Teacher {tentative_pareto_idx} ({self.teacher_names[tentative_pareto_idx]})')
        print('='*80)

        return self.schedule

    def finalize_phase3_teacher(self, student_acc):
        """Finalize Phase 3 teacher selection"""
        if self.phase3_teacher_locked:
            return

        pareto_idx = self.find_pareto_optimal_teacher(student_acc=student_acc)

        phase2_end = self.phase_boundaries['phase2_end']
        phase3_end = self.phase_boundaries['phase3_end']

        for i in range(phase2_end, phase3_end):
            self.schedule[i] = pareto_idx

        self.phase3_teacher_locked = True
        self.phase3_teacher_idx = pareto_idx

        print(f'\n{"="*80}')
        print(f'PHASE 3 TEACHER FINALIZED')
        print(f'Selected: Teacher {pareto_idx} ({self.teacher_names[pareto_idx]})')
        print(f'{"="*80}\n')

    def get_current_phase(self, epoch):
        """Get current phase"""
        if epoch <= self.phase_boundaries['phase1_end']:
            return 1
        elif epoch <= self.phase_boundaries['phase2_end']:
            return 2
        else:
            return 3

    def get_current_teacher(self, epoch):
        """Get teacher for current epoch"""
        return self.teachers[self.schedule[epoch - 1]]

    def get_current_teacher_name(self, epoch):
        """Get teacher name for current epoch"""
        return self.teacher_names[self.schedule[epoch - 1]]

    def get_current_teacher_idx(self, epoch):
        """Get teacher index for current epoch"""
        return self.schedule[epoch - 1]

    def is_teacher_changed(self, epoch):
        """Check if teacher changes"""
        if epoch == 1:
            return True
        return self.schedule[epoch - 1] != self.schedule[epoch - 2]

    def is_phase_transition(self, epoch):
        """Check if phase boundary"""
        return epoch in [self.phase_boundaries['phase1_end'] + 1,
                        self.phase_boundaries['phase2_end'] + 1]

    def get_teacher_accuracy(self, epoch):
        """Get current teacher's accuracy"""
        return self.teacher_accuracies[self.schedule[epoch - 1]]


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_distill_multi_teacher(epoch, train_loader, module_list, criterion_list,
                                optimizer, opt, teacher_idx=None, is_ensemble=False):
    """One epoch of training with multi-teacher distillation or ensemble"""

    for module in module_list:
        module.train()
    module_list[-1].eval()

    if opt.distill == 'abound':
        module_list[1].eval()
    elif opt.distill == 'factor':
        module_list[2].eval()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    criterion_cls = criterion_list[0]
    criterion_div = criterion_list[1]
    criterion_kd = criterion_list[2]

    model_s = module_list[0]

    end = time.time()
    for idx, data in enumerate(train_loader):
        if opt.distill in ['crd']:
            input, target, index, contrast_idx = data
        else:
            input, target, index = data
        data_time.update(time.time() - end)

        input = input.float()
        if torch.cuda.is_available():
            input = input.cuda()
            target = target.cuda()
            if opt.distill in ['crd']:
                contrast_idx = contrast_idx.cuda()
                index = index.cuda()

        preact = False
        if opt.distill in ['abound']:
            preact = True

        feat_s, logit_s = model_s(input, is_feat=True, preact=preact)

        loss_cls = criterion_cls(logit_s, target)

        # KD loss - different handling for ensemble vs single teacher
        if is_ensemble:
            # For ensemble methods, pass input so they can get all teacher outputs
            loss_kd = criterion_kd(logit_s, input_for_teachers=input)
        else:
            # Single teacher
            model_t = module_list[-1]
            with torch.no_grad():
                feat_t, logit_t = model_t(input, is_feat=True, preact=preact)

            if opt.distill in ['kd', 'multi_teacher']:
                loss_kd = criterion_kd(logit_s, logit_t)
            elif opt.distill == 'hint':
                f_s = module_list[1](feat_s[opt.hint_layer])
                f_t = feat_t[opt.hint_layer]
                loss_kd = criterion_kd(f_s, f_t)
            elif opt.distill == 'crd':
                f_s = feat_s[-1]
                f_t = feat_t[-1]
                loss_kd = criterion_kd(f_s, f_t, target, index, contrast_idx)
            else:
                raise NotImplementedError(opt.distill)

        loss = opt.gamma * loss_cls + opt.alpha * loss_kd

        acc1, acc5 = accuracy(logit_s, target, topk=(1, 5))
        losses.update(loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if idx % opt.print_freq == 0:
            if is_ensemble:
                method_info = f'Ensemble:{opt.distill} '
            else:
                teacher_info = f'T:{teacher_idx} ' if teacher_idx is not None else ''
                method_info = teacher_info

            temp_info = f'Temp:{criterion_kd.current_temperature:.2f} ' if hasattr(criterion_kd, 'current_temperature') else ''

            print(f'Epoch: [{epoch}][{idx}/{len(train_loader)}]\t{method_info}{temp_info}'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  f'Acc@5 {top5.val:.3f} ({top5.avg:.3f})')

    print(f' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}')
    return top1.avg, losses.avg


# ============================================================================
# ARGUMENT PARSING
# ============================================================================

def parse_option():
    hostname = socket.gethostname()

    parser = argparse.ArgumentParser('Multi-Teacher Knowledge Distillation with Ensemble Baselines')

    # Basic settings
    parser.add_argument('--print_freq', type=int, default=100)
    parser.add_argument('--tb_freq', type=int, default=500)
    parser.add_argument('--save_freq', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--init_epochs', type=int, default=30)

    # Optimization
    parser.add_argument('--learning_rate', type=float, default=0.05)
    parser.add_argument('--lr_decay_epochs', type=str, default='150,180,210')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--momentum', type=float, default=0.9)

    # Dataset and model
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100','imagenet'])
    parser.add_argument('--model_s', type=str, default='resnet8',
                        choices=['resnet8', 'resnet14', 'resnet20', 'resnet32', 'resnet44', 'resnet56', 'resnet110',
                                 'resnet8x4', 'resnet32x4', 'wrn_16_1', 'wrn_16_2', 'wrn_40_1', 'wrn_40_2',
                                 'vgg8', 'vgg11', 'vgg13', 'vgg16', 'vgg19', 'ResNet50',
                                 'MobileNetV2', 'ShuffleV1', 'ShuffleV2'])

    # Multi-teacher paths
    parser.add_argument('--path_t', type=str, nargs='+', required=True,
                        help='teacher model snapshots (multiple paths for multi-teacher)')

    # Distillation method - UPDATED WITH ENSEMBLE OPTIONS
    parser.add_argument('--distill', type=str, default='kd',
                        choices=['kd', 'hint', 'attention', 'similarity',
                                 'correlation', 'vid', 'crd', 'kdsvd', 'fsp',
                                 'rkd', 'pkt', 'abound', 'factor', 'nst',
                                 'multi_teacher',
                                 'average_ensemble',
                                 'weighted_ensemble_acc',
                                 'weighted_ensemble_size'])
    parser.add_argument('--trial', type=str, default='1')

    # Loss weights
    parser.add_argument('-r', '--gamma', type=float, default=0.1)
    parser.add_argument('-a', '--alpha', type=float, default=0.9)
    parser.add_argument('-b', '--beta', type=float, default=0.0)

    # KL distillation
    parser.add_argument('--kd_T', type=float, default=4)

    # Multi-teacher specific
    parser.add_argument('--split_ratio_1', type=float, default=0.6)
    parser.add_argument('--split_ratio_2', type=float, default=0.25)
    parser.add_argument('--use_adaptive_temp', action='store_true')
    parser.add_argument('--min_temp', type=float, default=2.0)
    parser.add_argument('--max_temp', type=float, default=6.0)
    parser.add_argument('--temp_window_size', type=int, default=10)

    # NCE distillation
    parser.add_argument('--feat_dim', type=int, default=128)
    parser.add_argument('--mode', type=str, default='exact', choices=['exact', 'relax'])
    parser.add_argument('--nce_k', type=int, default=16384)
    parser.add_argument('--nce_t', type=float, default=0.07)
    parser.add_argument('--nce_m', type=float, default=0.5)

    # Hint layer
    parser.add_argument('--hint_layer', default=2, type=int, choices=[0, 1, 2, 3, 4])

    # Other
    parser.add_argument('--seed', type=int, default=0)

    opt = parser.parse_args()

    # Set different learning rate for mobile/shuffle
    if opt.model_s in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
        opt.learning_rate = 0.01

    # Set paths
    opt.model_path = './save/student_model'
    opt.tb_path = './save/student_tensorboards'

    # Parse learning rate decay epochs
    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = [int(it) for it in iterations]

    # Handle model names
    is_ensemble = opt.distill in ['average_ensemble', 'weighted_ensemble_acc', 'weighted_ensemble_size']

    if opt.distill == 'multi_teacher' or is_ensemble:
        if len(opt.path_t) > 1:
            teacher_names = [MultiTeacherManager.get_teacher_name(p) for p in opt.path_t]
            opt.model_t = '+'.join(teacher_names[:2]) + f'_mt{len(teacher_names)}'
        else:
            opt.model_t = MultiTeacherManager.get_teacher_name(opt.path_t[0])
    else:
        opt.model_t = MultiTeacherManager.get_teacher_name(opt.path_t[0])

    opt.model_name = 'S:{}_T:{}_{}_{}_r:{}_a:{}_b:{}_{}'.format(
        opt.model_s, opt.model_t, opt.dataset, opt.distill,
        opt.gamma, opt.alpha, opt.beta, opt.trial)

    opt.tb_folder = os.path.join(opt.tb_path, opt.model_name)
    if not os.path.isdir(opt.tb_folder):
        os.makedirs(opt.tb_folder)

    opt.save_folder = os.path.join(opt.model_path, opt.model_name)
    if not os.path.isdir(opt.save_folder):
        os.makedirs(opt.save_folder)

    return opt


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    best_acc = 0

    opt = parse_option()
    set_seed(opt.seed)

    # Tensorboard logger
    logger = tb_logger.Logger(logdir=opt.tb_folder, flush_secs=2)

    # Dataloader - Fixed for ImageNet
    if opt.dataset == 'cifar100':
        if opt.distill in ['crd']:
            train_loader, val_loader, n_data = get_cifar100_dataloaders_sample(
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                k=opt.nce_k,
                mode=opt.mode)
        else:
            train_loader, val_loader, n_data = get_cifar100_dataloaders(
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                is_instance=True)
        n_cls = 100
    elif opt.dataset == 'imagenet':
        if opt.distill in ['crd']:
            # For CRD, use contrastive sampling
            train_loader, val_loader, n_data, n_cls = get_dataloader_sample(
                dataset='imagenet',
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                is_sample=True,
                k=opt.nce_k
            )
        else:
            # For other distillation methods
            train_loader, val_loader, n_data = get_imagenet_dataloader(
                dataset='imagenet',
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                is_instance=True
            )
            n_cls = 1000
    else:
        raise NotImplementedError(opt.dataset)

    # ========================================================================
    # MULTI-TEACHER / ENSEMBLE SETUP
    # ========================================================================
    is_ensemble_method = opt.distill in ['average_ensemble', 'weighted_ensemble_acc', 'weighted_ensemble_size']

    if opt.distill == 'multi_teacher' or is_ensemble_method:
        # Initialize multi-teacher manager
        teacher_manager = MultiTeacherManager(opt.path_t, n_cls)

        # Evaluate all teachers
        criterion_cls = nn.CrossEntropyLoss()
        teacher_manager.evaluate_teachers(val_loader, criterion_cls, opt)

        if opt.distill == 'multi_teacher':
            # Three-phase curriculum
            teacher_manager.create_three_phase_schedule(
                opt.epochs,
                split_ratio_1=opt.split_ratio_1,
                split_ratio_2=opt.split_ratio_2
            )
            model_t = teacher_manager.teachers[0]
        else:
            # Ensemble methods use all teachers
            model_t = teacher_manager.teachers[0]  # Placeholder
    else:
        # Single teacher mode
        teacher_manager = MultiTeacherManager([opt.path_t[0]], n_cls)
        model_t = teacher_manager.teachers[0]

    # Build student model
    model_s = model_dict[opt.model_s](num_classes=n_cls)

    # Initialize modules with correct image size for each dataset
    if opt.dataset == 'cifar100':
        data = torch.randn(2, 3, 32, 32)
    elif opt.dataset == 'imagenet':
        data = torch.randn(2, 3, 224, 224)  # ImageNet uses 224x224 images
    else:
        raise NotImplementedError(opt.dataset)

    if torch.cuda.is_available():
        model_t = model_t.cuda()
        model_s = model_s.cuda()
        data = data.cuda()

    model_t.eval()
    model_s.eval()
    feat_t, _ = model_t(data, is_feat=True)
    feat_s, _ = model_s(data, is_feat=True)

    module_list = nn.ModuleList([])
    module_list.append(model_s)
    trainable_list = nn.ModuleList([])
    trainable_list.append(model_s)

    criterion_cls = nn.CrossEntropyLoss()
    criterion_div = DistillKL(opt.kd_T)

    # ========================================================================
    # INITIALIZE DISTILLATION METHOD
    # ========================================================================
    if opt.distill == 'kd':
        criterion_kd = DistillKL(opt.kd_T)

    elif opt.distill == 'multi_teacher':
        if opt.use_adaptive_temp:
            criterion_kd = MultiTeacherSelfAwareKD(
                base_temperature=opt.kd_T,
                min_temp=opt.min_temp,
                max_temp=opt.max_temp,
                window_size=opt.temp_window_size
            )
        else:
            criterion_kd = DistillKL(opt.kd_T)

    # ========================================================================
    # ENSEMBLE BASELINES
    # ========================================================================
    elif opt.distill == 'average_ensemble':
        criterion_kd = AverageEnsembleKD(
            teachers=teacher_manager.teachers,
            temperature=opt.kd_T
        )

    elif opt.distill == 'weighted_ensemble_acc':
        criterion_kd = WeightedEnsembleByAccuracy(
            teachers=teacher_manager.teachers,
            teacher_accuracies=teacher_manager.teacher_accuracies,
            temperature=opt.kd_T
        )

    elif opt.distill == 'weighted_ensemble_size':
        student_params = sum(p.numel() for p in model_s.parameters()) / 1e6
        teacher_sizes = [p / 1e6 for p in teacher_manager.teacher_params]

        criterion_kd = WeightedEnsembleBySizeDistance(
            teachers=teacher_manager.teachers,
            teacher_sizes=teacher_sizes,
            student_size=student_params,
            temperature=opt.kd_T
        )

    elif opt.distill == 'hint':
        criterion_kd = HintLoss()
        regress_s = ConvReg(feat_s[opt.hint_layer].shape, feat_t[opt.hint_layer].shape)
        module_list.append(regress_s)
        trainable_list.append(regress_s)

    elif opt.distill == 'crd':
        opt.s_dim = feat_s[-1].shape[1]
        opt.t_dim = feat_t[-1].shape[1]
        opt.n_data = n_data
        criterion_kd = CRDLoss(opt)
        module_list.append(criterion_kd.embed_s)
        module_list.append(criterion_kd.embed_t)
        trainable_list.append(criterion_kd.embed_s)
        trainable_list.append(criterion_kd.embed_t)

    else:
        raise NotImplementedError(opt.distill)

    criterion_list = nn.ModuleList([])
    criterion_list.append(criterion_cls)
    criterion_list.append(criterion_div)
    criterion_list.append(criterion_kd)

    # Optimizer
    optimizer = optim.SGD(trainable_list.parameters(),
                          lr=opt.learning_rate,
                          momentum=opt.momentum,
                          weight_decay=opt.weight_decay)

    # Append teacher after optimizer
    module_list.append(model_t)

    if torch.cuda.is_available():
        module_list.cuda()
        criterion_list.cuda()
        cudnn.benchmark = True

    # Validate teacher accuracy (single teacher only)
    if opt.distill not in ['multi_teacher'] + ['average_ensemble', 'weighted_ensemble_acc', 'weighted_ensemble_size']:
        teacher_acc, _, _ = validate(val_loader, model_t, criterion_cls, opt)
        print('teacher accuracy: ', teacher_acc)

    # ========================================================================
    # TRAINING LOOP
    # ========================================================================
    for epoch in range(1, opt.epochs + 1):

        adjust_learning_rate(epoch, opt, optimizer)
        print("==> training...")

        time1 = time.time()

        if opt.distill == 'multi_teacher':
            # Three-phase curriculum
            if teacher_manager.is_phase_transition(epoch):
                phase = teacher_manager.get_current_phase(epoch)
                print(f'\n{"="*80}')
                print(f'ENTERING PHASE {phase}')
                print(f'{"="*80}\n')

            current_teacher = teacher_manager.get_current_teacher(epoch)
            current_teacher_name = teacher_manager.get_current_teacher_name(epoch)
            teacher_idx = teacher_manager.get_current_teacher_idx(epoch)
            current_phase = teacher_manager.get_current_phase(epoch)

            module_list[-1] = current_teacher.cuda() if torch.cuda.is_available() else current_teacher

            print(f"==> Epoch {epoch} [Phase {current_phase}]: Using Teacher {teacher_idx} ({current_teacher_name})")

            train_acc, train_loss = train_distill_multi_teacher(
                epoch, train_loader, module_list, criterion_list,
                optimizer, opt, teacher_idx=teacher_idx, is_ensemble=False
            )

            logger.log_value('teacher_idx', teacher_idx, epoch)
            logger.log_value('phase', current_phase, epoch)
            if hasattr(criterion_kd, 'current_temperature'):
                logger.log_value('temperature', criterion_kd.current_temperature, epoch)

        elif is_ensemble_method:
            # Ensemble baselines
            print(f"==> Epoch {epoch}: Using {opt.distill}")

            train_acc, train_loss = train_distill_multi_teacher(
                epoch, train_loader, module_list, criterion_list,
                optimizer, opt, teacher_idx=None, is_ensemble=True
            )

        else:
            # Standard single-teacher (not implemented here, use original code)
            raise NotImplementedError("Use original train function for single teacher")

        time2 = time.time()
        print('epoch {}, total time {:.2f}'.format(epoch, time2 - time1))

        logger.log_value('train_acc', train_acc, epoch)
        logger.log_value('train_loss', train_loss, epoch)

        # Validation
        test_acc, test_acc_top5, test_loss = validate(val_loader, model_s, criterion_cls, opt)

        # Finalize Phase 3 teacher at end of Phase 2
        if opt.distill == 'multi_teacher' and epoch == teacher_manager.phase_boundaries['phase2_end']:
            print(f'\n==> End of Phase 2. Finalizing Phase 3 teacher...')
            teacher_manager.finalize_phase3_teacher(test_acc)

        # Update adaptive temperature
        if opt.distill == 'multi_teacher' and opt.use_adaptive_temp:
            teacher_changed = teacher_manager.is_teacher_changed(epoch)
            teacher_acc = teacher_manager.get_teacher_accuracy(epoch)

            new_temp = criterion_kd.update_temperature(
                test_acc, epoch, opt.epochs,
                teacher_changed=teacher_changed,
                teacher_acc=teacher_acc
            )

            diag = criterion_kd.get_diagnostics()

            if teacher_changed:
                print(f'Temperature reset to: {new_temp:.2f} [TEACHER CHANGED]')
            else:
                print(f'Temperature: {new_temp:.2f} | Gap: {diag["gap"]:.1f}%')

            # Log diagnostics
            for key, val in diag.items():
                logger.log_value(key, val, epoch)

        logger.log_value('test_acc', test_acc, epoch)
        logger.log_value('test_loss', test_loss, epoch)
        logger.log_value('test_acc_top5', test_acc_top5, epoch)

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            state = {
                'epoch': epoch,
                'model': model_s.state_dict(),
                'best_acc': best_acc,
            }
            save_file = os.path.join(opt.save_folder, '{}_best.pth'.format(opt.model_s))
            print('saving the best model!')
            torch.save(state, save_file)

        # Regular saving
        if epoch % opt.save_freq == 0:
            print('==> Saving...')
            state = {
                'epoch': epoch,
                'model': model_s.state_dict(),
                'accuracy': test_acc,
            }
            save_file = os.path.join(opt.save_folder, 'ckpt_epoch_{epoch}.pth'.format(epoch=epoch))
            torch.save(state, save_file)

    # Print final results
    print('best accuracy:', best_acc)

    # Save final model
    state = {
        'opt': opt,
        'model': model_s.state_dict(),
    }
    save_file = os.path.join(opt.save_folder, '{}_last.pth'.format(opt.model_s))
    torch.save(state, save_file)


if __name__ == '__main__':
    main()
