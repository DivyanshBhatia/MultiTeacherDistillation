"""
Fixed Multi-Teacher Self-Aware Knowledge Distillation
Three-Phase Curriculum: Curriculum → Pareto-Optimal Teacher → Best Teacher
PHASES 2 AND 3 SWAPPED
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

from helper.util import adjust_learning_rate
from helper.loops import validate
from helper.pretrain import init

from distiller_zoo import DistillKL, HintLoss, Attention, Similarity, Correlation, VIDLoss, RKDLoss
from distiller_zoo import PKT, ABLoss, FactorTransfer, KDSVD, FSP, NSTLoss
from crd.criterion import CRDLoss

try:
    from distiller_zoo import TFIDFCurriculumKD
except:
    TFIDFCurriculumKD = None

import random


class MultiTeacherSelfAwareKD(nn.Module):
    """
    Stabilized Multi-Teacher Self-Aware KD with adaptive temperature

    Key features:
    - Reduced adjustment magnitudes for stability
    - Increased momentum for smooth transitions
    - Simplified U-shaped mapping (4 regions)
    - Multi-epoch averaging to filter noise (configurable window)
    - Rate limiting on temperature changes
    - Comprehensive diagnostics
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
        self.averaging_window = min(3, window_size)  # Use 3 or window_size, whichever is smaller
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
        # Use multi-epoch averaging if we have enough history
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


class MultiTeacherManager:
    """Manages multiple teachers with three-phase curriculum (SWAPPED: Phase 2 = Pareto, Phase 3 = Best)"""

    def __init__(self, teacher_paths, n_cls):
        self.teachers = []
        self.teacher_names = []
        self.teacher_accuracies = []
        self.teacher_params = []
        self.schedule = []
        self.phase_boundaries = {}
        self.phase2_teacher_locked = False
        self.phase2_teacher_idx = None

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

        If student_acc is provided (end of Phase 1), finds the nearest teacher
        on the Pareto frontier that has higher accuracy than the student.
        Otherwise (initial setup), uses efficiency score as fallback.
        """
        if student_acc is not None and isinstance(student_acc, torch.Tensor):
            student_acc = student_acc.cpu().item()
        accuracies = np.array(self.teacher_accuracies)
        params = np.array(self.teacher_params)

        # Get best teacher index (used in Phase 3)
        best_idx = np.argmax(accuracies)

        if student_acc is not None:
            # Dynamic selection based on student accuracy at end of Phase 1
            print(f'\n==> Dynamic Pareto-Optimal Teacher Selection (Phase 2):')
            print(f'Student accuracy at end of Phase 1: {student_acc:.2f}%')

            # Find teachers with higher accuracy than student
            better_teachers = accuracies > student_acc

            if not np.any(better_teachers):
                # Student already exceeds all teachers - use best teacher
                print(f'Student exceeds all teachers! Using best teacher for Phase 2.')
                return best_idx

            # Calculate Pareto frontier (max accuracy for each param level)
            # A teacher is on Pareto frontier if no other teacher has both
            # higher accuracy AND fewer parameters
            pareto_mask = np.ones(len(accuracies), dtype=bool)
            for i in range(len(accuracies)):
                for j in range(len(accuracies)):
                    if i != j:
                        # Teacher j dominates teacher i if it has higher acc and fewer params
                        if accuracies[j] > accuracies[i] and params[j] < params[i]:
                            pareto_mask[i] = False
                            break

            # Filter to teachers that: (1) beat student, (2) on Pareto frontier, (3) not best teacher
            candidates = better_teachers & pareto_mask
            candidates[best_idx] = False  # Exclude best teacher (saved for Phase 3)

            if not np.any(candidates):
                # No valid candidates, fall back to best non-best teacher
                candidates = better_teachers.copy()
                candidates[best_idx] = False

            if not np.any(candidates):
                # Still no candidates, use best teacher
                print(f'No suitable candidates. Using best teacher for Phase 2.')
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

            print(f'\nPhase 2 Teacher: {self.teacher_names[nearest_idx]} '
                  f'({accuracies[nearest_idx]:.2f}%, {params[nearest_idx]/1e6:.2f}M params)')
            print(f'Rationale: Nearest Pareto-optimal teacher above student accuracy')

            return nearest_idx

        else:
            # Initial selection (fallback) - use efficiency score
            acc_norm = (accuracies - accuracies.min()) / (accuracies.max() - accuracies.min() + 1e-8)
            params_norm = (params - params.min()) / (params.max() - params.min() + 1e-8)
            efficiency_scores = acc_norm / (params_norm + 0.1)

            efficiency_scores_copy = efficiency_scores.copy()
            efficiency_scores_copy[best_idx] = -np.inf
            pareto_idx = np.argmax(efficiency_scores_copy)

            print(f'\n==> Initial Pareto-Optimal Teacher Selection:')
            print(f'Phase 2 Teacher (tentative): {self.teacher_names[pareto_idx]} '
                  f'({accuracies[pareto_idx]:.2f}%, {params[pareto_idx]/1e6:.2f}M params, '
                  f'efficiency={efficiency_scores[pareto_idx]:.2f})')
            print(f'Note: Will be dynamically re-selected at end of Phase 1 based on student progress')

            return pareto_idx

    def create_three_phase_schedule(self, total_epochs, split_ratio_1=0.6, split_ratio_2=0.25):
        """
        Three-Phase Curriculum (SWAPPED):
        Phase 1: First split_ratio_1 of epochs - all teachers proportionally
        Phase 2: Next split_ratio_2 of epochs - pareto-optimal teacher (decided dynamically at end of Phase 1)
        Phase 3: Remaining epochs - best teacher only
        """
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

        # === Phase 1: Proportional allocation (weakest to strongest) ===
        sorted_indices = np.argsort(accuracies)  # Weakest to strongest
        sorted_accuracies = accuracies[sorted_indices]

        # Normalize for proportional allocation
        normalized = sorted_accuracies / sorted_accuracies.sum()

        # Allocate Phase 1 epochs proportionally
        epoch_allocation = (normalized * phase1_epochs).astype(int)

        # Handle rounding errors
        diff = phase1_epochs - epoch_allocation.sum()
        if diff > 0:
            for i in range(min(diff, len(epoch_allocation))):
                epoch_allocation[i] += 1
        elif diff < 0:
            for i in range(len(epoch_allocation)-1, max(len(epoch_allocation)+diff-1, -1), -1):
                if epoch_allocation[i] > 0:
                    epoch_allocation[i] -= 1

        # Create Phase 1 schedule
        self.schedule = []
        for i, num_epochs in enumerate(epoch_allocation):
            teacher_idx = sorted_indices[i]
            self.schedule.extend([teacher_idx] * num_epochs)

        # === Phase 2: Pareto-optimal teacher (placeholder) ===
        # Use initial estimate for now, will be updated at end of Phase 1
        tentative_pareto_idx = self.find_pareto_optimal_teacher(student_acc=None)
        self.schedule.extend([tentative_pareto_idx] * phase2_epochs)
        self.phase2_teacher_locked = False  # Flag to track if Phase 2 teacher is finalized

        # === Phase 3: Best teacher only ===
        best_idx = np.argmax(accuracies)
        self.schedule.extend([best_idx] * phase3_epochs)

        # Print schedule summary
        print('\n' + '='*80)
        print('THREE-PHASE CURRICULUM SCHEDULE (PHASES 2 & 3 SWAPPED)')
        print('='*80)

        print(f'\nPhase 1 (Epochs 1-{phase1_epochs}): Curriculum Learning')
        print(f'  Strategy: All teachers, proportional by accuracy (weakest → strongest)')
        for i, num_epochs in enumerate(epoch_allocation):
            teacher_idx = sorted_indices[i]
            if num_epochs > 0:
                print(f'    Teacher {teacher_idx} ({self.teacher_names[teacher_idx]}): '
                      f'{num_epochs} epochs ({accuracies[teacher_idx]:.2f}%)')

        print(f'\nPhase 2 (Epochs {phase1_epochs+1}-{phase1_epochs+phase2_epochs}): Efficient Refinement')
        print(f'  Strategy: Nearest Pareto-optimal teacher (DYNAMIC - decided at end of Phase 1)')
        print(f'  Tentative: Teacher {tentative_pareto_idx} ({self.teacher_names[tentative_pareto_idx]})')
        print(f'  Will select teacher closest to student accuracy on Pareto frontier')

        print(f'\nPhase 3 (Epochs {phase1_epochs+phase2_epochs+1}-{total_epochs}): Maximum Exploitation')
        print(f'  Strategy: Best teacher only for final knowledge transfer')
        print(f'    Teacher {best_idx} ({self.teacher_names[best_idx]}): '
              f'{phase3_epochs} epochs ({accuracies[best_idx]:.2f}%)')

        print('='*80)

        return self.schedule

    def finalize_phase2_teacher(self, student_acc):
        """
        Finalize Phase 2 teacher selection based on student accuracy at end of Phase 1
        This should be called at the end of Phase 1
        """
        if self.phase2_teacher_locked:
            print("Phase 2 teacher already finalized.")
            return

        # Find optimal teacher based on current student performance
        pareto_idx = self.find_pareto_optimal_teacher(student_acc=student_acc)

        # Update Phase 2 schedule
        phase1_end = self.phase_boundaries['phase1_end']
        phase2_end = self.phase_boundaries['phase2_end']

        # Replace all Phase 2 epochs with the dynamically selected teacher
        for i in range(phase1_end, phase2_end):
            self.schedule[i] = pareto_idx

        self.phase2_teacher_locked = True
        self.phase2_teacher_idx = pareto_idx

        print(f'\n{"="*80}')
        print(f'PHASE 2 TEACHER FINALIZED')
        print(f'{"="*80}')
        print(f'Selected: Teacher {pareto_idx} ({self.teacher_names[pareto_idx]})')
        print(f'Accuracy: {self.teacher_accuracies[pareto_idx]:.2f}%')
        print(f'Parameters: {self.teacher_params[pareto_idx]/1e6:.2f}M')
        print(f'Student accuracy: {student_acc:.2f}%')
        print(f'{"="*80}\n')

    def get_current_phase(self, epoch):
        """Determine which phase the current epoch belongs to"""
        if epoch <= self.phase_boundaries['phase1_end']:
            return 1
        elif epoch <= self.phase_boundaries['phase2_end']:
            return 2
        else:
            return 3

    def get_current_teacher(self, epoch):
        """Get teacher for current epoch (1-indexed)"""
        if not self.schedule:
            raise ValueError("Schedule not created!")
        return self.teachers[self.schedule[epoch - 1]]

    def get_current_teacher_name(self, epoch):
        """Get teacher name for current epoch"""
        if not self.schedule:
            raise ValueError("Schedule not created!")
        return self.teacher_names[self.schedule[epoch - 1]]

    def get_current_teacher_idx(self, epoch):
        """Get teacher index for current epoch"""
        if not self.schedule:
            raise ValueError("Schedule not created!")
        return self.schedule[epoch - 1]

    def is_teacher_changed(self, epoch):
        """Check if teacher changes at this epoch"""
        if epoch == 1:
            return True
        current_idx = self.schedule[epoch - 1]
        prev_idx = self.schedule[epoch - 2]
        return current_idx != prev_idx

    def is_phase_transition(self, epoch):
        """Check if this epoch is a phase boundary"""
        return epoch in [self.phase_boundaries['phase1_end'] + 1,
                        self.phase_boundaries['phase2_end'] + 1]

    def get_teacher_accuracy(self, epoch):
        """Get current teacher's accuracy"""
        teacher_idx = self.schedule[epoch - 1]
        return self.teacher_accuracies[teacher_idx]


def train_distill_multi_teacher(epoch, train_loader, module_list, criterion_list,
                                optimizer, opt, teacher_idx=None):
    """One epoch of training with multi-teacher distillation"""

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
    model_t = module_list[-1]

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
        with torch.no_grad():
            feat_t, logit_t = model_t(input, is_feat=True, preact=preact)
            feat_t = [f.detach() for f in feat_t]

        loss_cls = criterion_cls(logit_s, target)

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
            teacher_info = f'T:{teacher_idx} ' if teacher_idx is not None else ''
            temp_info = f'Temp:{criterion_kd.current_temperature:.2f} ' if hasattr(criterion_kd, 'current_temperature') else ''

            print(f'Epoch: [{epoch}][{idx}/{len(train_loader)}]\t{teacher_info}{temp_info}'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  f'Acc@5 {top5.val:.3f} ({top5.avg:.3f})')

    print(f' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}')
    return top1.avg, losses.avg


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


def parse_option():
    hostname = socket.gethostname()

    parser = argparse.ArgumentParser('Multi-Teacher Self-Aware Knowledge Distillation - Three-Phase (Swapped)')

    # Basic settings
    parser.add_argument('--print_freq', type=int, default=100, help='print frequency')
    parser.add_argument('--tb_freq', type=int, default=500, help='tb frequency')
    parser.add_argument('--save_freq', type=int, default=40, help='save frequency')
    parser.add_argument('--batch_size', type=int, default=64, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=8, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=240, help='number of training epochs')
    parser.add_argument('--init_epochs', type=int, default=30, help='init training for two-stage methods')

    # Optimization
    parser.add_argument('--learning_rate', type=float, default=0.05, help='learning rate')
    parser.add_argument('--lr_decay_epochs', type=str, default='150,180,210', help='where to decay lr')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1, help='decay rate for learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')

    # Dataset and model
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100'], help='dataset')
    parser.add_argument('--model_s', type=str, default='resnet8',
                        choices=['resnet8', 'resnet14', 'resnet20', 'resnet32', 'resnet44', 'resnet56', 'resnet110',
                                 'resnet8x4', 'resnet32x4', 'wrn_16_1', 'wrn_16_2', 'wrn_40_1', 'wrn_40_2',
                                 'vgg8', 'vgg11', 'vgg13', 'vgg16', 'vgg19', 'ResNet50',
                                 'MobileNetV2', 'ShuffleV1', 'ShuffleV2'])

    # Multi-teacher paths
    parser.add_argument('--path_t', type=str, nargs='+', default=None,
                        help='teacher model snapshots (multiple paths for multi-teacher)')

    # Distillation
    parser.add_argument('--distill', type=str, default='kd',
                        choices=['kd', 'hint', 'attention', 'similarity',
                                 'correlation', 'vid', 'crd', 'kdsvd', 'fsp',
                                 'rkd', 'pkt', 'abound', 'factor', 'nst',
                                 'multi_teacher'])
    parser.add_argument('--trial', type=str, default='1', help='trial id')

    # Loss weights
    parser.add_argument('-r', '--gamma', type=float, default=0.1, help='weight for classification')
    parser.add_argument('-a', '--alpha', type=float, default=0.9, help='weight balance for KD')
    parser.add_argument('-b', '--beta', type=float, default=0.0, help='weight balance for other losses')

    # KL distillation
    parser.add_argument('--kd_T', type=float, default=4, help='temperature for KD distillation')

    # Multi-teacher specific - THREE PHASE (SWAPPED)
    parser.add_argument('--split_ratio_1', type=float, default=0.6,
                        help='Fraction of epochs for Phase 1 (curriculum learning)')
    parser.add_argument('--split_ratio_2', type=float, default=0.25,
                        help='Fraction of epochs for Phase 2 (pareto-optimal teacher)')
    # Phase 3 gets remainder: 1 - split_ratio_1 - split_ratio_2

    parser.add_argument('--use_adaptive_temp', action='store_true',
                        help='use adaptive temperature based on student progress')
    parser.add_argument('--min_temp', type=float, default=2.0,
                        help='minimum temperature for adaptive scheduling')
    parser.add_argument('--max_temp', type=float, default=6.0,
                        help='maximum temperature for adaptive scheduling')
    parser.add_argument('--temp_window_size', type=int, default=10,
                        help='window size for trend-based temperature adaptation')

    # NCE distillation
    parser.add_argument('--feat_dim', type=int, default=128, help='feature dimension')
    parser.add_argument('--mode', type=str, default='exact', choices=['exact', 'relax'])
    parser.add_argument('--nce_k', type=int, default=16384)
    parser.add_argument('--nce_t', type=float, default=0.07)
    parser.add_argument('--nce_m', type=float, default=0.5)

    # Hint layer
    parser.add_argument('--hint_layer', default=2, type=int, choices=[0, 1, 2, 3, 4])

    # Other
    parser.add_argument('--seed', type=int, default=0, help='random seed')

    opt = parser.parse_args()

    # Set different learning rate for mobile/shuffle models
    if opt.model_s in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
        opt.learning_rate = 0.01

    # Set paths
    if hostname.startswith('visiongpu'):
        opt.model_path = '/path/to/my/student_model'
        opt.tb_path = '/path/to/my/student_tensorboards'
    else:
        opt.model_path = './save/student_model'
        opt.tb_path = './save/student_tensorboards'

    # Parse learning rate decay epochs
    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = list([])
    for it in iterations:
        opt.lr_decay_epochs.append(int(it))

    # Handle model names
    if opt.distill == 'multi_teacher':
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


def main():
    best_acc = 0

    opt = parse_option()
    set_seed(opt.seed)

    # Tensorboard logger
    logger = tb_logger.Logger(logdir=opt.tb_folder, flush_secs=2)

    # Dataloader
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
    else:
        raise NotImplementedError(opt.dataset)

    # Multi-teacher setup
    if opt.distill == 'multi_teacher':
        # Initialize multi-teacher manager
        teacher_manager = MultiTeacherManager(opt.path_t, n_cls)

        # Evaluate all teachers
        criterion_cls = nn.CrossEntropyLoss()
        teacher_manager.evaluate_teachers(val_loader, criterion_cls, opt)

        # Create THREE-PHASE epoch schedule (SWAPPED)
        teacher_manager.create_three_phase_schedule(
            opt.epochs,
            split_ratio_1=opt.split_ratio_1,
            split_ratio_2=opt.split_ratio_2
        )

        # Use first teacher for initialization
        model_t = teacher_manager.teachers[0]
    else:
        # Single teacher mode
        from helper.loops import train_distill as train
        model_t = MultiTeacherManager.load_teacher(
            opt.path_t[0],
            MultiTeacherManager.get_teacher_name(opt.path_t[0]),
            n_cls
        )

    # Build student model
    model_s = model_dict[opt.model_s](num_classes=n_cls)

    # Initialize modules
    data = torch.randn(2, 3, 32, 32)

    # Move models and data to CUDA if available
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

    # Initialize distillation method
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

    # Append teacher after optimizer to avoid weight_decay
    module_list.append(model_t)

    if torch.cuda.is_available():
        module_list.cuda()
        criterion_list.cuda()
        cudnn.benchmark = True

    # Validate teacher accuracy (single teacher mode only)
    if opt.distill != 'multi_teacher':
        teacher_acc, _, _ = validate(val_loader, model_t, criterion_cls, opt)
        print('teacher accuracy: ', teacher_acc)

    # Training routine
    for epoch in range(1, opt.epochs + 1):

        adjust_learning_rate(epoch, opt, optimizer)
        print("==> training...")

        time1 = time.time()

        if opt.distill == 'multi_teacher':
            # Check for phase transition
            if teacher_manager.is_phase_transition(epoch):
                phase = teacher_manager.get_current_phase(epoch)
                print(f'\n{"="*80}')
                print(f'ENTERING PHASE {phase}')
                if phase == 1:
                    print('Strategy: Curriculum learning with all teachers')
                elif phase == 2:
                    print('Strategy: Pareto-optimal teacher refinement')
                elif phase == 3:
                    print('Strategy: Best teacher exploitation')
                print(f'{"="*80}\n')

            # Get current teacher for this epoch
            current_teacher = teacher_manager.get_current_teacher(epoch)
            current_teacher_name = teacher_manager.get_current_teacher_name(epoch)
            teacher_idx = teacher_manager.get_current_teacher_idx(epoch)
            current_phase = teacher_manager.get_current_phase(epoch)

            # Update the teacher in module list
            module_list[-1] = current_teacher.cuda() if torch.cuda.is_available() else current_teacher

            print(f"==> Epoch {epoch} [Phase {current_phase}]: Using Teacher {teacher_idx} ({current_teacher_name})")

            # Train with current teacher
            train_acc, train_loss = train_distill_multi_teacher(
                epoch, train_loader, module_list, criterion_list,
                optimizer, opt, teacher_idx
            )

            # Log teacher info and phase
            logger.log_value('teacher_idx', teacher_idx, epoch)
            logger.log_value('phase', current_phase, epoch)
            if hasattr(criterion_kd, 'current_temperature'):
                logger.log_value('temperature', criterion_kd.current_temperature, epoch)
        else:
            # Standard single-teacher training
            train_acc, train_loss = train(
                epoch, train_loader, module_list, criterion_list,
                optimizer, opt
            )

        time2 = time.time()
        print('epoch {}, total time {:.2f}'.format(epoch, time2 - time1))

        logger.log_value('train_acc', train_acc, epoch)
        logger.log_value('train_loss', train_loss, epoch)

        # Validation
        test_acc, test_acc_top5, test_loss = validate(val_loader, model_s, criterion_cls, opt)

        # CRITICAL: Finalize Phase 2 teacher at end of Phase 1 (SWAPPED)
        if opt.distill == 'multi_teacher' and epoch == teacher_manager.phase_boundaries['phase1_end']:
            print(f'\n==> End of Phase 1 (Epoch {epoch}). Finalizing Phase 2 teacher selection...')
            teacher_manager.finalize_phase2_teacher(test_acc)

        # Update adaptive temperature if using multi-teacher with adaptive temp
        if opt.distill == 'multi_teacher' and opt.use_adaptive_temp:
            # Check if teacher changed
            teacher_changed = teacher_manager.is_teacher_changed(epoch)
            teacher_acc = teacher_manager.get_teacher_accuracy(epoch)

            # Update temperature
            new_temp = criterion_kd.update_temperature(
                test_acc, epoch, opt.epochs,
                teacher_changed=teacher_changed,
                teacher_acc=teacher_acc
            )

            # Get diagnostics
            diag = criterion_kd.get_diagnostics()

            # Print detailed status with component breakdown
            if teacher_changed:
                print(f'Temperature reset to: {new_temp:.2f} [TEACHER CHANGED]')
            else:
                print(f'Temperature: {new_temp:.2f} | Gap: {diag["gap"]:.1f}% (rel:{diag["relative_gap"]*100:.1f}%)')
                print(f'  Components: Base={diag["gap_base_temp"]:.2f} Sched={diag["schedule_bias"]:.2f} '
                      f'Dyn={diag["dynamics_adjustment"]:.2f} Over={diag["overfitting_penalty"]:.2f}')
                print(f'  EMA: {diag["ema_acc"]:.2f}% | RBest: {diag["recent_best"]:.2f}% | '
                      f'GBest: {diag["global_best"]:.2f}% | GDecline: {diag["global_decline"]:.2f}%')

            # Log all diagnostics
            logger.log_value('knowledge_gap', diag['gap'], epoch)
            logger.log_value('relative_gap', diag['relative_gap'], epoch)
            logger.log_value('ema_student_acc', diag['ema_acc'], epoch)
            logger.log_value('recent_best_acc', diag['recent_best'], epoch)
            logger.log_value('global_best_acc', diag['global_best'], epoch)
            logger.log_value('global_decline', diag['global_decline'], epoch)
            logger.log_value('improvement_from_recent_best', diag['improvement_from_recent_best'], epoch)
            logger.log_value('gap_base_temp', diag['gap_base_temp'], epoch)
            logger.log_value('schedule_bias', diag['schedule_bias'], epoch)
            logger.log_value('dynamics_adjustment', diag['dynamics_adjustment'], epoch)
            logger.log_value('overfitting_penalty', diag['overfitting_penalty'], epoch)

        logger.log_value('test_acc', test_acc, epoch)
        logger.log_value('test_loss', test_loss, epoch)
        logger.log_value('test_acc_top5', test_acc_top5, epoch)

        # Save the best model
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

            # Save additional info for multi-teacher
            if opt.distill == 'multi_teacher':
                mt_info = {
                    'teacher_schedule': teacher_manager.schedule,
                    'teacher_accuracies': teacher_manager.teacher_accuracies,
                    'teacher_names': teacher_manager.teacher_names,
                    'teacher_params': teacher_manager.teacher_params,
                    'phase_boundaries': teacher_manager.phase_boundaries,
                    'split_ratio_1': opt.split_ratio_1,
                    'split_ratio_2': opt.split_ratio_2,
                    'phase2_teacher_idx': teacher_manager.phase2_teacher_idx if teacher_manager.phase2_teacher_locked else None
                }
                info_file = os.path.join(opt.save_folder, 'multi_teacher_info.pth')
                torch.save(mt_info, info_file)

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

    # Save multi-teacher summary if applicable
    if opt.distill == 'multi_teacher':
        summary = {
            'best_acc': best_acc,
            'teacher_schedule': teacher_manager.schedule,
            'teacher_accuracies': teacher_manager.teacher_accuracies,
            'teacher_names': teacher_manager.teacher_names,
            'teacher_params': teacher_manager.teacher_params,
            'phase_boundaries': teacher_manager.phase_boundaries,
            'phase2_teacher_idx': teacher_manager.phase2_teacher_idx,
            'epoch_allocation': [teacher_manager.schedule.count(i) for i in range(len(teacher_manager.teachers))]
        }

        print('\n' + '='*80)
        print('THREE-PHASE MULTI-TEACHER TRAINING SUMMARY (PHASES 2 & 3 SWAPPED)')
        print('='*80)
        print(f'Best Student Accuracy: {best_acc:.2f}%')
        print(f'\nPhase Boundaries:')
        print(f'  Phase 1 (Curriculum): Epochs 1-{teacher_manager.phase_boundaries["phase1_end"]}')
        print(f'  Phase 2 (Pareto-Optimal): Epochs {teacher_manager.phase_boundaries["phase1_end"]+1}-{teacher_manager.phase_boundaries["phase2_end"]}')
        print(f'  Phase 3 (Best Teacher): Epochs {teacher_manager.phase_boundaries["phase2_end"]+1}-{teacher_manager.phase_boundaries["phase3_end"]}')

        if teacher_manager.phase2_teacher_idx is not None:
            print(f'  Phase 2 Teacher: {teacher_manager.teacher_names[teacher_manager.phase2_teacher_idx]} (dynamically selected)')

        print(f'\nTeacher Usage:')
        for i, (name, acc, params) in enumerate(zip(
            teacher_manager.teacher_names,
            teacher_manager.teacher_accuracies,
            teacher_manager.teacher_params)):
            epochs_used = teacher_manager.schedule.count(i)
            marker = ' [PHASE 2]' if i == teacher_manager.phase2_teacher_idx else ''
            print(f'  Teacher {i} ({name}): {acc:.2f}%, {params/1e6:.2f}M params - Used for {epochs_used} epochs{marker}')
        print('='*80)


if __name__ == '__main__':
    main()
