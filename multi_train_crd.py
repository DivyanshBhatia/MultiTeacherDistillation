"""
Fixed Multi-Teacher Self-Aware Knowledge Distillation with CRD Support
Three-Phase Curriculum: Curriculum → Best Teacher → Pareto-Optimal Teacher
CRD-enabled for multi-teacher training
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
        """Find Pareto-optimal teacher based on proximity to student on Pareto curve"""
        if student_acc is not None and isinstance(student_acc, torch.Tensor):
            student_acc = student_acc.cpu().item()
        accuracies = np.array(self.teacher_accuracies)
        params = np.array(self.teacher_params)

        best_idx = np.argmax(accuracies)

        if student_acc is not None:
            print(f'\n==> Dynamic Pareto-Optimal Teacher Selection (Phase 3):')
            print(f'Student accuracy at end of Phase 2: {student_acc:.2f}%')

            better_teachers = accuracies > student_acc

            if not np.any(better_teachers):
                print(f'Student exceeds all teachers! Using best teacher for Phase 3.')
                return best_idx

            pareto_mask = np.ones(len(accuracies), dtype=bool)
            for i in range(len(accuracies)):
                for j in range(len(accuracies)):
                    if i != j:
                        if accuracies[j] > accuracies[i] and params[j] < params[i]:
                            pareto_mask[i] = False
                            break

            candidates = better_teachers & pareto_mask
            candidates[best_idx] = False

            if not np.any(candidates):
                candidates = better_teachers.copy()
                candidates[best_idx] = False

            if not np.any(candidates):
                print(f'No suitable candidates. Using best teacher for Phase 3.')
                return best_idx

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

            return nearest_idx

        else:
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
        """Three-Phase Curriculum with proportional allocation"""
        if not self.teacher_accuracies:
            raise ValueError("Teachers not evaluated yet!")

        if split_ratio_1 + split_ratio_2 >= 1.0:
            raise ValueError(f"split_ratio_1 + split_ratio_2 must be < 1.0")

        phase1_epochs = int(total_epochs * split_ratio_1)
        phase2_epochs = int(total_epochs * split_ratio_2)
        phase3_epochs = total_epochs - phase1_epochs - phase2_epochs

        self.phase_boundaries = {
            'phase1_end': phase1_epochs,
            'phase2_end': phase1_epochs + phase2_epochs,
            'phase3_end': total_epochs
        }

        accuracies = np.array(self.teacher_accuracies)

        # Phase 1: Proportional allocation
        sorted_indices = np.argsort(accuracies)
        sorted_accuracies = accuracies[sorted_indices]
        normalized = sorted_accuracies / sorted_accuracies.sum()
        epoch_allocation = (normalized * phase1_epochs).astype(int)

        diff = phase1_epochs - epoch_allocation.sum()
        if diff > 0:
            for i in range(min(diff, len(epoch_allocation))):
                epoch_allocation[i] += 1
        elif diff < 0:
            for i in range(len(epoch_allocation)-1, max(len(epoch_allocation)+diff-1, -1), -1):
                if epoch_allocation[i] > 0:
                    epoch_allocation[i] -= 1

        self.schedule = []
        for i, num_epochs in enumerate(epoch_allocation):
            teacher_idx = sorted_indices[i]
            self.schedule.extend([teacher_idx] * num_epochs)

        # Phase 2: Best teacher
        best_idx = np.argmax(accuracies)
        self.schedule.extend([best_idx] * phase2_epochs)

        # Phase 3: Tentative pareto-optimal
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
        print(f'  Teacher {best_idx} ({self.teacher_names[best_idx]}): '
              f'{phase2_epochs} epochs ({accuracies[best_idx]:.2f}%)')

        print(f'\nPhase 3 (Epochs {phase1_epochs+phase2_epochs+1}-{total_epochs}): Pareto-Optimal (DYNAMIC)')
        print(f'  Tentative: Teacher {tentative_pareto_idx} ({self.teacher_names[tentative_pareto_idx]})')

        print('='*80)

        return self.schedule

    def finalize_phase3_teacher(self, student_acc):
        """Finalize Phase 3 teacher selection based on student accuracy"""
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
        print(f'{"="*80}')
        print(f'Selected: Teacher {pareto_idx} ({self.teacher_names[pareto_idx]})')
        print(f'{"="*80}\n')

    def get_current_phase(self, epoch):
        """Determine current phase"""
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
        """Get teacher name"""
        return self.teacher_names[self.schedule[epoch - 1]]

    def get_current_teacher_idx(self, epoch):
        """Get teacher index"""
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


def train_distill_multi_teacher_crd(epoch, train_loader, module_list, criterion_list,
                                    optimizer, opt, teacher_idx=None):
    """One epoch of training with multi-teacher CRD distillation"""

    for module in module_list:
        module.train()
    module_list[-1].eval()  # Teacher always in eval mode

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
        # CRD requires additional data
        input, target, index, contrast_idx = data
        data_time.update(time.time() - end)

        input = input.float()
        if torch.cuda.is_available():
            input = input.cuda()
            target = target.cuda()
            index = index.cuda()
            contrast_idx = contrast_idx.cuda()

        # Forward pass
        feat_s, logit_s = model_s(input, is_feat=True)
        with torch.no_grad():
            feat_t, logit_t = model_t(input, is_feat=True)
            feat_t = [f.detach() for f in feat_t]

        # Classification loss
        loss_cls = criterion_cls(logit_s, target)

        # CRD loss uses features instead of logits
        f_s = feat_s[-1]
        f_t = feat_t[-1]
        loss_kd = criterion_kd(f_s, f_t, target, index, contrast_idx)

        # Combined loss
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

            print(f'Epoch: [{epoch}][{idx}/{len(train_loader)}]\t{teacher_info}'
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

    parser = argparse.ArgumentParser('Multi-Teacher CRD Knowledge Distillation')

    # Basic settings
    parser.add_argument('--print_freq', type=int, default=100)
    parser.add_argument('--tb_freq', type=int, default=500)
    parser.add_argument('--save_freq', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=240)

    # Optimization
    parser.add_argument('--learning_rate', type=float, default=0.05)
    parser.add_argument('--lr_decay_epochs', type=str, default='150,180,210')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--momentum', type=float, default=0.9)

    # Dataset and model
    parser.add_argument('--dataset', type=str, default='cifar100')
    parser.add_argument('--model_s', type=str, default='resnet8')
    parser.add_argument('--path_t', type=str, nargs='+', required=True)

    # Distillation
    parser.add_argument('--distill', type=str, default='multi_teacher_crd',
                        choices=['crd', 'multi_teacher_crd'])
    parser.add_argument('--trial', type=str, default='1')

    # Loss weights
    parser.add_argument('-r', '--gamma', type=float, default=0.1)
    parser.add_argument('-a', '--alpha', type=float, default=0.9)
    parser.add_argument('-b', '--beta', type=float, default=0.0)

    # Multi-teacher phases
    parser.add_argument('--split_ratio_1', type=float, default=0.6)
    parser.add_argument('--split_ratio_2', type=float, default=0.25)

    # CRD specific
    parser.add_argument('--feat_dim', type=int, default=128)
    parser.add_argument('--mode', type=str, default='exact')
    parser.add_argument('--nce_k', type=int, default=16384)
    parser.add_argument('--nce_t', type=float, default=0.07)
    parser.add_argument('--nce_m', type=float, default=0.5)

    parser.add_argument('--seed', type=int, default=0)

    opt = parser.parse_args()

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
    if opt.distill == 'multi_teacher_crd':
        if len(opt.path_t) > 1:
            teacher_names = [MultiTeacherManager.get_teacher_name(p) for p in opt.path_t]
            opt.model_t = '+'.join(teacher_names[:2]) + f'_mt{len(teacher_names)}_crd'
        else:
            opt.model_t = MultiTeacherManager.get_teacher_name(opt.path_t[0]) + '_crd'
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

    # Dataloader - ALWAYS use CRD dataloader for multi_teacher_crd
    if opt.dataset == 'cifar100':
        train_loader, val_loader, n_data = get_cifar100_dataloaders_sample(
            batch_size=opt.batch_size,
            num_workers=opt.num_workers,
            k=opt.nce_k,
            mode=opt.mode)
        n_cls = 100
    else:
        raise NotImplementedError(opt.dataset)

    # Multi-teacher setup with CRD
    if opt.distill == 'multi_teacher_crd':
        # Initialize multi-teacher manager
        teacher_manager = MultiTeacherManager(opt.path_t, n_cls)

        # Evaluate all teachers
        criterion_cls = nn.CrossEntropyLoss()
        teacher_manager.evaluate_teachers(val_loader, criterion_cls, opt)

        # Create THREE-PHASE epoch schedule
        teacher_manager.create_three_phase_schedule(
            opt.epochs,
            split_ratio_1=opt.split_ratio_1,
            split_ratio_2=opt.split_ratio_2
        )

        # Use first teacher for initialization
        model_t = teacher_manager.teachers[0]
    else:
        # Single teacher CRD mode
        model_t_name = MultiTeacherManager.get_teacher_name(opt.path_t[0])
        model_t = MultiTeacherManager([opt.path_t[0]], n_cls).teachers[0]

    # Build student model
    model_s = model_dict[opt.model_s](num_classes=n_cls)

    # Initialize modules
    data = torch.randn(2, 3, 32, 32)

    # Move models to CUDA if available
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
    criterion_div = DistillKL(4.0)  # Not used in CRD but needed for compatibility

    # Initialize CRD criterion
    print('==> Initializing CRD criterion...')
    opt.s_dim = feat_s[-1].shape[1]
    opt.t_dim = feat_t[-1].shape[1]
    opt.n_data = n_data
    criterion_kd = CRDLoss(opt)

    # Add CRD embeddings to trainable modules
    module_list.append(criterion_kd.embed_s)
    module_list.append(criterion_kd.embed_t)
    trainable_list.append(criterion_kd.embed_s)
    trainable_list.append(criterion_kd.embed_t)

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

    print('\n' + '='*80)
    print('MULTI-TEACHER CRD TRAINING CONFIGURATION')
    print('='*80)
    print(f'Distillation Method: CRD (Contrastive Representation Distillation)')
    print(f'Student Model: {opt.model_s}')
    print(f'Number of Teachers: {len(teacher_manager.teachers) if opt.distill == "multi_teacher_crd" else 1}')
    print(f'NCE Parameters: k={opt.nce_k}, t={opt.nce_t}, m={opt.nce_m}')
    print(f'Feature Dimension: {opt.feat_dim}')
    print('='*80 + '\n')

    # Validate teacher accuracy (single teacher mode only)
    if opt.distill != 'multi_teacher_crd':
        teacher_acc, _, _ = validate(val_loader, model_t, criterion_cls, opt)
        print('teacher accuracy: ', teacher_acc)

    # Training routine
    for epoch in range(1, opt.epochs + 1):

        adjust_learning_rate(epoch, opt, optimizer)
        print("==> training...")

        time1 = time.time()

        if opt.distill == 'multi_teacher_crd':
            # Check for phase transition
            if teacher_manager.is_phase_transition(epoch):
                phase = teacher_manager.get_current_phase(epoch)
                print(f'\n{"="*80}')
                print(f'ENTERING PHASE {phase}')
                if phase == 1:
                    print('Strategy: Curriculum learning with all teachers (CRD)')
                elif phase == 2:
                    print('Strategy: Best teacher exploitation (CRD)')
                elif phase == 3:
                    print('Strategy: Pareto-optimal teacher refinement (CRD)')
                print(f'{"="*80}\n')

            # Get current teacher for this epoch
            current_teacher = teacher_manager.get_current_teacher(epoch)
            current_teacher_name = teacher_manager.get_current_teacher_name(epoch)
            teacher_idx = teacher_manager.get_current_teacher_idx(epoch)
            current_phase = teacher_manager.get_current_phase(epoch)

            # Check if teacher changed - need to reinitialize CRD embeddings
            if teacher_manager.is_teacher_changed(epoch):
                print(f'\n==> Teacher changed! Reinitializing CRD embeddings for new teacher...')

                # Update teacher in module list
                module_list[-1] = current_teacher.cuda() if torch.cuda.is_available() else current_teacher

                # Get teacher feature dimension
                with torch.no_grad():
                    model_t_new = module_list[-1]
                    model_t_new.eval()
                    feat_t_new, _ = model_t_new(data, is_feat=True)
                    opt.t_dim = feat_t_new[-1].shape[1]

                # Create new CRD criterion with updated teacher dimension
                criterion_kd_new = CRDLoss(opt)

                # Replace old CRD embeddings with new ones
                module_list[1] = criterion_kd_new.embed_s
                module_list[2] = criterion_kd_new.embed_t

                # Update trainable list
                trainable_list = nn.ModuleList([])
                trainable_list.append(model_s)
                trainable_list.append(criterion_kd_new.embed_s)
                trainable_list.append(criterion_kd_new.embed_t)

                # Recreate optimizer with new parameters
                optimizer = optim.SGD(trainable_list.parameters(),
                                     lr=optimizer.param_groups[0]['lr'],  # Keep current LR
                                     momentum=opt.momentum,
                                     weight_decay=opt.weight_decay)

                # Update criterion list
                criterion_list[2] = criterion_kd_new
                criterion_kd = criterion_kd_new

                if torch.cuda.is_available():
                    module_list.cuda()
                    criterion_list.cuda()

                print(f'==> CRD embeddings reinitialized for Teacher {teacher_idx} ({current_teacher_name})')
                print(f'    Teacher feature dim: {opt.t_dim}, Student feature dim: {opt.s_dim}')
            else:
                # Just update teacher (embeddings stay the same)
                module_list[-1] = current_teacher.cuda() if torch.cuda.is_available() else current_teacher

            print(f"==> Epoch {epoch} [Phase {current_phase}]: Using Teacher {teacher_idx} ({current_teacher_name}) with CRD")

            # Train with current teacher using CRD
            train_acc, train_loss = train_distill_multi_teacher_crd(
                epoch, train_loader, module_list, criterion_list,
                optimizer, opt, teacher_idx
            )

            # Log teacher info and phase
            logger.log_value('teacher_idx', teacher_idx, epoch)
            logger.log_value('phase', current_phase, epoch)
        else:
            # Standard single-teacher CRD training
            train_acc, train_loss = train_distill_multi_teacher_crd(
                epoch, train_loader, module_list, criterion_list,
                optimizer, opt, None
            )

        time2 = time.time()
        print('epoch {}, total time {:.2f}'.format(epoch, time2 - time1))

        logger.log_value('train_acc', train_acc, epoch)
        logger.log_value('train_loss', train_loss, epoch)

        # Validation
        test_acc, test_acc_top5, test_loss = validate(val_loader, model_s, criterion_cls, opt)

        # CRITICAL: Finalize Phase 3 teacher at end of Phase 2
        if opt.distill == 'multi_teacher_crd' and epoch == teacher_manager.phase_boundaries['phase2_end']:
            print(f'\n==> End of Phase 2 (Epoch {epoch}). Finalizing Phase 3 teacher selection...')
            teacher_manager.finalize_phase3_teacher(test_acc)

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
            if opt.distill == 'multi_teacher_crd':
                mt_info = {
                    'teacher_schedule': teacher_manager.schedule,
                    'teacher_accuracies': teacher_manager.teacher_accuracies,
                    'teacher_names': teacher_manager.teacher_names,
                    'teacher_params': teacher_manager.teacher_params,
                    'phase_boundaries': teacher_manager.phase_boundaries,
                    'split_ratio_1': opt.split_ratio_1,
                    'split_ratio_2': opt.split_ratio_2,
                    'phase3_teacher_idx': teacher_manager.phase3_teacher_idx if teacher_manager.phase3_teacher_locked else None,
                    'distill_method': 'CRD'
                }
                info_file = os.path.join(opt.save_folder, 'multi_teacher_crd_info.pth')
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
    if opt.distill == 'multi_teacher_crd':
        summary = {
            'best_acc': best_acc,
            'teacher_schedule': teacher_manager.schedule,
            'teacher_accuracies': teacher_manager.teacher_accuracies,
            'teacher_names': teacher_manager.teacher_names,
            'teacher_params': teacher_manager.teacher_params,
            'phase_boundaries': teacher_manager.phase_boundaries,
            'phase3_teacher_idx': teacher_manager.phase3_teacher_idx,
            'epoch_allocation': [teacher_manager.schedule.count(i) for i in range(len(teacher_manager.teachers))],
            'distill_method': 'CRD'
        }

        print('\n' + '='*80)
        print('THREE-PHASE MULTI-TEACHER CRD TRAINING SUMMARY')
        print('='*80)
        print(f'Distillation Method: CRD (Contrastive Representation Distillation)')
        print(f'Best Student Accuracy: {best_acc:.2f}%')
        print(f'\nPhase Boundaries:')
        print(f'  Phase 1 (Curriculum): Epochs 1-{teacher_manager.phase_boundaries["phase1_end"]}')
        print(f'  Phase 2 (Best Teacher): Epochs {teacher_manager.phase_boundaries["phase1_end"]+1}-{teacher_manager.phase_boundaries["phase2_end"]}')
        print(f'  Phase 3 (Pareto-Optimal): Epochs {teacher_manager.phase_boundaries["phase2_end"]+1}-{teacher_manager.phase_boundaries["phase3_end"]}')

        if teacher_manager.phase3_teacher_idx is not None:
            print(f'  Phase 3 Teacher: {teacher_manager.teacher_names[teacher_manager.phase3_teacher_idx]} (dynamically selected)')

        print(f'\nTeacher Usage:')
        for i, (name, acc, params) in enumerate(zip(
            teacher_manager.teacher_names,
            teacher_manager.teacher_accuracies,
            teacher_manager.teacher_params)):
            epochs_used = teacher_manager.schedule.count(i)
            marker = ' [PHASE 3]' if i == teacher_manager.phase3_teacher_idx else ''
            print(f'  Teacher {i} ({name}): {acc:.2f}%, {params/1e6:.2f}M params - Used for {epochs_used} epochs{marker}')
        print('='*80)


if __name__ == '__main__':
    main()
