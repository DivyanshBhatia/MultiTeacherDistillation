"""
Multi-Teacher Knowledge Distillation with Ensemble Baselines
NOW WITH TINY IMAGENET SUPPORT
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
from dataset.cifar10 import get_cifar10_dataloaders, get_cifar10_dataloaders_sample

# ============================================================================
# TINY IMAGENET DATALOADER (copied from train.py)
# ============================================================================
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_tinyimagenet_dataloaders(data_folder='./data/imagenet', batch_size=64,
                                  num_workers=8, is_instance=False):
    """
    Get data loaders for Tiny ImageNet dataset
    """
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.RandomCrop(64, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    train_folder = os.path.join(data_folder, 'train')
    val_folder = os.path.join(data_folder, 'val')

    train_dataset = datasets.ImageFolder(train_folder, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_folder, transform=val_transform)

    print(f"Loaded Tiny ImageNet: {len(train_dataset)} training images, {len(val_dataset)} validation images")
    print(f"Number of classes: {len(train_dataset.classes)}")

    # For compatibility with distillation code that expects n_data
    n_data = len(train_dataset)

    if is_instance:
        # Add instance indices for contrastive learning
        from dataset.cifar100 import CIFAR100Instance
        # Create a wrapper that adds indices
        class ImageFolderInstance(datasets.ImageFolder):
            def __getitem__(self, index):
                img, target = super().__getitem__(index)
                return img, target, index

        train_dataset = ImageFolderInstance(train_folder, transform=train_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, n_data


def get_tinyimagenet_dataloaders_sample(data_folder='./data/imagenet', batch_size=64,
                                         num_workers=8, k=4096, mode='exact'):
    """
    Get Tiny ImageNet dataloaders with contrastive sampling for CRD
    """
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.RandomCrop(64, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    train_folder = os.path.join(data_folder, 'train')
    val_folder = os.path.join(data_folder, 'val')

    # Create instance dataset for CRD
    from dataset.cifar100 import CIFAR100InstanceSample

    class TinyImageNetInstanceSample(datasets.ImageFolder):
        def __init__(self, root, transform=None, k=4096, mode='exact', is_sample=True, percent=1.0):
            super().__init__(root, transform=transform)
            self.k = k
            self.mode = mode
            self.is_sample = is_sample

            num_classes = len(self.classes)
            num_samples = len(self.samples)
            label = [self.samples[i][1] for i in range(num_samples)]

            self.cls_positive = [[] for _ in range(num_classes)]
            for i in range(num_samples):
                self.cls_positive[label[i]].append(i)

            self.cls_negative = [[] for _ in range(num_classes)]
            for i in range(num_classes):
                for j in range(num_classes):
                    if j == i:
                        continue
                    self.cls_negative[i].extend(self.cls_positive[j])

            self.cls_positive = [np.asarray(self.cls_positive[i]) for i in range(num_classes)]
            self.cls_negative = [np.asarray(self.cls_negative[i]) for i in range(num_classes)]

            if 0 < percent < 1:
                n = int(len(self.cls_negative[0]) * percent)
                self.cls_negative = [np.random.permutation(self.cls_negative[i])[0:n]
                                    for i in range(num_classes)]

            self.cls_positive = np.asarray(self.cls_positive)
            self.cls_negative = np.asarray(self.cls_negative)

        def __getitem__(self, index):
            img, target = super().__getitem__(index)

            if not self.is_sample:
                return img, target, index
            else:
                if self.mode == 'exact':
                    pos_idx = index
                elif self.mode == 'relax':
                    pos_idx = np.random.choice(self.cls_positive[target], 1)[0]
                else:
                    raise NotImplementedError(self.mode)
                replace = True if self.k > len(self.cls_negative[target]) else False
                neg_idx = np.random.choice(self.cls_negative[target], self.k, replace=replace)
                sample_idx = np.hstack((np.asarray([pos_idx]), neg_idx))
                return img, target, index, sample_idx

    train_dataset = TinyImageNetInstanceSample(
        train_folder,
        transform=train_transform,
        k=k,
        mode=mode,
        is_sample=True
    )

    val_dataset = datasets.ImageFolder(val_folder, transform=val_transform)

    n_data = len(train_dataset)
    print(f"Loaded Tiny ImageNet (CRD mode): {n_data} training images")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, n_data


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

class SimpleCIFARToTinyImageNet(nn.Module):
    """
    Adapter to use CIFAR models (32x32) with Tiny ImageNet (64x64)
    Uses average pooling to downsample 64x64 → 32x32
    """
    def __init__(self, base_model, num_classes=200):
        super(SimpleCIFARToTinyImageNet, self).__init__()

        # Downsample 64x64 to 32x32
        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        self.base_model = base_model

        print(f'    SimpleCIFARToTinyImageNet initialized:')
        print(f'      Base model type: {type(base_model).__name__}')
        if hasattr(base_model, 'fc'):
            print(f'      FC layer: {base_model.fc}')
        elif hasattr(base_model, 'linear'):
            print(f'      Linear layer: {base_model.linear}')

    def forward(self, x, is_feat=False, preact=False):
        # Downsample input first: 64x64 → 32x32
        x_down = self.downsample(x)

        # Forward through base model
        # Try to call with is_feat parameter if the model supports it
        try:
            return self.base_model(x_down, is_feat=is_feat, preact=preact)
        except TypeError:
            # Model doesn't accept is_feat parameter (shouldn't happen with model_dict models)
            # Fall back to simple forward
            if is_feat:
                # Return empty features list and logits
                logits = self.base_model(x_down)
                return [], logits
            else:
                return self.base_model(x_down)

    def train(self, mode=True):
        super(SimpleCIFARToTinyImageNet, self).train(mode)
        self.base_model.train(mode)
        return self

    def eval(self):
        super(SimpleCIFARToTinyImageNet, self).eval()
        self.base_model.eval()
        return self


class TorchvisionResNetWrapper(nn.Module):
    """Wrapper to make torchvision ResNet compatible with is_feat=True interface"""

    def __init__(self, torchvision_model):
        super(TorchvisionResNetWrapper, self).__init__()
        self.model = torchvision_model
        self.conv1 = self.model.conv1
        self.bn1 = self.model.bn1
        self.relu = self.model.relu
        self.maxpool = self.model.maxpool
        self.layer1 = self.model.layer1
        self.layer2 = self.model.layer2
        self.layer3 = self.model.layer3
        self.layer4 = self.model.layer4
        self.avgpool = self.model.avgpool
        self.fc = self.model.fc

    def forward(self, x, is_feat=False, preact=False):
        if not is_feat:
            return self.model(x)

        features = []
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        features.append(x)

        x = self.layer1(x)
        features.append(x)

        x = self.layer2(x)
        features.append(x)

        x = self.layer3(x)
        features.append(x)

        x = self.layer4(x)
        features.append(x)

        x = self.avgpool(x)
        x_flat = torch.flatten(x, 1)
        logits = self.fc(x_flat)

        return features, logits

    def parameters(self):
        return self.model.parameters()

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict, strict=True):
        return self.model.load_state_dict(state_dict, strict=strict)

    def eval(self):
        self.model.eval()
        return self

    def train(self, mode=True):
        self.model.train(mode)
        return self

    def cuda(self):
        self.model.cuda()
        return self

    def cpu(self):
        self.model.cpu()
        return self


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
    """Average Ensemble Baseline"""
    def __init__(self, teachers, temperature=3.0):
        super(AverageEnsembleKD, self).__init__()
        self.teachers = teachers
        self.temperature = temperature
        self.current_temperature = temperature

        for teacher in self.teachers:
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False

        print(f'\n==> Average Ensemble Baseline:')
        print(f'  Using {len(teachers)} teachers with equal weights')
        print(f'  Temperature: {temperature}')

    def forward(self, logit_s, logit_t=None, input_for_teachers=None):
        if input_for_teachers is None:
            raise ValueError("Average Ensemble requires input_for_teachers")

        teacher_logits_list = []
        with torch.no_grad():
            for teacher in self.teachers:
                teacher_output = teacher(input_for_teachers)
                if isinstance(teacher_output, tuple):
                    teacher_logits = teacher_output[1]
                else:
                    teacher_logits = teacher_output
                teacher_logits_list.append(teacher_logits)

        avg_teacher_logits = torch.stack(teacher_logits_list).mean(dim=0)

        T = self.temperature
        p_s = F.log_softmax(logit_s / T, dim=1)
        p_t = F.softmax(avg_teacher_logits / T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='batchmean') * (T * T)

        return loss


class WeightedEnsembleByAccuracy(nn.Module):
    """Weighted Ensemble by Teacher Accuracy"""
    def __init__(self, teachers, teacher_accuracies, temperature=3.0):
        super(WeightedEnsembleByAccuracy, self).__init__()
        self.teachers = teachers
        self.temperature = temperature
        self.current_temperature = temperature

        accuracies = torch.tensor(teacher_accuracies, dtype=torch.float32)
        self.weights = accuracies / accuracies.sum()

        for teacher in self.teachers:
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False

        print(f'\n==> Weighted Ensemble Baseline (by Accuracy):')
        for i, (w, acc) in enumerate(zip(self.weights, teacher_accuracies)):
            print(f'    Teacher {i}: weight={w:.3f} (acc={acc:.2f}%)')
        print(f'  Temperature: {temperature}')

    def forward(self, logit_s, logit_t=None, input_for_teachers=None):
        if input_for_teachers is None:
            raise ValueError("Weighted Ensemble requires input_for_teachers")

        teacher_logits_list = []
        with torch.no_grad():
            for teacher in self.teachers:
                teacher_output = teacher(input_for_teachers)
                if isinstance(teacher_output, tuple):
                    teacher_logits = teacher_output[1]
                else:
                    teacher_logits = teacher_output
                teacher_logits_list.append(teacher_logits)

        weighted_logits = sum(
            w.item() * logits for w, logits in zip(self.weights, teacher_logits_list)
        )

        T = self.temperature
        p_s = F.log_softmax(logit_s / T, dim=1)
        p_t = F.softmax(weighted_logits / T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='batchmean') * (T * T)

        return loss


class WeightedEnsembleBySizeDistance(nn.Module):
    """Weighted Ensemble by Parameter Distance"""
    def __init__(self, teachers, teacher_sizes, student_size, temperature=3.0):
        super(WeightedEnsembleBySizeDistance, self).__init__()
        self.teachers = teachers
        self.temperature = temperature
        self.current_temperature = temperature

        sizes = torch.tensor(teacher_sizes, dtype=torch.float32)
        student_sz = torch.tensor(student_size, dtype=torch.float32)

        distances = torch.abs(sizes - student_sz)
        inv_distances = 1.0 / (distances + 0.1)
        self.weights = inv_distances / inv_distances.sum()

        for teacher in self.teachers:
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False

        print(f'\n==> Weighted Ensemble Baseline (by Size Distance):')
        print(f'  Student size: {student_size:.2f}M params')
        for i, (w, size, dist) in enumerate(zip(self.weights, teacher_sizes, distances)):
            print(f'    Teacher {i}: weight={w:.3f} (size={size:.2f}M, dist={dist:.2f}M)')
        print(f'  Temperature: {temperature}')

    def forward(self, logit_s, logit_t=None, input_for_teachers=None):
        if input_for_teachers is None:
            raise ValueError("Weighted Ensemble requires input_for_teachers")

        teacher_logits_list = []
        with torch.no_grad():
            for teacher in self.teachers:
                teacher_output = teacher(input_for_teachers)
                if isinstance(teacher_output, tuple):
                    teacher_logits = teacher_output[1]
                else:
                    teacher_logits = teacher_output
                teacher_logits_list.append(teacher_logits)

        weighted_logits = sum(
            w.item() * logits for w, logits in zip(self.weights, teacher_logits_list)
        )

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

    def __init__(self, teacher_paths, n_cls, dataset='cifar100'):
        self.teachers = []
        self.teacher_names = []
        self.teacher_accuracies = []
        self.teacher_params = []
        self.schedule = []
        self.phase_boundaries = {}
        self.phase3_teacher_locked = False
        self.phase3_teacher_idx = None
        self.dataset = dataset

        print(f'\n=== Initializing MultiTeacherManager ===')
        print(f'Target dataset: {dataset}, num_classes: {n_cls}')
        print(f'Loading {len(teacher_paths)} teachers...\n')

        for idx, path in enumerate(teacher_paths):
            print(f'\n--- Loading Teacher {idx+1}/{len(teacher_paths)} ---')
            teacher_name = self.get_teacher_name(path)
            teacher = self.load_teacher(path, teacher_name, n_cls, dataset)

            # Verify what we got
            print(f'Loaded teacher type: {type(teacher).__name__}')
            if isinstance(teacher, SimpleCIFARToTinyImageNet):
                print(f'  ✓ Teacher is wrapped with SimpleCIFARToTinyImageNet')
                print(f'  Base model type: {type(teacher.base_model).__name__}')
            else:
                print(f'  ℹ Teacher is unwrapped (type: {type(teacher).__name__})')

            self.teachers.append(teacher)
            self.teacher_names.append(teacher_name)

            n_params = sum(p.numel() for p in teacher.parameters())
            self.teacher_params.append(n_params)

            print(f'✓ Stored as Teacher {idx}: {teacher_name} ({n_params/1e6:.2f}M params)')

        print(f'\n=== All {len(self.teachers)} teachers loaded ===\n')

    @staticmethod
    def remap_torchvision_to_custom_keys(state_dict):
        """Remap torchvision-style keys to custom model keys"""
        new_state_dict = {}

        for key, value in state_dict.items():
            new_key = key

            if 'fc.' in new_key:
                new_key = new_key.replace('fc.', 'linear.')

            if 'downsample.' in new_key:
                new_key = new_key.replace('downsample.', 'shortcut.')

            new_state_dict[new_key] = value

        return new_state_dict

    @staticmethod
    def get_teacher_name(model_path):
        """Parse teacher name from path"""
        segments = model_path.split('/')[-2].split('_')
        if segments[0] != 'wrn':
            return segments[0]
        else:
            return segments[0] + '_' + segments[1] + '_' + segments[2]

    def load_teacher(self, model_path, model_name, n_cls, dataset='cifar100'):
        """Load a single teacher model with dataset-aware adaptation"""
        print(f'==> loading teacher model: {model_name}')
        print(f'    Target dataset: {dataset} ({n_cls} classes)')

        checkpoint = torch.load(model_path, weights_only=False)

        # Detect what dataset the checkpoint was trained on
        checkpoint_dataset = None
        if 'dataset' in checkpoint:
            checkpoint_dataset = checkpoint['dataset']
            print(f'    Checkpoint dataset (from metadata): {checkpoint_dataset}')

        if 'num_classes' in checkpoint:
            checkpoint_n_cls_meta = checkpoint['num_classes']
            print(f'    Checkpoint num_classes (from metadata): {checkpoint_n_cls_meta}')
            if checkpoint_dataset is None:
                if checkpoint_n_cls_meta == 100:
                    checkpoint_dataset = 'cifar100'
                elif checkpoint_n_cls_meta == 10:
                    checkpoint_dataset = 'cifar10'
                elif checkpoint_n_cls_meta == 200:
                    checkpoint_dataset = 'tinyimagenet'
                print(f'    Inferred checkpoint dataset: {checkpoint_dataset}')

        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        checkpoint_keys = list(state_dict.keys())
        has_fc = any('fc.' in k for k in checkpoint_keys)
        has_downsample = any('downsample.' in k for k in checkpoint_keys)
        has_linear = any('linear.' in k for k in checkpoint_keys)
        has_shortcut = any('shortcut.' in k for k in checkpoint_keys)

        # CRITICAL: Detect if checkpoint was saved with SimpleCIFARToTinyImageNet wrapper
        has_wrapper_keys = any('base_model.' in k for k in checkpoint_keys)
        has_downsample_layer = any(k.startswith('downsample.') for k in checkpoint_keys)
        is_wrapped_checkpoint = has_wrapper_keys or (has_downsample_layer and 'base_model' not in checkpoint_keys[0])

        if is_wrapped_checkpoint:
            print(f'    ⚠️  Checkpoint contains WRAPPER keys (SimpleCIFARToTinyImageNet)')
            print(f'    Sample keys: {checkpoint_keys[:3]}')

        uses_torchvision_names = has_fc or has_downsample

        conv1_key = 'conv1.weight' if 'conv1.weight' in state_dict else None
        if not conv1_key and 'base_model.conv1.weight' in state_dict:
            conv1_key = 'base_model.conv1.weight'

        if conv1_key:
            conv1_shape = state_dict[conv1_key].shape
            kernel_size = conv1_shape[2]
            is_cifar_style = (kernel_size == 3)
            print(f'    Conv1 kernel size: {kernel_size}x{kernel_size}')
        else:
            is_cifar_style = True

        # Get checkpoint's num_classes BEFORE stripping
        if is_wrapped_checkpoint:
            # Keys like 'base_model.fc.weight' or 'base_model.linear.weight'
            if 'base_model.fc.weight' in state_dict:
                checkpoint_n_cls = state_dict['base_model.fc.weight'].shape[0]
            elif 'base_model.linear.weight' in state_dict:
                checkpoint_n_cls = state_dict['base_model.linear.weight'].shape[0]
            else:
                checkpoint_n_cls = n_cls
        else:
            if 'fc.weight' in state_dict:
                checkpoint_n_cls = state_dict['fc.weight'].shape[0]
            elif 'linear.weight' in state_dict:
                checkpoint_n_cls = state_dict['linear.weight'].shape[0]
            else:
                checkpoint_n_cls = n_cls

        print(f'    Checkpoint has {checkpoint_n_cls} output classes (from FC layer shape)')

        # If metadata didn't give us dataset info, infer from checkpoint classes
        if checkpoint_dataset is None:
            if checkpoint_n_cls == 100:
                checkpoint_dataset = 'cifar100'
            elif checkpoint_n_cls == 10:
                checkpoint_dataset = 'cifar10'
            elif checkpoint_n_cls == 200:
                checkpoint_dataset = 'tinyimagenet'
            else:
                checkpoint_dataset = 'unknown'
            print(f'    Inferred checkpoint dataset from output classes: {checkpoint_dataset}')

        # *** CRITICAL: Handle wrapped checkpoints properly ***
        if is_wrapped_checkpoint:
            print(f'    >>> Loading WRAPPED checkpoint - will reconstruct wrapper <<<')

            # Step 1: Create the base model with the checkpoint's num_classes
            try:
                print(f'    Creating base model from model_dict with {checkpoint_n_cls} classes')
                base_model = model_dict[model_name](num_classes=checkpoint_n_cls)
                print(f'    Base model created: {model_name}')
            except KeyError:
                model_name_lower = model_name.lower()
                for key in model_dict.keys():
                    if key.lower() == model_name_lower:
                        print(f'    Using case-corrected: {key}')
                        base_model = model_dict[key](num_classes=checkpoint_n_cls)
                        break
                else:
                    raise KeyError(f'Model "{model_name}" not found')

            # Step 2: Wrap it
            print(f'    Wrapping base model with SimpleCIFARToTinyImageNet')
            model = SimpleCIFARToTinyImageNet(base_model, num_classes=checkpoint_n_cls)

            # Step 3: Load the FULL state dict (with wrapper keys) into wrapped model
            try:
                model.load_state_dict(state_dict, strict=True)
                print('==> Loaded wrapped checkpoint successfully (strict=True)')
            except RuntimeError as e:
                error_msg = str(e)
                print(f'    Strict loading failed: {error_msg[:200]}')
                print(f'    Trying strict=False...')
                missing, unexpected = model.load_state_dict(state_dict, strict=False)

                if missing:
                    print(f'    Missing {len(missing)} keys')
                if unexpected:
                    print(f'    Unexpected {len(unexpected)} keys')

            # Step 4: If target num_classes differs, replace final layer
            if checkpoint_n_cls != n_cls:
                print(f'    Adjusting final layer: {checkpoint_n_cls} → {n_cls} classes')
                if hasattr(model.base_model, 'fc'):
                    in_features = model.base_model.fc.in_features
                    model.base_model.fc = nn.Linear(in_features, n_cls)
                elif hasattr(model.base_model, 'linear'):
                    in_features = model.base_model.linear.in_features
                    model.base_model.linear = nn.Linear(in_features, n_cls)

            print(f'==> Returning WRAPPED model type: {type(model).__name__}')
            print('==> done')
            return model

        conv1_key = 'conv1.weight' if 'conv1.weight' in state_dict else None
        if conv1_key:
            conv1_shape = state_dict[conv1_key].shape
            kernel_size = conv1_shape[2]
            is_cifar_style = (kernel_size == 3)
            print(f'    Conv1 kernel size: {kernel_size}x{kernel_size}')
        else:
            is_cifar_style = True

        if model_name in ['ResNet50', 'ResNet34', 'ResNet18', 'ResNet101', 'ResNet152']:
            if uses_torchvision_names and not is_cifar_style:
                print(f'    Loading as ImageNet torchvision ResNet')
                import torchvision.models as tv_models

                tv_map = {
                    'ResNet18': tv_models.resnet18,
                    'ResNet34': tv_models.resnet34,
                    'ResNet50': tv_models.resnet50,
                    'ResNet101': tv_models.resnet101,
                    'ResNet152': tv_models.resnet152,
                }

                model = tv_map[model_name](pretrained=False)

                if n_cls != 1000:
                    in_features = model.fc.in_features
                    model.fc = nn.Linear(in_features, n_cls)

                model.load_state_dict(state_dict, strict=True)
                model = TorchvisionResNetWrapper(model)
                print('==> done')
                return model

            elif uses_torchvision_names and is_cifar_style:
                print(f'    CIFAR-adapted checkpoint with torchvision naming')
                print(f'    Remapping keys: fc->linear, downsample->shortcut')
                state_dict = self.remap_torchvision_to_custom_keys(state_dict)

        # Load base model
        try:
            # Get checkpoint's num_classes from state dict
            if 'fc.weight' in state_dict:
                checkpoint_n_cls = state_dict['fc.weight'].shape[0]
            elif 'linear.weight' in state_dict:
                checkpoint_n_cls = state_dict['linear.weight'].shape[0]
            else:
                checkpoint_n_cls = n_cls

            print(f'    Checkpoint has {checkpoint_n_cls} classes')

            # IMPORTANT: Create model with checkpoint's ORIGINAL num_classes
            # so we can load the weights properly
            model = model_dict[model_name](num_classes=checkpoint_n_cls)
            print(f'    Using model from model_dict: {model_name}')
        except KeyError:
            model_name_lower = model_name.lower()
            for key in model_dict.keys():
                if key.lower() == model_name_lower:
                    print(f'    Using case-corrected: {key}')
                    checkpoint_n_cls = n_cls
                    model = model_dict[key](num_classes=checkpoint_n_cls)
                    break
            else:
                raise KeyError(f'Model "{model_name}" not found')

        # Load state dict with the ORIGINAL number of classes
        try:
            model.load_state_dict(state_dict, strict=True)
            print('==> Loaded successfully (strict=True)')
        except RuntimeError as e:
            error_msg = str(e)
            print(f'    Strict loading failed: {error_msg[:200]}')
            print(f'    Trying strict=False...')
            missing, unexpected = model.load_state_dict(state_dict, strict=False)

            if missing:
                print(f'    Missing {len(missing)} keys')
            if unexpected:
                print(f'    Unexpected {len(unexpected)} keys')

        # NOW handle class mismatch and dataset adaptation

        # Detect if we need to adapt CIFAR → Tiny ImageNet
        # IMPORTANT: If checkpoint is ALREADY from Tiny ImageNet, don't wrap again!
        needs_cifar_to_tiny_adaptation = False

        if dataset == 'tinyimagenet':
            # If checkpoint is from CIFAR, we need adaptation
            if checkpoint_dataset in ['cifar100', 'cifar10']:
                needs_cifar_to_tiny_adaptation = True
                print(f'    ⚠️  Checkpoint is {checkpoint_dataset}, target is {dataset}')
            # If checkpoint is ALREADY tinyimagenet, no adaptation needed
            elif checkpoint_dataset == 'tinyimagenet':
                needs_cifar_to_tiny_adaptation = False
                print(f'    ℹ️  Checkpoint is already Tiny ImageNet - no wrapping needed')
            # Unknown dataset but model_dict (assume CIFAR)
            elif checkpoint_dataset is None or checkpoint_dataset == 'unknown':
                if model_name in model_dict or model_name.lower() in [k.lower() for k in model_dict.keys()]:
                    needs_cifar_to_tiny_adaptation = True
                    print(f'    ⚠️  Using model_dict model for Tiny ImageNet (assuming CIFAR-trained)')

        if needs_cifar_to_tiny_adaptation:
            print(f'    >>> ADAPTING CIFAR MODEL FOR TINY IMAGENET <<<')

            # Step 1: Replace the final layer if class count differs
            if checkpoint_n_cls != n_cls:
                print(f'    Step 1: Replacing final layer: {checkpoint_n_cls} → {n_cls} classes')
                if hasattr(model, 'fc'):
                    in_features = model.fc.in_features
                    print(f'      Old fc: {model.fc}')
                    model.fc = nn.Linear(in_features, n_cls)
                    print(f'      New fc: {model.fc}')
                elif hasattr(model, 'linear'):
                    in_features = model.linear.in_features
                    print(f'      Old linear: {model.linear}')
                    model.linear = nn.Linear(in_features, n_cls)
                    print(f'      New linear: {model.linear}')
            else:
                print(f'    Step 1: Class count matches ({n_cls}), no layer replacement needed')

            # Step 2: Wrap with downsampling adapter
            print(f'    Step 2: Wrapping with SimpleCIFARToTinyImageNet adapter')
            model = SimpleCIFARToTinyImageNet(model, num_classes=n_cls)
            print(f'    ✓ Model wrapped! (will downsample 64x64 → 32x32)')

        elif checkpoint_n_cls != n_cls:
            # Just replace final layer for class mismatch (same dataset family)
            print(f'    Replacing final layer only: {checkpoint_n_cls} → {n_cls} classes')
            if hasattr(model, 'fc'):
                in_features = model.fc.in_features
                model.fc = nn.Linear(in_features, n_cls)
            elif hasattr(model, 'linear'):
                in_features = model.linear.in_features
                model.linear = nn.Linear(in_features, n_cls)
        else:
            print(f'    No adaptation needed (checkpoint and target match)')

        print(f'==> Returning model type: {type(model).__name__}')
        print('==> done')
        return model

    def evaluate_teachers(self, val_loader, criterion, opt):
        """Evaluate all teachers on validation set"""
        print('\n==> Evaluating all teachers...')
        self.teacher_accuracies = []

        for i, teacher in enumerate(self.teachers):
            print(f'\n--- Evaluating Teacher {i} ({self.teacher_names[i]}) ---')

            # Debug: Test teacher with sample batch
            try:
                sample_batch = next(iter(val_loader))
                if len(sample_batch) == 3:
                    sample_input = sample_batch[0][:2]  # Take 2 samples
                else:
                    sample_input = sample_batch[0][:2]

                if torch.cuda.is_available():
                    teacher = teacher.cuda()
                    sample_input = sample_input.cuda()

                teacher.eval()
                with torch.no_grad():
                    # Test without is_feat first
                    try:
                        output = teacher(sample_input)
                        if isinstance(output, tuple):
                            output = output[-1]  # Get logits from (feat, logits)
                        print(f'  Input shape: {sample_input.shape}')
                        print(f'  Output shape: {output.shape}')
                        print(f'  ✓ Teacher forward pass successful')
                    except Exception as e:
                        print(f'  ✗ Teacher forward pass failed: {e}')
                        raise
            except Exception as e:
                print(f'  Error during teacher test: {e}')
                raise

            # Now run full validation
            acc, _, _ = validate(val_loader, teacher, criterion, opt)

            if isinstance(acc, torch.Tensor):
                acc = acc.cpu().item()

            self.teacher_accuracies.append(acc)
            print(f'Teacher {i} ({self.teacher_names[i]}): {acc:.2f}% | {self.teacher_params[i]/1e6:.2f}M params')

        return self.teacher_accuracies

    def find_pareto_optimal_teacher(self, student_acc=None):
        """Find Pareto-optimal teacher"""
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
                print(f'Student exceeds all teachers! Using best teacher.')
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
                return best_idx

            candidate_indices = np.where(candidates)[0]
            acc_distances = np.abs(accuracies[candidate_indices] - student_acc)
            nearest_idx = candidate_indices[np.argmin(acc_distances)]

            print(f'\nPhase 3 Teacher: {self.teacher_names[nearest_idx]}')
            return nearest_idx

        else:
            acc_norm = (accuracies - accuracies.min()) / (accuracies.max() - accuracies.min() + 1e-8)
            params_norm = (params - params.min()) / (params.max() - params.min() + 1e-8)
            efficiency_scores = acc_norm / (params_norm + 0.1)

            efficiency_scores_copy = efficiency_scores.copy()
            efficiency_scores_copy[best_idx] = -np.inf
            pareto_idx = np.argmax(efficiency_scores_copy)

            return pareto_idx

    def create_three_phase_schedule(self, total_epochs, split_ratio_1=0.6, split_ratio_2=0.25):
        """Create three-phase curriculum schedule"""
        if not self.teacher_accuracies:
            raise ValueError("Teachers not evaluated yet!")

        phase1_epochs = int(total_epochs * split_ratio_1)
        phase2_epochs = int(total_epochs * split_ratio_2)
        phase3_epochs = total_epochs - phase1_epochs - phase2_epochs

        self.phase_boundaries = {
            'phase1_end': phase1_epochs,
            'phase2_end': phase1_epochs + phase2_epochs,
            'phase3_end': total_epochs
        }

        accuracies = np.array(self.teacher_accuracies)

        sorted_indices = np.argsort(accuracies)
        sorted_accuracies = accuracies[sorted_indices]
        normalized = sorted_accuracies / sorted_accuracies.sum()
        epoch_allocation = (normalized * phase1_epochs).astype(int)

        diff = phase1_epochs - epoch_allocation.sum()
        if diff > 0:
            for i in range(min(diff, len(epoch_allocation))):
                epoch_allocation[i] += 1

        self.schedule = []
        for i, num_epochs in enumerate(epoch_allocation):
            teacher_idx = sorted_indices[i]
            self.schedule.extend([teacher_idx] * num_epochs)

        best_idx = np.argmax(accuracies)
        self.schedule.extend([best_idx] * phase2_epochs)

        tentative_pareto_idx = self.find_pareto_optimal_teacher(student_acc=None)
        self.schedule.extend([tentative_pareto_idx] * phase3_epochs)

        print('\n' + '='*80)
        print('THREE-PHASE CURRICULUM SCHEDULE')
        print('='*80)
        print(f'\nPhase 1 (Epochs 1-{phase1_epochs}): Curriculum Learning')
        print(f'\nPhase 2 (Epochs {phase1_epochs+1}-{phase1_epochs+phase2_epochs}): Best Teacher')
        print(f'\nPhase 3 (Epochs {phase1_epochs+phase2_epochs+1}-{total_epochs}): Pareto-Optimal')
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

        print(f'\nPHASE 3 TEACHER FINALIZED: {self.teacher_names[pareto_idx]}\n')

    def get_current_phase(self, epoch):
        """Get current phase"""
        if epoch <= self.phase_boundaries['phase1_end']:
            return 1
        elif epoch <= self.phase_boundaries['phase2_end']:
            return 2
        else:
            return 3

    def get_current_teacher(self, epoch):
        return self.teachers[self.schedule[epoch - 1]]

    def get_current_teacher_name(self, epoch):
        return self.teacher_names[self.schedule[epoch - 1]]

    def get_current_teacher_idx(self, epoch):
        return self.schedule[epoch - 1]

    def is_teacher_changed(self, epoch):
        if epoch == 1:
            return True
        return self.schedule[epoch - 1] != self.schedule[epoch - 2]

    def is_phase_transition(self, epoch):
        return epoch in [self.phase_boundaries['phase1_end'] + 1,
                        self.phase_boundaries['phase2_end'] + 1]

    def get_teacher_accuracy(self, epoch):
        return self.teacher_accuracies[self.schedule[epoch - 1]]


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_distill_multi_teacher(epoch, train_loader, module_list, criterion_list,
                                optimizer, opt, teacher_idx=None, is_ensemble=False):
    """One epoch of training"""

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

        if is_ensemble:
            loss_kd = criterion_kd(logit_s, input_for_teachers=input)
        else:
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
            print(f'Epoch: [{epoch}][{idx}/{len(train_loader)}]\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})')

    print(f' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}')
    return top1.avg, losses.avg


# ============================================================================
# ARGUMENT PARSING
# ============================================================================

def parse_option():
    parser = argparse.ArgumentParser('Multi-Teacher KD with Tiny ImageNet Support')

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

    # Dataset and model - UPDATED FOR TINY IMAGENET
    parser.add_argument('--dataset', type=str, default='cifar100',
                        choices=['cifar100', 'cifar10', 'tinyimagenet', 'imagenet'])
    parser.add_argument('--data_folder', type=str, default='./data/imagenet',
                        help='Path to Tiny ImageNet dataset')
    parser.add_argument('--model_s', type=str, default='resnet8',
                        choices=['resnet8', 'resnet14', 'resnet20', 'resnet32',
                                 'resnet44', 'resnet56', 'resnet110',
                                 'resnet8x4', 'resnet32x4', 'wrn_16_1', 'wrn_16_2',
                                 'wrn_40_1', 'wrn_40_2', 'vgg8', 'vgg11', 'vgg13',
                                 'vgg16', 'vgg19', 'ResNet50', 'MobileNetV2',
                                 'ShuffleV1', 'ShuffleV2'])

    # Multi-teacher paths
    parser.add_argument('--path_t', type=str, nargs='+', required=True,
                        help='Teacher model paths (multiple for multi-teacher)')

    # Distillation method
    parser.add_argument('--distill', type=str, default='kd',
                        choices=['kd', 'hint', 'crd', 'multi_teacher',
                                 'average_ensemble', 'weighted_ensemble_acc',
                                 'weighted_ensemble_size'])
    parser.add_argument('--trial', type=str, default='1')

    # Loss weights
    parser.add_argument('-r', '--gamma', type=float, default=0.1)
    parser.add_argument('-a', '--alpha', type=float, default=0.9)
    parser.add_argument('-b', '--beta', type=float, default=0.0)

    # KD parameters
    parser.add_argument('--kd_T', type=float, default=4)

    # Multi-teacher specific
    parser.add_argument('--split_ratio_1', type=float, default=0.6)
    parser.add_argument('--split_ratio_2', type=float, default=0.25)
    parser.add_argument('--use_adaptive_temp', action='store_true')
    parser.add_argument('--min_temp', type=float, default=2.0)
    parser.add_argument('--max_temp', type=float, default=6.0)
    parser.add_argument('--temp_window_size', type=int, default=10)

    # CRD parameters
    parser.add_argument('--feat_dim', type=int, default=128)
    parser.add_argument('--mode', type=str, default='exact')
    parser.add_argument('--nce_k', type=int, default=16384)
    parser.add_argument('--nce_t', type=float, default=0.07)
    parser.add_argument('--nce_m', type=float, default=0.5)

    # Hint layer
    parser.add_argument('--hint_layer', default=2, type=int)

    # Seed
    parser.add_argument('--seed', type=int, default=0)

    opt = parser.parse_args()

    # HANDLE IMAGENET -> TINYIMAGENET
    if opt.dataset == 'imagenet':
        print("Note: 'imagenet' interpreted as 'tinyimagenet' (200 classes, 64x64 images)")
        opt.dataset = 'tinyimagenet'

    if opt.model_s in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
        opt.learning_rate = 0.01

    opt.model_path = './save/student_model'
    opt.tb_path = './save/student_tensorboards'

    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = [int(it) for it in iterations]

    is_ensemble = opt.distill in ['average_ensemble', 'weighted_ensemble_acc',
                                   'weighted_ensemble_size']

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

    logger = tb_logger.Logger(logdir=opt.tb_folder, flush_secs=2)

    # ========================================================================
    # DATALOADER - UPDATED WITH TINY IMAGENET SUPPORT
    # ========================================================================
    if opt.dataset == 'cifar100':
        if opt.distill in ['crd']:
            train_loader, val_loader, n_data = get_cifar100_dataloaders_sample(
                batch_size=opt.batch_size, num_workers=opt.num_workers,
                k=opt.nce_k, mode=opt.mode)
        else:
            train_loader, val_loader, n_data = get_cifar100_dataloaders(
                batch_size=opt.batch_size, num_workers=opt.num_workers,
                is_instance=True)
        n_cls = 100

    elif opt.dataset == 'cifar10':
        if opt.distill in ['crd']:
            train_loader, val_loader, n_data = get_cifar10_dataloaders_sample(
                batch_size=opt.batch_size, num_workers=opt.num_workers,
                k=opt.nce_k, mode=opt.mode)
        else:
            train_loader, val_loader, n_data = get_cifar10_dataloaders(
                batch_size=opt.batch_size, num_workers=opt.num_workers,
                is_instance=True)
        n_cls = 10

    elif opt.dataset == 'tinyimagenet':
        # TINY IMAGENET: 200 classes, 64x64 images
        if opt.distill in ['crd']:
            train_loader, val_loader, n_data = get_tinyimagenet_dataloaders_sample(
                data_folder=opt.data_folder,
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                k=opt.nce_k,
                mode=opt.mode
            )
        else:
            train_loader, val_loader, n_data = get_tinyimagenet_dataloaders(
                data_folder=opt.data_folder,
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                is_instance=True
            )
        n_cls = 200
        print(f'\n==> Using Tiny ImageNet: {n_cls} classes, 64x64 images')
        print(f'    Data folder: {opt.data_folder}\n')

    else:
        raise NotImplementedError(opt.dataset)

    # ========================================================================
    # MULTI-TEACHER / ENSEMBLE SETUP
    # ========================================================================
    is_ensemble_method = opt.distill in ['average_ensemble', 'weighted_ensemble_acc',
                                          'weighted_ensemble_size']

    if opt.distill == 'multi_teacher' or is_ensemble_method:
        teacher_manager = MultiTeacherManager(opt.path_t, n_cls, dataset=opt.dataset)
        criterion_cls = nn.CrossEntropyLoss()
        teacher_manager.evaluate_teachers(val_loader, criterion_cls, opt)

        if opt.distill == 'multi_teacher':
            teacher_manager.create_three_phase_schedule(
                opt.epochs, opt.split_ratio_1, opt.split_ratio_2)
            model_t = teacher_manager.teachers[0]
        else:
            model_t = teacher_manager.teachers[0]
    else:
        teacher_manager = MultiTeacherManager([opt.path_t[0]], n_cls, dataset=opt.dataset)
        model_t = teacher_manager.teachers[0]

    # Build student model
    model_s = model_dict[opt.model_s](num_classes=n_cls)

    # ADAPTATION: If student is CIFAR model but dataset is Tiny ImageNet
    if opt.dataset == 'tinyimagenet':
        print(f'\n==> Adapting student model {opt.model_s} for Tiny ImageNet')
        model_s = SimpleCIFARToTinyImageNet(model_s, num_classes=n_cls)
        print(f'    ✓ Student wrapped with downsampling adapter\n')

    # ========================================================================
    # INITIALIZE WITH CORRECT IMAGE SIZE FOR EACH DATASET
    # ========================================================================
    if opt.dataset in ['cifar10', 'cifar100']:
        data = torch.randn(2, 3, 32, 32)
    elif opt.dataset == 'tinyimagenet':
        data = torch.randn(2, 3, 64, 64)  # Tiny ImageNet uses 64x64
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

    module_list.append(model_t)

    if torch.cuda.is_available():
        module_list.cuda()
        criterion_list.cuda()
        cudnn.benchmark = True

    # ========================================================================
    # TRAINING LOOP
    # ========================================================================
    for epoch in range(1, opt.epochs + 1):

        adjust_learning_rate(epoch, opt, optimizer)
        print("==> training...")

        time1 = time.time()

        if opt.distill == 'multi_teacher':
            if teacher_manager.is_phase_transition(epoch):
                phase = teacher_manager.get_current_phase(epoch)
                print(f'\nENTERING PHASE {phase}\n')

            current_teacher = teacher_manager.get_current_teacher(epoch)
            current_teacher_name = teacher_manager.get_current_teacher_name(epoch)
            teacher_idx = teacher_manager.get_current_teacher_idx(epoch)
            current_phase = teacher_manager.get_current_phase(epoch)

            module_list[-1] = current_teacher.cuda() if torch.cuda.is_available() else current_teacher

            print(f"Epoch {epoch} [Phase {current_phase}]: Teacher {teacher_idx} ({current_teacher_name})")

            train_acc, train_loss = train_distill_multi_teacher(
                epoch, train_loader, module_list, criterion_list,
                optimizer, opt, teacher_idx=teacher_idx, is_ensemble=False
            )

            logger.log_value('teacher_idx', teacher_idx, epoch)
            logger.log_value('phase', current_phase, epoch)

        elif is_ensemble_method:
            print(f"Epoch {epoch}: Using {opt.distill}")

            train_acc, train_loss = train_distill_multi_teacher(
                epoch, train_loader, module_list, criterion_list,
                optimizer, opt, teacher_idx=None, is_ensemble=True
            )

        else:
            raise NotImplementedError("Use original train function for single teacher")

        time2 = time.time()
        print('epoch {}, total time {:.2f}'.format(epoch, time2 - time1))

        logger.log_value('train_acc', train_acc, epoch)
        logger.log_value('train_loss', train_loss, epoch)

        # Validation
        test_acc, test_acc_top5, test_loss = validate(val_loader, model_s, criterion_cls, opt)

        # Finalize Phase 3 teacher
        if opt.distill == 'multi_teacher' and epoch == teacher_manager.phase_boundaries['phase2_end']:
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
            print(f'Temperature: {new_temp:.2f} | Gap: {diag["gap"]:.1f}%')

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
