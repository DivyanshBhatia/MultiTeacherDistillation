"""
Training script for knowledge distillation with DKD support
Compatible with RepDistiller framework
"""

from __future__ import print_function

import os
import argparse
import socket
import time
import numpy as np
import random
import tensorboard_logger as tb_logger
import torch
import torch.optim as optim
import torch.nn as nn
import torch.backends.cudnn as cudnn

from models import model_dict
from models.util import Embed, ConvReg, LinearEmbed
from models.util import Connector, Translator, Paraphraser

from dataset.cifar100 import get_cifar100_dataloaders, get_cifar100_dataloaders_sample
from dataset.imagenet import get_imagenet_dataloader, get_dataloader_sample

from helper.util import (
    adjust_learning_rate,
    accuracy,
    AverageMeter,
    validate,
    save_checkpoint,
    load_teacher,
    print_model_info,
    log_msg
)

from helper.loops import train_vanilla as train
from helper.loops import train_distill

from distiller_zoo import DistillKL, HintLoss, Attention, Similarity, Correlation, VIDLoss, RKDLoss
from distiller_zoo import PKT, ABLoss, FactorTransfer, KDSVD, FSP, NSTLoss
from crd.criterion import CRDLoss

# Import DKD loss
from distiller_zoo.DKD import DKDLoss, CombinedDistillationLoss


def parse_option():
    hostname = socket.gethostname()

    parser = argparse.ArgumentParser('argument for training')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--print_freq', type=int, default=100, help='print frequency')
    parser.add_argument('--tb_freq', type=int, default=500, help='tensorboard frequency')
    parser.add_argument('--save_freq', type=int, default=40, help='save frequency')
    parser.add_argument('--batch_size', type=int, default=64, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=8, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=240, help='number of training epochs')
    parser.add_argument('--init_epochs', type=int, default=30, help='init training for two-stage methods')

    # optimization
    parser.add_argument('--learning_rate', type=float, default=0.05, help='learning rate')
    parser.add_argument('--lr_decay_epochs', type=str, default='150,180,210', help='where to decay lr, can be a list')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1, help='decay rate for learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')

    # dataset
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100', 'imagenet'], help='dataset')
    parser.add_argument('--data_folder', type=str, default='./data', help='path to data directory')

    # model
    parser.add_argument('--model_s', type=str, default='resnet8',
                        choices=['resnet8', 'resnet14', 'resnet20', 'resnet32', 'resnet44', 'resnet56', 'resnet110',
                                 'resnet8x4', 'resnet32x4', 'wrn_16_1', 'wrn_16_2', 'wrn_40_1', 'wrn_40_2',
                                 'vgg8', 'vgg11', 'vgg13', 'vgg16', 'vgg19', 'ResNet50',
                                 'MobileNetV2', 'ShuffleV1', 'ShuffleV2'])
    parser.add_argument('--path_t', type=str, default=None, help='teacher model snapshot')

    # distillation
    parser.add_argument('--distill', type=str, default='kd',
                        choices=['kd', 'hint', 'attention', 'similarity',
                                'correlation', 'vid', 'crd', 'kdsvd', 'fsp',
                                'rkd', 'pkt', 'abound', 'factor', 'nst',
                                'dkd', 'dkd_kd'])
    parser.add_argument('--trial', type=str, default='1', help='trial id')

    # KL distillation
    parser.add_argument('-r', '--gamma', type=float, default=1, help='weight for classification')
    parser.add_argument('-a', '--alpha', type=float, default=None, help='weight balance for KD')
    parser.add_argument('-b', '--beta', type=float, default=None, help='weight balance for other losses')

    # KD temperature
    parser.add_argument('--kd_T', type=float, default=4, help='temperature for KD distillation')

    # DKD specific parameters
    parser.add_argument('--dkd_alpha', type=float, default=1.0, help='alpha for DKD (TCKD weight)')
    parser.add_argument('--dkd_beta', type=float, default=8.0, help='beta for DKD (NCKD weight)')
    parser.add_argument('--dkd_warmup', type=int, default=20, help='warmup epochs for DKD')
    parser.add_argument('--dkd_T', type=float, default=4.0, help='temperature for DKD')

    # NCE distillation
    parser.add_argument('--feat_dim', default=128, type=int, help='feature dimension')
    parser.add_argument('--mode', default='exact', type=str, choices=['exact', 'relax'])
    parser.add_argument('--nce_k', default=16384, type=int, help='number of negative samples for NCE')
    parser.add_argument('--nce_t', default=0.07, type=float, help='temperature parameter for softmax')
    parser.add_argument('--nce_m', default=0.5, type=float, help='momentum for non-parametric updates')

    # hint layer
    parser.add_argument('--hint_layer', default=2, type=int, choices=[0, 1, 2, 3, 4])

    # save and load
    parser.add_argument('--model_name', type=str, default='')
    parser.add_argument('--save_folder', type=str, default='./save', help='path to save models')
    parser.add_argument('--resume', type=str, default='', help='path to latest checkpoint (default: none)')

    # misc
    parser.add_argument('--deterministic', action='store_true', help='make training deterministic')
    parser.add_argument('--gpu_id', type=str, default='0', help='id(s) for CUDA_VISIBLE_DEVICES')

    opt = parser.parse_args()

    # set different learning rate for different datasets
    if opt.dataset == 'cifar100':
        if opt.model_s in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
            opt.learning_rate = 0.01
    elif opt.dataset == 'imagenet':
        if opt.model_s in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
            opt.learning_rate = 0.01

    # set the path according to the environment
    opt.model_path = os.path.join(opt.save_folder, 'models')
    opt.tb_path = os.path.join(opt.save_folder, 'tensorboard')

    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = list([])
    for it in iterations:
        opt.lr_decay_epochs.append(int(it))

    opt.model_t = get_teacher_name(opt.path_t)

    if opt.model_name == '':
        opt.model_name = 'S:{}_T:{}_{}_{}_r:{}_a:{}_b:{}_{}'.format(
            opt.model_s, opt.model_t, opt.dataset, opt.distill,
            opt.gamma, opt.alpha, opt.beta, opt.trial)

    opt.tb_folder = os.path.join(opt.tb_path, opt.model_name)
    if not os.path.isdir(opt.tb_folder):
        os.makedirs(opt.tb_folder)

    opt.save_folder = os.path.join(opt.model_path, opt.model_name)
    if not os.path.isdir(opt.save_folder):
        os.makedirs(opt.save_folder)

    opt.n_cls = 100 if opt.dataset == 'cifar100' else 1000

    return opt


def get_teacher_name(model_path):
    """parse teacher name"""
    segments = model_path.split('/')[-2].split('_')
    if segments[0] != 'wrn':
        return segments[0]
    else:
        return segments[0] + '_' + segments[1] + '_' + segments[2]


def load_teacher(model_path, n_cls):
    print('==> loading teacher model')
    model_t = get_teacher_name(model_path)
    model = model_dict[model_t](num_classes=n_cls)
    model.load_state_dict(torch.load(model_path, weights_only=False)['model'])
    print('==> done')
    return model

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

    # Set GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_id

    # Tensorboard logger
    logger = tb_logger.Logger(logdir=opt.tb_folder, flush_secs=2)

    # Dataloader
    if opt.dataset == 'cifar100':
        if opt.distill in ['crd']:
            train_loader, val_loader, n_data = get_cifar100_dataloaders_sample(
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                k=opt.nce_k,
                mode=opt.mode,
                data_folder=opt.data_folder)
        else:
            train_loader, val_loader, n_data = get_cifar100_dataloaders(
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                is_instance=True)
    elif opt.dataset == 'imagenet':
        if opt.distill in ['crd']:
            train_loader, val_loader, n_data, _ = get_dataloader_sample(
                dataset='imagenet',
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                is_sample=True,
                k=opt.nce_k)
        else:
            train_loader, val_loader, n_data = get_imagenet_dataloader(
                dataset='imagenet',
                batch_size=opt.batch_size,
                num_workers=opt.num_workers,
                data_folder=opt.data_folder)
    else:
        raise NotImplementedError(opt.dataset)

    # Model
    print('==> loading teacher model')
    model_t = load_teacher(opt.path_t, opt.n_cls)
    print('==> done')

    model_s = model_dict[opt.model_s](num_classes=opt.n_cls)

    # Print model info
    print_model_info(model_s, f'Student ({opt.model_s})')
    print_model_info(model_t, f'Teacher ({opt.model_t})')

    data = torch.randn(2, 3, 32, 32)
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

    # Setup distillation method
    if opt.distill == 'kd':
        criterion_kd = DistillKL(opt.kd_T)
    elif opt.distill == 'dkd':
        criterion_kd = DKDLoss(
            alpha=opt.dkd_alpha,
            beta=opt.dkd_beta,
            temperature=opt.dkd_T,
            warmup=opt.dkd_warmup
        )
    elif opt.distill == 'dkd_kd':
        # Combined DKD with standard KD
        criterion_kd = CombinedDistillationLoss(
            cls_weight=0.0,  # CE loss handled separately
            kd_weight=0.5,   # Standard KD weight
            dkd_weight=1.0,  # DKD weight
            temperature=opt.dkd_T,
            dkd_alpha=opt.dkd_alpha,
            dkd_beta=opt.dkd_beta,
            warmup=opt.dkd_warmup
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
    elif opt.distill == 'attention':
        criterion_kd = Attention()
    elif opt.distill == 'nst':
        criterion_kd = NSTLoss()
    elif opt.distill == 'similarity':
        criterion_kd = Similarity()
    elif opt.distill == 'rkd':
        criterion_kd = RKDLoss()
    elif opt.distill == 'pkt':
        criterion_kd = PKT()
    elif opt.distill == 'kdsvd':
        criterion_kd = KDSVD()
    elif opt.distill == 'correlation':
        criterion_kd = Correlation()
        embed_s = LinearEmbed(feat_s[-1].shape[1], opt.feat_dim)
        embed_t = LinearEmbed(feat_t[-1].shape[1], opt.feat_dim)
        module_list.append(embed_s)
        module_list.append(embed_t)
        trainable_list.append(embed_s)
        trainable_list.append(embed_t)
    elif opt.distill == 'vid':
        s_n = [f.shape[1] for f in feat_s[1:-1]]
        t_n = [f.shape[1] for f in feat_t[1:-1]]
        criterion_kd = VIDLoss(s_n, t_n, t_n)
        trainable_list.append(criterion_kd)
    elif opt.distill == 'abound':
        s_shapes = [f.shape for f in feat_s[1:-1]]
        t_shapes = [f.shape for f in feat_t[1:-1]]
        connector = Connector(s_shapes, t_shapes)
        init_trainable_list = nn.ModuleList([])
        init_trainable_list.append(connector)
        init_trainable_list.append(model_s.get_feat_modules())
        criterion_kd = ABLoss(len(feat_s[1:-1]))
        init(model_s, model_t, init_trainable_list, criterion_kd, train_loader, logger, opt)
        module_list.append(connector)
    elif opt.distill == 'factor':
        s_shape = feat_s[-2].shape
        t_shape = feat_t[-2].shape
        paraphraser = Paraphraser(t_shape)
        translator = Translator(s_shape, t_shape)
        init_trainable_list = nn.ModuleList([])
        init_trainable_list.append(paraphraser)
        criterion_init = nn.MSELoss()
        init(model_s, model_t, init_trainable_list, criterion_init, train_loader, logger, opt)
        criterion_kd = FactorTransfer()
        module_list.append(translator)
        module_list.append(paraphraser)
        trainable_list.append(translator)
    elif opt.distill == 'fsp':
        s_shapes = [s.shape for s in feat_s[:-1]]
        t_shapes = [t.shape for t in feat_t[:-1]]
        criterion_kd = FSP(s_shapes, t_shapes)
        trainable_list.append(criterion_kd)
    else:
        raise NotImplementedError(opt.distill)

    criterion_list = nn.ModuleList([])
    criterion_list.append(criterion_cls)    # classification loss
    criterion_list.append(criterion_div)    # KL divergence loss, original knowledge distillation
    criterion_list.append(criterion_kd)     # other knowledge distillation loss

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

    # Optionally resume from a checkpoint
    if opt.resume:
        if os.path.isfile(opt.resume):
            print(f"=> loading checkpoint '{opt.resume}'")
            checkpoint = torch.load(opt.resume)
            opt.start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint['best_acc']
            model_s.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print(f"=> loaded checkpoint '{opt.resume}' (epoch {checkpoint['epoch']})")
        else:
            print(f"=> no checkpoint found at '{opt.resume}'")

    # Routine: supervised model distillation
    for epoch in range(1, opt.epochs + 1):

        adjust_learning_rate(epoch, opt, optimizer)
        print(f"==> Training epoch {epoch}, LR={optimizer.param_groups[0]['lr']:.6f}")

        time1 = time.time()

        if opt.distill in ['dkd', 'dkd_kd']:
            # Use DKD training loop
            train_acc, train_loss = train_distill_dkd(
                epoch, train_loader, module_list, criterion_list, optimizer, opt
            )
        else:
            # Use standard distillation training loop
            train_acc, train_loss = train_distill(
                epoch, train_loader, module_list, criterion_list, optimizer, opt
            )

        time2 = time.time()
        print(f'Epoch {epoch}, total time {time2 - time1:.2f}s')

        # Tensorboard logging
        logger.log_value('train_acc', train_acc, epoch)
        logger.log_value('train_loss', train_loss, epoch)

        # Evaluation
        test_acc, test_acc_top5, test_loss = validate(val_loader, model_s, criterion_cls, opt)

        # Tensorboard logging
        logger.log_value('test_acc', test_acc, epoch)
        logger.log_value('test_acc_top5', test_acc_top5, epoch)
        logger.log_value('test_loss', test_loss, epoch)

        # Save the best model
        if test_acc > best_acc:
            best_acc = test_acc
            state = {
                'epoch': epoch,
                'model': model_s.state_dict(),
                'best_acc': best_acc,
                'optimizer': optimizer.state_dict(),
            }
            save_path = os.path.join(opt.save_folder, f'{opt.model_s}_best.pth')
            print(f'Saving the best model to {save_path}')
            torch.save(state, save_path)

        # Regular saving
        if epoch % opt.save_freq == 0:
            print(f'==> Saving checkpoint at epoch {epoch}...')
            state = {
                'epoch': epoch,
                'model': model_s.state_dict(),
                'accuracy': test_acc,
                'optimizer': optimizer.state_dict(),
            }
            save_path = os.path.join(opt.save_folder, f'ckpt_epoch_{epoch}.pth')
            torch.save(state, save_path)

    # Save final model
    state = {
        'opt': opt,
        'model': model_s.state_dict(),
    }
    save_path = os.path.join(opt.save_folder, f'{opt.model_s}_last.pth')
    torch.save(state, save_path)

    # Print final results
    print(f'Best accuracy: {best_acc:.2f}')

    # Save best accuracy to file
    with open(os.path.join(opt.save_folder, 'best_acc.txt'), 'w') as f:
        f.write(f'Best accuracy: {best_acc:.2f}\n')


def train_distill_dkd(epoch, train_loader, module_list, criterion_list, optimizer, opt):
    """
    One epoch distillation with DKD
    """
    # Set modules to train mode
    for module in module_list:
        module.train()
    # Set teacher to eval mode
    module_list[-1].eval()

    if opt.distill in ['abound']:
        module_list[0].eval()
    elif opt.distill in ['factor']:
        module_list[2].eval()

    criterion_cls = criterion_list[0]
    criterion_div = criterion_list[1]
    criterion_kd = criterion_list[2]

    model_s = module_list[0]
    model_t = module_list[-1]

    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    batch_time = AverageMeter()
    data_time = AverageMeter()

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
            index = index.cuda()
            if opt.distill in ['crd']:
                contrast_idx = contrast_idx.cuda()

        # Forward
        preact = False
        if opt.distill in ['abound']:
            preact = True

        feat_s, logit_s = model_s(input, is_feat=True, preact=preact)
        with torch.no_grad():
            feat_t, logit_t = model_t(input, is_feat=True, preact=preact)
            feat_t = [f.detach() for f in feat_t]

        # Classification loss
        loss_cls = criterion_cls(logit_s, target)

        # DKD loss
        if opt.distill == 'dkd':
            loss_div = criterion_kd(logit_s, logit_t, target, epoch=epoch)
        elif opt.distill == 'dkd_kd':
            # Combined loss returns tuple (loss, loss_dict)
            loss_div_result = criterion_kd(logit_s, logit_t, target, epoch=epoch)
            if isinstance(loss_div_result, tuple):
                loss_div = loss_div_result[0]
            else:
                loss_div = loss_div_result
        else:
            loss_div = criterion_kd(logit_s, logit_t, target)

        # Total loss
        loss = opt.gamma * loss_cls + opt.alpha * loss_div

        acc1, acc5 = accuracy(logit_s, target, topk=(1, 5))
        losses.update(loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        # Print info
        if idx % opt.print_freq == 0:
            print(f'Epoch: [{epoch}][{idx}/{len(train_loader)}]\t'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  f'Acc@5 {top5.val:.3f} ({top5.avg:.3f})')

    print(f' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}')

    return top1.avg, losses.avg


def init(model_s, model_t, init_modules, criterion, train_loader, logger, opt):
    """
    Initialize modules for two-stage training
    """
    print('==> Initialization stage')
    init_modules.eval()
    criterion.eval()

    optimizer = optim.SGD(init_modules.parameters(),
                         lr=opt.learning_rate,
                         momentum=opt.momentum,
                         weight_decay=opt.weight_decay)

    model_t.eval()

    for epoch in range(1, opt.init_epochs + 1):
        adjust_learning_rate(epoch, opt, optimizer)
        print(f"==> Init epoch {epoch}, LR={optimizer.param_groups[0]['lr']:.6f}")

        losses = AverageMeter()
        batch_time = AverageMeter()
        data_time = AverageMeter()

        end = time.time()
        for idx, data in enumerate(train_loader):
            input, target, index = data
            data_time.update(time.time() - end)

            input = input.float()
            if torch.cuda.is_available():
                input = input.cuda()
                target = target.cuda()

            # Forward
            feat_s, _ = model_s(input, is_feat=True)
            feat_t, _ = model_t(input, is_feat=True)
            feat_t = [f.detach() for f in feat_t]

            if opt.distill == 'abound':
                g_s = init_modules[0](feat_s[1:-1])
                g_t = feat_t[1:-1]
                loss_group = criterion(g_s, g_t)
                loss = sum(loss_group)
            elif opt.distill == 'factor':
                f_t = feat_t[-2]
                _, f_t_rec = init_modules[0](f_t)
                loss = criterion(f_t_rec, f_t)
            else:
                raise NotImplementedError(f'Initialization not supported for {opt.distill}')

            losses.update(loss.item(), input.size(0))

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_time.update(time.time() - end)
            end = time.time()

            if idx % opt.print_freq == 0:
                print(f'Init: [{epoch}][{idx}/{len(train_loader)}]\t'
                      f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      f'Loss {losses.val:.4f} ({losses.avg:.4f})')

        print(f' * Init Loss {losses.avg:.4f}')
        logger.log_value('init_loss', losses.avg, epoch)


if __name__ == '__main__':
    main()
