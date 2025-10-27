"""
Helper utilities for RepDistiller with DKD support
"""

from __future__ import print_function

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


def adjust_learning_rate_new(epoch, optimizer, LUT):
    """
    new learning rate schedule according to RotNet
    """
    lr = next((lr for (max_epoch, lr) in LUT if max_epoch > epoch), LUT[-1][1])
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def adjust_learning_rate(epoch, opt, optimizer):
    """Sets the learning rate to the initial LR decayed by decay rate every steep step"""
    steps = np.sum(epoch > np.asarray(opt.lr_decay_epochs))
    if steps > 0:
        new_lr = opt.learning_rate * (opt.lr_decay_rate ** steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr


def adjust_learning_rate_cosine(epoch, opt, optimizer):
    """Cosine annealing learning rate schedule"""
    lr = opt.learning_rate * 0.5 * (1. + np.cos(np.pi * epoch / opt.epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


class AverageMeter(object):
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


class MetricLogger(object):
    """Logger for multiple metrics"""
    def __init__(self):
        self.meters = {}

    def add_meter(self, name):
        if name not in self.meters:
            self.meters[name] = AverageMeter()

    def update(self, name, val, n=1):
        if name not in self.meters:
            self.add_meter(name)
        self.meters[name].update(val, n)

    def get_avg(self, name):
        return self.meters[name].avg if name in self.meters else 0

    def reset(self):
        for meter in self.meters.values():
            meter.reset()


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def validate(val_loader, model, criterion, opt):
    """Validation"""
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # Switch to evaluate mode
    model.eval()

    with torch.no_grad():
        import time
        end = time.time()
        for idx, (input, target) in enumerate(val_loader):
            input = input.float()
            if torch.cuda.is_available():
                input = input.cuda()
                target = target.cuda()

            # Compute output
            output = model(input)
            loss = criterion(output, target)

            # Measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(acc1[0], input.size(0))
            top5.update(acc5[0], input.size(0))

            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if idx % opt.print_freq == 0:
                print('Test: [{0}/{1}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                      'Acc@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                       idx, len(val_loader), batch_time=batch_time, loss=losses,
                       top1=top1, top5=top5))

        print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'
              .format(top1=top1, top5=top5))

    return top1.avg, top5.avg, losses.avg


def load_teacher(model_path, n_cls, model_name='resnet110', gpu_id=0):
    """Load teacher model from checkpoint"""
    print(f'==> Loading teacher model from {model_path}')
    from models import model_dict

    model = model_dict[model_name](num_classes=n_cls)
    checkpoint = torch.load(model_path, map_location=f'cuda:{gpu_id}')

    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    print(f'==> Teacher model loaded successfully')
    return model


def save_checkpoint(state, is_best, filename='checkpoint.pth', best_filename='model_best.pth'):
    """Save checkpoint"""
    torch.save(state, filename)
    if is_best:
        import shutil
        shutil.copyfile(filename, best_filename)


def get_teacher_name(model_path):
    """Parse teacher name from model path"""
    segments = model_path.split('/')[-2].split('_')
    if segments[0] != 'wrn':
        return segments[0]
    else:
        return segments[0] + '_' + segments[1] + '_' + segments[2]


def count_parameters(model):
    """Count the number of parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_info(model, model_name='Model'):
    """Print model information"""
    num_params = count_parameters(model)
    print(f'==> {model_name}: {num_params / 1e6:.2f}M parameters')


def mixup_data(x, y, alpha=1.0):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).cuda() if x.is_cuda else torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup criterion"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class EarlyStopping:
    """Early stopping handler"""
    def __init__(self, patience=10, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_acc_max = 0

    def __call__(self, val_acc):
        score = val_acc

        if self.best_score is None:
            self.best_score = score
            self.val_acc_max = val_acc
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.val_acc_max = val_acc
            self.counter = 0


def get_lr_scheduler(optimizer, opt):
    """Get learning rate scheduler"""
    if opt.lr_scheduler == 'cosine':
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=opt.epochs)
    elif opt.lr_scheduler == 'multistep':
        from torch.optim.lr_scheduler import MultiStepLR
        scheduler = MultiStepLR(optimizer, milestones=opt.lr_decay_epochs,
                               gamma=opt.lr_decay_rate)
    elif opt.lr_scheduler == 'step':
        from torch.optim.lr_scheduler import StepLR
        scheduler = StepLR(optimizer, step_size=opt.lr_decay_epochs[0],
                          gamma=opt.lr_decay_rate)
    else:
        scheduler = None

    return scheduler


def log_msg(msg, log_file):
    """Log message to file and print"""
    print(msg)
    with open(log_file, 'a') as f:
        f.write(msg + '\n')


def init_distributed_mode(args):
    """Initialize distributed training mode"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    print(f'| distributed init (rank {args.rank}): ')
    torch.distributed.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                         world_size=args.world_size, rank=args.rank)
    torch.distributed.barrier()


if __name__ == '__main__':
    # Test utilities
    import torch

    # Test accuracy
    output = torch.randn(32, 100)
    target = torch.randint(0, 100, (32,))
    acc1, acc5 = accuracy(output, target, topk=(1, 5))
    print(f'Test Acc@1: {acc1.item():.2f}, Acc@5: {acc5.item():.2f}')

    # Test AverageMeter
    meter = AverageMeter()
    for i in range(10):
        meter.update(i, n=1)
    print(f'Average: {meter.avg:.2f}')

    # Test MetricLogger
    logger = MetricLogger()
    logger.update('loss', 0.5, 32)
    logger.update('acc', 85.5, 32)
    print(f'Loss: {logger.get_avg("loss"):.4f}, Acc: {logger.get_avg("acc"):.2f}')
