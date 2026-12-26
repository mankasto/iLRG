"""Part of the code from https://github.com/JonasGeiping/invertinggradients"""

import os
import math
import torch
import numpy as np
from ..options import options
from .models import get_model
from .loss import Classification
from .data import get_dataloader, get_dataset
from collections import defaultdict
from .scheduler import GradualWarmupScheduler
from ..utils import Config, get_device, lr_milestones

NON_BLOCKING = False
WARMUP_MULTIPLIER = 10
WARMUP_STEPS = 10


def checkpoint_prefix(args):
    """Start of the checkpoint file names: model, its non-default variant options and dataset.

    Only options the model uses are named, e.g. lenet5-silu_CIFAR100 or dnn-hidden2_MNIST_GRAY.
    """
    parts = [args.model]
    if args.model == 'dnn':
        if args.n_hidden != 1:
            parts.append(f'hidden{args.n_hidden}')
        if args.n_dim != 300:
            parts.append(f'dim{args.n_dim}')
    elif args.model == 'lenet5':
        if args.batchnorm:
            parts.append('bn')
        if args.silu:
            parts.append('silu')
        elif args.leaky_relu:
            parts.append('leaky')
    elif 'vgg' in args.model and args.dropout:
        parts.append('dropout')
    return '-'.join(parts) + f'_{args.dataset}'


def training_config(args):
    """Training settings from the parsed command-line options."""
    return Config({'iter_train': args.iter_train,
                   'epochs': args.epochs,
                   'iterations': args.iters,
                   'batch_size': args.batch_size,
                   'optimizer': args.optimizer,
                   'lr': args.lr,
                   'scheduler': args.scheduler,
                   'weight_decay': args.weight_decay,
                   'warmup': args.warmup,
                   'epoch_interval': args.epoch_interval,
                   'iter_interval': args.iter_interval,
                   'dryrun': args.dryrun,
                   'checkpoint_prefix': checkpoint_prefix(args),
                   'mid_save': args.mid_save,
                   'save_dir': args.model_path})


def save_checkpoint(model, defs, step_name):
    """Save the weights as <checkpoint_prefix>_<step_name>.pth, e.g. step_name 'Epoch10'."""
    os.makedirs(defs.save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(defs.save_dir, f'{defs.checkpoint_prefix}_{step_name}.pth'))


def check_finite(stats):
    if not np.isfinite(stats['train_losses'][-1]):
        raise RuntimeError('The training loss is NaN or infinite, so no checkpoint is saved; try a smaller --lr.')


def set_optimizer(model, defs):
    """Build model optimizer and scheduler from defs.

    The linear scheduler drops the learning rate in intervals.
    # Example: epochs=160 leads to drops at 60, 100, 140.
    """
    # The warmup scheduler multiplies its starting rate, so that it ends at defs.lr
    lr = defs.lr / WARMUP_MULTIPLIER if defs.warmup else defs.lr
    if defs.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                                    weight_decay=defs.weight_decay, nesterov=True)
    elif defs.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=defs.weight_decay)

    if defs.scheduler == 'linear':
        total_steps = defs.iterations if defs.iter_train else defs.epochs
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=lr_milestones(total_steps), gamma=0.1)

    if defs.warmup:
        scheduler = GradualWarmupScheduler(optimizer, multiplier=WARMUP_MULTIPLIER, total_epoch=WARMUP_STEPS,
                                           after_scheduler=scheduler)

    return optimizer, scheduler


def step(model, loss_fn, dataloader, optimizer, scheduler, defs, setup, stats):
    """Step through one epoch."""
    epoch_loss, epoch_metric = 0, 0
    for batch, (inputs, targets) in enumerate(dataloader):
        # Prep Mini-Batch
        optimizer.zero_grad()

        # Transfer to GPU
        inputs = inputs.to(**setup)
        targets = targets.to(device=setup['device'], non_blocking=NON_BLOCKING)

        # Get loss
        outputs, _ = model(inputs)
        loss, _, _ = loss_fn(outputs, targets)

        epoch_loss += loss.item()

        loss.backward()
        optimizer.step()

        metric, name, _ = loss_fn.metric(outputs, targets)
        epoch_metric += metric.item()
    if defs.scheduler == 'linear':
        scheduler.step()

    stats['train_losses'].append(epoch_loss / (batch + 1))
    stats['train_' + name].append(epoch_metric / (batch + 1))


def iter_step(model, loss_fn, inputs, targets, optimizer, scheduler, setup, stats):
    """Step through one iteration."""
    # Prep Mini-Batch
    optimizer.zero_grad()
    # Transfer to GPU
    inputs = inputs.to(**setup)
    targets = targets.to(device=setup['device'], non_blocking=NON_BLOCKING)
    # Get loss
    outputs, _ = model(inputs)
    loss, _, _ = loss_fn(outputs, targets)
    iter_loss = loss.item()
    loss.backward()
    optimizer.step()
    metric, name, _ = loss_fn.metric(outputs, targets)
    iter_metric = metric.item()
    scheduler.step()
    stats['train_losses'].append(iter_loss)
    stats['train_' + name].append(iter_metric)


def print_status(loss_fn, optimizer, defs, stats, epoch=0, iteration=0):
    """Print basic console printout every defs.validation epochs."""
    current_lr = optimizer.param_groups[0]['lr']
    name, pt_format = loss_fn.metric()
    step_name, step_index = ('Iteration', iteration) if defs.iter_train else ('Epoch', epoch)
    print(f'{step_name}: {step_index + 1}| lr: {current_lr:.4f} | '
          f'Train loss is {stats["train_losses"][-1]:6.4f}, Train {name}: {stats["train_" + name][-1]:{pt_format}} | '
          f'Val loss is {stats["valid_losses"][-1]:6.4f}, Val {name}: {stats["valid_" + name][-1]:{pt_format}} |')


def validate(model, loss_fn, dataloader, defs, setup, stats):
    """Validate model effectiveness of val dataset."""
    epoch_loss, epoch_metric = 0, 0
    with torch.no_grad():
        for batch, (inputs, targets) in enumerate(dataloader):
            # Transfer to GPU
            inputs = inputs.to(**setup)
            targets = targets.to(device=setup['device'], non_blocking=NON_BLOCKING)

            # Get loss and metric
            outputs, _ = model(inputs)
            loss, _, _ = loss_fn(outputs, targets)
            metric, name, _ = loss_fn.metric(outputs, targets)

            epoch_loss += loss.item()
            epoch_metric += metric.item()

            if defs.dryrun:
                break

    stats['valid_losses'].append(epoch_loss / (batch + 1))
    stats['valid_' + name].append(epoch_metric / (batch + 1))


def train(model, loss_fn, trainloader, validloader, defs, setup=None):
    """Train for defs.epochs epochs, validating every defs.epoch_interval epochs, and save the model."""
    if setup is None:
        setup = dict(dtype=torch.float, device=torch.device('cpu'))
    stats = defaultdict(list)
    optimizer, scheduler = set_optimizer(model, defs)

    for epoch in range(defs.epochs):
        model.train()
        step(model, loss_fn, trainloader, optimizer, scheduler, defs, setup, stats)
        check_finite(stats)

        if (epoch + 1) % defs.epoch_interval == 0 or epoch == 0:
            model.eval()
            validate(model, loss_fn, validloader, defs, setup, stats)
            # Print information about loss and accuracy
            print_status(loss_fn, optimizer, defs, stats, epoch)
            if defs.mid_save and 0 < epoch < defs.epochs - 1:
                save_checkpoint(model, defs, f'Epoch{epoch + 1}')

        if defs.dryrun:
            break
    # Final validation and saving model
    validate(model, loss_fn, validloader, defs, setup, stats)
    # Print information about loss and accuracy
    print_status(loss_fn, optimizer, defs, stats, epoch)
    save_checkpoint(model, defs, f'Epoch{defs.epochs}')

    return stats


def iter_train(model, loss_fn, trainloader, validloader, defs, setup=None):
    """Train for defs.iterations steps, validating every defs.iter_interval steps, and save the model."""
    if setup is None:
        setup = dict(dtype=torch.float, device=torch.device('cpu'))
    stats = defaultdict(list)
    optimizer, scheduler = set_optimizer(model, defs)
    epochs = math.ceil(defs.iterations / len(trainloader))
    iter_cnt = 0
    for epoch in range(epochs):
        model.train()
        for batch, (inputs, targets) in enumerate(trainloader):
            iter_step(model, loss_fn, inputs, targets, optimizer, scheduler, setup, stats)
            check_finite(stats)
            if (iter_cnt + 1) % defs.iter_interval == 0 or iter_cnt == 0:
                model.eval()
                validate(model, loss_fn, validloader, defs, setup, stats)
                # Print information about loss and accuracy
                print_status(loss_fn, optimizer, defs, stats, iteration=iter_cnt)
                if defs.mid_save and 0 < iter_cnt < defs.iterations - 1:
                    save_checkpoint(model, defs, f'Iter{iter_cnt + 1}')
            iter_cnt += 1
            if iter_cnt >= defs.iterations:
                break
        if iter_cnt >= defs.iterations:
            break
        if defs.dryrun:
            break
    save_checkpoint(model, defs, f'Iter{defs.iterations}')

    return stats


def train_model(model, defs, train_data, valid_data, setup):
    """Train by epochs or by iterations, as defs says, and save the final checkpoint."""
    train_loader = get_dataloader(train_data, batch_size=defs.batch_size, shuffle=True)
    valid_loader = get_dataloader(valid_data, batch_size=defs.batch_size, shuffle=False)
    run_training = iter_train if defs.iter_train else train
    return run_training(model, Classification(), train_loader, valid_loader, defs, setup=setup)


if __name__ == '__main__':
    args = options().parse_args()
    defs = training_config(args)
    device = get_device(use_cuda=False if args.cpu else True)
    setup = dict(device=device, dtype=torch.float)

    dataset_params = get_dataset(dataset=args.dataset,
                                 data_path=args.data_path,
                                 model=args.model,
                                 aug=False)  # as in python -m ilrg --trained_model
    img_shape, num_classes, channel, hidden, dataset = dataset_params
    train_data, valid_data = dataset
    model = get_model(model_name=args.model,
                      net_params=(num_classes, channel, hidden),
                      device=device,
                      n_hidden=args.n_hidden,
                      n_dim=args.n_dim,
                      batchnorm=args.batchnorm,
                      dropout=args.dropout,
                      silu=args.silu,
                      leaky_relu=args.leaky_relu)
    stats = train_model(model, defs, train_data, valid_data, setup)
    print(dict(stats))
