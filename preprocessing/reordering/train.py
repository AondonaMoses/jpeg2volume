"""
Training script for Subtask A: Slice Reordering (Multi-GPU DDP)
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import argparse
import os
import sys
import subprocess
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.dataset import Task2Dataset, collate_task2
from preprocessing.reordering.model import SliceReorderingModel, ReorderingLoss


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return local_rank, rank, world_size, True
    else:
        return 0, 0, 1, False


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def compute_metrics(position_logits, gt_positions, padding_mask, num_slices):
    """Compute reordering accuracy metrics."""
    b = position_logits.shape[0]
    exact_correct = 0
    total_slices = 0
    kendall_taus = []

    for i in range(b):
        n = num_slices[i].item()
        pred = position_logits[i, :n, :n].argmax(dim=-1).cpu().numpy()
        gt = gt_positions[i, :n].cpu().numpy()

        correct = (pred == gt).sum()
        exact_correct += correct
        total_slices += n

        concordant = 0
        discordant = 0
        for a in range(n):
            for c in range(a + 1, n):
                if (gt[a] < gt[c] and pred[a] < pred[c]) or \
                   (gt[a] > gt[c] and pred[a] > pred[c]):
                    concordant += 1
                else:
                    discordant += 1
        total_pairs = concordant + discordant
        tau = (concordant - discordant) / total_pairs if total_pairs > 0 else 0
        kendall_taus.append(tau)

    return {
        'slice_accuracy': exact_correct / total_slices if total_slices > 0 else 0,
        'kendall_tau': np.mean(kendall_taus) if kendall_taus else 0
    }


def train():
    parser = argparse.ArgumentParser(description='Train Subtask A: Slice Reordering')
    parser.add_argument('--jpeg_root', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, default=None)
    parser.add_argument('--json_log', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./checkpoints/reordering')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, nargs=3, default=[32, 128, 128],
                        help='Target size (D H W)')
    parser.add_argument('--patch_size', type=int, nargs=2, default=[32, 32],
                        help='Patch size for slice encoder (H W)')
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--slice_encoder_depth', type=int, default=2)
    parser.add_argument('--reorder_depth', type=int, default=4)
    parser.add_argument('--reorder_heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--use_ranking_loss', action='store_true')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()

    local_rank, rank, world_size, distributed = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    main = rank == 0

    if main:
        print(f"Using device: {device}")
        print(f"Distributed: {distributed} | World size: {world_size}")
        os.makedirs(args.output_dir, exist_ok=True)

    if distributed:
        dist.barrier()
        os.makedirs(args.output_dir, exist_ok=True)

    image_size = tuple(args.image_size)

    train_dataset = Task2Dataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split="train",
        target_size=image_size, mode='reorder'
    )
    val_dataset = Task2Dataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split="val",
        target_size=image_size, mode='reorder'
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_task2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_task2,
        pin_memory=True
    )

    if main:
        print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    model = SliceReorderingModel(
        image_height=image_size[1],
        image_width=image_size[2],
        patch_height=args.patch_size[0],
        patch_width=args.patch_size[1],
        embed_dim=args.embed_dim,
        encoder_depth=args.slice_encoder_depth,
        encoder_heads=4,
        reorder_depth=args.reorder_depth,
        reorder_heads=args.reorder_heads,
        max_slices=image_size[0],
        dropout=args.dropout
    ).to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    if main:
        raw_model = model.module if distributed else model
        total_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        print(f"Model parameters: {total_params:,}")

    criterion = ReorderingLoss(use_ranking_loss=args.use_ranking_loss)
    effective_lr = args.lr * world_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    start_epoch = 0
    best_val_acc = 0.0

    if args.resume:
        if main:
            print(f"Resuming from checkpoint: {args.resume}")
        map_location = {'cuda:0': f'cuda:{local_rank}'}
        checkpoint = torch.load(args.resume, map_location=map_location, weights_only=False)
        raw_model = model.module if distributed else model
        raw_model.load_state_dict(checkpoint['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('val_accuracy', 0.0)
        for _ in range(start_epoch):
            scheduler.step()
        if main:
            print(f"Resumed at epoch {start_epoch} with acc: {best_val_acc:.4f}")

    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        if distributed:
            train_sampler.set_epoch(epoch)

        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Train]", disable=not main)
        for batch in pbar:
            input_slices = batch['input_slices'].to(device, non_blocking=True)
            gt_positions = batch['gt_positions'].to(device, non_blocking=True)
            padding_mask = batch['input_padding_mask'].to(device, non_blocking=True)
            num_slices = batch['num_slices'].to(device, non_blocking=True)

            optimizer.zero_grad()
            position_logits = model(input_slices, padding_mask, num_slices)
            loss = criterion(position_logits, gt_positions, padding_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            if main:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_metrics = {'slice_accuracy': [], 'kendall_tau': []}

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Val]", disable=not main):
                input_slices = batch['input_slices'].to(device, non_blocking=True)
                gt_positions = batch['gt_positions'].to(device, non_blocking=True)
                padding_mask = batch['input_padding_mask'].to(device, non_blocking=True)
                num_slices = batch['num_slices'].to(device, non_blocking=True)

                position_logits = model(input_slices, padding_mask, num_slices)
                loss = criterion(position_logits, gt_positions, padding_mask)
                val_loss += loss.item()

                metrics = compute_metrics(position_logits, gt_positions, padding_mask, num_slices)
                all_metrics['slice_accuracy'].append(metrics['slice_accuracy'])
                all_metrics['kendall_tau'].append(metrics['kendall_tau'])

        if distributed:
            val_loss_tensor = torch.tensor([val_loss], device=device)
            val_count_tensor = torch.tensor([len(val_loader)], device=device)
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_count_tensor, op=dist.ReduceOp.SUM)
            avg_val_loss = val_loss_tensor.item() / val_count_tensor.item()

            acc_tensor = torch.tensor([np.mean(all_metrics['slice_accuracy'])], device=device)
            tau_tensor = torch.tensor([np.mean(all_metrics['kendall_tau'])], device=device)
            for t in [acc_tensor, tau_tensor]:
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                t /= world_size
            avg_acc, avg_tau = acc_tensor.item(), tau_tensor.item()
        else:
            avg_val_loss = val_loss / len(val_loader)
            avg_acc = np.mean(all_metrics['slice_accuracy'])
            avg_tau = np.mean(all_metrics['kendall_tau'])

        if main:
            print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | Acc: {avg_acc:.4f} | Tau: {avg_tau:.4f}")

            raw_model = model.module if distributed else model
            if avg_acc > best_val_acc:
                best_val_acc = avg_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': avg_val_loss,
                    'val_accuracy': avg_acc,
                    'val_kendall_tau': avg_tau,
                    'args': vars(args)
                }, os.path.join(args.output_dir, 'best_model.pth'))
                print(f"  -> Best model saved (acc: {avg_acc:.4f})")

            if (epoch + 1) % 20 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': avg_val_loss,
                    'args': vars(args)
                }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth'))

        if distributed:
            dist.barrier()

        scheduler.step()

    if main:
        print(f"Training complete. Best val accuracy: {best_val_acc:.4f}")

    cleanup_distributed()


if __name__ == "__main__":
    gpu_count = torch.cuda.device_count()
    already_distributed = "RANK" in os.environ

    if gpu_count > 1 and not already_distributed:
        print(f"Detected {gpu_count} GPUs - auto-launching with torchrun (DDP)")
        cmd = ["torchrun", f"--nproc_per_node={gpu_count}"] + sys.argv
        sys.exit(subprocess.run(cmd).returncode)
    else:
        train()