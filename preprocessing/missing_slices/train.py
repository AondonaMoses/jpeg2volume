"""
Training script for Subtask B: Missing Slice Prediction (Multi-GPU DDP)
"""

import torch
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
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.dataset import Task2Dataset, collate_task2
from preprocessing.missing_slices.model import (
    MissingSlicePredictionModel, MissingSliceLoss
)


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


def compute_metrics(predicted_list, gt_missing_slices, missing_positions_gt):
    """Compute reconstruction quality metrics."""
    psnr_scores = []
    ssim_scores = []
    for i, pred in enumerate(predicted_list):
        if pred.shape[0] == 0:
            continue
        gt_valid = missing_positions_gt[i]
        gt_valid = gt_valid[gt_valid >= 0]
        n = min(pred.shape[0], len(gt_valid))
        if n == 0:
            continue
        for j in range(n):
            p = pred[j, 0].cpu().numpy()
            g = gt_missing_slices[i, j, 0].cpu().numpy()
            dr = g.max() - g.min()
            if dr > 0:
                psnr_scores.append(psnr(g, p, data_range=dr))
                ssim_scores.append(ssim(g, p, data_range=dr))
    return {
        'psnr': np.mean(psnr_scores) if psnr_scores else 0,
        'ssim': np.mean(ssim_scores) if ssim_scores else 0
    }


def train():
    parser = argparse.ArgumentParser(description='Train Subtask B: Missing Slice Prediction')
    parser.add_argument('--jpeg_root', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, default=None)
    parser.add_argument('--json_log', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./checkpoints/missing')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, nargs=3, default=[32, 128, 128])
    parser.add_argument('--patch_size', type=int, nargs=2, default=[32, 32])
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--slice_encoder_depth', type=int, default=2)
    parser.add_argument('--encoder_depth', type=int, default=4)
    parser.add_argument('--decoder_depth', type=int, default=4)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--missing_ratio', type=float, default=0.2)
    parser.add_argument('--dropout', type=float, default=0.1)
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
        target_size=image_size, mode='missing', missing_ratio=args.missing_ratio
    )
    val_dataset = Task2Dataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split="val",
        target_size=image_size, mode='missing', missing_ratio=args.missing_ratio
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

    model = MissingSlicePredictionModel(
        image_height=image_size[1], image_width=image_size[2],
        patch_height=args.patch_size[0], patch_width=args.patch_size[1],
        embed_dim=args.embed_dim,
        slice_encoder_depth=args.slice_encoder_depth, slice_encoder_heads=4,
        encoder_depth=args.encoder_depth, encoder_heads=args.heads,
        decoder_depth=args.decoder_depth, decoder_heads=args.heads,
        max_slices=image_size[0], dropout=args.dropout
    ).to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    if main:
        raw_model = model.module if distributed else model
        print(f"Parameters: {sum(p.numel() for p in raw_model.parameters() if p.requires_grad):,}")

    criterion = MissingSliceLoss(mse_weight=1.0, l1_weight=0.5)
    effective_lr = args.lr * world_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    start_epoch = 0
    best_val_psnr = 0.0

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
        best_val_psnr = checkpoint.get('val_psnr', 0.0)
        for _ in range(start_epoch):
            scheduler.step()
        if main:
            print(f"Resumed at epoch {start_epoch} with PSNR: {best_val_psnr:.2f}")

    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        if distributed:
            train_sampler.set_epoch(epoch)

        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Train]", disable=not main)
        for batch in pbar:
            input_slices = batch['input_slices'].to(device, non_blocking=True)
            gt_positions = batch['gt_positions'].to(device, non_blocking=True)
            present_mask = batch['present_mask'].to(device, non_blocking=True)
            num_slices = batch['num_slices'].to(device, non_blocking=True)
            padding_mask = batch['input_padding_mask'].to(device, non_blocking=True)
            missing_slices = batch['missing_slices'].to(device, non_blocking=True)
            missing_positions = batch['missing_positions'].to(device, non_blocking=True)

            optimizer.zero_grad()
            predicted_list, missing_pos_pred = model(
                input_slices, gt_positions, present_mask, num_slices, padding_mask
            )
            loss = criterion(predicted_list, missing_slices, missing_pos_pred, missing_positions)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            if main:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_psnr, all_ssim = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Val]", disable=not main):
                input_slices = batch['input_slices'].to(device, non_blocking=True)
                gt_positions = batch['gt_positions'].to(device, non_blocking=True)
                present_mask = batch['present_mask'].to(device, non_blocking=True)
                num_slices = batch['num_slices'].to(device, non_blocking=True)
                padding_mask = batch['input_padding_mask'].to(device, non_blocking=True)
                missing_slices = batch['missing_slices'].to(device, non_blocking=True)
                missing_positions = batch['missing_positions'].to(device, non_blocking=True)

                predicted_list, missing_pos_pred = model(
                    input_slices, gt_positions, present_mask, num_slices, padding_mask
                )
                loss = criterion(predicted_list, missing_slices, missing_pos_pred, missing_positions)
                val_loss += loss.item()
                metrics = compute_metrics(predicted_list, missing_slices, missing_positions)
                if metrics['psnr'] > 0:
                    all_psnr.append(metrics['psnr'])
                    all_ssim.append(metrics['ssim'])

        if distributed:
            val_loss_tensor = torch.tensor([val_loss], device=device)
            val_count_tensor = torch.tensor([len(val_loader)], device=device)
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_count_tensor, op=dist.ReduceOp.SUM)
            avg_val_loss = val_loss_tensor.item() / val_count_tensor.item()

            local_psnr = torch.tensor([np.mean(all_psnr) if all_psnr else 0], device=device)
            local_ssim = torch.tensor([np.mean(all_ssim) if all_ssim else 0], device=device)
            for t in [local_psnr, local_ssim]:
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                t /= world_size
            avg_psnr, avg_ssim = local_psnr.item(), local_ssim.item()
        else:
            avg_val_loss = val_loss / len(val_loader)
            avg_psnr = np.mean(all_psnr) if all_psnr else 0
            avg_ssim = np.mean(all_ssim) if all_ssim else 0

        if main:
            print(f"Epoch {epoch+1} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | "
                  f"PSNR: {avg_psnr:.2f} | SSIM: {avg_ssim:.4f}")

            raw_model = model.module if distributed else model
            if avg_psnr > best_val_psnr:
                best_val_psnr = avg_psnr
                torch.save({
                    'epoch': epoch, 'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': avg_val_loss, 'val_psnr': avg_psnr, 'val_ssim': avg_ssim,
                    'args': vars(args)
                }, os.path.join(args.output_dir, 'best_model.pth'))
                print(f"  -> Best model saved (PSNR: {avg_psnr:.2f})")

            if (epoch + 1) % 20 == 0:
                torch.save({
                    'epoch': epoch, 'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': avg_val_loss, 'args': vars(args)
                }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth'))

        if distributed:
            dist.barrier()

        scheduler.step()

    if main:
        print(f"Training complete. Best PSNR: {best_val_psnr:.2f}")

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