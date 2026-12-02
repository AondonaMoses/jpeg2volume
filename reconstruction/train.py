import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from dataset import JPEGSequenceDataset
from ViViT import ViViT, ReconstructionLoss
from tqdm import tqdm
import numpy as np
import os
import argparse


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return local_rank, rank, world_size, True
    else:
        gpu_count = torch.cuda.device_count()
        if gpu_count <= 1:
            return 0, 0, 1, False
        print(f"Found {gpu_count} GPUs but not launched with torchrun. Running on single GPU.")
        print(f"For multi-GPU, use: torchrun --nproc_per_node={gpu_count} train.py [args]")
        return 0, 0, 1, False


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def train():
    parser = argparse.ArgumentParser(description='Train ViViT for JPEG to NIfTI reconstruction')
    parser.add_argument('--jpeg_root', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, required=True)
    parser.add_argument('--json_log', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./checkpoints/reconstruction')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, nargs=3, default=[32, 128, 128])
    parser.add_argument('--patch_size', type=int, nargs=3, default=[8, 16, 16])
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--dim_head', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--mse_weight', type=float, default=1.0)
    parser.add_argument('--l1_weight', type=float, default=0.5)
    parser.add_argument('--ssim_weight', type=float, default=0.5)
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()

    local_rank, rank, world_size, distributed = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    main = is_main_process(rank)

    if main:
        print(f"Using device: {device}")
        print(f"Distributed: {distributed} | World size: {world_size}")
        os.makedirs(args.output_dir, exist_ok=True)

    image_size = tuple(args.image_size)
    patch_size = tuple(args.patch_size)

    train_dataset = JPEGSequenceDataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split="train",
        target_size=image_size, normalize=True
    )
    val_dataset = JPEGSequenceDataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split="val",
        target_size=image_size, normalize=True
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True
    )

    if main:
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")

    nifti_sample, jpeg_sample = train_dataset[0]
    num_frames = jpeg_sample.shape[0]
    if main:
        print(f"JPEG shape: {jpeg_sample.shape} | NIfTI shape: {nifti_sample.shape}")

    model = ViViT(
        image_size=image_size, patch_size=patch_size,
        num_frames=num_frames, depth=args.depth,
        heads=args.heads, dim_head=args.dim_head,
        dropout=args.dropout, emb_dropout=args.dropout
    ).to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    if main:
        raw_model = model.module if distributed else model
        total_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        print(f"Parameters: {total_params:,}")

    criterion = ReconstructionLoss(
        mse_weight=args.mse_weight,
        l1_weight=args.l1_weight,
        ssim_weight=args.ssim_weight
    )

    effective_lr = args.lr * world_size
    optimizer = torch.optim.Adam(model.parameters(), lr=effective_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    start_epoch = 0
    best_val_loss = float('inf')

    if args.resume:
        if main:
            print(f"Resuming from checkpoint: {args.resume}")
        map_location = {'cuda:0': f'cuda:{local_rank}'}
        checkpoint = torch.load(args.resume, map_location=map_location, weights_only=False)
        raw_model = model.module if distributed else model
        raw_model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        for _ in range(start_epoch):
            scheduler.step()
        if main:
            print(f"Resumed at epoch {start_epoch} with val loss: {best_val_loss:.6f}")

    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        if distributed:
            train_sampler.set_epoch(epoch)

        train_loss = 0.0
        train_metrics = {'mse': 0, 'l1': 0, 'ssim': 0}

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}", disable=not main)
        for nifti_target, jpeg_input in pbar:
            nifti_target = nifti_target.to(device, non_blocking=True)
            jpeg_input = jpeg_input.to(device, non_blocking=True)

            optimizer.zero_grad()
            output = model(jpeg_input)
            loss, loss_dict = criterion(output, nifti_target)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            for k in train_metrics:
                train_metrics[k] += loss_dict[k]
            if main:
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'ssim': f'{loss_dict["ssim"]:.4f}'})

        n_batches = len(train_loader)
        avg_train_loss = train_loss / n_batches

        model.eval()
        val_loss = 0.0
        val_metrics = {'mse': 0, 'l1': 0, 'ssim': 0}

        with torch.no_grad():
            for nifti_target, jpeg_input in val_loader:
                nifti_target = nifti_target.to(device, non_blocking=True)
                jpeg_input = jpeg_input.to(device, non_blocking=True)
                output = model(jpeg_input)
                loss, loss_dict = criterion(output, nifti_target)
                val_loss += loss.item()
                for k in val_metrics:
                    val_metrics[k] += loss_dict[k]

        if distributed:
            val_loss_tensor = torch.tensor([val_loss], device=device)
            val_count_tensor = torch.tensor([len(val_loader)], device=device)
            val_ssim_tensor = torch.tensor([val_metrics['ssim']], device=device)
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_count_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_ssim_tensor, op=dist.ReduceOp.SUM)
            avg_val_loss = val_loss_tensor.item() / val_count_tensor.item()
            avg_val_ssim = val_ssim_tensor.item() / val_count_tensor.item()
        else:
            n_val = len(val_loader)
            avg_val_loss = val_loss / n_val
            avg_val_ssim = val_metrics['ssim'] / n_val

        if main:
            print(f"Epoch {epoch+1}/{args.num_epochs} | "
                  f"Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | "
                  f"Val SSIM: {avg_val_ssim:.4f}")

            raw_model = model.module if distributed else model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                }, os.path.join(args.output_dir, 'best_model.pth'))
                print(f"Best model saved with val loss: {best_val_loss:.6f}")

            if (epoch + 1) % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth'))

        if distributed:
            dist.barrier()

        scheduler.step()

    if main:
        print("Training completed!")

    cleanup_distributed()


if __name__ == "__main__":
    import subprocess, sys

    gpu_count = torch.cuda.device_count()
    already_distributed = "RANK" in os.environ

    if gpu_count > 1 and not already_distributed:
        print(f"Detected {gpu_count} GPUs - auto-launching with torchrun (DDP)")
        cmd = ["torchrun", f"--nproc_per_node={gpu_count}"] + sys.argv
        sys.exit(subprocess.run(cmd).returncode)
    else:
        train()