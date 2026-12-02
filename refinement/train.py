"""
Training script for Stage 3: 3D Volume Refinement (Multi-GPU DDP)
"""

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import numpy as np
import os
import sys
import subprocess
import argparse
from tqdm import tqdm
import nibabel as nib
from glob import glob
from scipy.ndimage import zoom

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from refinement.model import (
    RefinementGenerator, PatchDiscriminator3D, RefinementLoss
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


class RefinementDataset(Dataset):
    def __init__(self, predictions_dir, nifti_root, split="train",
                 target_size=(32, 128, 128), normalize=True):
        self.nifti_root = nifti_root
        self.normalize = normalize
        self.target_size = target_size

        all_pred_files = sorted(glob(os.path.join(predictions_dir, "*_pred.nii.gz")))

        self.cases = []
        for pf in all_pred_files:
            case_name = os.path.basename(pf).replace("_pred.nii.gz", "")
            gt_path = os.path.join(nifti_root, f"{case_name}.nii.gz")
            if not os.path.exists(gt_path):
                gt_path = os.path.join(nifti_root, f"{case_name}.nii")
            if os.path.exists(gt_path):
                self.cases.append({
                    'name': case_name,
                    'pred_path': pf,
                    'gt_path': gt_path
                })

        n = len(self.cases)
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)
        if split == "train":
            self.cases = self.cases[:train_end]
        elif split == "val":
            self.cases = self.cases[train_end:val_end]
        elif split == "test":
            self.cases = self.cases[val_end:]

        print(f"RefinementDataset [{split}]: {len(self.cases)} cases")

    def resize_volume(self, volume, target_shape):
        zoom_factors = [t / c for t, c in zip(target_shape, volume.shape)]
        return zoom(volume, zoom_factors, order=1)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case = self.cases[idx]

        pred_data = nib.load(case['pred_path']).get_fdata()
        gt_data = nib.load(case['gt_path']).get_fdata()

        if self.normalize:
            gt_min, gt_max = gt_data.min(), gt_data.max()
            if gt_max > gt_min:
                gt_data = (gt_data - gt_min) / (gt_max - gt_min)

        if pred_data.shape != self.target_size:
            pred_data = self.resize_volume(pred_data, self.target_size)
        if gt_data.shape != self.target_size:
            gt_data = self.resize_volume(gt_data, self.target_size)

        pred_data = np.clip(pred_data, 0, 1)

        pred_tensor = torch.from_numpy(pred_data.astype(np.float32)).unsqueeze(0)
        gt_tensor = torch.from_numpy(gt_data.astype(np.float32)).unsqueeze(0)

        return pred_tensor, gt_tensor, case['name']


def train():
    parser = argparse.ArgumentParser(description='Train Stage 3: Volume Refinement')
    parser.add_argument('--predictions_dir', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./checkpoints/stage3')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--lr_g', type=float, default=1e-4)
    parser.add_argument('--lr_d', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, nargs=3, default=[32, 128, 128])
    parser.add_argument('--channels', type=int, default=64)
    parser.add_argument('--num_rrdb', type=int, default=4)
    parser.add_argument('--growth_rate', type=int, default=32)
    parser.add_argument('--l1_weight', type=float, default=1.0)
    parser.add_argument('--perc_weight', type=float, default=0.1)
    parser.add_argument('--adv_weight', type=float, default=0.005)
    parser.add_argument('--warmup_epochs', type=int, default=20)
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

    target_size = tuple(args.image_size)

    train_dataset = RefinementDataset(
        args.predictions_dir, args.nifti_root,
        split="train", target_size=target_size
    )
    val_dataset = RefinementDataset(
        args.predictions_dir, args.nifti_root,
        split="val", target_size=target_size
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

    generator = RefinementGenerator(
        in_channels=1, channels=args.channels,
        num_rrdb=args.num_rrdb, growth_rate=args.growth_rate
    ).to(device)

    discriminator = PatchDiscriminator3D(in_channels=1).to(device)

    if distributed:
        generator = DDP(generator, device_ids=[local_rank], output_device=local_rank)
        discriminator = DDP(discriminator, device_ids=[local_rank], output_device=local_rank)

    if main:
        raw_g = generator.module if distributed else generator
        raw_d = discriminator.module if distributed else discriminator
        g_params = sum(p.numel() for p in raw_g.parameters() if p.requires_grad)
        d_params = sum(p.numel() for p in raw_d.parameters() if p.requires_grad)
        print(f"Generator params: {g_params:,}")
        print(f"Discriminator params: {d_params:,}")

    criterion = RefinementLoss(
        l1_weight=args.l1_weight,
        perc_weight=args.perc_weight,
        adv_weight=args.adv_weight,
        device=device
    ).to(device)

    effective_lr_g = args.lr_g * world_size
    effective_lr_d = args.lr_d * world_size
    opt_g = torch.optim.Adam(generator.parameters(), lr=effective_lr_g, betas=(0.9, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=effective_lr_d, betas=(0.9, 0.999))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.num_epochs)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.num_epochs)

    start_epoch = 0
    best_val_loss = float('inf')

    if args.resume:
        if main:
            print(f"Resuming from checkpoint: {args.resume}")
        map_location = {'cuda:0': f'cuda:{local_rank}'}
        checkpoint = torch.load(args.resume, map_location=map_location, weights_only=False)
        raw_g = generator.module if distributed else generator
        raw_d = discriminator.module if distributed else discriminator
        raw_g.load_state_dict(checkpoint['generator_state_dict'])
        raw_d.load_state_dict(checkpoint['discriminator_state_dict'])
        if 'opt_g_state_dict' in checkpoint:
            opt_g.load_state_dict(checkpoint['opt_g_state_dict'])
        if 'opt_d_state_dict' in checkpoint:
            opt_d.load_state_dict(checkpoint['opt_d_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        for _ in range(start_epoch):
            sched_g.step()
            sched_d.step()
        if main:
            print(f"Resumed at epoch {start_epoch} with val loss: {best_val_loss:.4f}")

    for epoch in range(start_epoch, args.num_epochs):
        generator.train()
        discriminator.train()
        if distributed:
            train_sampler.set_epoch(epoch)

        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        epoch_metrics = {'l1': 0, 'perceptual': 0, 'adversarial': 0}

        use_gan = epoch >= args.warmup_epochs

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}", disable=not main)
        for pred_vol, gt_vol, _ in pbar:
            pred_vol = pred_vol.to(device, non_blocking=True)
            gt_vol = gt_vol.to(device, non_blocking=True)

            opt_g.zero_grad()
            refined = generator(pred_vol)

            if use_gan:
                disc_fake = discriminator(refined)
                g_loss, g_dict = criterion.generator_loss(refined, gt_vol, disc_fake)
            else:
                l1 = F.l1_loss(refined, gt_vol)
                perc = criterion.perceptual(refined, gt_vol)
                g_loss = args.l1_weight * l1 + args.perc_weight * perc
                g_dict = {'l1': l1.item(), 'perceptual': perc.item(),
                          'adversarial': 0.0, 'total': g_loss.item()}

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            opt_g.step()

            epoch_g_loss += g_loss.item()
            for k in epoch_metrics:
                epoch_metrics[k] += g_dict.get(k, 0)

            d_loss_val = 0.0
            if use_gan:
                opt_d.zero_grad()
                disc_real = discriminator(gt_vol)
                disc_fake = discriminator(refined.detach())
                d_loss = criterion.discriminator_loss(disc_real, disc_fake)
                d_loss.backward()
                opt_d.step()
                d_loss_val = d_loss.item()
                epoch_d_loss += d_loss_val

            if main:
                pbar.set_postfix({
                    'G': f'{g_loss.item():.4f}',
                    'D': f'{d_loss_val:.4f}',
                    'L1': f'{g_dict["l1"]:.4f}'
                })

        generator.eval()
        val_loss = 0.0

        with torch.no_grad():
            for pred_vol, gt_vol, _ in val_loader:
                pred_vol = pred_vol.to(device, non_blocking=True)
                gt_vol = gt_vol.to(device, non_blocking=True)
                refined = generator(pred_vol)
                l1 = F.l1_loss(refined, gt_vol)
                val_loss += l1.item()

        if distributed:
            val_loss_tensor = torch.tensor([val_loss], device=device)
            val_count_tensor = torch.tensor([len(val_loader)], device=device)
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_count_tensor, op=dist.ReduceOp.SUM)
            avg_val = val_loss_tensor.item() / val_count_tensor.item()
        else:
            n_val = len(val_loader)
            avg_val = val_loss / n_val if n_val > 0 else 0

        if main:
            n_train = len(train_loader)
            gan_status = "GAN" if use_gan else "warmup"
            print(f"Epoch {epoch+1} [{gan_status}] | "
                  f"G: {epoch_g_loss/n_train:.4f} | D: {epoch_d_loss/n_train:.4f} | "
                  f"Val L1: {avg_val:.4f} | "
                  f"Perc: {epoch_metrics['perceptual']/n_train:.4f}")

            raw_g = generator.module if distributed else generator
            raw_d = discriminator.module if distributed else discriminator
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                torch.save({
                    'epoch': epoch,
                    'generator_state_dict': raw_g.state_dict(),
                    'discriminator_state_dict': raw_d.state_dict(),
                    'opt_g_state_dict': opt_g.state_dict(),
                    'opt_d_state_dict': opt_d.state_dict(),
                    'val_loss': avg_val,
                    'args': vars(args)
                }, os.path.join(args.output_dir, 'best_model.pth'))
                print(f"  -> Best model saved (val L1: {avg_val:.4f})")

            if (epoch + 1) % 20 == 0:
                torch.save({
                    'epoch': epoch,
                    'generator_state_dict': raw_g.state_dict(),
                    'discriminator_state_dict': raw_d.state_dict(),
                    'args': vars(args)
                }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth'))

        if distributed:
            dist.barrier()

        sched_g.step()
        sched_d.step()

    if main:
        print(f"\nTraining complete. Best val L1: {best_val_loss:.4f}")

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