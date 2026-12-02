"""
Training: Combined Reordering + Missing Slice Prediction
"""

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import argparse
import os
import sys
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.dataset import Task2Dataset, collate_task2
from preprocessing.combined.model import CombinedModel, CombinedLoss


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


def compute_metrics(position_logits, gt_positions, padding_mask, num_slices,
                    predicted_slices, gt_missing_slices, missing_positions_gt):
    b = position_logits.shape[0]
    exact_correct, total_slices = 0, 0
    for i in range(b):
        n = num_slices[i].item()
        n_in = (~padding_mask[i]).sum().item()
        n_eval = min(n_in, n)
        pred = position_logits[i, :n_eval, :n].argmax(dim=-1).cpu().numpy()
        gt = gt_positions[i, :n_eval].cpu().numpy()
        exact_correct += (pred == gt).sum()
        total_slices += n_eval
    slice_acc = exact_correct / total_slices if total_slices > 0 else 0

    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    psnr_scores, ssim_scores = [], []
    for i, pred in enumerate(predicted_slices):
        if pred.shape[0] == 0:
            continue
        gt_valid = missing_positions_gt[i]
        gt_valid = gt_valid[gt_valid >= 0]
        n = min(pred.shape[0], len(gt_valid))
        for j in range(n):
            p = pred[j, 0].cpu().numpy()
            g = gt_missing_slices[i, j, 0].cpu().numpy()
            dr = g.max() - g.min()
            if dr > 0:
                psnr_scores.append(psnr(g, p, data_range=dr))
                ssim_scores.append(ssim(g, p, data_range=dr))
    return {
        'slice_accuracy': slice_acc,
        'psnr': np.mean(psnr_scores) if psnr_scores else 0,
        'ssim': np.mean(ssim_scores) if ssim_scores else 0
    }


def train():
    parser = argparse.ArgumentParser(description='Train Subtask C: Combined')
    parser.add_argument('--jpeg_root', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, default=None)
    parser.add_argument('--json_log', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./checkpoints/combined')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, nargs=3, default=[32, 128, 128])
    parser.add_argument('--patch_size', type=int, nargs=2, default=[32, 32])
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--slice_encoder_depth', type=int, default=2)
    parser.add_argument('--reorder_depth', type=int, default=4)
    parser.add_argument('--decoder_depth', type=int, default=4)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--missing_ratio', type=float, default=0.2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pretrained_a', type=str, default=None, help='Pretrained Subtask A ckpt')
    parser.add_argument('--pretrained_b', type=str, default=None, help='Pretrained Subtask B ckpt')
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
        target_size=image_size, mode='combined', missing_ratio=args.missing_ratio
    )
    val_dataset = Task2Dataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split="val",
        target_size=image_size, mode='combined', missing_ratio=args.missing_ratio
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

    model = CombinedModel(
        image_height=image_size[1], image_width=image_size[2],
        patch_height=args.patch_size[0], patch_width=args.patch_size[1],
        embed_dim=args.embed_dim, slice_encoder_depth=args.slice_encoder_depth,
        slice_encoder_heads=4, reorder_depth=args.reorder_depth, reorder_heads=args.heads,
        decoder_depth=args.decoder_depth, decoder_heads=args.heads,
        max_slices=image_size[0], dropout=args.dropout
    ).to(device)

    if args.pretrained_a:
        if main:
            print(f"Loading Subtask A weights: {args.pretrained_a}")
        ckpt = torch.load(args.pretrained_a, map_location=device, weights_only=False)['model_state_dict']
        ms = model.state_dict()
        ct = sum(1 for k, v in ckpt.items() if k in ms and ms[k].shape == v.shape and not ms.update({k: v}))
        model.load_state_dict(ms)

    if args.pretrained_b:
        if main:
            print(f"Loading Subtask B weights: {args.pretrained_b}")
        ckpt = torch.load(args.pretrained_b, map_location=device, weights_only=False)['model_state_dict']
        ms = model.state_dict()
        for k, v in ckpt.items():
            for pfx in ['reconstruction_decoder', 'slice_decoder', 'mask_token', 'pos_encoding']:
                if k.startswith(pfx) and k in ms and ms[k].shape == v.shape:
                    ms[k] = v
        model.load_state_dict(ms)

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    if main:
        raw_model = model.module if distributed else model
        print(f"Parameters: {sum(p.numel() for p in raw_model.parameters() if p.requires_grad):,}")

    criterion = CombinedLoss()
    effective_lr = args.lr * world_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=0.01)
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
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        for _ in range(start_epoch):
            scheduler.step()
        if main:
            print(f"Resumed at epoch {start_epoch} with val loss: {best_val_loss:.4f}")

    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        if distributed:
            train_sampler.set_epoch(epoch)

        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Train]", disable=not main)
        for batch in pbar:
            inp = batch['input_slices'].to(device, non_blocking=True)
            gtp = batch['gt_positions'].to(device, non_blocking=True)
            pm = batch['present_mask'].to(device, non_blocking=True)
            ns = batch['num_slices'].to(device, non_blocking=True)
            padm = batch['input_padding_mask'].to(device, non_blocking=True)
            ms = batch['missing_slices'].to(device, non_blocking=True)
            mp = batch['missing_positions'].to(device, non_blocking=True)

            optimizer.zero_grad()
            pos_logits, pred_total, pred_slices, mpp = model(inp, gtp, pm, ns, padm)
            loss, ld = criterion(pos_logits, gtp, pred_total, ns.float(), pred_slices, ms, mp, padm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            if main:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        model.eval()
        val_loss = 0.0
        am = {'slice_accuracy': [], 'psnr': [], 'ssim': []}
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]", disable=not main):
                inp = batch['input_slices'].to(device, non_blocking=True)
                gtp = batch['gt_positions'].to(device, non_blocking=True)
                pm = batch['present_mask'].to(device, non_blocking=True)
                ns = batch['num_slices'].to(device, non_blocking=True)
                padm = batch['input_padding_mask'].to(device, non_blocking=True)
                ms = batch['missing_slices'].to(device, non_blocking=True)
                mp = batch['missing_positions'].to(device, non_blocking=True)
                pos_logits, pred_total, pred_slices, mpp = model(inp, gtp, pm, ns, padm)
                loss, _ = criterion(pos_logits, gtp, pred_total, ns.float(), pred_slices, ms, mp, padm)
                val_loss += loss.item()
                m = compute_metrics(pos_logits, gtp, padm, ns, pred_slices, ms, mp)
                for k, v in m.items():
                    am[k].append(v)

        if distributed:
            val_loss_tensor = torch.tensor([val_loss], device=device)
            val_count_tensor = torch.tensor([len(val_loader)], device=device)
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_count_tensor, op=dist.ReduceOp.SUM)
            avl = val_loss_tensor.item() / val_count_tensor.item()

            acc_tensor = torch.tensor([np.mean(am['slice_accuracy']) if am['slice_accuracy'] else 0], device=device)
            psnr_tensor = torch.tensor([np.mean(am['psnr']) if am['psnr'] else 0], device=device)
            ssim_tensor = torch.tensor([np.mean(am['ssim']) if am['ssim'] else 0], device=device)
            for t in [acc_tensor, psnr_tensor, ssim_tensor]:
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                t /= world_size
            aa, ap, ass_ = acc_tensor.item(), psnr_tensor.item(), ssim_tensor.item()
        else:
            avl = val_loss / len(val_loader)
            aa = np.mean(am['slice_accuracy'])
            ap = np.mean(am['psnr']) if am['psnr'] else 0
            ass_ = np.mean(am['ssim']) if am['ssim'] else 0

        if main:
            print(f"Epoch {epoch+1} | Train: {train_loss/len(train_loader):.4f} | "
                  f"Val: {avl:.4f} | Acc: {aa:.4f} | PSNR: {ap:.2f} | SSIM: {ass_:.4f}")

            raw_model = model.module if distributed else model
            if avl < best_val_loss:
                best_val_loss = avl
                torch.save({
                    'epoch': epoch, 'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': avl, 'val_accuracy': aa, 'val_psnr': ap, 'val_ssim': ass_,
                    'args': vars(args)
                }, os.path.join(args.output_dir, 'best_model.pth'))
                print(f"  -> Best model saved")

            if (epoch + 1) % 20 == 0:
                torch.save({
                    'epoch': epoch, 'model_state_dict': raw_model.state_dict(),
                    'args': vars(args)
                }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth'))

        if distributed:
            dist.barrier()

        scheduler.step()

    if main:
        print(f"Done. Best val loss: {best_val_loss:.4f}")

    cleanup_distributed()


if __name__ == "__main__":
    import subprocess

    gpu_count = torch.cuda.device_count()
    already_distributed = "RANK" in os.environ

    if gpu_count > 1 and not already_distributed:
        print(f"Detected {gpu_count} GPUs - auto-launching with torchrun (DDP)")
        cmd = ["torchrun", f"--nproc_per_node={gpu_count}"] + sys.argv
        sys.exit(subprocess.run(cmd).returncode)
    else:
        train()