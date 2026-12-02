"""
Inference: Combined Model (Multi-GPU DDP)
"""

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import argparse
import os
import sys
import time
import subprocess
import numpy as np
from tqdm import tqdm
import nibabel as nib
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.dataset import Task2Dataset, collate_task2
from preprocessing.combined.model import CombinedModel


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


def gather_list(local_list, world_size, distributed):
    if not distributed:
        return local_list
    output = [None] * world_size
    dist.all_gather_object(output, local_list)
    return [item for sublist in output for item in sublist]


def inference():
    parser = argparse.ArgumentParser(description='Inference: Combined')
    parser.add_argument('--jpeg_root', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, default=None,
                        help='Optional NIfTI root')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./results/combined')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--missing_ratio', type=float, default=0.2)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)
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

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt.get('args', {})
    image_size = tuple(train_args.get('image_size', [32, 128, 128]))
    patch_size = train_args.get('patch_size', [32, 32])

    dataset = Task2Dataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        split=args.split, target_size=image_size,
        mode='combined', missing_ratio=args.missing_ratio, seed=42
    )

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None
    loader = DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=False, sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=collate_task2,
        pin_memory=True
    )

    model = CombinedModel(
        image_height=image_size[1], image_width=image_size[2],
        patch_height=patch_size[0], patch_width=patch_size[1],
        embed_dim=train_args.get('embed_dim', 256),
        slice_encoder_depth=train_args.get('slice_encoder_depth', 2),
        reorder_depth=train_args.get('reorder_depth', 4),
        decoder_depth=train_args.get('decoder_depth', 4),
        reorder_heads=train_args.get('heads', 8),
        decoder_heads=train_args.get('heads', 8),
        max_slices=image_size[0],
        dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    model.eval()

    if main:
        print(f"Loaded Stage 1 checkpoint from epoch {ckpt['epoch']}")

    all_acc, all_psnr, all_ssim, all_time = [], [], [], []

    raw_model = model.module if distributed else model

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Inference", disable=not main)):
            input_slices = batch['input_slices'].to(device, non_blocking=True)
            gt_positions = batch['gt_positions'].to(device, non_blocking=True)
            present_mask = batch['present_mask'].to(device, non_blocking=True)
            num_slices = batch['num_slices'].to(device, non_blocking=True)
            padding_mask = batch['input_padding_mask'].to(device, non_blocking=True)
            full_sequence_gt = batch['full_sequence'].to(device, non_blocking=True)
            missing_slices_gt = batch['missing_slices'].to(device, non_blocking=True)
            missing_positions_gt = batch['missing_positions'].to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

            full_seq_pred, pred_positions, est_total = raw_model.predict(
                input_slices, estimated_total=num_slices, padding_mask=padding_mask
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
            per_case_time = (time.perf_counter() - start) / input_slices.shape[0]
            if batch_idx > 0:
                all_time.extend([per_case_time] * input_slices.shape[0])

            for i in range(input_slices.shape[0]):
                n = num_slices[i].item()
                case_name = batch['case_names'][i]

                n_in = (~padding_mask[i]).sum().item()
                pred_pos = pred_positions[i, :n_in].cpu().numpy()
                gt_pos = gt_positions[i, :n_in].cpu().numpy()
                valid = gt_pos >= 0
                acc = (pred_pos[valid] == gt_pos[valid]).mean() if valid.sum() > 0 else 0
                all_acc.append(acc)

                pred_vol = full_seq_pred[i, :n, 0].cpu().numpy()
                gt_vol = full_sequence_gt[i, :n, 0].cpu().numpy()

                for s in range(n):
                    p = pred_vol[s]
                    g = gt_vol[s]
                    dr = g.max() - g.min()
                    if dr > 0:
                        all_psnr.append(psnr(g, p, data_range=dr))
                        all_ssim.append(ssim(g, p, data_range=dr))

                pred_nifti = nib.Nifti1Image(pred_vol, affine=np.eye(4))
                nib.save(pred_nifti, os.path.join(args.output_dir, f"{case_name}_task2_pred.nii.gz"))

                if main:
                    print(f"  {case_name}: order_acc={acc:.4f}, "
                          f"seq_psnr={np.mean(all_psnr[-n:]):.2f}, "
                          f"time={per_case_time*1000:.1f}ms")

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated(device)
    else:
        peak_bytes = 0

    all_acc = gather_list(all_acc, world_size, distributed)
    all_psnr = gather_list(all_psnr, world_size, distributed)
    all_ssim = gather_list(all_ssim, world_size, distributed)
    all_time = gather_list(all_time, world_size, distributed)
    all_peak = gather_list([peak_bytes], world_size, distributed)

    if main:
        print(f"\n=== Test Results (Subtask C) ===")
        print(f"Ordering Accuracy: {np.mean(all_acc):.4f} (+/- {np.std(all_acc):.4f})")
        print(f"Sequence PSNR:     {np.mean(all_psnr):.2f} (+/- {np.std(all_psnr):.2f})")
        print(f"Sequence SSIM:     {np.mean(all_ssim):.4f} (+/- {np.std(all_ssim):.4f})")

        if len(all_time) > 0:
            mean_t = np.mean(all_time)
            print(f"Inference time:    {mean_t*1000:.2f} ms/case (+/- {np.std(all_time)*1000:.2f})")
            print(f"Throughput:        {world_size/mean_t:.2f} cases/sec ({1.0/mean_t:.2f} per GPU)")

        if any(p > 0 for p in all_peak):
            peak_mb = [p / (1024 ** 2) for p in all_peak]
            print(f"Peak memory:       {max(peak_mb):.1f} MB (max across {len(peak_mb)} GPU(s))")
            if len(peak_mb) > 1:
                per_gpu = ", ".join(f"gpu{r}={m:.1f}MB" for r, m in enumerate(peak_mb))
                print(f"                   {per_gpu}")

        np.savez(os.path.join(args.output_dir, 'results.npz'),
                 accuracy=all_acc, psnr=all_psnr, ssim=all_ssim,
                 inference_time=all_time, peak_memory_bytes=all_peak)

    cleanup_distributed()


if __name__ == "__main__":
    gpu_count = torch.cuda.device_count()
    already_distributed = "RANK" in os.environ

    if gpu_count > 1 and not already_distributed:
        print(f"Detected {gpu_count} GPUs - auto-launching with torchrun (DDP)")
        cmd = ["torchrun", f"--nproc_per_node={gpu_count}"] + sys.argv
        sys.exit(subprocess.run(cmd).returncode)
    else:
        inference()