"""
Inference: Slice Reordering (Multi-GPU DDP)
Evaluates reordering accuracy on test set.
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.dataset import Task2Dataset, collate_task2
from preprocessing.reordering.model import SliceReorderingModel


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
    parser = argparse.ArgumentParser(description='Inference Subtask A: Slice Reordering')
    parser.add_argument('--jpeg_root', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./results/reordering')
    parser.add_argument('--split', type=str, default='test')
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
        jpeg_root=args.jpeg_root, split=args.split,
        target_size=image_size, mode='reorder', seed=42
    )

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None
    loader = DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=False, sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=collate_task2,
        pin_memory=True
    )

    model = SliceReorderingModel(
        image_height=image_size[1], image_width=image_size[2],
        patch_height=patch_size[0], patch_width=patch_size[1],
        embed_dim=train_args.get('embed_dim', 256),
        encoder_depth=train_args.get('slice_encoder_depth', 2),
        reorder_depth=train_args.get('reorder_depth', 4),
        reorder_heads=train_args.get('reorder_heads', 8),
        max_slices=image_size[0],
        dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    model.eval()

    if main:
        print(f"Loaded checkpoint from epoch {ckpt['epoch']}")

    all_acc, all_tau, all_time = [], [], []

    raw_model = model.module if distributed else model

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Inference", disable=not main)):
            input_slices = batch['input_slices'].to(device, non_blocking=True)
            gt_positions = batch['gt_positions'].to(device, non_blocking=True)
            padding_mask = batch['input_padding_mask'].to(device, non_blocking=True)
            num_slices = batch['num_slices'].to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

            reordered, pred_positions = raw_model.predict_order(
                input_slices, padding_mask, num_slices
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
            per_case_time = (time.perf_counter() - start) / input_slices.shape[0]
            record_time = batch_idx > 0

            for i in range(input_slices.shape[0]):
                n = num_slices[i].item()
                pred = pred_positions[i, :n].cpu().numpy()
                gt = gt_positions[i, :n].cpu().numpy()

                acc = (pred == gt).mean()
                all_acc.append(acc)

                concordant = discordant = 0
                for a in range(n):
                    for c in range(a + 1, n):
                        if (gt[a] < gt[c] and pred[a] < pred[c]) or \
                           (gt[a] > gt[c] and pred[a] > pred[c]):
                            concordant += 1
                        else:
                            discordant += 1
                total = concordant + discordant
                tau = (concordant - discordant) / total if total > 0 else 0
                all_tau.append(tau)

                if record_time:
                    all_time.append(per_case_time)

                if main:
                    case_name = batch['case_names'][i]
                    print(f"  {case_name}: acc={acc:.4f}, tau={tau:.4f}, time={per_case_time*1000:.1f}ms")

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated(device)
    else:
        peak_bytes = 0

    all_acc = gather_list(all_acc, world_size, distributed)
    all_tau = gather_list(all_tau, world_size, distributed)
    all_time = gather_list(all_time, world_size, distributed)
    all_peak = gather_list([peak_bytes], world_size, distributed)

    if main:
        print(f"\n=== Test Results ===")
        print(f"Slice Accuracy: {np.mean(all_acc):.4f} (+/- {np.std(all_acc):.4f})")
        print(f"Kendall Tau:    {np.mean(all_tau):.4f} (+/- {np.std(all_tau):.4f})")

        if len(all_time) > 0:
            mean_t = np.mean(all_time)
            print(f"Inference time: {mean_t*1000:.2f} ms/case (+/- {np.std(all_time)*1000:.2f})")
            print(f"Throughput:     {world_size/mean_t:.2f} cases/sec ({1.0/mean_t:.2f} per GPU)")

        if any(p > 0 for p in all_peak):
            peak_mb = [p / (1024 ** 2) for p in all_peak]
            print(f"Peak memory:    {max(peak_mb):.1f} MB (max across {len(peak_mb)} GPU(s))")
            if len(peak_mb) > 1:
                per_gpu = ", ".join(f"gpu{r}={m:.1f}MB" for r, m in enumerate(peak_mb))
                print(f"                {per_gpu}")

        np.savez(os.path.join(args.output_dir, 'results.npz'),
                 accuracy=all_acc, kendall_tau=all_tau,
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