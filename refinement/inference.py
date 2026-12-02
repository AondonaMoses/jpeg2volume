"""
Inference for Stage 3: Apply refinement to Stage 2 outputs. (Multi-GPU DDP)
"""

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import time
import numpy as np
import nibabel as nib
import argparse
import os
import sys
import subprocess
from glob import glob
from tqdm import tqdm
from scipy.ndimage import zoom
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from refinement.model import RefinementGenerator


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


class RefinementInferenceDataset(Dataset):
    """Dataset that pairs prediction files with ground truth for inference."""
    def __init__(self, predictions_dir, nifti_root, target_size=(32, 128, 128)):
        self.nifti_root = nifti_root
        self.target_size = target_size

        pred_files = sorted(glob(os.path.join(predictions_dir, "*_pred.nii.gz")))
        self.cases = []
        for pf in pred_files:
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

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case = self.cases[idx]

        pred_data = nib.load(case['pred_path']).get_fdata()
        if pred_data.shape != self.target_size:
            zoom_factors = [t / c for t, c in zip(self.target_size, pred_data.shape)]
            pred_data = zoom(pred_data, zoom_factors, order=1)
        pred_data = np.clip(pred_data, 0, 1).astype(np.float32)

        gt_data = nib.load(case['gt_path']).get_fdata()
        gt_min, gt_max = gt_data.min(), gt_data.max()
        if gt_max > gt_min:
            gt_data = (gt_data - gt_min) / (gt_max - gt_min)
        if gt_data.shape != self.target_size:
            zoom_factors = [t / c for t, c in zip(self.target_size, gt_data.shape)]
            gt_data = zoom(gt_data, zoom_factors, order=1)
        gt_data = gt_data.astype(np.float32)

        pred_tensor = torch.from_numpy(pred_data).unsqueeze(0)
        gt_tensor = torch.from_numpy(gt_data).unsqueeze(0)

        return pred_tensor, gt_tensor, case['name']


def inference():
    parser = argparse.ArgumentParser(description='Stage 3: Refine Stage 2 outputs')
    parser.add_argument('--predictions_dir', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./results/stage3')
    parser.add_argument('--image_size', type=int, nargs=3, default=[32, 128, 128])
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

    target_size = tuple(args.image_size)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt.get('args', {})

    generator = RefinementGenerator(
        in_channels=1,
        channels=train_args.get('channels', 64),
        num_rrdb=train_args.get('num_rrdb', 4),
        growth_rate=train_args.get('growth_rate', 32)
    ).to(device)
    generator.load_state_dict(ckpt['generator_state_dict'])

    if distributed:
        generator = DDP(generator, device_ids=[local_rank], output_device=local_rank)

    generator.eval()

    if main:
        print(f"Loaded Stage 3 model (epoch {ckpt['epoch']})")

    dataset = RefinementInferenceDataset(
        args.predictions_dir, args.nifti_root, target_size=target_size
    )

    if main:
        print(f"Found {len(dataset)} prediction files")

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None
    loader = DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=False, sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True
    )

    psnr_before, psnr_after = [], []
    ssim_before, ssim_after = [], []
    all_time = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for batch_idx, (pred_tensor, gt_tensor, case_names) in enumerate(tqdm(loader, desc="Refining", disable=not main)):
            pred_tensor = pred_tensor.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

            refined = generator(pred_tensor)

            if device.type == "cuda":
                torch.cuda.synchronize()
            per_case_time = (time.perf_counter() - start) / pred_tensor.shape[0]
            if batch_idx > 0:
                all_time.extend([per_case_time] * pred_tensor.shape[0])

            for i in range(pred_tensor.shape[0]):
                pred_data = pred_tensor[i, 0].cpu().numpy()
                gt_data = gt_tensor[i, 0].numpy()
                refined_data = np.clip(refined[i, 0].cpu().numpy(), 0, 1)
                case_name = case_names[i]

                dr = gt_data.max() - gt_data.min()
                if dr > 0:
                    psnr_before.append(psnr(gt_data, pred_data, data_range=dr))
                    psnr_after.append(psnr(gt_data, refined_data, data_range=dr))
                    ssim_before.append(ssim(gt_data, pred_data, data_range=dr))
                    ssim_after.append(ssim(gt_data, refined_data, data_range=dr))

                nib.save(nib.Nifti1Image(refined_data, np.eye(4)),
                         os.path.join(args.output_dir, f"{case_name}_refined.nii.gz"))

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated(device)
    else:
        peak_bytes = 0

    psnr_before = gather_list(psnr_before, world_size, distributed)
    psnr_after = gather_list(psnr_after, world_size, distributed)
    ssim_before = gather_list(ssim_before, world_size, distributed)
    ssim_after = gather_list(ssim_after, world_size, distributed)
    all_time = gather_list(all_time, world_size, distributed)
    all_peak = gather_list([peak_bytes], world_size, distributed)

    if main:
        print(f"\n{'='*60}")
        print(f"REFINEMENT RESULTS")
        print(f"{'='*60}")
        print(f"\nBefore refinement:")
        print(f"  PSNR: {np.mean(psnr_before):.2f} +/- {np.std(psnr_before):.2f}")
        print(f"  SSIM: {np.mean(ssim_before):.4f} +/- {np.std(ssim_before):.4f}")
        print(f"\nAfter refinement:")
        print(f"  PSNR: {np.mean(psnr_after):.2f} +/- {np.std(psnr_after):.2f}")
        print(f"  SSIM: {np.mean(ssim_after):.4f} +/- {np.std(ssim_after):.4f}")
        print(f"\nImprovement:")
        print(f"  PSNR: +{np.mean(psnr_after) - np.mean(psnr_before):.2f} dB")
        print(f"  SSIM: +{np.mean(ssim_after) - np.mean(ssim_before):.4f}")

        if len(all_time) > 0:
            mean_t = np.mean(all_time)
            print(f"\nPerformance:")
            print(f"  Inference time: {mean_t*1000:.2f} ms/case (+/- {np.std(all_time)*1000:.2f})")
            print(f"  Throughput:     {world_size/mean_t:.2f} cases/sec ({1.0/mean_t:.2f} per GPU)")

        if any(p > 0 for p in all_peak):
            peak_mb = [p / (1024 ** 2) for p in all_peak]
            print(f"  Peak memory:    {max(peak_mb):.1f} MB (max across {len(peak_mb)} GPU(s))")
            if len(peak_mb) > 1:
                per_gpu = ", ".join(f"gpu{r}={m:.1f}MB" for r, m in enumerate(peak_mb))
                print(f"                  {per_gpu}")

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