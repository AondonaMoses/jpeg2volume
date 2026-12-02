import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import time
import numpy as np
import nibabel as nib
from dataset import JPEGSequenceDataset
from ViViT import ViViT
import argparse
import os
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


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
    parser = argparse.ArgumentParser(description='Inference: Generate NIfTI from JPEG sequences')
    parser.add_argument('--jpeg_root', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./predictions')
    parser.add_argument('--json_log', type=str, default=None)
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--image_size', type=int, nargs=3, default=[32, 128, 128])
    parser.add_argument('--patch_size', type=int, nargs=3, default=[8, 16, 16])
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--dim_head', type=int, default=32)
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
    patch_size = tuple(args.patch_size)

    dataset = JPEGSequenceDataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split=args.split,
        target_size=image_size, normalize=True
    )

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=False, sampler=sampler,
        num_workers=1, pin_memory=True
    )

    nifti_sample, jpeg_sample = dataset[0]
    num_frames = jpeg_sample.shape[0]

    model = ViViT(
        image_size=image_size, patch_size=patch_size,
        num_frames=num_frames, depth=args.depth,
        heads=args.heads, dim_head=args.dim_head,
        dropout=0.0, emb_dropout=0.0
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    model.eval()

    if main:
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"Checkpoint val loss: {checkpoint['val_loss']:.6f}")

    mse_losses, mae_losses, psnr_scores, ssim_scores = [], [], [], []
    inference_times = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for idx, (nifti_target, jpeg_input) in enumerate(tqdm(dataloader, desc="Inference", disable=not main)):
            nifti_target = nifti_target.to(device, non_blocking=True)
            jpeg_input = jpeg_input.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

            output = model(jpeg_input)

            if device.type == "cuda":
                torch.cuda.synchronize()
            per_case_time = (time.perf_counter() - start) / jpeg_input.shape[0]
            if idx > 0:
                inference_times.extend([per_case_time] * jpeg_input.shape[0])

            mse_losses.append(torch.mean((output - nifti_target) ** 2).item())
            mae_losses.append(torch.mean(torch.abs(output - nifti_target)).item())

            for i in range(output.shape[0]):
                pred_volume = output[i, 0].cpu().numpy()
                target_volume = nifti_target[i, 0].cpu().numpy()
                data_range = target_volume.max() - target_volume.min()

                psnr_scores.append(psnr(target_volume, pred_volume, data_range=data_range))
                ssim_scores.append(ssim(target_volume, pred_volume, data_range=data_range))

                if distributed:
                    global_idx = sampler.dataset.__len__()
                    actual_idx = idx * args.batch_size * world_size + rank * args.batch_size + i
                else:
                    actual_idx = idx * args.batch_size + i

                if actual_idx < len(dataset.case_dirs):
                    case_name = dataset.case_dirs[actual_idx]
                    pred_nifti = nib.Nifti1Image(pred_volume, affine=np.eye(4))
                    nib.save(pred_nifti, os.path.join(args.output_dir, f"{case_name}_pred.nii.gz"))
                    target_nifti = nib.Nifti1Image(target_volume, affine=np.eye(4))
                    nib.save(target_nifti, os.path.join(args.output_dir, f"{case_name}_target.nii.gz"))

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated(device)
    else:
        peak_bytes = 0

    all_mse = gather_list(mse_losses, world_size, distributed)
    all_mae = gather_list(mae_losses, world_size, distributed)
    all_psnr = gather_list(psnr_scores, world_size, distributed)
    all_ssim = gather_list(ssim_scores, world_size, distributed)
    all_time = gather_list(inference_times, world_size, distributed)
    all_peak = gather_list([peak_bytes], world_size, distributed)

    if main:
        print(f"\nResults ({len(all_psnr)} samples):")
        print(f"MSE:  {np.mean(all_mse):.6f} (+/- {np.std(all_mse):.6f})")
        print(f"MAE:  {np.mean(all_mae):.6f} (+/- {np.std(all_mae):.6f})")
        print(f"PSNR: {np.mean(all_psnr):.2f} dB (+/- {np.std(all_psnr):.2f})")
        print(f"SSIM: {np.mean(all_ssim):.4f} (+/- {np.std(all_ssim):.4f})")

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

        print(f"Predictions saved to: {args.output_dir}")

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
        inference()