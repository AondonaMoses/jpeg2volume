"""
End-to-end evaluation: Stage 1 (slice reordering and completion) followed by
Stage 2 (3D volume reconstruction).

Input:  shuffled, incomplete JPEG slice sequences
Stage 1 reorders the slices and predicts the missing ones (--task2_checkpoint).
Stage 2 reconstructs the 3D volume from the corrected sequence (--task1_checkpoint).
Output: reconstructed 3D NIfTI volumes and metrics.
"""

import torch
from torch.utils.data import DataLoader
import argparse
import os
import sys
import numpy as np
from tqdm import tqdm
import nibabel as nib
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared.dataset import Task2Dataset, collate_task2
from preprocessing.combined.model import CombinedModel
from reconstruction.ViViT import ViViT


def load_task2_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = ckpt.get('args', {})
    image_size = tuple(args.get('image_size', [32, 128, 128]))
    patch_size = args.get('patch_size', [32, 32])

    model = CombinedModel(
        image_height=image_size[1], image_width=image_size[2],
        patch_height=patch_size[0], patch_width=patch_size[1],
        embed_dim=args.get('embed_dim', 256),
        slice_encoder_depth=args.get('slice_encoder_depth', 2),
        slice_encoder_heads=4,
        reorder_depth=args.get('reorder_depth', 4),
        reorder_heads=args.get('heads', 8),
        decoder_depth=args.get('decoder_depth', 4),
        decoder_heads=args.get('heads', 8),
        max_slices=image_size[0],
        dropout=0.0
    ).to(device)

    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Stage 1 model loaded (epoch {ckpt['epoch']})")
    return model, image_size, patch_size


def load_task1_model(checkpoint_path, image_size, num_frames, device,
                     patch_size=(8, 16, 16), depth=6, heads=8, dim_head=32):
    model = ViViT(
        image_size=image_size,
        patch_size=patch_size,
        num_frames=num_frames,
        depth=depth,
        heads=heads,
        dim_head=dim_head,
        dropout=0.0,
        emb_dropout=0.0
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Stage 2 model loaded (epoch {ckpt['epoch']})")
    return model


def run_pipeline():
    parser = argparse.ArgumentParser(description='End-to-end evaluation: Stage 1 -> Stage 2')
    parser.add_argument('--jpeg_root', type=str, required=True)
    parser.add_argument('--nifti_root', type=str, required=True)
    parser.add_argument('--json_log', type=str, default=None)
    parser.add_argument('--task2_checkpoint', type=str, required=True)
    parser.add_argument('--task1_checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./results/end_to_end')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--missing_ratio', type=float, default=0.2)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--t1_image_size', type=int, nargs=3, default=[32, 128, 128])
    parser.add_argument('--t1_patch_size', type=int, nargs=3, default=[8, 16, 16])
    parser.add_argument('--t1_depth', type=int, default=6)
    parser.add_argument('--t1_heads', type=int, default=8)
    parser.add_argument('--t1_dim_head', type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    task2_model, t2_image_size, t2_patch_size = load_task2_model(
        args.task2_checkpoint, device
    )

    dataset = Task2Dataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split=args.split,
        target_size=t2_image_size, mode='combined',
        missing_ratio=args.missing_ratio, seed=42
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_task2)

    t1_image_size = tuple(args.t1_image_size)
    num_frames = t2_image_size[0]
    task1_model = load_task1_model(
        args.task1_checkpoint, t1_image_size, num_frames, device,
        patch_size=tuple(args.t1_patch_size),
        depth=args.t1_depth, heads=args.t1_heads, dim_head=args.t1_dim_head
    )

    from reconstruction.dataset import JPEGSequenceDataset
    gt_dataset = JPEGSequenceDataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
        json_log=args.json_log, split=args.split,
        target_size=t1_image_size, normalize=True
    )

    task2_acc, task2_psnr, task2_ssim = [], [], []
    e2e_psnr, e2e_ssim, e2e_mse, e2e_mae = [], [], [], []

    print(f"\nRunning end-to-end pipeline on {len(dataset)} cases...")
    print(f"Stage 1 image size: {t2_image_size}")
    print(f"Stage 2 image size: {t1_image_size}")

    with torch.no_grad():
        for idx, batch in enumerate(tqdm(loader, desc="End-to-End Inference")):
            input_slices = batch['input_slices'].to(device)
            gt_positions = batch['gt_positions'].to(device)
            num_slices = batch['num_slices'].to(device)
            padding_mask = batch['input_padding_mask'].to(device)
            full_sequence_gt = batch['full_sequence'].to(device)

            full_seq_pred, pred_positions, est_total = task2_model.predict(
                input_slices, estimated_total=num_slices, padding_mask=padding_mask
            )

            for i in range(input_slices.shape[0]):
                n = num_slices[i].item()
                case_name = batch['case_names'][i]

                n_in = (~padding_mask[i]).sum().item()
                pred_pos = pred_positions[i, :n_in].cpu().numpy()
                gt_pos = gt_positions[i, :n_in].cpu().numpy()
                valid = gt_pos >= 0
                acc = (pred_pos[valid] == gt_pos[valid]).mean() if valid.sum() > 0 else 0
                task2_acc.append(acc)

                pred_seq = full_seq_pred[i, :n, 0].cpu().numpy()
                gt_seq = full_sequence_gt[i, :n, 0].cpu().numpy()
                for s in range(n):
                    dr = gt_seq[s].max() - gt_seq[s].min()
                    if dr > 0:
                        task2_psnr.append(psnr(gt_seq[s], pred_seq[s], data_range=dr))
                        task2_ssim.append(ssim(gt_seq[s], pred_seq[s], data_range=dr))

                task1_input = full_seq_pred[i:i+1, :n]
                volume_pred = task1_model(task1_input)

                gt_nifti, _ = gt_dataset[idx * args.batch_size + i]
                gt_volume = gt_nifti.unsqueeze(0).to(device)

                pred_vol = volume_pred[0, 0].cpu().numpy()
                gt_vol = gt_volume[0, 0].cpu().numpy()
                dr = gt_vol.max() - gt_vol.min()

                e2e_mse.append(np.mean((pred_vol - gt_vol) ** 2))
                e2e_mae.append(np.mean(np.abs(pred_vol - gt_vol)))
                if dr > 0:
                    e2e_psnr.append(psnr(gt_vol, pred_vol, data_range=dr))
                    e2e_ssim.append(ssim(gt_vol, pred_vol, data_range=dr))

                pred_nifti = nib.Nifti1Image(pred_vol, affine=np.eye(4))
                nib.save(pred_nifti, os.path.join(
                    args.output_dir, f"{case_name}_e2e_pred.nii.gz"))

                gt_nifti_img = nib.Nifti1Image(gt_vol, affine=np.eye(4))
                nib.save(gt_nifti_img, os.path.join(
                    args.output_dir, f"{case_name}_e2e_target.nii.gz"))

                print(f"  {case_name}: order_acc={acc:.4f} | "
                      f"e2e_psnr={e2e_psnr[-1]:.2f} | e2e_ssim={e2e_ssim[-1]:.4f}")

    print(f"\n{'='*60}")
    print(f"END-TO-END PIPELINE RESULTS")
    print(f"{'='*60}")
    print(f"\n--- Stage 1: reordering and completion ---")
    print(f"Ordering Accuracy: {np.mean(task2_acc):.4f} (+/- {np.std(task2_acc):.4f})")
    print(f"Sequence PSNR:     {np.mean(task2_psnr):.2f} (+/- {np.std(task2_psnr):.2f})")
    print(f"Sequence SSIM:     {np.mean(task2_ssim):.4f} (+/- {np.std(task2_ssim):.4f})")
    print(f"\n--- End-to-end: Stage 1 -> Stage 2 ---")
    print(f"MSE:  {np.mean(e2e_mse):.6f} (+/- {np.std(e2e_mse):.6f})")
    print(f"MAE:  {np.mean(e2e_mae):.6f} (+/- {np.std(e2e_mae):.6f})")
    print(f"PSNR: {np.mean(e2e_psnr):.2f} dB (+/- {np.std(e2e_psnr):.2f})")
    print(f"SSIM: {np.mean(e2e_ssim):.4f} (+/- {np.std(e2e_ssim):.4f})")

    np.savez(os.path.join(args.output_dir, 'e2e_results.npz'),
             task2_accuracy=task2_acc, task2_psnr=task2_psnr, task2_ssim=task2_ssim,
             e2e_psnr=e2e_psnr, e2e_ssim=e2e_ssim, e2e_mse=e2e_mse, e2e_mae=e2e_mae)
    print(f"\nResults saved to: {args.output_dir}")


if __name__ == "__main__":
    run_pipeline()