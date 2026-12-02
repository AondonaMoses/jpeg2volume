"""
Write the four stage volumes per case, all with identical shape and one shared affine:
  01_original      : ground-truth ordered volume
  02_missing       : same volume with the removed slices blanked at their true depths
  03_reconstructed : Stage 1B missing-slice model fills the gaps
  04_enhanced      : Stage 3 refinement applied to the reconstructed volume

A montage PNG is also written for each case at a slice that was removed.

Usage:
  python visualization/export_stages.py \
      --jpeg_root /path/to/data/JPEG \
      --nifti_root /path/to/data/t2 \
      --json_log /path/to/data/JPEG/nifti_to_jpeg_log.json \
      --missing_checkpoint /path/to/checkpoints/missing/best_model.pth \
      --refinement_checkpoint /path/to/checkpoints/refinement/best_model.pth \
      --output_dir /path/to/results/stage_figures \
      --num_cases 4 --split test
"""

import os
import sys
import json
import argparse

import numpy as np
import torch
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.dataset import Task2Dataset, collate_task2
from preprocessing.missing_slices.model import MissingSlicePredictionModel
from refinement.model import RefinementGenerator
from visualization.nifti_io import resized_affine, anisotropic_affine, save_volume, assert_same_geometry

STAGE_NAMES = ["01_original", "02_missing", "03_reconstructed", "04_enhanced"]


def load_missing_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    image_size = tuple(a.get("image_size", [32, 128, 128]))
    patch_size = a.get("patch_size", [32, 32])
    heads = a.get("heads", 8)
    model = MissingSlicePredictionModel(
        image_height=image_size[1], image_width=image_size[2],
        patch_height=patch_size[0], patch_width=patch_size[1],
        embed_dim=a.get("embed_dim", 256),
        slice_encoder_depth=a.get("slice_encoder_depth", 2), slice_encoder_heads=4,
        encoder_depth=a.get("encoder_depth", 4), encoder_heads=heads,
        decoder_depth=a.get("decoder_depth", 4), decoder_heads=heads,
        max_slices=image_size[0], dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded missing-slice model (epoch {ckpt.get('epoch', '?')}) at {image_size}")
    return model, image_size, a.get("missing_ratio", 0.2)


def load_refinement_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    gen = RefinementGenerator(
        in_channels=1, channels=a.get("channels", 64),
        num_rrdb=a.get("num_rrdb", 4), growth_rate=a.get("growth_rate", 32),
    ).to(device)
    gen.load_state_dict(ckpt["generator_state_dict"])
    gen.eval()
    print(f"Loaded refinement generator (epoch {ckpt.get('epoch', '?')})")
    return gen


def geometry_for_case(case_name, json_log_data, nifti_root, target_size, default_orig_shape):
    """One affine per case, shared by all four stage volumes. Correct proportions, no shrink."""
    orig_affine, orig_shape = None, None
    if json_log_data is not None and case_name in json_log_data:
        entry = json_log_data[case_name]
        orig_affine = np.asarray(entry.get("orig_affine"), dtype=np.float64) \
            if entry.get("orig_affine") is not None else None
        orig_shape = entry.get("orig_shape")
    if (orig_affine is None or orig_shape is None) and nifti_root:
        for ext in (".nii.gz", ".nii"):
            p = os.path.join(nifti_root, f"{case_name}{ext}")
            if os.path.exists(p):
                img = nib.load(p)
                orig_affine, orig_shape = img.affine, img.shape
                break
    if orig_affine is not None and orig_shape is not None:
        return resized_affine(orig_affine, orig_shape, target_size)
    return anisotropic_affine(default_orig_shape, target_size)


def pick_missing_slice(present_mask_1d):
    """Pick a representative missing slice index (median of missing positions)."""
    missing = np.where(present_mask_1d == 0)[0]
    if len(missing) == 0:
        return len(present_mask_1d) // 2
    return int(missing[len(missing) // 2])


def save_montage(arrays, titles, case_name, slice_idx, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"  (montage skipped, matplotlib unavailable: {e})")
        return
    n = len(arrays)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.2))
    if n == 1:
        axes = [axes]
    for ax, arr, title in zip(axes, arrays, titles):
        ax.imshow(arr[slice_idx], cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle(f"{case_name}  (axial slice {slice_idx})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Export per-stage NIfTI volumes plus montages.")
    parser.add_argument("--jpeg_root", type=str, required=True)
    parser.add_argument("--nifti_root", type=str, default=None)
    parser.add_argument("--json_log", type=str, default=None)
    parser.add_argument("--missing_checkpoint", type=str, required=True)
    parser.add_argument("--refinement_checkpoint", type=str, default=None,
                        help="Stage 3 generator. If omitted, the enhanced stage is skipped.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--num_cases", type=int, default=4)
    parser.add_argument("--cases", type=str, nargs="+", default=None,
                        help="Specific case names to export (overrides --num_cases).")
    parser.add_argument("--missing_ratio", type=float, default=None,
                        help="Override the missing fraction; default uses the checkpoint value.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--default_orig_shape", type=int, nargs=3, default=[240, 240, 155],
                        help="Fallback original shape for the affine if no NIfTI/log is found.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    json_log_data = None
    if args.json_log and os.path.exists(args.json_log):
        with open(args.json_log) as f:
            json_log_data = json.load(f)[0]

    missing_model, image_size, ckpt_ratio = load_missing_model(args.missing_checkpoint, device)
    missing_ratio = args.missing_ratio if args.missing_ratio is not None else ckpt_ratio

    refine_model = None
    stage_names = STAGE_NAMES[:3]
    if args.refinement_checkpoint and os.path.exists(args.refinement_checkpoint):
        refine_model = load_refinement_model(args.refinement_checkpoint, device)
        stage_names = STAGE_NAMES[:4]
    else:
        print("No refinement checkpoint: the enhanced stage will be skipped.")

    for s in stage_names:
        os.makedirs(os.path.join(args.output_dir, s), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "figures"), exist_ok=True)

    dataset = Task2Dataset(
        jpeg_root=args.jpeg_root, nifti_root=args.nifti_root, json_log=args.json_log,
        split=args.split, target_size=image_size, mode="missing",
        missing_ratio=missing_ratio, seed=args.seed,
    )

    # Select indices for the requested cases.
    if args.cases:
        wanted = set(args.cases)
        indices = [i for i, c in enumerate(dataset.case_dirs) if c in wanted]
        if not indices:
            print(f"None of the requested cases were found in split '{args.split}'.")
            return
    else:
        indices = list(range(min(args.num_cases, len(dataset))))

    print(f"Exporting {len(indices)} case(s) from split '{args.split}' "
          f"at target {image_size}, missing_ratio {missing_ratio}")

    for count, idx in enumerate(indices, start=1):
        batch = collate_task2([dataset[idx]])
        case_name = batch["case_names"][0]

        input_slices = batch["input_slices"].to(device)
        gt_positions = batch["gt_positions"].to(device)
        present_mask = batch["present_mask"].to(device)
        num_slices = batch["num_slices"].to(device)
        padding_mask = batch["input_padding_mask"].to(device)
        full_sequence = batch["full_sequence"].to(device)

        depth = full_sequence.shape[1]

        with torch.no_grad():
            recon_full = missing_model.reconstruct_full_sequence(
                input_slices, gt_positions, present_mask, num_slices, padding_mask
            )  # (1, D, 1, H, W)

            original = full_sequence[0, :, 0]                    # (D, H, W)
            present = present_mask[0, :depth]                    # (D,)
            missing = original.clone()
            missing[present == 0] = 0.0
            reconstructed = recon_full[0, :, 0]                  # (D, H, W)

            stage_arrays = [original, missing, reconstructed]
            if refine_model is not None:
                vol = recon_full.squeeze(2).unsqueeze(1)         # (1, 1, D, H, W)
                enhanced = refine_model(vol)[0, 0].clamp(0.0, 1.0)  # (D, H, W)
                stage_arrays.append(enhanced)

        np_arrays = [a.detach().cpu().numpy().astype(np.float32) for a in stage_arrays]

        affine = geometry_for_case(case_name, json_log_data, args.nifti_root,
                                   image_size, tuple(args.default_orig_shape))

        # Guarantee identical geometry across stages before writing or plotting.
        assert_same_geometry(np_arrays, affines=[affine] * len(np_arrays))

        for name, arr in zip(stage_names, np_arrays):
            save_volume(arr, os.path.join(args.output_dir, name, f"{case_name}.nii.gz"), affine)

        present_np = present.detach().cpu().numpy()
        slice_idx = pick_missing_slice(present_np)
        titles = ["Original", "Missing", "Reconstructed", "Enhanced"][:len(np_arrays)]
        save_montage(np_arrays, titles, case_name, slice_idx,
                     os.path.join(args.output_dir, "figures", f"{case_name}_slice{slice_idx}.png"))

        shape_str = "x".join(str(s) for s in np_arrays[0].shape)
        print(f"  [{count}/{len(indices)}] {case_name}: saved {len(np_arrays)} stages, "
              f"shape {shape_str}, montage slice {slice_idx}")

    print(f"\nDone. Stage volumes and montages are under {args.output_dir}")
    print("All stages share one shape and one affine per case, so panels align and do not shrink.")


if __name__ == "__main__":
    main()
