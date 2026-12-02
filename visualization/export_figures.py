"""
Export figures for the missing-slice pipeline.

For each selected test case and each missing ratio (default 5, 10, 15, 20 percent):
  original      : ground-truth ordered volume
  missing       : original with the removed slices blanked at their true depths
  reconstructed : Stage 1 fills the gaps, Stage 2 (ViViT) reconstructs the volume
  refined       : Stage 3 refinement applied to the reconstructed volume

Outputs under --output_dir:
  nifti/{case}_original.nii.gz
  nifti/{case}_pNN_missing.nii.gz, _reconstructed.nii.gz, _refined.nii.gz
  png/{case}_pNN.png             axial panels at a missing slice for that ratio
  grid/{case}_grid.png, .pdf     axial grid at a fixed slice
  views/{plane}/{case}_{plane}.png, .pdf
      per-plane grids; in coronal and sagittal views the removed axial slices appear
      as dark stripes in the Missing column.

All volumes for a case share one shape and one affine so panels align.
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
from reconstruction.ViViT import ViViT
from refinement.model import RefinementGenerator
from visualization.nifti_io import resized_affine, anisotropic_affine, save_volume, assert_same_geometry

COLS = ["Original", "Missing", "Reconstructed", "Refined"]


def load_missing_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    image_size = tuple(a.get("image_size", [32, 128, 128]))
    patch = a.get("patch_size", [32, 32])
    heads = a.get("heads", 8)
    model = MissingSlicePredictionModel(
        image_height=image_size[1], image_width=image_size[2],
        patch_height=patch[0], patch_width=patch[1],
        embed_dim=a.get("embed_dim", 256),
        slice_encoder_depth=a.get("slice_encoder_depth", 2), slice_encoder_heads=4,
        encoder_depth=a.get("encoder_depth", 4), encoder_heads=heads,
        decoder_depth=a.get("decoder_depth", 4), decoder_heads=heads,
        max_slices=image_size[0], dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, image_size


def load_vivit(ckpt_path, image_size, patch_size, depth, heads, dim_head, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ViViT(
        image_size=image_size, patch_size=patch_size, num_frames=image_size[0],
        depth=depth, heads=heads, dim_head=dim_head,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_refiner(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    gen = RefinementGenerator(
        in_channels=1, channels=a.get("channels", 64),
        num_rrdb=a.get("num_rrdb", 4), growth_rate=a.get("growth_rate", 32),
    ).to(device)
    gen.load_state_dict(ckpt["generator_state_dict"])
    gen.eval()
    return gen


def case_affine(case, json_data, nifti_root, target, default_shape):
    aff, shp = None, None
    if json_data is not None and case in json_data:
        e = json_data[case]
        if e.get("orig_affine") is not None:
            aff = np.asarray(e["orig_affine"], dtype=np.float64)
        shp = e.get("orig_shape")
    if (aff is None or shp is None) and nifti_root:
        for ext in (".nii.gz", ".nii"):
            p = os.path.join(nifti_root, f"{case}{ext}")
            if os.path.exists(p):
                img = nib.load(p)
                aff, shp = img.affine, img.shape
                break
    if aff is not None and shp is not None:
        return resized_affine(aff, shp, target)
    return anisotropic_affine(default_shape, target)


def voxel_spacing(affine):
    return [float(np.linalg.norm(np.asarray(affine)[:3, i])) for i in range(3)]


def plane_slice(vol, plane, idx):
    if plane == "axial":
        return vol[idx, :, :]
    if plane == "coronal":
        return vol[:, idx, :]
    return vol[:, :, idx]


def plane_aspect(spacing, plane):
    if plane == "axial":
        return spacing[1] / spacing[2]
    if plane == "coronal":
        return spacing[0] / spacing[2]
    return spacing[0] / spacing[1]


def run_pipeline(batch, missing_model, vivit, refiner, device):
    input_slices = batch["input_slices"].to(device)
    gt_positions = batch["gt_positions"].to(device)
    present_mask = batch["present_mask"].to(device)
    num_slices = batch["num_slices"].to(device)
    padding_mask = batch["input_padding_mask"].to(device)
    full_sequence = batch["full_sequence"].to(device)
    depth = full_sequence.shape[1]

    with torch.no_grad():
        filled = missing_model.reconstruct_full_sequence(
            input_slices, gt_positions, present_mask, num_slices, padding_mask)
        recon = vivit(filled)[0, 0]
        refined = refiner(recon[None, None])[0, 0].clamp(0, 1)

    original = full_sequence[0, :, 0]
    present = present_mask[0, :depth]
    missing = original.clone()
    missing[present == 0] = 0.0

    to_np = lambda t: t.detach().cpu().numpy().astype(np.float32)
    return (to_np(original), to_np(missing), to_np(recon), to_np(refined),
            present.detach().cpu().numpy())


def save_panel_png(arrays, slice_idx, case, ratio_pct, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(1, len(arrays), figsize=(4 * len(arrays), 4.2))
    for ax, arr, title in zip(axes, arrays, COLS):
        ax.imshow(arr[slice_idx], cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle(f"{case}   {ratio_pct}% missing   axial slice {slice_idx}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_grid(rows, ratios, case, slice_idx, out_png, out_pdf):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    nrow, ncol = len(ratios), 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.2 * nrow))
    if nrow == 1:
        axes = axes[None, :]
    for ri, ratio in enumerate(ratios):
        for ci in range(ncol):
            ax = axes[ri, ci]
            ax.imshow(rows[ratio][ci][slice_idx], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if ri == 0:
                ax.set_title(COLS[ci], fontsize=13)
            if ci == 0:
                ax.text(-0.12, 0.5, f"{int(ratio * 100)}% missing", rotation=90,
                        va="center", ha="center", transform=ax.transAxes, fontsize=12)
    fig.suptitle(f"{case}   axial slice {slice_idx}", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def save_plane_grid(rows, present_by_ratio, ratios, case, plane, idx, aspect,
                    out_png, out_pdf):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    nrow, ncol = len(ratios), 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.4 * nrow))
    if nrow == 1:
        axes = axes[None, :]
    for ri, ratio in enumerate(ratios):
        present = present_by_ratio[ratio]
        n_missing = int((present == 0).sum())
        depth = int(present.shape[0])
        for ci in range(ncol):
            ax = axes[ri, ci]
            img = plane_slice(rows[ratio][ci], plane, idx)
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect=aspect)
            ax.axis("off")
            if ci == 1:
                ax.text(0.03, 0.96, f"{n_missing}/{depth} slices",
                        transform=ax.transAxes, color="yellow", fontsize=9,
                        va="top", ha="left")
            if ri == 0:
                ax.set_title(COLS[ci], fontsize=13)
            if ci == 0:
                ax.text(-0.14, 0.5, f"{int(ratio * 100)}% missing", rotation=90,
                        va="center", ha="center", transform=ax.transAxes, fontsize=12)
    fig.suptitle(f"{case}   {plane} view   index {idx}", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Export missing-slice pipeline figures.")
    p.add_argument("--jpeg_root", required=True)
    p.add_argument("--nifti_root", default=None)
    p.add_argument("--json_log", default=None)
    p.add_argument("--missing_checkpoint", required=True)
    p.add_argument("--vivit_checkpoint", required=True)
    p.add_argument("--refinement_checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--num_samples", type=int, default=12)
    p.add_argument("--missing_ratios", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20])
    p.add_argument("--planes", nargs="+", default=["axial", "coronal", "sagittal"],
                   choices=["axial", "coronal", "sagittal"])
    p.add_argument("--patch_size", type=int, nargs=3, default=[8, 16, 16])
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dim_head", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--default_orig_shape", type=int, nargs=3, default=[240, 240, 155])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    json_data = None
    if args.json_log and os.path.exists(args.json_log):
        with open(args.json_log) as f:
            json_data = json.load(f)[0]

    missing_model, image_size = load_missing_model(args.missing_checkpoint, device)
    vivit = load_vivit(args.vivit_checkpoint, image_size, tuple(args.patch_size),
                       args.depth, args.heads, args.dim_head, device)
    refiner = load_refiner(args.refinement_checkpoint, device)
    print(f"Loaded Stage 1, Stage 2 and Stage 3 at {image_size}")

    nifti_dir = os.path.join(args.output_dir, "nifti")
    png_dir = os.path.join(args.output_dir, "png")
    grid_dir = os.path.join(args.output_dir, "grid")
    view_dirs = {pl: os.path.join(args.output_dir, "views", pl) for pl in args.planes}
    for d in [nifti_dir, png_dir, grid_dir, *view_dirs.values()]:
        os.makedirs(d, exist_ok=True)

    ratios = sorted(args.missing_ratios)
    datasets = {
        r: Task2Dataset(jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
                        json_log=args.json_log, split=args.split, target_size=image_size,
                        mode="missing", missing_ratio=r, seed=args.seed)
        for r in ratios
    }
    base = datasets[ratios[0]]
    n = min(args.num_samples, len(base))
    print(f"Exporting {n} case(s) from split '{args.split}' at ratios {ratios}")

    for s in range(n):
        case = base.case_dirs[s]
        affine = case_affine(case, json_data, args.nifti_root, image_size,
                             tuple(args.default_orig_shape))
        spacing = voxel_spacing(affine)
        rows, present_by_ratio = {}, {}
        original_saved = False

        for r in ratios:
            batch = collate_task2([datasets[r][s]])
            original, missing, recon, refined, present = run_pipeline(
                batch, missing_model, vivit, refiner, device)
            assert_same_geometry([original, missing, recon, refined], [affine] * 4)
            rows[r] = (original, missing, recon, refined)
            present_by_ratio[r] = present

            if not original_saved:
                idx_ax = int(np.argmax(original.reshape(original.shape[0], -1).sum(1)))
                idx_cor = int(np.argmax(original.sum(axis=(0, 2))))
                idx_sag = int(np.argmax(original.sum(axis=(0, 1))))
                save_volume(original, os.path.join(nifti_dir, f"{case}_original.nii.gz"), affine)
                original_saved = True

            tag = f"p{int(r * 100):02d}"
            save_volume(missing, os.path.join(nifti_dir, f"{case}_{tag}_missing.nii.gz"), affine)
            save_volume(recon, os.path.join(nifti_dir, f"{case}_{tag}_reconstructed.nii.gz"), affine)
            save_volume(refined, os.path.join(nifti_dir, f"{case}_{tag}_refined.nii.gz"), affine)

            miss_idx = np.where(present == 0)[0]
            ps = int(miss_idx[len(miss_idx) // 2]) if len(miss_idx) else idx_ax
            save_panel_png([original, missing, recon, refined], ps, case, int(r * 100),
                           os.path.join(png_dir, f"{case}_{tag}.png"))

        save_grid(rows, ratios, case, idx_ax,
                  os.path.join(grid_dir, f"{case}_grid.png"),
                  os.path.join(grid_dir, f"{case}_grid.pdf"))

        plane_index = {"axial": idx_ax, "coronal": idx_cor, "sagittal": idx_sag}
        for pl in args.planes:
            save_plane_grid(rows, present_by_ratio, ratios, case, pl,
                            plane_index[pl], plane_aspect(spacing, pl),
                            os.path.join(view_dirs[pl], f"{case}_{pl}.png"),
                            os.path.join(view_dirs[pl], f"{case}_{pl}.pdf"))

        print(f"  [{s + 1}/{n}] {case}: nifti + panels + grid + {len(args.planes)} plane views")

    print(f"\nDone. Figures under {args.output_dir}")


if __name__ == "__main__":
    main()
