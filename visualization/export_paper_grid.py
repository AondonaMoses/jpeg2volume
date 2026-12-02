"""
Compact publication grids for the missing-slice pipeline.

For each case and plane one figure is written: one row per missing ratio (default
5% and 20%) by four columns (Original, Missing, Reconstructed, Refined), labelled
only by row. Per-plane rotate and flip flags adjust the display orientation of the
coronal and sagittal views without changing the data.

Outputs under --output_dir/paper_grid/:
  {case}_axial.png, .pdf
  {case}_coronal.png, .pdf
  {case}_sagittal.png, .pdf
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
from visualization.nifti_io import resized_affine, anisotropic_affine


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
    model = ViViT(image_size=image_size, patch_size=patch_size, num_frames=image_size[0],
                  depth=depth, heads=heads, dim_head=dim_head).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_refiner(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    gen = RefinementGenerator(in_channels=1, channels=a.get("channels", 64),
                              num_rrdb=a.get("num_rrdb", 4),
                              growth_rate=a.get("growth_rate", 32)).to(device)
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


def base_spacing(spacing, plane):
    if plane == "axial":
        return spacing[1], spacing[2]
    if plane == "coronal":
        return spacing[0], spacing[2]
    return spacing[0], spacing[1]


def oriented(vol, plane, idx, spacing, rot_k, flip_ud, flip_lr):
    img = plane_slice(vol, plane, idx)
    rs, cs = base_spacing(spacing, plane)
    img = np.rot90(img, k=rot_k)
    if rot_k % 2 == 1:
        rs, cs = cs, rs
    if flip_ud:
        img = np.flipud(img)
    if flip_lr:
        img = np.fliplr(img)
    return img, rs / cs


def run_pipeline(batch, missing_model, vivit, refiner, device):
    inp = batch["input_slices"].to(device)
    gtp = batch["gt_positions"].to(device)
    pm = batch["present_mask"].to(device)
    ns = batch["num_slices"].to(device)
    pad = batch["input_padding_mask"].to(device)
    full = batch["full_sequence"].to(device)
    depth = full.shape[1]
    with torch.no_grad():
        filled = missing_model.reconstruct_full_sequence(inp, gtp, pm, ns, pad)
        recon = vivit(filled)[0, 0]
        refined = refiner(recon[None, None])[0, 0].clamp(0, 1)
    original = full[0, :, 0]
    present = pm[0, :depth]
    missing = original.clone()
    missing[present == 0] = 0.0
    tn = lambda t: t.detach().cpu().numpy().astype(np.float32)
    return tn(original), tn(missing), tn(recon), tn(refined)


def save_tight_grid(rows, ratios, plane, idx, spacing, rot_k, flip_ud, flip_lr,
                    wspace, hspace, pad_inches, col_titles, out_png, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = ["Original", "Missing", "Reconstructed", "Refined"]
    nrow, ncol = len(ratios), 4
    img0, aspect = oriented(rows[ratios[0]][0], plane, idx, spacing, rot_k, flip_ud, flip_lr)
    cell = 2.6
    fig, axes = plt.subplots(nrow, ncol, figsize=(cell * ncol, cell * nrow * aspect / 1.0),
                             gridspec_kw={"wspace": wspace, "hspace": hspace})
    if nrow == 1:
        axes = axes[None, :]
    for ri, ratio in enumerate(ratios):
        for ci in range(ncol):
            ax = axes[ri, ci]
            img, asp = oriented(rows[ratio][ci], plane, idx, spacing, rot_k, flip_ud, flip_lr)
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect=asp)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if ci == 0:
                ax.annotate(f"{int(ratio * 100)}% missing", xy=(-0.03, 0.5),
                            xycoords="axes fraction", rotation=90,
                            ha="right", va="center", fontsize=11)
            if col_titles and ri == 0:
                ax.set_title(cols[ci], fontsize=11)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description="Tight 2-row paper grids per plane.")
    p.add_argument("--jpeg_root", required=True)
    p.add_argument("--nifti_root", default=None)
    p.add_argument("--json_log", default=None)
    p.add_argument("--missing_checkpoint", required=True)
    p.add_argument("--vivit_checkpoint", required=True)
    p.add_argument("--refinement_checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--cases", nargs="+", default=None, help="Specific case names.")
    p.add_argument("--num_samples", type=int, default=6, help="Used when --cases is not given.")
    p.add_argument("--missing_ratios", type=float, nargs="+", default=[0.05, 0.20])
    p.add_argument("--planes", nargs="+", default=["axial", "coronal", "sagittal"],
                   choices=["axial", "coronal", "sagittal"])
    p.add_argument("--col_titles", action="store_true", help="Show column titles (off by default).")
    p.add_argument("--wspace", type=float, default=0.03)
    p.add_argument("--hspace", type=float, default=0.03)
    p.add_argument("--pad_inches", type=float, default=0.02)
    p.add_argument("--rot_axial", type=int, default=0)
    p.add_argument("--rot_coronal", type=int, default=1)
    p.add_argument("--rot_sagittal", type=int, default=1)
    p.add_argument("--flipud_axial", action="store_true")
    p.add_argument("--fliplr_axial", action="store_true")
    p.add_argument("--flipud_coronal", action="store_true")
    p.add_argument("--fliplr_coronal", action="store_true")
    p.add_argument("--flipud_sagittal", action="store_true")
    p.add_argument("--fliplr_sagittal", action="store_true")
    p.add_argument("--patch_size", type=int, nargs=3, default=[8, 16, 16])
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dim_head", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--default_orig_shape", type=int, nargs=3, default=[240, 240, 155])
    args = p.parse_args()

    rot = {"axial": args.rot_axial, "coronal": args.rot_coronal, "sagittal": args.rot_sagittal}
    # Axial slices are stored bottom-up, so flip vertically for correct display.
    flipud = {"axial": True, "coronal": args.flipud_coronal, "sagittal": args.flipud_sagittal}
    fliplr = {"axial": args.fliplr_axial, "coronal": args.fliplr_coronal, "sagittal": args.fliplr_sagittal}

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

    out_dir = os.path.join(args.output_dir, "paper_grid")
    os.makedirs(out_dir, exist_ok=True)

    ratios = sorted(args.missing_ratios)
    datasets = {r: Task2Dataset(jpeg_root=args.jpeg_root, nifti_root=args.nifti_root,
                                json_log=args.json_log, split=args.split,
                                target_size=image_size, mode="missing",
                                missing_ratio=r, seed=args.seed) for r in ratios}
    base = datasets[ratios[0]]

    if args.cases:
        wanted = set(args.cases)
        indices = [i for i, c in enumerate(base.case_dirs) if c in wanted]
    else:
        indices = list(range(min(args.num_samples, len(base))))
    if not indices:
        print("No matching cases.")
        return

    for s in indices:
        case = base.case_dirs[s]
        affine = case_affine(case, json_data, args.nifti_root, image_size,
                             tuple(args.default_orig_shape))
        spacing = voxel_spacing(affine)
        rows = {}
        for r in ratios:
            rows[r] = run_pipeline(collate_task2([datasets[r][s]]),
                                   missing_model, vivit, refiner, device)
        original = rows[ratios[0]][0]
        index = {
            "axial": int(np.argmax(original.reshape(original.shape[0], -1).sum(1))),
            "coronal": int(np.argmax(original.sum(axis=(0, 2)))),
            "sagittal": int(np.argmax(original.sum(axis=(0, 1)))),
        }
        for pl in args.planes:
            save_tight_grid(rows, ratios, pl, index[pl], spacing,
                            rot[pl], flipud[pl], fliplr[pl],
                            args.wspace, args.hspace, args.pad_inches, args.col_titles,
                            os.path.join(out_dir, f"{case}_{pl}.png"),
                            os.path.join(out_dir, f"{case}_{pl}.pdf"))
        print(f"  {case}: wrote {len(args.planes)} plane grids")

    print(f"\nDone. Paper grids under {out_dir}")


if __name__ == "__main__":
    main()
