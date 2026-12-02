"""
Convert each NIfTI volume into a per-case folder of axial JPEG slices, with
background-only slices removed.

Output format expected by the dataset loaders:
  1. Files named slice_000.jpg, slice_001.jpg, ... (zero padded).
  2. Loaders apply np.rot90(img, k=-1) on read, so slices are saved with
     np.rot90(slice, k=1) so the orientation round-trips.
  3. Slices are taken along axis 0 (the depth axis), in order.
  4. Each volume is min-max normalised and written as uint8, so jpeg / 255 matches
     the normalised NIfTI up to JPEG compression loss.
  5. Slices whose maximum is below --bg_threshold are dropped.

The original affine and shape of each case are recorded in the JSON log and used
later to write figure volumes with correct physical geometry. Run with --self_check
on a few cases first to confirm the orientation round-trip.

Usage:
  python data_prep/nifti_to_jpeg.py \
      --nifti_root /path/to/data/t2 \
      --jpeg_root  /path/to/data/JPEG \
      --json_log   /path/to/data/JPEG/nifti_to_jpeg_log.json \
      --quality 90 --self_check
"""

import os
import json
import argparse
from glob import glob

import numpy as np
import nibabel as nib
from PIL import Image


def normalize_volume(vol):
    vmin, vmax = float(vol.min()), float(vol.max())
    if vmax > vmin:
        return (vol - vmin) / (vmax - vmin)
    return np.zeros_like(vol, dtype=np.float32)


def find_nifti_files(nifti_root):
    """Return (case_name, path), searching the root and one level of subfolders."""
    root_norm = os.path.normpath(nifti_root)
    direct = sorted(glob(os.path.join(nifti_root, "*.nii.gz")) +
                    glob(os.path.join(nifti_root, "*.nii")))
    nested = sorted(glob(os.path.join(nifti_root, "*", "*.nii.gz")) +
                    glob(os.path.join(nifti_root, "*", "*.nii")))
    cases, seen = [], set()
    for p in direct + nested:
        parent = os.path.basename(os.path.dirname(p))
        base = os.path.basename(p)
        stem = base[:-7] if base.endswith(".nii.gz") else base[:-4]
        case = parent if os.path.normpath(os.path.dirname(p)) != root_norm else stem
        if case in seen:
            continue
        seen.add(case)
        cases.append((case, p))
    return cases


def convert_case(case_name, nifti_path, jpeg_root, slice_axis, rotate_k,
                 bg_threshold, quality):
    img = nib.load(nifti_path)
    affine = img.affine
    raw = img.get_fdata().astype(np.float32)
    orig_shape = list(raw.shape)

    vol = normalize_volume(raw)
    vol = np.moveaxis(vol, slice_axis, 0)

    out_dir = os.path.join(jpeg_root, case_name)
    os.makedirs(out_dir, exist_ok=True)

    kept, dropped, kept_idx = 0, 0, []
    for i in range(vol.shape[0]):
        sl = vol[i]
        if float(sl.max()) < bg_threshold:
            dropped += 1
            continue
        sl_to_save = np.rot90(sl, k=rotate_k)  # inverse of loader's rot90(k=-1)
        sl_uint8 = np.clip(sl_to_save * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(sl_uint8, mode="L").save(
            os.path.join(out_dir, f"slice_{kept:03d}.jpg"), quality=quality)
        kept_idx.append(i)
        kept += 1

    return {
        "case": case_name,
        "orig_shape": orig_shape,
        "orig_affine": np.asarray(affine, dtype=float).tolist(),
        "slice_axis": slice_axis,
        "rotate_k": rotate_k,
        "slices_kept": kept,
        "slices_dropped": dropped,
        "kept_source_indices": kept_idx,
        "jpeg_quality": quality,
    }


def self_check(case_name, jpeg_root, nifti_path, slice_axis, rotate_k, bg_threshold):
    raw = nib.load(nifti_path).get_fdata().astype(np.float32)
    vol = normalize_volume(raw)
    vol = np.moveaxis(vol, slice_axis, 0)
    source = [vol[i] for i in range(vol.shape[0]) if float(vol[i].max()) >= bg_threshold]

    files = sorted(glob(os.path.join(jpeg_root, case_name, "slice_*.jpg")))
    if len(files) != len(source):
        return False, f"count mismatch: {len(files)} jpgs vs {len(source)} kept slices"

    max_err, checked = 0.0, min(5, len(files))
    for k in range(checked):
        loaded = np.array(Image.open(files[k])).astype(np.float32)
        loaded = np.rot90(loaded, k=-1) / 255.0  # exactly what the loader does
        if loaded.shape != source[k].shape:
            return False, f"shape mismatch at slice {k}: {loaded.shape} vs {source[k].shape}"
        max_err = max(max_err, float(np.abs(loaded - source[k]).max()))
    return (max_err < 0.10), f"checked {checked} slices, max abs error {max_err:.4f} (tol 0.10)"


def main():
    parser = argparse.ArgumentParser(description="Convert NIfTI volumes to JPEG slice archives.")
    parser.add_argument("--nifti_root", type=str, required=True)
    parser.add_argument("--jpeg_root", type=str, required=True)
    parser.add_argument("--json_log", type=str, default=None)
    parser.add_argument("--slice_axis", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--rotate_k", type=int, default=1)
    parser.add_argument("--bg_threshold", type=float, default=1e-6)
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--self_check", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.jpeg_root, exist_ok=True)
    cases = find_nifti_files(args.nifti_root)
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases:
        print(f"No NIfTI files found in {args.nifti_root}")
        return

    print(f"Found {len(cases)} NIfTI volumes. Writing JPEG archives to {args.jpeg_root}")
    log, failures = [], []
    for idx, (case_name, nifti_path) in enumerate(cases):
        info = convert_case(case_name, nifti_path, args.jpeg_root,
                            args.slice_axis, args.rotate_k, args.bg_threshold, args.quality)
        if args.self_check:
            ok, msg = self_check(case_name, args.jpeg_root, nifti_path,
                                args.slice_axis, args.rotate_k, args.bg_threshold)
            info["self_check_ok"], info["self_check_msg"] = ok, msg
            if not ok:
                failures.append((case_name, msg))
        log.append(info)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(cases):
            tail = (f", self_check {'OK' if info.get('self_check_ok') else 'FAIL'}"
                    if args.self_check else "")
            print(f"  [{idx + 1}/{len(cases)}] {case_name}: "
                  f"kept {info['slices_kept']}, dropped {info['slices_dropped']}{tail}")

    if args.json_log:
        os.makedirs(os.path.dirname(args.json_log) or ".", exist_ok=True)
        # Loaders read json.load(f)[0] as a dict, so element 0 is the per-case map.
        payload = [{c["case"]: c for c in log}, {"cases": [c["case"] for c in log]}]
        with open(args.json_log, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Log written to {args.json_log}")

    if args.self_check:
        if failures:
            print(f"\nSELF-CHECK: {len(failures)} case(s) FAILED the orientation round-trip:")
            for c, m in failures[:10]:
                print(f"  {c}: {m}")
            print("If these fail, try a different --slice_axis or --rotate_k on a small --limit and re-check.")
        else:
            print("\nSELF-CHECK: all converted cases passed the orientation round-trip.")


if __name__ == "__main__":
    main()
