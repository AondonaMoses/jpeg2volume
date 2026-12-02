"""
Extract one MRI modality per case from a BraTS dataset into a flat per-case folder
that nifti_to_jpeg.py can read.

Matching is token based: the modality token is the last [_-] separated piece of the
filename before .nii, so "BraTS2021_00495_t2.nii.gz" gives "t2" and
"BraTS-GLI-00000-000-t2f.nii.gz" gives "t2f". This avoids substring false matches.

In BraTS 2021 the T2-FLAIR sequence is the *_flair* file. Use --modality_keys flair
to select it. The token chosen for each case is printed for verification.

Usage:
  python data_prep/extract_modality.py --brats_root /path/to/BraTS2021 --output_dir /path/to/data/t2
  python data_prep/extract_modality.py --brats_root /path/to/BraTS2021 --output_dir /path/to/data/flair --modality_keys flair
  python data_prep/extract_modality.py ... --dry_run
"""

import os
import re
import shutil
import argparse
from glob import glob


def modality_token(filepath):
    """Return the modality token: last [_-] delimited piece before .nii(.gz)."""
    name = os.path.basename(filepath)
    name = re.sub(r"\.nii(\.gz)?$", "", name)
    parts = re.split(r"[_\-]", name)
    return parts[-1].lower() if parts else ""


def find_modality_file(case_path, modality_keys):
    """Return the first NIfTI in case_path whose modality token matches a key, in order."""
    all_niftis = sorted(
        glob(os.path.join(case_path, "*.nii.gz")) +
        glob(os.path.join(case_path, "*.nii"))
    )
    token_map = {modality_token(p): p for p in all_niftis}
    for key in modality_keys:
        if key.lower() in token_map:
            return token_map[key.lower()], key.lower()
    return None, None


def extract_t2(brats_root, output_dir, modality_keys=("t2f", "t2"), dry_run=False):
    os.makedirs(output_dir, exist_ok=True)

    case_dirs = sorted([
        d for d in os.listdir(brats_root)
        if os.path.isdir(os.path.join(brats_root, d))
    ])
    if not case_dirs:
        print(f"No subdirectories found in {brats_root}")
        return

    print(f"Found {len(case_dirs)} case directories")
    if dry_run:
        print("Dry run: no files will be copied\n")

    copied = 0
    missing = []
    token_counts = {}

    for case in case_dirs:
        case_path = os.path.join(brats_root, case)
        found, token = find_modality_file(case_path, modality_keys)

        if found is None:
            missing.append(case)
            print(f"  NOT FOUND: {case}")
            continue

        token_counts[token] = token_counts.get(token, 0) + 1
        # Flat output named by case, so it matches nifti_root/{case}.nii.gz that the
        # dataset loaders expect, with the case name equal to the JPEG folder name.
        ext = ".nii.gz" if found.endswith(".nii.gz") else ".nii"
        dest = os.path.join(output_dir, f"{case}{ext}")

        if not dry_run:
            shutil.copy2(found, dest)

        print(f"  {'[DRY RUN] ' if dry_run else ''}{case}: token '{token}' -> {os.path.basename(dest)}")
        copied += 1

    print("\nSummary:")
    print(f"  Total cases     : {len(case_dirs)}")
    print(f"  Copied          : {copied}")
    print(f"  Not found       : {len(missing)}")
    print(f"  Tokens selected : {token_counts}")
    if missing:
        print(f"  Missing (first 10): {missing[:10]}{'...' if len(missing) > 10 else ''}")
    if len(token_counts) > 1:
        print("  WARNING: more than one modality token was selected across cases. "
              "Check that your dataset naming is consistent.")
    if not dry_run:
        print(f"\nOutput: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract one modality (T2 or FLAIR) from a BraTS dataset directory."
    )
    parser.add_argument("--brats_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--modality_keys", type=str, nargs="+", default=["t2f", "t2"],
                        help="Modality tokens to try, in priority order. "
                             "Use 'flair' for BraTS 2021 T2-FLAIR.")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    extract_t2(
        brats_root=args.brats_root,
        output_dir=args.output_dir,
        modality_keys=args.modality_keys,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
