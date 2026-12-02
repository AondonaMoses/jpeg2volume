#!/bin/bash
#SBATCH --job-name=jpeg2vol_dataprep
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -e
source "$SLURM_SUBMIT_DIR/slurm/config.sh"
load_environment

BRATS_ROOT="${BRATS_ROOT:-$DATA/BraTS2021}"
MODALITY_KEYS="${MODALITY_KEYS:-t2f t2}"
mkdir -p "$NIFTI_ROOT" "$JPEG_ROOT"

python3 "$CODE/data_prep/extract_modality.py" \
    --brats_root "$BRATS_ROOT" \
    --output_dir "$NIFTI_ROOT" \
    --modality_keys $MODALITY_KEYS

python3 "$CODE/data_prep/nifti_to_jpeg.py" \
    --nifti_root "$NIFTI_ROOT" \
    --jpeg_root "$JPEG_ROOT" \
    --json_log "$JSON_LOG" \
    --quality 90 \
    --self_check
