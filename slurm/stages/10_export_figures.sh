#!/bin/bash
#SBATCH --job-name=jpeg2vol_export_figures
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/visualization/export_figures.py" \
    --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" --json_log "$JSON_LOG" \
    --missing_checkpoint "$CKPT/missing/best_model.pth" \
    --vivit_checkpoint "$CKPT/reconstruction/best_model.pth" \
    --refinement_checkpoint "$CKPT/refinement/best_model.pth" \
    --output_dir "$RES/figures" \
    --split test --num_samples 12 \
    --missing_ratios 0.05 0.10 0.15 0.20 \
    --patch_size 8 16 16 --depth 6 --heads 8 --dim_head 32
