#!/bin/bash
#SBATCH --job-name=jpeg2vol_paper_grid
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

CASES="${CASES:?Set CASES to one or more test case names, e.g. CASES=BraTS2021_00000}"

python3 "$CODE/visualization/export_paper_grid.py" \
    --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" --json_log "$JSON_LOG" \
    --missing_checkpoint "$CKPT/missing/best_model.pth" \
    --vivit_checkpoint "$CKPT/reconstruction/best_model.pth" \
    --refinement_checkpoint "$CKPT/refinement/best_model.pth" \
    --output_dir "$RES/figures" \
    --split test --cases $CASES \
    --missing_ratios 0.05 0.20 \
    --planes axial coronal sagittal \
    --rot_axial 0 --rot_coronal 1 --rot_sagittal 1 \
    --patch_size 8 16 16 --depth 6 --heads 8 --dim_head 32
