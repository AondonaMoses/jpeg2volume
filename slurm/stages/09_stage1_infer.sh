#!/bin/bash
#SBATCH --job-name=jpeg2vol_stage1_infer
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/preprocessing/reordering/inference.py" \
    --jpeg_root "$JPEG_ROOT" \
    --checkpoint "$CKPT/reordering/best_model.pth" \
    --output_dir "$RES/reordering" \
    --split test --batch_size 1

python3 "$CODE/preprocessing/missing_slices/inference.py" \
    --jpeg_root "$JPEG_ROOT" \
    --checkpoint "$CKPT/missing/best_model.pth" \
    --output_dir "$RES/missing" \
    --split test --missing_ratio $MISSING_RATIO --batch_size 1

python3 "$CODE/preprocessing/combined/inference.py" \
    --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" \
    --checkpoint "$CKPT/combined/best_model.pth" \
    --output_dir "$RES/combined" \
    --split test --missing_ratio $MISSING_RATIO --batch_size 1
