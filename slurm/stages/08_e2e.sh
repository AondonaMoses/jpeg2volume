#!/bin/bash
#SBATCH --job-name=jpeg2vol_e2e
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/end_to_end_pipeline.py" \
    --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" --json_log "$JSON_LOG" \
    --task2_checkpoint "$CKPT/combined/best_model.pth" \
    --task1_checkpoint "$CKPT/reconstruction/best_model.pth" \
    --output_dir "$RES/end_to_end" \
    --split test --missing_ratio $MISSING_RATIO --batch_size 1 \
    --t1_image_size $D $H $W --t1_patch_size 8 16 16 \
    --t1_depth 6 --t1_heads 8 --t1_dim_head 32
