#!/bin/bash
#SBATCH --job-name=jpeg2vol_combined
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/preprocessing/combined/train.py" \
    --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" --json_log "$JSON_LOG" \
    --output_dir "$CKPT/combined" \
    --batch_size 2 --num_epochs $COMBINED_EPOCHS --lr 5e-5 \
    --image_size $D $H $W --patch_size 32 32 \
    --embed_dim 256 --slice_encoder_depth 2 \
    --reorder_depth 4 --decoder_depth 4 --heads 8 \
    --missing_ratio $MISSING_RATIO --dropout 0.1 \
    --pretrained_a "$CKPT/reordering/best_model.pth" \
    --pretrained_b "$CKPT/missing/best_model.pth" \
    $(resume_arg "$CKPT/combined")
