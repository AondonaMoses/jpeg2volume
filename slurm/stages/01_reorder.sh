#!/bin/bash
#SBATCH --job-name=jpeg2vol_reorder
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/preprocessing/reordering/train.py" \
    --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" --json_log "$JSON_LOG" \
    --output_dir "$CKPT/reordering" \
    --batch_size 2 --num_epochs $REORDER_EPOCHS --lr 1e-4 \
    --image_size $D $H $W --patch_size 32 32 \
    --embed_dim 256 --slice_encoder_depth 2 \
    --reorder_depth 4 --reorder_heads 8 --dropout 0.1 --use_ranking_loss \
    $(resume_arg "$CKPT/reordering")
