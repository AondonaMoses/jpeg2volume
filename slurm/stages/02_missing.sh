#!/bin/bash
#SBATCH --job-name=jpeg2vol_missing
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/preprocessing/missing_slices/train.py" \
    --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" --json_log "$JSON_LOG" \
    --output_dir "$CKPT/missing" \
    --batch_size 2 --num_epochs $MISSING_EPOCHS --lr 1e-4 \
    --image_size $D $H $W --patch_size 32 32 \
    --embed_dim 256 --slice_encoder_depth 2 \
    --encoder_depth 4 --decoder_depth 4 --heads 8 \
    --missing_ratio $MISSING_RATIO --dropout 0.1 \
    $(resume_arg "$CKPT/missing")
