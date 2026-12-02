#!/bin/bash
#SBATCH --job-name=jpeg2vol_recon
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/reconstruction/train.py" \
    --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" --json_log "$JSON_LOG" \
    --output_dir "$CKPT/reconstruction" \
    --batch_size $RECON_BS --num_epochs $RECON_EPOCHS --lr 1e-4 \
    --image_size $D $H $W --patch_size 8 16 16 \
    --depth 6 --heads 8 --dim_head 32 --dropout 0.1 \
    --mse_weight 1.0 --l1_weight 0.5 --ssim_weight 0.5 \
    $(resume_arg "$CKPT/reconstruction")
