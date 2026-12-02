#!/bin/bash
#SBATCH --job-name=jpeg2vol_recon_infer
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

for SPLIT in test val train; do
  python3 "$CODE/reconstruction/inference.py" \
      --jpeg_root "$JPEG_ROOT" --nifti_root "$NIFTI_ROOT" --json_log "$JSON_LOG" \
      --checkpoint "$CKPT/reconstruction/best_model.pth" \
      --output_dir "$PRED" --split $SPLIT --batch_size 1 \
      --image_size $D $H $W --patch_size 8 16 16 \
      --depth 6 --heads 8 --dim_head 32
done
