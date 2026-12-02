#!/bin/bash
#SBATCH --job-name=jpeg2vol_refine_infer
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/refinement/inference.py" \
    --predictions_dir "$PRED" --nifti_root "$NIFTI_ROOT" \
    --checkpoint "$CKPT/refinement/best_model.pth" \
    --output_dir "$RES/refined" \
    --image_size $D $H $W --batch_size 1
