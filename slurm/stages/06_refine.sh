#!/bin/bash
#SBATCH --job-name=jpeg2vol_refine
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SLURM_SUBMIT_DIR/slurm/common.sh"

python3 "$CODE/refinement/train.py" \
    --predictions_dir "$PRED" --nifti_root "$NIFTI_ROOT" \
    --output_dir "$CKPT/refinement" \
    --batch_size $REFINE_BS --num_epochs $REFINE_EPOCHS \
    --lr_g 1e-4 --lr_d 1e-4 \
    --image_size $D $H $W \
    --channels 64 --num_rrdb 4 --growth_rate 32 \
    --l1_weight 1.0 --perc_weight 0.1 --adv_weight 0.005 --warmup_epochs 20 \
    $(resume_arg "$CKPT/refinement")
