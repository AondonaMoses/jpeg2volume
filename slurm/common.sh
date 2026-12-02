set -e

: "${EXP_NAME:?EXP_NAME is not set. Submit with: sbatch --export=ALL,EXP_NAME=32x128x128 <script>}"

source "$SLURM_SUBMIT_DIR/slurm/config.sh"
source "$CODE/slurm/experiments/$EXP_NAME.sh"
load_environment

EXP="$DATA/experiments/exp_$EXP_NAME"
CKPT="$EXP/checkpoints"
RES="$EXP/results"
PRED="$RES/predictions"
mkdir -p "$CKPT" "$RES" "$PRED"

resume_arg () {
  local d="$1"
  local c
  c=$(ls -1 "$d"/checkpoint_epoch_*.pth 2>/dev/null | sort -t_ -k3 -n | tail -1)
  if [ -z "$c" ] && [ -f "$d/best_model.pth" ]; then c="$d/best_model.pth"; fi
  if [ -n "$c" ]; then echo "--resume $c"; fi
}
