#!/bin/bash
set -e

NAME=$1
if [ -z "$NAME" ]; then
  echo "Usage: bash slurm/submit_experiment.sh <experiment> [extra sbatch options]"
  echo "Experiments: $(ls slurm/experiments | sed 's/\.sh$//' | tr '\n' ' ')"
  exit 1
fi
shift
if [ ! -f "slurm/experiments/$NAME.sh" ]; then
  echo "No experiment config: slurm/experiments/$NAME.sh (run from the repository root)"
  exit 1
fi

mkdir -p logs
ST=slurm/stages
OPTS=(--parsable --export=ALL,EXP_NAME=$NAME "$@")

A1=$(sbatch "${OPTS[@]}" "$ST/01_reorder.sh")
A2=$(sbatch "${OPTS[@]}" --dependency=afterok:$A1 "$ST/02_missing.sh")
A3=$(sbatch "${OPTS[@]}" --dependency=afterok:$A2 "$ST/03_combined.sh")

B1=$(sbatch "${OPTS[@]}" "$ST/04_recon.sh")
B2=$(sbatch "${OPTS[@]}" --dependency=afterok:$B1 "$ST/05_recon_infer.sh")
B3=$(sbatch "${OPTS[@]}" --dependency=afterok:$B2 "$ST/06_refine.sh")
B4=$(sbatch "${OPTS[@]}" --dependency=afterok:$B3 "$ST/07_refine_infer.sh")

E=$(sbatch "${OPTS[@]}" --dependency=afterok:$A3:$B1 "$ST/08_e2e.sh")
C=$(sbatch "${OPTS[@]}" --dependency=afterok:$A3 "$ST/09_stage1_infer.sh")

echo "Submitted experiment $NAME"
echo "  01_reorder       $A1"
echo "  02_missing       $A2  (after $A1)"
echo "  03_combined      $A3  (after $A2)"
echo "  04_recon         $B1"
echo "  05_recon_infer   $B2  (after $B1)"
echo "  06_refine        $B3  (after $B2)"
echo "  07_refine_infer  $B4  (after $B3)"
echo "  08_e2e           $E  (after $A3 and $B1)"
echo "  09_stage1_infer  $C  (after $A3)"
