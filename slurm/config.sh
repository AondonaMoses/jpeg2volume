CODE="${CODE:-$SLURM_SUBMIT_DIR}"
DATA="${DATA:-/path/to/jpeg2volume_data}"
VENV="${VENV:-/path/to/venv}"

JPEG_ROOT="$DATA/JPEG"
NIFTI_ROOT="$DATA/t2"
JSON_LOG="$JPEG_ROOT/nifti_to_jpeg_log.json"

load_environment () {
  module load python
  module load cuda
  source "$VENV/bin/activate"
}
