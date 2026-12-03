#!/bin/bash
# =============================================================================
# Slurm job: Stage 5 inference — async HTTP calls to an external vLLM server.
#
# This stage needs NO GPU on the pipeline node; all model compute runs on
# the vLLM server (started separately via vllm/slurm_serve_array.sh or
# vllm/serve.sh).  A single CPU node with ~32 GB RAM is sufficient.
#
# Usage:
#   sbatch scripts/slurm_stage5.sh                          # default config
#   sbatch scripts/slurm_stage5.sh config/hero.yaml
#
# Prerequisites:
#   1. Stage 4 complete: {base_path}/stage4/part-*.jsonl exists
#   2. vLLM server is already running and reachable at stage5_inference.api_base
#      Check with:  curl http://<node>:<port>/v1/models
#   3. Export TEACHER_API_BASE (config/hero.yaml reads it) or set api_base
#
# Resume:
#   Re-submit this job at any time — already-written responses are skipped
#   automatically via DuckDB checkpointing.
#
# Time estimates (7M prompts, 8192 max_tokens):
#   4 replicas, concurrency=256  → ~10 days
#  16 replicas, concurrency=1024 → ~2.5 days
#  64 replicas, concurrency=4096 → ~15 hours
#  Adjust concurrency in config/hero.yaml before submitting.
# =============================================================================

#SBATCH --job-name=sft-stage5
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --account=YOUR_PROJECT
#SBATCH --partition=dev-g          # CPU-only partition — no GPU allocation needed
#SBATCH --output=logs/slurm-%j-stage5.out
#SBATCH --error=logs/slurm-%j-stage5.err

set -euo pipefail

# ── Guard: must be submitted via sbatch ──────────────────────────────────────
if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "ERROR: This script must be submitted via sbatch, not run directly."
    echo "       Usage: sbatch scripts/slurm_stage5.sh [config/path.yaml]"
    exit 1
fi

# ── Config ────────────────────────────────────────────────────────────────────
PIPELINE_CONFIG="${1:-config/hero.yaml}"

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRATCH="${SCRATCH:?set SCRATCH to your project scratch directory}"
SIF="${SCRATCH}/${USER}/sincons/python_latest.sif"
OVERLAY="${SCRATCH}/${USER}/sincons/python_latest_overlay.img"

# ── Logging helper ────────────────────────────────────────────────────────────
log() { echo "[$(date '+%H:%M:%S')] $*"; }

mkdir -p "${PROJECT_DIR}/logs"

log "Job ID    : $SLURM_JOB_ID"
log "Node      : $(hostname)"
log "Config    : $PIPELINE_CONFIG"
log "Project   : $PROJECT_DIR"

# ── Singularity wrapper (no --rocm — no GPUs requested) ──────────────────────
SING="singularity exec \
    --bind ${SCRATCH} \
    --bind ${HOME} \
    --overlay ${OVERLAY}:ro ${SIF} \
    bash ${PROJECT_DIR}/scripts/run_in_env.sh"

# ── Sanity check: vLLM server reachable? ─────────────────────────────────────
# Extract api_base from the config YAML and hit /v1/models.
API_BASE=$(grep '^  api_base:' "${PROJECT_DIR}/${PIPELINE_CONFIG}" \
    | head -1 | awk '{print $2}' | tr -d '"')
API_BASE=$(eval echo "$API_BASE")   # expand ${VAR} references
MODELS_URL="${API_BASE}/models"

log "Checking vLLM server at $MODELS_URL ..."
if curl --silent --fail --max-time 15 "$MODELS_URL" > /dev/null 2>&1; then
    log "vLLM server is reachable."
else
    log "WARNING: vLLM server health check failed ($MODELS_URL)."
    log "         Ensure the vLLM job is running before submitting stage 5."
    log "         Continuing anyway — inference tasks will fail immediately if unreachable."
fi

# ── Raise file descriptor limit ──────────────────────────────────────────────
# concurrency=4096 opens ~4096 simultaneous TCP connections.
# Default ulimit -n (1024) causes "Too many open files".
ulimit -n 65536

# ── Run Stage 5 ───────────────────────────────────────────────────────────────
log "Starting Stage 5 inference ..."
cd "$PROJECT_DIR"

$SING sft-pipeline run-stage stage5_inference --config "$PIPELINE_CONFIG"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    log "Stage 5 completed successfully."
else
    log "ERROR: Stage 5 exited with code $EXIT_CODE."
fi

log "Job finished."
exit $EXIT_CODE
