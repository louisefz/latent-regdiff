#!/bin/bash
set -e

# Usage: bash run_infer_diffusion.sh [--dataset formality] [--gpu_id 0] [extra args...]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REGDIFF_ROOT="$(dirname "$SCRIPT_DIR")"
CODES_ROOT="$(dirname "$(dirname "$REGDIFF_ROOT")")"

export PYTHONPATH="$CODES_ROOT:$PYTHONPATH"

CONFIG="${REGDIFF_ROOT}/configs/diffusion_config.yaml"

python -m Main_Codes.regdiff.inference.infer_diffusion \
    --config "$CONFIG" \
    "$@"
