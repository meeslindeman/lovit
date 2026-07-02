#!/bin/bash
# Train a ViT variant. Usage: ./run.sh [MODEL] [SIZE]
#   MODEL: euclidean | hyperbolic | hypercore | hexformer (default: hyperbolic)
#   SIZE:  tiny | small | base                            (default: base)

set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/experiments/main"

# Activate the conda environment from environment.yml, if available.
if command -v conda &>/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate hvit
fi

# -------------------------
# Choose model and size
# -------------------------
MODEL="${1:-hyperbolic}"   # euclidean | hyperbolic | hypercore | hexformer
SIZE="${2:-base}"         # tiny | small | base

# -------------------------
# Global knobs
# -------------------------
EPOCHS=100
BATCH_SIZE=128
DATASET=tiny_imagenet      # cifar10 | cifar100 | tiny_imagenet
AUGMENTATION=simple        # simple | advanced

# patch_size=8 on 64x64 gives 64 tokens (same as cifar32/patch4); patch_size=4 gives 256 tokens
if [[ "$DATASET" == "tiny_imagenet" ]]; then PATCH_SIZE=8; else PATCH_SIZE=4; fi
CURVATURE=1.0

# -------------------------
# Size configs
# -------------------------
declare -A CONFIGS

CONFIGS[tiny]="--num_hidden_layers 12 --hidden_size 192 --num_attention_heads 3 --mlp_dim 768"
CONFIGS[small]="--num_hidden_layers 12 --hidden_size 384 --num_attention_heads 6 --mlp_dim 1536"
CONFIGS[base]="--num_hidden_layers 12 --hidden_size 768 --num_attention_heads 12 --mlp_dim 3072"

# hypercore uses hidden_channel = hidden_size // num_heads, which must include the Lorentz
# time coordinate. Paper uses hidden_channel=65 (64 spatial + 1 time), so hidden_size=780.
# mlp_dim = 4 * 64 * num_heads (Lorentz dims), so base: 4*64*12=3072. build_model passes
# mlp_hidden_size = mlp_dim + 1 (ambient) directly to LViT without per-head division.
declare -A HYPERCORE_CONFIGS
HYPERCORE_CONFIGS[tiny]="--num_hidden_layers 12 --hidden_size 195 --num_attention_heads 3 --mlp_dim 768"
HYPERCORE_CONFIGS[small]="--num_hidden_layers 12 --hidden_size 390 --num_attention_heads 6 --mlp_dim 1536"
HYPERCORE_CONFIGS[base]="--num_hidden_layers 12 --hidden_size 780 --num_attention_heads 12 --mlp_dim 3072"

# -------------------------
# Run
# -------------------------
if [[ -z "${CONFIGS[$SIZE]+x}" ]]; then
  echo "Unknown SIZE='${SIZE}'. Valid: tiny | small | base"
  exit 1
fi

if [[ "${MODEL}" == "hypercore" ]]; then
  MODEL_CONFIG="${HYPERCORE_CONFIGS[$SIZE]}"
else
  MODEL_CONFIG="${CONFIGS[$SIZE]}"
fi

echo "MODEL=${MODEL} SIZE=${SIZE} EPOCHS=${EPOCHS} DATASET=${DATASET}"
python -u "${REPO_ROOT}/experiments/main/train.py" \
  --model "${MODEL}" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --dataset "${DATASET}" \
  --patch_size "${PATCH_SIZE}" \
  --curvature "${CURVATURE}" \
  --checkpoint_dir "${REPO_ROOT}/checkpoints/${AUGMENTATION}/${DATASET}/${MODEL}_${SIZE}" \
  --augmentation "${AUGMENTATION}" \
  ${MODEL_CONFIG}
