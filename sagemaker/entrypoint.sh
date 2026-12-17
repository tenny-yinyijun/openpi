#!/bin/bash
set -euo pipefail

# Activate the uv-managed venv so `python`/jax/etc. are the openpi env, not system python.
source /opt/ml/code/.venv/bin/activate
cd /opt/ml/code

# CRITICAL: the SageMaker training toolkit runs under the base image's system Python 3.12
# and injects the 3.12 stdlib into PYTHONPATH (…/lib/python3.12…). Our venv is Python 3.11,
# so that leak makes the 3.11 interpreter import 3.12's re/dataclasses -> "SRE module
# mismatch". openpi is installed editable in the venv, so reset PYTHONPATH to code dirs only.
export PYTHONPATH=/opt/ml/code/src:/opt/ml/code

# --- SageMaker channel / path wiring -----------------------------------------
# dataset channel (FastFile): its root is used as HF_LEROBOT_HOME, so a config's
# repo_id (e.g. "tri/bike_rotor_cartesian") resolves to <channel>/tri/bike_rotor_cartesian.
export HF_LEROBOT_HOME=${SM_CHANNEL_DATASET:-/opt/ml/input/data/dataset}
# base_ckpt channel (File): holds {pi0_base,pi05_base}/params, overriding the config's
# gs:// weight_loader path so no GCS egress is needed at train time.
BASE_CKPT_ROOT=${SM_CHANNEL_BASE_CKPT:-/opt/ml/input/data/base_ckpt}

export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
# Let JAX use most of the H200's 141GB (default is 75%).
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}
# lerobot prefers torchcodec, which loads its FFmpeg shared libs lazily and fails minutes
# into training if they are missing. PyAV ships its own ffmpeg, so it always decodes.
export OPENPI_VIDEO_BACKEND=${OPENPI_VIDEO_BACKEND:-pyav}

CONFIG=${SM_HP_CONFIG:?SM_HP_CONFIG (openpi config name) is required}
EXP_NAME=${SM_HP_EXP_NAME:-${SM_JOB_NAME:-run}}
NPROC=$(nvidia-smi -L | wc -l)

# Params dir this run initializes from, relative to the base_ckpt channel root.
# The *_dagger configs continue the fine-tuned policy their corrections were collected
# against, NOT pi0/pi05_base -- and nothing in the config NAME says which one, so refuse to
# guess: falling through to pi05_base would train the wrong weights and still produce a
# plausible-looking loss curve. The launcher passes it explicitly (--base-params).
if [ -n "${SM_HP_BASE_PARAMS:-}" ]; then
    BASE_PARAMS="$BASE_CKPT_ROOT/$SM_HP_BASE_PARAMS"
else
    case "$CONFIG" in
        *_dagger*)
            echo "ERROR: $CONFIG continues a fine-tuned policy; pass --base-params <dir>/params" >&2
            exit 1 ;;
        pi05_*) BASE_PARAMS="$BASE_CKPT_ROOT/pi05_base/params" ;;
        *)      BASE_PARAMS="$BASE_CKPT_ROOT/pi0_base/params" ;;
    esac
fi

echo "=== openpi SageMaker entrypoint ==="
echo "CONFIG=$CONFIG  EXP_NAME=$EXP_NAME  NPROC=$NPROC"
echo "HF_LEROBOT_HOME=$HF_LEROBOT_HOME"
echo "BASE_PARAMS=$BASE_PARAMS"
echo "==================================="

# Fail before the (long) model init if the weights are not actually mounted -- a missing
# File-mode channel otherwise surfaces much later as an opaque orbax error.
if [ ! -d "$BASE_PARAMS" ]; then
    echo "ERROR: base params dir not found: $BASE_PARAMS" >&2
    echo "base_ckpt channel contains:" >&2
    ls -la "$BASE_CKPT_ROOT" >&2 || true
    exit 1
fi

if [ "${SM_HP_STAGE:-train}" = "smoke_test" ]; then
    python -c "import jax; print('jax devices:', jax.devices())"
    ls -la "$HF_LEROBOT_HOME" || true
    ls -la "$BASE_PARAMS" || true
    exit 0
fi

EXTRA_ARGS=()
# SM_HP_RESUME=1 on a re-submit under the same job name: checkpoint_s3_uri is re-synced into
# /opt/ml/checkpoints before the container starts, so the run picks up where it died instead
# of --overwrite wiping it. They are mutually exclusive in openpi.
if [ "${SM_HP_RESUME:-0}" = "1" ]; then
    EXTRA_ARGS+=(--resume)
else
    EXTRA_ARGS+=(--overwrite)
fi
[ -n "${SM_HP_NUM_WORKERS:-}" ] && EXTRA_ARGS+=("--num-workers=${SM_HP_NUM_WORKERS}")

# Checkpoints go to /opt/ml/checkpoints -> SageMaker syncs them to checkpoint_s3_uri.
# JAX single-node uses all local GPUs automatically; --fsdp-devices shards the model
# across them to cut memory (set to NPROC here; harmless data-parallel-equivalent for
# a model that fits, essential if it would otherwise OOM).
exec python scripts/train.py "$CONFIG" \
    --exp-name="$EXP_NAME" \
    --checkpoint-base-dir=/opt/ml/checkpoints \
    --weight-loader.params-path="$BASE_PARAMS" \
    --fsdp-devices="${SM_HP_FSDP_DEVICES:-$NPROC}" \
    "${EXTRA_ARGS[@]}"
