#!/bin/bash
# Stage the inputs a *_dagger fine-tune needs onto S3: the mixed LeRobot dataset and the
# policy the corrections were collected against.
#
# The policy goes to its OWN prefix, not openpi/base_ckpts/ -- that channel is mounted in
# File mode, so adding a 12 GB policy next to pi0_base+pi05_base would download all ~36 GB
# on every launch. Mount this prefix as --s3-base-ckpt instead.
#
#   s3://.../openpi/datasets/<repo_id>/
#   s3://.../openpi/dagger_policies/<policy>/params/
#
# Usage: bash sagemaker/stage_dagger_to_s3.sh <repo_id> <policy_name>
#   e.g. bash sagemaker/stage_dagger_to_s3.sh tri/clean_spill_dagger_mix50_v2 \
#            pi05_clean_spill_v2_3999
set -euo pipefail

REPO_ID=${1:?usage: stage_dagger_to_s3.sh <repo_id> <policy_name>}
POLICY=${2:?usage: stage_dagger_to_s3.sh <repo_id> <policy_name>}
PROFILE=${AWS_PROFILE_STAGE:-rob-sm}
REGION=us-west-2
S3_ROOT="s3://tri-ml-sandbox-16011-us-west-2-datasets/openpi"
LEROBOT_HOME=${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}
# open-world's DAgger asset tree; this repo is its external/openpi submodule.
POLICY_ROOT=${DAGGER_POLICY_ROOT:-$(dirname "$0")/../../../data/dagger/policies}

unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE

SRC_DATA="$LEROBOT_HOME/$REPO_ID"
SRC_POLICY="$POLICY_ROOT/$POLICY/params"
[ -d "$SRC_DATA" ] || { echo "no such dataset: $SRC_DATA" >&2; exit 1; }
[ -d "$SRC_POLICY" ] || { echo "no such policy params: $SRC_POLICY" >&2; exit 1; }

echo "== 1/2 dataset ($(du -sh "$SRC_DATA" | cut -f1)) -> $S3_ROOT/datasets/$REPO_ID"
aws s3 sync "$SRC_DATA" "$S3_ROOT/datasets/$REPO_ID" --profile "$PROFILE" --region "$REGION"

echo "== 2/2 policy ($(du -sh "$SRC_POLICY" | cut -f1)) -> $S3_ROOT/dagger_policies/$POLICY/params"
aws s3 sync "$SRC_POLICY" "$S3_ROOT/dagger_policies/$POLICY/params" --profile "$PROFILE" --region "$REGION"

echo "Done. Launch with:"
echo "  --s3-base-ckpt $S3_ROOT/dagger_policies/  --base-params $POLICY/params"
