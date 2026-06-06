#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_isaacsim_env.sh"

headless_args=()
if [[ "${DEXGRASP_HEADLESS:-1}" != "0" ]]; then
  headless_args+=(--headless)
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python train_isaacsim.py \
  --config=cfg/ppo_isaacsim_unidexgrasp_l20_state_trainset_prior.yaml \
  --num_envs="${NUM_ENVS:-32}" \
  --max_iterations="${MAX_ITERATIONS:-1200}" \
  --logdir="${LOGDIR:-logs/ppo_isaacsim_unidexgrasp_l20_state_trainset_prior}" \
  "${headless_args[@]}" \
  "$@"
