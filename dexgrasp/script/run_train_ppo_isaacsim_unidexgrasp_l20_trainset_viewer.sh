#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export DEXGRASP_HEADLESS=0
exec "${SCRIPT_DIR}/run_train_ppo_isaacsim_unidexgrasp_l20_trainset.sh" \
  --num_envs="${NUM_ENVS:-36}" \
  --max_iterations="${MAX_ITERATIONS:-500}" \
  --rendering_mode="${RENDERING_MODE:-quality}" \
  --logdir="${LOGDIR:-logs/ppo_isaacsim_unidexgrasp_l20_state_trainset_viewer}" \
  "$@"
