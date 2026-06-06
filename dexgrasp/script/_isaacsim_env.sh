#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEXGRASP_DIR="${PROJECT_ROOT}/dexgrasp"
DEXGRASP_CONDA_ENV_NAME="${DEXGRASP_CONDA_ENV_NAME:-isaaclab}"
ENV_TARGET="${DEXGRASP_ISAACSIM_ENV_PREFIX:-${DEXGRASP_CONDA_ENV_NAME}}"
ISAACSIM_ROOT="${ISAACSIM_ROOT:-/opt/IsaacSim}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/root/IsaacLab}"

if [[ ! -d "${ISAACLAB_ROOT}" ]]; then
  echo "Isaac Lab root not found: ${ISAACLAB_ROOT}" >&2
  exit 1
fi

# Activate conda environment properly
# Find conda installation
if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
  CONDA_BIN="${CONDA_EXE}"
elif [[ -x "${HOME}/miniconda3/bin/conda" ]]; then
  CONDA_BIN="${HOME}/miniconda3/bin/conda"
elif [[ -x "${HOME}/anaconda3/bin/conda" ]]; then
  CONDA_BIN="${HOME}/anaconda3/bin/conda"
else
  CONDA_BIN="conda"
fi

CONDA_BASE="$("${CONDA_BIN}" info --base 2>/dev/null || true)"
if [[ -z "${CONDA_BASE}" && "${CONDA_BIN}" != "conda" ]]; then
  CONDA_BASE="$(cd "$(dirname "${CONDA_BIN}")/.." && pwd)"
fi

# Source conda and activate environment
if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  if ! conda activate "${ENV_TARGET}"; then
    echo "Conda env not found: ${ENV_TARGET}" >&2
    echo "Expected the preinstalled cloud env: conda activate isaaclab" >&2
    exit 1
  fi
else
  if [[ -n "${DEXGRASP_ISAACSIM_ENV_PREFIX:-}" && -d "${DEXGRASP_ISAACSIM_ENV_PREFIX}" ]]; then
    export CONDA_PREFIX="${DEXGRASP_ISAACSIM_ENV_PREFIX}"
    export PATH="${DEXGRASP_ISAACSIM_ENV_PREFIX}/bin:${PATH}"
    export LD_LIBRARY_PATH="${DEXGRASP_ISAACSIM_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  else
    echo "Cannot find conda activation script under: ${CONDA_BASE}" >&2
    exit 1
  fi
fi

# Source Isaac Sim's conda environment setup when a standalone IsaacSim tree exists.
# Cloud images with IsaacSim installed inside the isaaclab conda env may not have this path.
if [[ -f "${ISAACSIM_ROOT}/setup_conda_env.sh" ]]; then
  set +u
  source "${ISAACSIM_ROOT}/setup_conda_env.sh"
  set -u
else
  echo "[UniDexGrasp] ${ISAACSIM_ROOT}/setup_conda_env.sh not found; using active conda env IsaacSim packages." >&2
fi

# Set PYTHONPATH for IsaacLab and project
export PYTHONPATH="${ISAACLAB_ROOT}/source/isaaclab:${ISAACLAB_ROOT}/source/isaaclab_assets:${ISAACLAB_ROOT}/source/isaaclab_tasks:${ISAACLAB_ROOT}/source/isaaclab_rl:${PROJECT_ROOT}:${PYTHONPATH:-}"
export TORCH_EXTENSIONS_DIR="${PROJECT_ROOT}/.torch_extensions"

cd "${DEXGRASP_DIR}"
