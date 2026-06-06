#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_NAME="${DEXGRASP_CONDA_ENV_NAME:-isaaclab}"

if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
  CONDA_BIN="${CONDA_EXE}"
elif [[ -x "${HOME}/miniconda3/bin/conda" ]]; then
  CONDA_BIN="${HOME}/miniconda3/bin/conda"
elif [[ -x "${HOME}/anaconda3/bin/conda" ]]; then
  CONDA_BIN="${HOME}/anaconda3/bin/conda"
else
  echo "Cannot find conda. Install Miniconda first, then rerun." >&2
  exit 1
fi

CONDA_BASE="$(cd "$(dirname "${CONDA_BIN}")/.." && pwd)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

echo "[ENV] project_root=${PROJECT_ROOT}"
echo "[ENV] conda_bin=${CONDA_BIN}"
echo "[ENV] env_name=${ENV_NAME}"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Conda env not found: ${ENV_NAME}" >&2
  echo "This cloud setup expects a preinstalled IsaacLab env named 'isaaclab'." >&2
  exit 1
fi

conda install -y -n "${ENV_NAME}" pyyaml scipy pandas matplotlib
conda run -n "${ENV_NAME}" pip install \
  gymnasium==0.29.1 \
  tensorboardX \
  trimesh \
  transforms3d \
  termcolor

conda run -n "${ENV_NAME}" python - <<'PY'
import gymnasium
import numpy
import yaml
import tensorboardX
print("[CHECK] gymnasium", gymnasium.__version__)
print("[CHECK] numpy", numpy.__version__)
print("[CHECK] pyyaml", yaml.__version__)
print("[CHECK] tensorboardX", tensorboardX.__version__)
PY

echo
echo "Conda env is ready."
echo "Use it with:"
echo "  conda activate ${ENV_NAME}"
