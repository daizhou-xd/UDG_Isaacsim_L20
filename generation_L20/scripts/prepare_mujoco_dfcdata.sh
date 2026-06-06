#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${GEN_ROOT}/data/DFCData"
MIRROR_ROOT="https://mirrors.pku.edu.cn/dl-release/UniDexGrasp_CVPR2023/DFCData"

mkdir -p "${DATA_ROOT}/splits"
cd "${DATA_ROOT}"

download_if_needed() {
  local url="$1"
  local file_name="$2"
  if [[ -f "${file_name}" ]]; then
    echo "[skip] ${file_name} already exists"
    return
  fi
  wget -c "${url}"
}

extract_selected_tree() {
  local archive="$1"
  local tree_name="$2"
  local keep_category="$3"
  local output_name="$4"
  local tmp_dir="${DATA_ROOT}/.extract_tmp_${tree_name}"
  local list_file="${DATA_ROOT}/.${tree_name}_${keep_category}.list"

  rm -rf "${tmp_dir}"
  mkdir -p "${tmp_dir}"
  tar -tzf "${archive}" | grep -E "(^|/)${tree_name}/${keep_category}/" > "${list_file}"
  if [[ ! -s "${list_file}" ]]; then
    echo "[error] ${archive} does not contain ${tree_name}/${keep_category}" >&2
    exit 1
  fi

  tar -xzf "${archive}" -C "${tmp_dir}" -T "${list_file}"
  local extracted_category
  extracted_category="$(find "${tmp_dir}" -type d -path "*/${tree_name}/${keep_category}" | head -n 1)"
  if [[ -z "${extracted_category}" ]]; then
    echo "[error] failed to locate extracted ${tree_name}/${keep_category}" >&2
    exit 1
  fi

  mkdir -p "${DATA_ROOT}/${output_name}"
  rm -rf "${DATA_ROOT}/${output_name:?}/${keep_category}"
  mv "${extracted_category}" "${DATA_ROOT}/${output_name}/${keep_category}"
  rm -rf "${tmp_dir}" "${list_file}"
  echo "[ok] extracted ${output_name}/${keep_category}"
}

download_if_needed "${MIRROR_ROOT}/datasetv4.1.tar.gz" "datasetv4.1.tar.gz"
download_if_needed "${MIRROR_ROOT}/meshdatav3.tar.gz" "meshdatav3.tar.gz"

extract_selected_tree "datasetv4.1.tar.gz" "datasetv4.1" "mujoco" "datasetv4.1"
extract_selected_tree "meshdatav3.tar.gz" "meshdatav3" "mujoco" "meshes"

cat <<'MSG'

Next step:
  Manually save the real split JSON files into:
    generation_L20/data/DFCData/splits

For the current mujoco-only configs, at minimum this file is required:
    generation_L20/data/DFCData/splits/mujoco.json

Do not use `wget -r` for the splits mirror if it saves HTML files instead of JSON.
MSG
