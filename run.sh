#!/usr/bin/env bash
# Start FaceSense, using an NVIDIA GPU when the machine has one.
#
#   ./run.sh            run in Docker
#   ./run.sh --cpu      run in Docker without the GPU
#   ./run.sh --native   run without Docker (needed to use an Apple GPU)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw data/processed runs  # so Docker does not create them as root
PORT="${PORT:-8000}"

if [[ "${1:-}" == "--native" ]]; then
  command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
  exec uv run facesense serve --port "$PORT"
fi

command -v docker >/dev/null || { echo "Install Docker first, or use ./run.sh --native"; exit 1; }
export PORT HOST_UID="$(id -u)" HOST_GID="$(id -g)"
files=(-f compose.yaml)

if [[ "${1:-}" != "--cpu" ]] && command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  # The driver reports the newest CUDA version it supports.
  cuda="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\.\([0-9]*\).*/\1 \2/p' | head -1)"
  read -r major minor <<<"${cuda:-0 0}"
  version=$((major * 100 + minor))
  if   ((version >= 1300)); then tag=cu130
  elif ((version >= 1208)); then tag=cu128
  elif ((version >= 1206)); then tag=cu126
  else tag=""; echo "The NVIDIA driver is too old for CUDA 12.6; update it to use the GPU."
  fi
  if [[ -n "$tag" ]]; then
    echo "NVIDIA GPU found: building with $tag"
    export TORCH_INDEX="https://download.pytorch.org/whl/$tag" FACESENSE_TAG="$tag"
    files+=(-f compose.gpu.yaml)
  fi
else
  echo "Using the CPU in Docker."
  [[ "$(uname)" == "Darwin" ]] && echo "Docker cannot use an Apple GPU; try ./run.sh --native."
fi

echo "Open http://localhost:$PORT once the server has started."
exec docker compose "${files[@]}" up --build
