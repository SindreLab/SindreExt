#!/usr/bin/env bash
# Host dispatcher; never build against a newer glibc and never modify the host.
set -euo pipefail
# Scope pip to this invocation, including the native Jammy fast path. The
# manually verified CUDA wheels have a separate source selection below.
case "${SINDRE_PIP_MIRROR:-${SINDRE_PYTHON_MIRROR:-tsinghua}}" in
  tsinghua) export PIP_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple ;;
  official) export PIP_INDEX_URL=https://pypi.org/simple ;;
  aliyun) export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple ;;
  *) echo "::error::SINDRE_PIP_MIRROR must be tsinghua, official or aliyun"; exit 2 ;;
esac
echo "pip index: $PIP_INDEX_URL"
source /etc/os-release
echo "Host: ${PRETTY_NAME:-unknown}; libc: $(getconf GNU_LIBC_VERSION); arch: $(uname -m)"
[[ "$(uname -m)" == x86_64 ]] || { echo "::error::Linux release build requires x86_64"; exit 1; }
case "${SINDRE_LINUX_MODE:-auto}" in
  auto)
    if [[ "${ID:-}" == ubuntu && "${VERSION_ID:-}" == 22.04 && "$(getconf GNU_LIBC_VERSION)" == "glibc 2.35" ]]; then
      exec bash scripts/runner_build.sh
    fi ;;
  container) ;; # Explicit option for repeatable builds even on a Jammy host.
  *) echo "::error::SINDRE_LINUX_MODE must be auto or container"; exit 2 ;;
esac

project="${SINDRE_PROJECT:-/home/elos/project/sindre_ext}"
[[ -d "$project" ]] || { echo "::error::Specified project directory does not exist: $project"; exit 1; }
project="$(realpath "$project")"
mkdir -p "$project/wheels"
workspace="$(pwd -P)"
# Run only with an already configured Docker daemon; no sudo, installer, or restart.
command -v docker >/dev/null && docker info >/dev/null 2>&1 || {
  echo "::error::Docker is unavailable to the runner. Ubuntu 22.04 container builds require existing Docker and NVIDIA Container Toolkit access."; exit 1;
}
# Only the two public build recipe files enter the Docker context.
recipe=scripts/linux-cuda.Dockerfile
# Only change the registry, never the pinned NVIDIA image digest.
registry="${SINDRE_CUDA_REGISTRY:-docker.1ms.run}"
case "$registry" in
  docker.io|docker.1ms.run) ;;
  *) echo "::error::SINDRE_CUDA_REGISTRY must be docker.io or docker.1ms.run"; exit 2 ;;
esac
echo "CUDA image registry: $registry"
python_mirror="${SINDRE_CUDA_WHEEL_MIRROR:-${SINDRE_PYTHON_MIRROR:-official}}"
case "$python_mirror" in
  official|aliyun) ;;
  *) echo "::error::SINDRE_CUDA_WHEEL_MIRROR must be official or aliyun"; exit 2 ;;
esac
echo "Pinned CUDA wheel mirror: $python_mirror"
context="$(mktemp -d)"
trap 'rm -rf "$context"' EXIT
cp "$recipe" "$context/Dockerfile"
cp scripts/fetch_cuda_wheels.py "$context/fetch_cuda_wheels.py"
recipe_hash="$(cd "$context" && sha256sum Dockerfile fetch_cuda_wheels.py | sha256sum | cut -c1-16)"
image="sindre-ext-cuda128-jammy:$recipe_hash-$python_mirror"
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 \
  --build-arg "CUDA_REGISTRY=$registry" --build-arg "PYTHON_MIRROR=$python_mirror" \
  --build-arg "PYTHON_INDEX_URL=$PIP_INDEX_URL" -t "$image" "$context" || {
  echo "::error::CUDA image build failed using $registry; inspect the build log. To use the original download sources, set SINDRE_CUDA_REGISTRY=docker.io, SINDRE_CUDA_WHEEL_MIRROR=official and SINDRE_PIP_MIRROR=official."
  exit 1
}
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
echo "Build image $image ($image_id)"

# Probe real GPU passthrough before any native component compilation.
docker run --rm --gpus all --entrypoint nvidia-smi "$image_id" \
  --query-gpu=index,name,driver_version,memory.total --format=csv || {
  echo "::error::GPU passthrough unavailable; check NVIDIA Container Toolkit and runner Docker permissions."; exit 1;
}

# Bind only the Actions checkout and existing wheel storage. Match the runner uid
# so build output and caches remain writable by the runner. Do not bind AI venv,
# host system libraries, Docker socket, or the user's home.
docker run --rm --gpus all --shm-size=4g \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$workspace,target=/workspace/sindre_ext" \
  --mount "type=bind,source=$project/wheels,target=/sindre-project/wheels" \
  --workdir /workspace/sindre_ext \
  -e HOME=/tmp/sindre-home -e PIP_INDEX_URL="$PIP_INDEX_URL" \
  -e SINDRE_PROJECT=/sindre-project \
  -e SINDRE_BUILD_PYTHON=/opt/sindre-python/bin/python3.12 \
  -e SINDRE_BUILD_IMAGE="$image" \
  -e SINDRE_BUILD_IMAGE_ID="$image_id" \
  -e SINDRE_NATIVE_MODE -e SINDRE_STAGE_NAME -e SINDRE_COMPONENTS -e SINDRE_ASSEMBLE_FROM \
  -e GITHUB_RUN_ID -e GITHUB_RUN_ATTEMPT \
  -e TORCH_CUDA_ARCH_LIST -e MAX_JOBS -e CMAKE_BUILD_PARALLEL_LEVEL \
  --entrypoint /bin/bash "$image_id" -c 'mkdir -p "$HOME"; exec bash scripts/runner_build.sh'
