#!/usr/bin/env bash
# 优先保留原 AI 环境；隔离 Jammy 容器显式提供 Python 和 CUDA。
set -euo pipefail
project="${SINDRE_PROJECT:-/home/elos/project/sindre_ext}"
test -d "$project" || { echo "::error::指定项目目录不存在"; exit 1; }
native_mode="${SINDRE_NATIVE_MODE:-full}"
case "$native_mode" in
  full|stage|assemble) ;;
  *) echo "::error::SINDRE_NATIVE_MODE must be full, stage, or assemble"; exit 2 ;;
esac
stage_name="${SINDRE_STAGE_NAME:-}"
if [[ "$native_mode" == stage ]]; then
  [[ "$stage_name" =~ ^[a-z0-9-]+$ ]] || { echo "::error::Invalid SINDRE_STAGE_NAME"; exit 2; }
fi
run_root="$project/wheels/runner/${GITHUB_RUN_ID:-manual}-${GITHUB_RUN_ATTEMPT:-1}"
out="$run_root"
if [[ "$native_mode" == stage ]]; then
  out="$run_root/stage-$stage_name"
fi
mkdir -p "$out"
exec > >(tee -a "$out/native-build.log") 2>&1
if [[ "$native_mode" == stage ]]; then
  lock_file="$project/wheels/.native-build.lock.${GITHUB_RUN_ID:-manual}-${GITHUB_RUN_ATTEMPT:-1}-${stage_name}"
else
  lock_file="$project/wheels/.native-build.lock"
fi
lock_owner="$lock_file.$(hostname).owner"
exec 9>"$lock_file"
if ! flock -w 120 9; then
  echo "::error::已有原生构建正在运行；不会删除或抢占锁"
  if [[ -f "$lock_owner" ]]; then
    cat "$lock_owner"
    owner_pid="$(sed -n 's/^pid=//p' "$lock_owner" | head -n 1)"
    if [[ -n "$owner_pid" ]] && kill -0 "$owner_pid" 2>/dev/null; then
      echo "::error::本机锁持有进程仍存在: pid=$owner_pid"
    else
      echo "::warning::锁所有者记录已过期或位于其他 runner；需人工核验后再清理"
    fi
  else
    echo "::warning::未找到本机锁所有者记录；可能由其他 runner 持有"
  fi
  exit 1
fi
printf 'pid=%s\nhost=%s\nstarted=%s\nmode=%s\n' "$$" "$(hostname)" "$(date -Is)" "$native_mode" > "$lock_owner"
testenv=""
cleanup() {
  if [[ "$testenv" == /tmp/sindre-runtime-?????? ]]; then rm -rf -- "$testenv"; fi
  rm -f -- "$lock_owner"
  flock -u 9
}
trap cleanup EXIT
# Ubuntu 22.04 is the minimum supported Linux runtime and build sysroot.
# Do not silently build against a newer glibc even with GCC 12.
source /etc/os-release
echo "Build userland: ${PRETTY_NAME:-unknown}; $(getconf GNU_LIBC_VERSION)"
[[ "${ID:-}" == ubuntu && "${VERSION_ID:-}" == 22.04 && "$(uname -m)" == x86_64 ]] || {
  echo "::error::Linux release builds require native Ubuntu 22.04 x86_64"; exit 1;
}
[[ "$(getconf GNU_LIBC_VERSION)" == "glibc 2.35" ]] || { echo "::error::Unexpected glibc"; exit 1; }
# Use the distribution GCC 12 toolchain, not alternatives/conda/default GCC.
export CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 CUDAHOSTCXX=/usr/bin/g++-12
for compiler in "$CC" "$CXX"; do
  [[ -x "$compiler" && "$("$compiler" -dumpversion)" == 12 ]] || {
    echo "::error::Install Ubuntu gcc-12 and g++-12 before running the build"; exit 1;
  }
  "$compiler" --version
done
# Avoid inherited alternate runtimes/sysroots and unsupported compiler overrides.
unset LD_LIBRARY_PATH LD_PRELOAD LIBRARY_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CMAKE_ARGS CMAKE_TOOLCHAIN_FILE
unset NVCC_FLAGS NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
export NVCC_CCBIN="$CXX"
echo "GPU:"
nvidia-smi
df -h "$project"
free -h
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MAX_JOBS="${MAX_JOBS:-8}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
# 用户明确指定的 AI 虚拟环境，不再扫描其他目录。
py="${SINDRE_BUILD_PYTHON:-/home/elos/.venvs/ai/bin/python}"
[[ -x "$py" ]] || { echo "::error::指定 AI Python 不存在: $py"; exit 1; }
echo "Checking build environment: $py"
"$py" -c 'import sys,torch; print("Python",sys.version.split()[0],"Torch",torch.__version__,"CUDA",torch.version.cuda,flush=True); assert sys.version_info[:2]==(3,12), "Python ABI 需要复核"; assert torch.__version__.split("+")[0]=="2.7.1" and torch.version.cuda=="12.8", "Torch/CUDA 基线需要复核"; assert torch.cuda.is_available(), "CUDA GPU 不可用"'
prefix="$(dirname "$(dirname "$py")")"
mapfile -t rc_toolkits < <(python3 - <<'PY'
import re
from pathlib import Path
rc = Path("/home/elos/.bashrc")
if rc.is_file():
    text = rc.read_text(encoding="utf-8", errors="replace")
    for path in dict.fromkeys(re.findall(r"(?<![\w/])/[\w./-]*cuda(?:[-.]?[0-9]+(?:\.[0-9]+)*)?(?=/bin|/lib64|[\s'\":;]|$)", text, re.I)):
        print(path)
PY
)
export CUDA_HOME=""
for candidate in "${rc_toolkits[@]}" "$prefix" /usr/local/cuda-12.8 /usr/local/cuda; do
  if [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]] && "$candidate/bin/nvcc" --version | grep -q 'release 12.8'; then
    export CUDA_HOME="$candidate"
    break
  fi
done
[[ -n "$CUDA_HOME" ]] || { echo "::error::未找到匹配的 CUDA Toolkit 12.8；不自动安装或覆盖系统 Toolkit"; exit 1; }
export CUDACXX="$CUDA_HOME/bin/nvcc"
# Some upstream generators invoke gcc/g++ by name rather than honoring CC/CXX.
compiler_bin="$out/compiler-bin"
mkdir -p "$compiler_bin"
ln -sfn "$CC" "$compiler_bin/gcc"
ln -sfn "$CC" "$compiler_bin/cc"
ln -sfn "$CXX" "$compiler_bin/g++"
ln -sfn "$CXX" "$compiler_bin/c++"
export PATH="$compiler_bin:$(dirname "$py"):$CUDA_HOME/bin:$PATH"
# Compile a real CUDA translation unit with this exact host toolchain before building.
printf '__global__ void probe() {}\n' > "$out/compiler-probe.cu"
"$CUDACXX" -ccbin "$CXX" -std=c++17 -arch=sm_86 -c "$out/compiler-probe.cu" -o "$out/compiler-probe.o"
"$CUDACXX" --version
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9;12.0+PTX}"
echo "Selected build Python=$py CUDA_HOME=$CUDA_HOME ARCH=$TORCH_CUDA_ARCH_LIST"
# 原 AI venv 直接提供 Torch；额外构建依赖只装到独立目录。
# 从 venv 再创建 venv 不一定继承原 venv 的 site-packages，因此使用 --target。
deps="$out/build-deps"
mkdir -p "$deps"
# Containers are ephemeral. Share only pip's download cache between jobs,
# while keeping packages, installation targets and the host AI venv separate.
if [[ -n "${SINDRE_BUILD_IMAGE:-}" ]]; then
  export PIP_CACHE_DIR="$project/wheels/.pip-cache"
fi
"$py" -m pip install --disable-pip-version-check --target "$deps" "setuptools>=77.0.3" wheel packaging ninja pybind11 scikit-build-core trove-classifiers cmake Cython scipy einops pccm ccimport fire psutil typing_extensions
export PYTHONPATH="$deps"
export PATH="$compiler_bin:$deps/bin:$PATH"
"$py" -c 'import torch; assert torch.__version__.split("+")[0]=="2.7.1" and torch.version.cuda=="12.8" and torch.cuda.is_available()'
scratch="$project/wheels/.scratch/${GITHUB_RUN_ID:-manual}-${GITHUB_RUN_ATTEMPT:-1}-${native_mode}-${stage_name:-full}"
mkdir -p "$scratch"
if [[ "$native_mode" == stage ]]; then
  read -r -a component_names <<< "${SINDRE_COMPONENTS:-}"
  [[ "${#component_names[@]}" -gt 0 ]] || { echo "::error::SINDRE_COMPONENTS is required in stage mode"; exit 2; }
  component_args=()
  for component in "${component_names[@]}"; do
    [[ "$component" =~ ^[a-z0-9_]+$ ]] || { echo "::error::Invalid component name: $component"; exit 2; }
    component_args+=(--component "$component")
  done
  "$py" scripts/build.py "${component_args[@]}" --retain-stage --output "$out" --scratch-dir "$scratch" --cache-dir "$project/wheels/.build-cache"
  [[ -f "$out/stage/manifest.json" ]] || { echo "::error::Stage manifest was not produced"; exit 1; }
  echo "Retained verified stage: $out/stage"
  exit 0
elif [[ "$native_mode" == assemble ]]; then
  assemble_from="${SINDRE_ASSEMBLE_FROM:-}"
  [[ -d "$assemble_from" ]] || { echo "::error::SINDRE_ASSEMBLE_FROM directory is required"; exit 2; }
  "$py" scripts/build.py --assemble-from "$(realpath "$assemble_from")" --output "$out" --scratch-dir "$scratch"
else
  "$py" scripts/build.py --output "$out" --cache-dir "$project/wheels/.build-cache"
fi
# Reject newer libstdc++ symbol requirements before installing or publishing the wheel.
command -v readelf >/dev/null || { echo "::error::readelf is required for Linux ABI auditing"; exit 1; }
shopt -s nullglob
wheels=("$out"/sindre_ext-*.whl)
[[ "${#wheels[@]}" == 1 ]] || { echo "::error::Expected exactly one unified wheel"; exit 1; }
wheel="${wheels[0]}"
"$py" scripts/audit_linux_abi.py "$wheel" --readelf "$(command -v readelf)" --output "$out/linux-abi-report.json"

# 临时安装到独立目录，不向 AI venv 写入统一 wheel。
testpy="$py"
testdir="$out/test-packages"
runtime_deps="$out/runtime-deps"
runtime_path="$testdir:$runtime_deps:$deps"
if [[ -n "${SINDRE_BUILD_IMAGE:-}" ]]; then
  # In a Jammy container, install the exact wheel in a clean venv, resolving
  # its declared runtime dependencies. Only the image's pinned Torch and
  # basic dependencies are inherited; never inherit the host or build-deps.
  unset PYTHONPATH
  export PYTHONNOUSERSITE=1
  testenv="$(mktemp -d /tmp/sindre-runtime-XXXXXX)"
  "$py" -m venv --system-site-packages "$testenv"
  testpy="$testenv/bin/python"
  "$testpy" -m pip install --disable-pip-version-check "$wheel" pygltflib
  "$testpy" -m pip check
  "$testpy" -c 'import torch; assert torch.__version__ == "2.7.1+cu128" and torch.version.cuda=="12.8"'
  testdir="$("$testpy" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  runtime_path="$testdir"
else
  [[ ! -e "$testdir" ]] || { echo "::error::Test installation directory already exists"; exit 1; }
  "$py" -m pip install --no-deps --target "$testdir" "$wheel"
  "$py" -m pip install --disable-pip-version-check --target "$runtime_deps" pygltflib
fi
# 检查真实 cubin/PTX，而不是将构建架构声明当作二进制覆盖证明。
"$py" scripts/audit_cuda_arch.py --root "$testdir" --cuobjdump "$CUDA_HOME/bin/cuobjdump" --output "$out/cuda-arch-report.json" --strict
cp tests/native_smoke.py "$out/native_smoke.py"
cd "$out"
export CUMM_DISABLE_JIT=1 SPCONV_DISABLE_JIT=1
export CUMM_CUDA_VERSION=12.8 CUMM_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST"
# 独立进程测试两张相同计算能力的 GPU，不修改用户环境。
unset CUMM_INCLUDE_PATH
# 禁止测试修改用户的 FlexGEMM 自动调优缓存。
export FLEX_GEMM_USE_AUTOTUNE_CACHE=0 FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE=0
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$out/flex_gemm-autotune.json"
export TORCH_EXTENSIONS_DIR="$out/torch-extensions"
gpu_failed=0
for device in 0 1; do
  if ! CUDA_VISIBLE_DEVICES="$device" "$testpy" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.get_device_capability() in {(8,6),(8,9),(12,0)}'; then
    echo "::error::预期 GPU $device 不可用或不在 RTX 30/40/50 目标架构内"
    gpu_failed=1
    continue
  fi
  echo "GPU smoke device=$device"
  if ! CUDA_VISIBLE_DEVICES="$device" PYTHONPATH="$runtime_path" "$testpy" -P - "$testdir" <<'PYTEST'
import pathlib, runpy, sys
import torch
import sindre_ext

target = pathlib.Path(sys.argv[1]).resolve()
assert pathlib.Path(sindre_ext.__file__).resolve().is_relative_to(target), sindre_ext.__file__
runpy.run_path("native_smoke.py", run_name="__main__")
# Verify the process actually uses Jammy's system libstdc++, not a venv/CUDA copy.
maps = pathlib.Path("/proc/self/maps").read_text().splitlines()
libs = {pathlib.Path(line.split()[-1]).resolve() for line in maps
        if "libstdc++.so" in line and line.split()[-1].startswith("/")}
system_lib = pathlib.Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6").resolve(strict=True)
assert libs == {system_lib}, f"Unexpected libstdc++: {libs}"
print("System libstdc++:", system_lib, flush=True)
PYTEST
  then
    echo "::error::GPU $device smoke failed"
    gpu_failed=1
  fi
done
if [[ "$gpu_failed" == 0 ]]; then
  # Bind successful native smoke tests to the exact audited candidate.
  sha256sum "$wheel" > "$out/native-smoke.sha256"
fi
exit "$gpu_failed"
