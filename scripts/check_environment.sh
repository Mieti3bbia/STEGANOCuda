#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

probe() {
    if ! command -v "$1" >/dev/null; then
        echo "UNAVAILABLE: $1"
    elif ! "$@"; then
        echo "UNAVAILABLE: $1 returned an error"
    fi
}

echo '=== Host ==='
probe uname -a
if [[ -r /etc/os-release ]]; then
    grep '^PRETTY_NAME=' /etc/os-release || true
fi
if command -v lscpu >/dev/null; then
    LC_ALL=C lscpu | grep -E '^(Architecture|Model name|CPU\(s\)|Core\(s\) per socket|Socket\(s\)):' || true
elif [[ -r /proc/cpuinfo ]]; then
    grep -m 1 -E '^(model name|Hardware)' /proc/cpuinfo || true
else
    echo 'UNAVAILABLE: CPU model'
fi
printf 'Available logical CPUs: '
probe nproc
if [[ -r /proc/meminfo ]]; then
    grep -E '^(MemTotal|MemAvailable):' /proc/meminfo || true
else
    probe free -h
fi

echo '=== Build tools ==='
probe "${CXX:-c++}" --version
probe cmake --version
probe ctest --version
probe git --version
if [[ -e "$root/.git" ]] && revision=$(git -C "$root" rev-parse --verify HEAD 2>/dev/null); then
    echo "Git commit: $revision"
    echo 'Working tree (empty when clean):'
    git -C "$root" status --porcelain --untracked-files=normal
else
    echo 'UNAVAILABLE: source revision (check snapshot provenance)'
fi

echo '=== CUDA compiler ==='
probe "${CUDACXX:-nvcc}" --version
echo '=== NVIDIA driver and devices ==='
probe nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
echo 'Check build.cuda in CTest for CUDA runtime visibility.'
