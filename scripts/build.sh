#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/build.sh [--cpu | --cuda] [--release | --debug]
       [--build-dir DIR] [--cuda-architectures LIST]'
}

invalid() {
    echo "build.sh: $1" >&2
    usage >&2
    exit 2
}

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=
config=
build_dir=
architectures=
while (($#)); do
    case "$1" in
        --cpu|--cuda)
            [[ -z $mode ]] || invalid 'choose a single build mode'
            mode=${1#--} ;;
        --release|--debug)
            [[ -z $config ]] || invalid 'choose a single build configuration'
            config=${1#--}
            config=${config^} ;;
        --build-dir|--cuda-architectures)
            [[ -n ${2:-} && $2 != --* ]] || invalid "$1 needs a value"
            if [[ $1 == --build-dir ]]; then build_dir=$2; else architectures=$2; fi
            shift ;;
        -h|--help) usage; exit 0 ;;
        *) invalid "unknown argument: $1" ;;
    esac
    shift
done
mode=${mode:-cpu}
config=${config:-Release}
build_dir=${build_dir:-"$root/build/$mode"}
cuda=OFF
if [[ $mode == cuda ]]; then cuda=ON; fi
args=(-S "$root" -B "$build_dir" "-DCMAKE_BUILD_TYPE=$config" "-DSTEGANO_ENABLE_CUDA=$cuda" -DBUILD_TESTING=ON)
if [[ -n $architectures ]]; then
    [[ $mode == cuda ]] || invalid '--cuda-architectures requires --cuda'
    args+=("-DCMAKE_CUDA_ARCHITECTURES=$architectures")
fi
command -v cmake >/dev/null || { echo 'CMake 3.24 or newer is required.' >&2; exit 1; }
cmake "${args[@]}"
cmake --build "$build_dir" --config "$config" --parallel
