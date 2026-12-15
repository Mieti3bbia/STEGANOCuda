#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/run_tests.sh [--cpu | --cuda | --all] [--release | --debug]
       [--build-dir DIR] [--junit FILE]'
}

invalid() {
    echo "run_tests.sh: $1" >&2
    usage >&2
    exit 2
}

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=
config=
build_dir=
junit=
while (($#)); do
    case "$1" in
        --cpu|--cuda|--all)
            [[ -z $mode ]] || invalid 'choose a single test mode'
            mode=${1#--} ;;
        --release|--debug)
            [[ -z $config ]] || invalid 'choose a single build configuration'
            config=${1#--}
            config=${config^} ;;
        --build-dir|--junit)
            [[ -n ${2:-} && $2 != --* ]] || invalid "$1 needs a value"
            if [[ $1 == --build-dir ]]; then build_dir=$2; else junit=$2; fi
            shift ;;
        -h|--help) usage; exit 0 ;;
        *) invalid "unknown argument: $1" ;;
    esac
    shift
done
mode=${mode:-cpu}
config=${config:-Release}
if [[ $mode == all && ( -n $build_dir || -n $junit ) ]]; then
    invalid 'use --cpu or --cuda individually with --build-dir or --junit'
fi
command -v ctest >/dev/null || { echo 'CTest is required.' >&2; exit 1; }

run_suite() {
    local suite=$1 dir=${build_dir:-"$root/build/$1"}
    local cache="$dir/CMakeCache.txt"
    if [[ ! -f $cache ]]; then
        echo "UNAVAILABLE: no $suite build in $dir. Run scripts/build.sh --$suite first." >&2
        if [[ $mode == all && $suite == cuda ]]; then return 0; fi
        return 1
    fi
    if [[ $suite == cuda ]] && ! grep -q '^STEGANO_ENABLE_CUDA:BOOL=ON' "$cache"; then
        echo "UNAVAILABLE: $dir was not configured with CUDA enabled." >&2
        return 1
    fi
    if ! grep -q '^CMAKE_CONFIGURATION_TYPES:' "$cache" &&
       ! grep -q "^CMAKE_BUILD_TYPE:STRING=$config$" "$cache"; then
        echo "Expected a $config build in $dir. Check --debug or --release." >&2
        return 1
    fi
    local args=(--test-dir "$dir" -C "$config" -L "^$suite$" --no-tests=error --output-on-failure)
    # Show the CUDA runtime device count and hardware skip reason even on success.
    if [[ $suite == cuda ]]; then args+=(--verbose); fi
    if [[ -n $junit ]]; then args+=(--output-junit "$junit"); fi
    ctest "${args[@]}"
}

if [[ $mode == all ]]; then
    run_suite cpu
    run_suite cuda
else
    run_suite "$mode"
fi
