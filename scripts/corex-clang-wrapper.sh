#!/usr/bin/env bash

set -euo pipefail

: "${LLAISYS_COREX_PATH:?Xmake 未提供 CoreX SDK 路径}"

filtered_args=()
while (($# > 0)); do
    if [[ "$1" == "-x" && "${2:-}" == "c++" ]]; then
        shift 2
        continue
    fi
    filtered_args+=("$1")
    shift
done

exec "$LLAISYS_COREX_PATH/bin/clang++" -x ivcore "${filtered_args[@]}"
