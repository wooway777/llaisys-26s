#!/usr/bin/env bash
set -euo pipefail

maca_root="${MACA_PATH:-/opt/maca}"
mxcc="${maca_root}/mxgpu_llvm/bin/mxcc"
filtered_args=()

for arg in "$@"; do
    case "${arg}" in
    -Qunused-arguments | -m64 | -s | -finput-charset=* | -fexec-charset=*)
        ;;
    -fPIC | -mavx2 | -mf16c | -mfma)
        filtered_args+=("-Xcompiler" "${arg}")
        ;;
    *)
        filtered_args+=("${arg}")
        ;;
    esac
done

exec "${mxcc}" "${filtered_args[@]}"
