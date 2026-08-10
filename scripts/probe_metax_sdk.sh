#!/usr/bin/env bash
set -euo pipefail

metax_root="${MACA_PATH:-/opt/maca}"

echo "== MetaX device =="
mx-smi

echo "== Compiler =="
command -v mxcc
mxcc --version

echo "== SDK directories =="
find -L "${metax_root}" -maxdepth 2 -type d | sort | head -n 80

echo "== Runtime declarations =="
grep -R -n -E \
    'mc(GetDeviceCount|SetDevice|DeviceSynchronize|StreamCreate|StreamDestroy|StreamSynchronize|MallocHost|HostMalloc|FreeHost|HostFree|Malloc|Free|MemcpyAsync|Memcpy|GetErrorString)|mcSuccess|mcMemcpyHostToHost' \
    "${metax_root}/include" "${metax_root}/mxgpu_llvm/include" 2>/dev/null | head -n 200 || true

echo "== Runtime libraries =="
find -L "${metax_root}" -maxdepth 3 \( -type f -o -type l \) \
    \( -name '*.so' -o -name '*.so.*' -o -name '*.a' \) | sort | \
    grep -E '/(lib|lib64)/.*(maca|runtime|mc)' | head -n 120 || true

echo "== vectorAdd sample =="
sample_dir="${metax_root}/samples/0_Introduction/vectorAdd"
if [[ -d "${sample_dir}" ]]; then
    find "${sample_dir}" -maxdepth 2 -type f -print
    sed -n '1,220p' "${sample_dir}/Makefile" 2>/dev/null || true
else
    echo "Missing sample: ${sample_dir}"
fi
