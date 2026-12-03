#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build/corex"
OBJ_DIR="$BUILD_DIR/obj"
OUT_DIR="$ROOT_DIR/python/llaisys/libllaisys"
LIB_DIR="$ROOT_DIR/lib"
COREX_ROOT="${COREX_ROOT:-/usr/local/corex}"
CXX="${CXX:-g++}"
CUDA_CXX="${CUDA_CXX:-$COREX_ROOT/bin/clang++}"

mkdir -p "$OBJ_DIR" "$OUT_DIR" "$LIB_DIR"

COMMON_CXXFLAGS=(
  -std=c++17
  -fPIC
  -O2
  -DENABLE_NVIDIA_API
  -I"$ROOT_DIR/include"
  -I"$ROOT_DIR/src"
)
COMMON_LDFLAGS=(
  -shared
  -Wl,--no-as-needed
  -L"$COREX_ROOT/lib64"
  -lcudart
  -Wl,--as-needed
)

compile_cpp() {
  local src="$1"
  local obj="$OBJ_DIR/${src#$ROOT_DIR/}"
  obj="${obj%.cpp}.o"
  obj="${obj%.cc}.o"
  mkdir -p "$(dirname "$obj")"
  "$CXX" "${COMMON_CXXFLAGS[@]}" -c "$src" -o "$obj"
}

compile_cu() {
  local src="$1"
  local obj="$OBJ_DIR/${src#$ROOT_DIR/}"
  obj="${obj%.cu}.o"
  mkdir -p "$(dirname "$obj")"
  "$CUDA_CXX" "${COMMON_CXXFLAGS[@]}" --cuda-path="$COREX_ROOT" --offload-arch=native -x ivcore -c "$src" -o "$obj"
}

mapfile -t CPP_SRCS < <(find "$ROOT_DIR/src" -type f \( -name '*.cpp' -o -name '*.cc' \) | sort)
mapfile -t CU_SRCS < <(find "$ROOT_DIR/src" -type f -name '*.cu' | sort)

for src in "${CPP_SRCS[@]}"; do
  compile_cpp "$src"
done

for src in "${CU_SRCS[@]}"; do
  compile_cu "$src"
done

mapfile -t OBJS < <(find "$OBJ_DIR" -type f -name '*.o' | sort)

"$CXX" "${COMMON_LDFLAGS[@]}" -o "$OUT_DIR/libllaisys.so" "${OBJS[@]}"
cp "$OUT_DIR/libllaisys.so" "$LIB_DIR/libllaisys.so"

echo "Built $OUT_DIR/libllaisys.so"
