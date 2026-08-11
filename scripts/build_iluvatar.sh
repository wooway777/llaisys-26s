#!/bin/bash
# Build LLAISYS for Iluvatar (智铠100 / MR-V100) using CoreX SDK clang.
set -e
cd "$(dirname "$0")/.."
COREX=/usr/local/corex
CC=$COREX/bin/clang
OBJDIR=build-ivcore
rm -rf $OBJDIR && mkdir -p $OBJDIR
INC="-Iinclude -I. -DENABLE_NVIDIA_API"
CXXFLAGS="-std=c++17 -fPIC -O2 -w"
CUFLAGS="-x ivcore --std=c++17 --cuda-path=$COREX -fPIC -O2 -w"
LDFLAGS="-shared -L$COREX/lib64 -lcudart"

echo "== CU 文件（CoreX clang）=="
CU_O=""
for f in src/device/nvidia/*.cu src/ops/*/nvidia/*.cu; do
  [ -f "$f" ] || continue
  o="$OBJDIR/$(echo $f | tr "/" "_").o"
  $CC $CUFLAGS $INC -c "$f" -o "$o" || exit 1
  CU_O="$CU_O $o"
done

echo "== C++/C 文件（g++）=="
CXX_O=""
for f in src/utils/*.cpp src/device/*.cpp src/device/cpu/*.cpp src/core/*/*.cpp src/tensor/*.cpp src/ops/*/op.cpp src/ops/*/cpu/*.cpp src/models/qwen2/*.cpp src/llaisys/*.cc src/llaisys/models/*.cc; do
  [ -f "$f" ] || continue
  o="$OBJDIR/$(echo $f | tr "/" "_").o"
  g++ $CXXFLAGS $INC -c "$f" -o "$o" || exit 1
  CXX_O="$CXX_O $o"
done

echo "== 链接 libllaisys.so =="
mkdir -p lib
g++ -shared -o lib/libllaisys.so $CU_O $CXX_O -L/usr/local/corex/lib64 -lcudart
echo "OK: $(ls -la lib/libllaisys.so)"
