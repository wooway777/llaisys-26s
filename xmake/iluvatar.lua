-- Iluvatar CoreX (天数智芯) CUDA-compatible implementation.
--
-- Enabled via: xmake f --ilu-gpu=y --cu=$(COREX_HOME)/bin/iXcc
--
-- The CoreX SDK (iXcc / libixcudart) is a drop-in replacement for the NVIDIA
-- CUDA toolchain: iXcc accepts the same .cu sources, `__global__` / `<<<>>>`
-- syntax and cuda* runtime calls as nvcc. So this file mirrors xmake/nvidia.lua
-- almost one-to-one; only the SDK paths, runtime library name and target arch
-- differ.
--
-- Key build flags (same rationale as the NVIDIA backend):
--   cuda.rdc=false : each .cu is self-contained (kernel + launcher in one
--                    translation unit); the device-link step would otherwise be
--                    silently skipped for the final shared library.
--   --fmad=false   : keep fp32 mul+add as two IEEE-rounded ops instead of one
--                    FMA, so device arithmetic stays bit-identical to the CPU
--                    reference (gcc -O3 on x86-64 has no FMA).
--                    NOTE: iXcc is Clang-based; if it rejects --fmad=false,
--                    replace it with `-Xcompiler -ffp-contract=off`.
--
-- The target Iluvatar device (e.g. BI150) is left to iXcc's default arch
-- detection. If the SDK requires an explicit arch, add a line like:
--   add_cuflags("-gencode arch=compute_XX,code=sm_XX", {force = true})
-- where XX is the CoreX compute capability for the target part.

local corex_home = os.getenv("COREX_HOME") or "/usr/local/corex"

target("llaisys-device-iluvatar")
    set_kind("static")
    add_deps("llaisys-utils")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    set_values("cuda.rdc", false)
    add_syslinks("ixcudart")
    add_includedirs(corex_home .. "/include")
    add_cuflags("--fmad=false", {force = true})
    add_cuflags("-Xcompiler -fPIC", {force = true})
    add_cuflags("-Xcompiler -fvisibility=hidden", {force = true})
    add_cuflags("-Xcompiler -Wno-unknown-pragmas", {force = true})
    add_defines("ENABLE_ILUVATAR_API")

    add_files("../src/device/iluvatar/*.cu")

    on_install(function (target) end)
target_end()

target("llaisys-ops-iluvatar")
    set_kind("static")
    add_deps("llaisys-tensor")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    set_values("cuda.rdc", false)
    add_syslinks("ixcudart")
    add_includedirs(corex_home .. "/include")
    add_cuflags("--fmad=false", {force = true})
    add_cuflags("-Xcompiler -fPIC", {force = true})
    add_cuflags("-Xcompiler -fvisibility=hidden", {force = true})
    add_cuflags("-Xcompiler -Wno-unknown-pragmas", {force = true})
    add_defines("ENABLE_ILUVATAR_API")

    add_files("../src/ops/*/iluvatar/*.cu")

    on_install(function (target) end)
target_end()
