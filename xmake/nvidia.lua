-- NVIDIA CUDA implementation (enabled via: xmake f --nv-gpu=y)
--
-- Compiles two static libraries with nvcc:
--   * llaisys-device-nvidia: CUDA runtime API + per-device resources.
--   * llaisys-ops-nvidia:    naive CUDA kernels that bit-exactly mirror the
--                            CPU arithmetic in src/ops/<op>/cpu/.
--
-- Key build flags:
--   cuda.rdc=false  : each .cu is self-contained (kernel + launcher in one
--                     translation unit). xmake defaults -rdc=true, but the
--                     device-link step is silently skipped for the final shared
--                     library (it has no .cu of its own), which would leave
--                     undefined device symbols.
--   --fmad=false    : the host baseline is compiled without FMA contraction
--                     (gcc -O3, no -march), so nvcc must not contract
--                     mul+add into FMA either, or results diverge from the
--                     CPU reference in the last bit.
--   -gencode sm_120 : this machine's GPU (RTX 5070 Ti, CUDA 13.3).

target("llaisys-device-nvidia")
    set_kind("static")
    add_deps("llaisys-utils")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    set_values("cuda.rdc", false)
    add_syslinks("cudart")
    add_cuflags("-gencode arch=compute_120,code=sm_120", {force = true})
    add_cuflags("--fmad=false", {force = true})
    add_cuflags("-Xcompiler -fPIC", {force = true})
    add_cuflags("-Xcompiler -fvisibility=hidden", {force = true})
    add_cuflags("-Xcompiler -Wno-unknown-pragmas", {force = true})
    add_defines("ENABLE_NVIDIA_API")

    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    add_deps("llaisys-tensor")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    set_values("cuda.rdc", false)
    add_syslinks("cudart")
    add_cuflags("-gencode arch=compute_120,code=sm_120", {force = true})
    add_cuflags("--fmad=false", {force = true})
    add_cuflags("-Xcompiler -fPIC", {force = true})
    add_cuflags("-Xcompiler -fvisibility=hidden", {force = true})
    add_cuflags("-Xcompiler -Wno-unknown-pragmas", {force = true})
    add_defines("ENABLE_NVIDIA_API")

    add_files("../src/ops/*/nvidia/*.cu")

    on_install(function (target) end)
target_end()
