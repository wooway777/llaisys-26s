-- NVIDIA CUDA device support
-- Included from xmake.lua when --nv-gpu=y is set (defines ENABLE_NVIDIA_API)

local cuda_dir = os.getenv("CUDA_PATH") or os.getenv("CUDA_HOME") or "/usr/local/cuda"

target("llaisys-device-nvidia")
    set_kind("static")
    set_languages("cxx17")
    add_rules("cuda")
    set_values("cuda.rdc", false)  -- 关闭 relocatable device code：避免 __cudaRegisterLinkedBinary undefined
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    add_includedirs(cuda_dir .. "/include")
    add_linkdirs(cuda_dir .. "/lib64")
    add_links("cudart")
    add_cuflags("-std=c++17", "-arch=sm_90a", "-Xcompiler=-fPIC")

    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

-- Attach the nvidia device library to the aggregate device target
target("llaisys-device")
    add_deps("llaisys-device-nvidia")
target_end()

target("llaisys-ops-cuda")
    set_kind("static")
    add_deps("llaisys-tensor")
    set_languages("cxx17")
    add_rules("cuda")
    set_values("cuda.rdc", false)
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end
    add_includedirs(cuda_dir .. "/include")
    add_cuflags("-std=c++17", "-arch=sm_90a", "-Xcompiler=-fPIC")
    add_files("../src/ops/*/nvidia/*.cu")
    on_install(function (target) end)
target_end()

target("llaisys-ops")
    add_deps("llaisys-ops-cuda")
target_end()
