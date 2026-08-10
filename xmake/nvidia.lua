local function config_cuda_target()
    set_languages("cxx17")
    set_warnings("all", "error")

    add_includedirs("../include", "../src")

    -- Keep the generated code useful on common NVIDIA cards used in labs/CI.
    -- sm_86 matches RTX 30-series cards, including the local RTX 3060 Laptop GPU.
    add_cugencodes("sm_75", "sm_80", "sm_86", "compute_80")

    if is_plat("windows") then
        -- CUDA 12.0 only officially checks up to VS 2022, while xmake may detect
        -- a newer MSVC toolset on this machine. This keeps local builds unblocked.
        add_cuflags("-allow-unsupported-compiler", {force = true})
        add_cuflags("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH", {force = true})
        if is_mode("debug") then
            add_cuflags("-Xcompiler=/MDd", {force = true})
        else
            add_cuflags("-Xcompiler=/MD", {force = true})
        end
        add_cuflags("-Xcompiler=/utf-8", {force = true})
    else
        add_cuflags("-Xcompiler=-fPIC", {force = true})
    end
end

target("llaisys-device-nvidia")
    set_kind("static")
    config_cuda_target()

    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

local nvidia_op_files = os.files("../src/ops/*/nvidia/*.cu")
if #nvidia_op_files > 0 then
    target("llaisys-ops-nvidia")
        set_kind("static")
        add_deps("llaisys-tensor")
        config_cuda_target()

        add_files(nvidia_op_files)

        on_install(function (target) end)
    target_end()
end

target("llaisys-device")
    add_deps("llaisys-device-nvidia")
target_end()

if #nvidia_op_files > 0 then
    target("llaisys-ops")
        add_deps("llaisys-ops-nvidia")
    target_end()
end
