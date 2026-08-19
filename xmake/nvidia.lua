-- NVIDIA device runtime / resources
target("llaisys-device-nvidia")
    set_kind("static")
    add_deps("llaisys-utils")

    set_policy("build.cuda.devlink", true)
    set_languages("cxx17")
    set_warnings("all", "error")
    add_cuflags("--std=c++17", {force = true})
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler=-fPIC", {force = true})
        -- make the device-link (gpucode) object PIC so it can be linked into a shared library
        add_culdflags("-Xcompiler=-fPIC", {force = true})
    end

    add_files("../src/device/nvidia/*.cu")
    add_includedirs("../include", "../src", {public = true})
    add_cugencodes("native")
    add_syslinks("cudart")

    on_install(function (target) end)
target_end()

-- NVIDIA operator implementations
target("llaisys-ops-nvidia")
    set_kind("static")
    add_deps("llaisys-utils")
    add_deps("llaisys-tensor")

    set_policy("build.cuda.devlink", true)
    set_languages("cxx17")
    set_warnings("all", "error")
    add_cuflags("--std=c++17", {force = true})
    add_cuflags("-rdc=true", {force = true})
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler=-fPIC", {force = true})
        -- make the device-link (gpucode) object PIC so it can be linked into a shared library
        add_culdflags("-Xcompiler=-fPIC", {force = true})
    end

    add_files("../src/ops/*/nvidia/*.cu")
    add_includedirs("../include", "../src", {public = true})
    add_cugencodes("native")
    add_syslinks("cudart")
    -- Optional accel libs:
    -- add_syslinks("cublas", "cudnn")

    on_install(function (target) end)
target_end()
