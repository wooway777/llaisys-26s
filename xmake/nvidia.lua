target("llaisys-device-nvidia")
    set_kind("static")
    set_languages("cxx17")
    set_warnings("all", "error")
    add_values("cuda.build.devlink", true)
    add_syslinks("cudart")
    add_culdflags("--cudart=shared", {force = true})
    if is_plat("windows") then
        if is_mode("debug") then
            set_runtimes("MDd")
            add_cuflags("--compiler-options=/MDd", {force = true})
        else
            set_runtimes("MD")
            add_cuflags("--compiler-options=/MD", {force = true})
        end
    end

    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    add_deps("llaisys-tensor")

    set_languages("cxx17")
    set_warnings("all", "error")
    add_values("cuda.build.devlink", true)
    add_syslinks("cudart")
    add_culdflags("--cudart=shared", {force = true})
    if is_plat("windows") then
        if is_mode("debug") then
            set_runtimes("MDd")
            add_cuflags("--compiler-options=/MDd", {force = true})
        else
            set_runtimes("MD")
            add_cuflags("--compiler-options=/MD", {force = true})
        end
    end

    add_files("../src/ops/*/nvidia/*.cu")

    on_install(function (target) end)
target_end()
