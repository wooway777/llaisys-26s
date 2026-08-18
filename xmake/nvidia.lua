target("llaisys-device-nvidia")
    set_kind("static")
    add_values("cuda.build.devlink", true)
    set_languages("cxx17")

    add_files("../src/device/nvidia/*.cu")
    add_cugencodes("native")

    if is_plat("linux") then
        add_cuflags("-Xcompiler=-fPIC", {force = true})
        add_culdflags("-Xcompiler=-fPIC", {force = true})
    end

    add_links("cudart", {public = true})

    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    add_values("cuda.build.devlink", true)
    add_deps("llaisys-tensor")
    set_languages("cxx17")

    add_files("../src/ops/*/nvidia/*.cu")
    add_cugencodes("native")

    if is_plat("linux") then
        add_cuflags("-Xcompiler=-fPIC", {force = true})
        add_culdflags("-Xcompiler=-fPIC", {force = true})
    end

    add_links("cudart", "cublas", {public = true})

    on_install(function (target) end)
target_end()
