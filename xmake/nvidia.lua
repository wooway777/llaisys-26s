target("llaisys-device-nvidia")
    set_kind("static")
    set_policy("build.cuda.devlink", true)
    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler=-fPIC", {force = true})
        add_culdflags("-Xcompiler=-fPIC", {force = true})
    end

    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    set_policy("build.cuda.devlink", true)
    add_deps("llaisys-tensor")
    add_links("cublas", {public = true})
    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler=-fPIC", {force = true})
        add_culdflags("-Xcompiler=-fPIC", {force = true})
    end

    local nvidia_op_files = os.files(path.join(os.projectdir(), "src/ops/*/nvidia/*.cu"))
    if #nvidia_op_files > 0 then
        add_files(nvidia_op_files)
    end

    on_install(function (target) end)
target_end()
