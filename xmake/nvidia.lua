target("llaisys-device-nvidia")
    set_kind("static")
    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas", {force = true})
    end

    add_files("../src/device/nvidia/*.cpp")
    add_includedirs("/usr/local/cuda/include")
    add_linkdirs("/usr/local/cuda/lib64")
    add_links("cudart")

    on_install(function (target) end)
target_end()


target("llaisys-ops-nvidia")
    set_kind("static")
    set_policy("build.cuda.devlink", true)
    add_deps("llaisys-tensor")
    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas", {force = true})
        add_cuflags("-Xcompiler=-fPIC", "--extended-lambda", "--expt-relaxed-constexpr")
        add_culdflags("-Xcompiler=-fPIC")
    end

    add_files("../src/ops/*/nvidia/*.cu")
    add_includedirs("../src", "../src/ops", "/usr/local/cuda/include")
    add_linkdirs("/usr/local/cuda/lib64")
    add_links("cudart")

    on_install(function (target) end)
target_end()
