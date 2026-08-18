local maca_path = os.getenv("MACA_PATH") or "/opt/maca"
local mxcc = path.join(maca_path, "mxgpu_llvm/bin/mxcc")

target("llaisys-device-maca")
    set_kind("static")
    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas", {force = true})
    end

    add_files("../src/device/maca/*.cpp")
    add_includedirs(path.join(maca_path, "include"), path.join(maca_path, "include/mcr"), path.join(maca_path, "include/common"))
    add_linkdirs(path.join(maca_path, "lib"), "/opt/mxdriver/lib")
    add_links("mcruntime")

    on_install(function (target) end)
target_end()

target("llaisys-ops-maca")
    set_kind("static")
    add_deps("llaisys-tensor")
    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas", "-x", "maca", "--maca-path=" .. maca_path, {force = true})
    end

    add_files("../src/ops/*/maca/*.cpp")
    add_includedirs("../src", "../src/ops", path.join(maca_path, "include"), path.join(maca_path, "include/mcr"), path.join(maca_path, "include/common"))
    add_linkdirs(path.join(maca_path, "lib"), "/opt/mxdriver/lib")
    add_links("mcruntime")

    on_install(function (target) end)
target_end()
