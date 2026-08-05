local musa_home = os.getenv("MUSA_HOME") or os.getenv("MUSA_PATH")
local musa_bin = musa_home and path.join(musa_home, "bin") or nil
local musa_include = musa_home and path.join(musa_home, "include") or nil
local musa_lib = musa_home and path.join(musa_home, "lib") or nil
local musa_lib64 = musa_home and path.join(musa_home, "lib64") or nil
local musa_compiler = musa_bin and path.join(musa_bin, "mcc") or "mcc"

toolchain("musa")
    set_kind("standalone")
    set_toolset("cc", musa_compiler)
    set_toolset("cxx", musa_compiler)
    set_toolset("ld", musa_compiler)
    set_toolset("sh", musa_compiler)
toolchain_end()

target("llaisys-device-moore")
    set_kind("static")
    set_toolchains("musa")
    set_languages("cxx17")

    add_cxxflags("-x", "musa", {force = true})
    if musa_include then
        add_includedirs(musa_include)
    end
    if musa_lib then
        add_linkdirs(musa_lib)
    end
    if musa_lib64 then
        add_linkdirs(musa_lib64)
    end
    add_syslinks("musart")

    add_files("../src/device/moore/*.cpp")

    on_install(function (target) end)
target_end()

target("llaisys-ops-moore")
    set_kind("static")
    add_deps("llaisys-tensor")
    set_toolchains("musa")
    set_languages("cxx17")

    add_cxxflags("-x", "musa", {force = true})
    if musa_include then
        add_includedirs(musa_include)
    end
    if musa_lib then
        add_linkdirs(musa_lib)
    end
    if musa_lib64 then
        add_linkdirs(musa_lib64)
    end
    add_syslinks("musart")

    add_files("../src/ops/*/moore/*.cpp")

    on_install(function (target) end)
target_end()
