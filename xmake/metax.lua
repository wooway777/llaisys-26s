-- xmake/metax.lua
-- MetaX (MXMACA) toolchain + device runtime / operator implementations.
--
-- mxcc is MXMACA's CUDA-compatible compiler and compiles .maca sources
-- natively. Register a "metax" toolchain that maps the c++ compiler to mxcc
-- and feed it the .maca files with {sourcekind = "cxx"}. The custom
-- core.tools.mxcc tool class (see xmake/modules/core/tools/mxcc.lua) stops
-- xmake from injecting "-x c++" for those files, which would make mxcc compile
-- .maca as plain host C++ and drop the device side.

-- MXMACA libs install under /usr/local/maca (or /opt/maca) on Linux; make them
-- findable by the host linker so -lmcruntime resolves when linking llaisys.
-- (The MXMACA runtime library is libmcruntime.so -- "mcr" = MACA Runtime.
--  There is no libmaca.so. A missing -L dir is ignored by ld, so we don't
--  guard these with os.exists -- same pattern as xmake/musa.lua.)
if is_plat("linux") then
    add_linkdirs("/usr/local/maca/lib", "/opt/maca/lib")
    add_rpathdirs("/usr/local/maca/lib", "/opt/maca/lib")
end

toolchain("metax")
    set_kind("standalone")
    set_homepage("https://www.metax-tech.com/")
    set_description("MetaX MXMACA toolkit (mxcc)")
    set_toolset("cxx", "mxcc")
    set_toolset("cc", "mxcc")
    set_toolset("ar", "ar")
toolchain_end()

-- MetaX device runtime
target("llaisys-device-metax")
    set_kind("static")
    add_deps("llaisys-utils")
    set_toolchains("metax")
    set_encodings("")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxxflags("-fPIC", "-Wno-unknown-pragmas", {force = true})
    end

    add_files("../src/device/metax/*.maca", {sourcekind = "cxx"})
    add_includedirs("../include", "../src", {public = true})
    add_syslinks("mcruntime")   -- MXMACA runtime library (libmcruntime.so)

    on_install(function (target) end)
target_end()

-- MetaX operator implementations
target("llaisys-ops-metax")
    set_kind("static")
    add_deps("llaisys-utils")
    add_deps("llaisys-tensor")
    set_toolchains("metax")
    set_encodings("")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxxflags("-fPIC", "-Wno-unknown-pragmas", {force = true})
    end

    add_files("../src/ops/**/metax/*.maca", {sourcekind = "cxx"})
    add_includedirs("../include", "../src", {public = true})
    add_syslinks("mcruntime")   -- MXMACA runtime library (libmcruntime.so)

    on_install(function (target) end)
target_end()
