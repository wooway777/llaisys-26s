-- xmake/musa.lua
-- MUSA (Moore Threads) toolchain + device runtime / operator implementations.
--
-- mcc is nvcc-compatible and compiles .mu sources natively. We register a small
-- "musa" toolchain that maps the c++ compiler to mcc and feed it the .mu files
-- with {sourcekind = "cxx"}, so xmake reuses the standard c++ compile/archive
-- machinery without pulling in the CUDA SDK rules (which would require nvcc).

-- MUSA libs install under /usr/local/musa on Linux; make them findable by the
-- host linker so -lmusart / -lmublas resolve when linking llaisys.
if is_plat("linux") then
    add_linkdirs("/usr/local/musa/lib")
end

toolchain("musa")
    set_homepage("https://www.mthreads.com/")
    set_description("Moore Threads MUSA toolkit (mcc)")
    set_toolset("cxx", "mcc")
    set_toolset("cc", "mcc")
    set_toolset("ar", "ar")
toolchain_end()

-- MUSA device runtime
target("llaisys-device-musa")
    set_kind("static")
    add_deps("llaisys-utils")
    set_toolchains("musa")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxxflags("-fPIC", "-Wno-unknown-pragmas", {force = true})
    end

    add_files("../src/device/musa/*.mu", {sourcekind = "cxx"})
    add_includedirs("../include", "../src", {public = true})
    add_syslinks("musart")   -- MUSA runtime library

    on_install(function (target) end)
target_end()

-- MUSA operator implementations
target("llaisys-ops-musa")
    set_kind("static")
    add_deps("llaisys-utils")
    add_deps("llaisys-tensor")
    set_toolchains("musa")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxxflags("-fPIC", "-Wno-unknown-pragmas", {force = true})
    end

    add_files("../src/ops/*/musa/*.mu", {sourcekind = "cxx"})
    add_includedirs("../include", "../src", {public = true})
    add_syslinks("musart")   -- MUSA runtime library
    -- Optional accel libs (e.g. muBLAS for linear):
    add_syslinks("mublas")

    on_install(function (target) end)
target_end()
