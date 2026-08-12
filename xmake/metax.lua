-- METAX / MXMACA backend template.
-- Copy this file to xmake/metax.lua, then keep your existing runtime fixes
-- and whole-archive link in the root xmake.lua target("llaisys").

local project_root = path.join(os.scriptdir(), "..")
local maca_path = os.getenv("MACA_PATH") or "/opt/maca"

target("llaisys-device-metax")
    set_kind("static")
    add_deps("llaisys-utils")

    set_languages("cxx17")
    set_warnings("all", "error")

    add_includedirs("../include", "../src", path.join(maca_path, "include"))
    add_files("../src/device/metax/*.cpp")

    add_linkdirs(path.join(maca_path, "lib"), {public = true})
    add_rpathdirs(path.join(maca_path, "lib"), {public = true})
    add_links("mcruntime", {public = true})

    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    on_install(function (target) end)
target_end()

target("llaisys-ops-metax")
    set_kind("static")
    add_deps("llaisys-tensor")

    on_build(function (target)
        local objdir = path.join(project_root, "build/metax")
        os.mkdir(objdir)

        local objs = {}
        local sources = os.files(path.join(project_root, "src/ops/*/metax/*_metax.cpp"))

        for _, src in ipairs(sources) do
            local name = path.basename(src)
            local obj = path.join(objdir, name .. ".o")
            table.insert(objs, obj)

            os.vrunv("mxcc", {
                "-x", "maca",
                "-std=c++17",
                "-c", src,
                "-o", obj,
                "--maca-path=" .. maca_path,
                "-I" .. path.join(project_root, "include"),
                "-I" .. path.join(project_root, "src"),
                "-I" .. path.join(maca_path, "include"),
                "-fPIC"
            })
        end

        local ar_args = {"rcs", target:targetfile()}
        for _, obj in ipairs(objs) do
            table.insert(ar_args, obj)
        end
        os.vrunv("ar", ar_args)
    end)

    on_install(function (target) end)
target_end()

target("llaisys-device")
    add_deps("llaisys-device-metax")
target_end()

target("llaisys-ops")
    add_deps("llaisys-ops-metax")
target_end()
