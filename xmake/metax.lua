local MACA_ROOT = os.getenv("MACA_PATH") or os.getenv("MACA_HOME") or os.getenv("MACA_ROOT") or "/opt/maca"

rule("maca")
    set_extensions(".maca")

    on_build_file(function (target, sourcefile)
        local objectfile = target:objectfile(sourcefile)
        os.mkdir(path.directory(objectfile))

        local mxcc = path.join(MACA_ROOT, "mxgpu_llvm/bin/mxcc")
        assert(os.isfile(mxcc), "MetaX compiler not found: " .. mxcc ..
               "; set MACA_PATH, MACA_HOME, or MACA_ROOT")

        local args = {
            "-x", "maca", "-c", sourcefile, "-o", objectfile,
            "--maca-path=" .. MACA_ROOT,
            "-O3", "-fPIC", "-Werror", "-std=c++17"
        }
        for _, includedir in ipairs(target:get("includedirs")) do
            table.insert(args, "-I" .. includedir)
        end
        for _, define in ipairs(target:get("defines")) do
            table.insert(args, "-D" .. define)
        end

        os.execv(mxcc, args)
        table.insert(target:objectfiles(), objectfile)
    end)
rule_end()

target("llaisys-device-metax")
    set_kind("static")
    set_languages("cxx17")
    set_warnings("all", "error")
    add_includedirs(MACA_ROOT .. "/include")
    add_linkdirs(MACA_ROOT .. "/lib", {public = true})
    add_links("mcruntime", {public = true})
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    add_files("../src/device/metax/*.cpp")

    on_install(function (target) end)
target_end()

target("llaisys-ops-metax")
    set_kind("static")
    add_deps("llaisys-tensor")
    set_languages("cxx17")
    set_warnings("all", "error")
    add_includedirs(MACA_ROOT .. "/include")
    add_linkdirs(MACA_ROOT .. "/lib", {public = true})
    add_links("mcblas", "mcruntime", {public = true})
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    -- Keep a native C++ object in this target. Xmake otherwise treats a static
    -- target containing only custom-rule .maca objects as non-linkable when it
    -- propagates dependencies to the final shared library.
    add_files("../src/ops/*/metax/*.cpp")
    local metax_op_files = os.files(path.join(os.projectdir(), "src/ops/*/metax/*.maca"))
    if #metax_op_files > 0 then
        add_files(metax_op_files, {rule = "maca"})
    end

    on_install(function (target) end)
target_end()
