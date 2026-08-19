-- MetaX (MACA) GPU device support
-- Included from xmake.lua when --mx-gpu=y is set (defines ENABLE_METAX_API)
-- Compiles CUDA-style kernels (.cu) with MetaX's mxcc compiler.

local maca_dir = os.getenv("MACA_PATH") or "/opt/maca"
local mxcc_bin = maca_dir .. "/mxgpu_llvm/bin/mxcc"

-- Custom rule: compile .mxcu files with mxcc
rule("maca")
    set_extensions(".mxcu")
    set_sourcekinds("cxx")
    on_build_file(function (target, sourcefile, opt)
        local objectfile = opt.objectfile or target:objectfile(sourcefile)
        os.mkdir(path.directory(objectfile))
        local argv = {
            "-x", "maca",
            "-offload-arch", "native",
            "--maca-path=" .. maca_dir,
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-I", path.join(os.projectdir(), "include"),
            "-c", sourcefile,
            "-o", objectfile
        }
        os.execv(mxcc_bin, argv)
        target:add("objects", objectfile)
        return objectfile
    end)
rule_end()

target("llaisys-device-metax")
    set_kind("static")
    set_languages("cxx17")
    add_rules("maca")
    add_linkdirs(maca_dir .. "/lib")
    add_links("mcruntime", "mccompiler")
    add_files("../src/device/metax/*.mxcu", {sourcekind = "cxx"})
    on_install(function (target) end)
target_end()

-- Attach the metax device library to the aggregate device target
target("llaisys-device")
    add_deps("llaisys-device-metax")
target_end()

target("llaisys-ops-metax")
    set_kind("static")
    add_deps("llaisys-tensor")
    set_languages("cxx17")
    add_rules("maca")
    add_linkdirs(maca_dir .. "/lib")
    add_links("mcruntime", "mccompiler")
    add_files("../src/ops/*/metax/*.mxcu", {sourcekind = "cxx"})
    on_install(function (target) end)
target_end()

target("llaisys-ops")
    add_deps("llaisys-ops-metax")
target_end()
