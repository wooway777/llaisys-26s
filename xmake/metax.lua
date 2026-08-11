local maca_path = os.getenv("MACA_PATH") or "/opt/maca"
local mxcc = path.join(maca_path, "mxgpu_llvm/bin/mxcc")
local gpu_dependency_patterns = {
    "include/**.h",
    "src/**.hpp",
    "src/device/nvidia/**.cu",
    "src/device/nvidia/**.cuh",
    "src/ops/**/nvidia/**.cu",
    "src/ops/nvidia/**.cuh",
    "src/ops/nvidia/**.maca",
}

rule("metax.build")
    set_extensions(".maca")
    on_buildcmd_file(function (target, batchcmds, sourcefile, opt)
        local objectfile = target:objectfile(sourcefile)
        table.insert(target:objectfiles(), objectfile)

        local argv = {
            "-c",
            "-x", "maca",
            "-offload-arch", "native",
            "--maca-path=" .. maca_path,
            "-std=c++17",
            "-fPIC",
            "-Wall",
            "-Werror",
            "-DENABLE_NVIDIA_API",
            "-DLLAISYS_PLATFORM_METAX",
            "-Iinclude",
            "-I" .. path.join(maca_path, "include"),
            "-O3",
            "-DNDEBUG",
        }
        table.insert(argv, sourcefile)
        table.insert(argv, "-o")
        table.insert(argv, objectfile)

        batchcmds:show_progress(opt.progress, "${color.build.object}compiling.metax %s", sourcefile)
        batchcmds:mkdir(path.directory(objectfile))
        batchcmds:vrunv(mxcc, argv)
        batchcmds:add_depfiles(sourcefile)
        for _, pattern in ipairs(gpu_dependency_patterns) do
            for _, depfile in ipairs(os.files(pattern)) do
                batchcmds:add_depfiles(depfile)
            end
        end
        batchcmds:set_depmtime(os.mtime(objectfile))
        batchcmds:set_depcache(target:dependfile(objectfile))
    end)
rule_end()

target("llaisys-device-nvidia")
    set_kind("static")
    set_languages("cxx17")
    add_rules("metax.build")
    add_files("../src/device/nvidia/metax_device.maca")
    add_linkdirs(path.join(maca_path, "lib"))
    add_links("mcblas", "mcruntime")
    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    add_deps("llaisys-tensor", "llaisys-device-nvidia")
    set_languages("cxx17")
    add_rules("metax.build")
    add_files("../src/ops/nvidia/metax_ops.maca")
    add_linkdirs(path.join(maca_path, "lib"))
    add_links("mcblas", "mcruntime")
    on_install(function (target) end)
target_end()
