rule("metax.build")
    set_extensions(".maca")

    on_buildcmd_file(function (target, batchcmds, sourcefile, opt)
        local objectfile = target:objectfile(sourcefile)
        table.insert(target:objectfiles(), objectfile)

        batchcmds:show_progress(
            opt.progress,
            "${color.build.object}compiling.metax %s",
            sourcefile)

        batchcmds:mkdir(path.directory(objectfile))

        batchcmds:vrunv("/opt/maca/mxgpu_llvm/bin/mxcc", {
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-I/opt/maca/include",
            "-I/opt/maca/include/common",
            "-I" .. path.absolute("include"),
            "-I" .. path.absolute("src"),
            "-x", "maca",
            "-c", sourcefile,
            "-o", objectfile
        })

        batchcmds:add_depfiles(sourcefile)
        batchcmds:set_depmtime(os.mtime(objectfile))
        batchcmds:set_depcache(target:dependfile(objectfile))
    end)
rule_end()

target("llaisys-device-metax")
    set_kind("static")
    add_deps("llaisys-utils")

    set_languages("cxx17")
    set_warnings("all", "error")
    add_cxflags("-fPIC", "-Wno-unknown-pragmas")

    add_includedirs("/opt/maca/include")
    add_linkdirs("/opt/maca/lib", {public = true})
    add_syslinks("mcruntime", {public = true})

    add_files("../src/device/metax/*.cpp")

    on_install(function (target) end)
target_end()
