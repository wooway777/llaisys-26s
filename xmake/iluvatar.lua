rule("ivcore.build")
    set_extensions(".ivcore")
    on_buildcmd_file(function (target, batchcmds, sourcefile, opt)
        local objectfile = target:objectfile(sourcefile)
        table.insert(target:objectfiles(), objectfile)

        batchcmds:show_progress(
            opt.progress,
            "${color.build.object}compiling.ivcore %s",
            sourcefile)
        batchcmds:mkdir(path.directory(objectfile))
        batchcmds:vrunv("/usr/local/corex/bin/clang++", {
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-x", "ivcore",
            "-I/usr/local/corex/include",
            "-I" .. path.absolute("include"),
            "-I" .. path.absolute("src"),
            "-c", sourcefile,
            "-o", objectfile
        })
        batchcmds:add_depfiles(sourcefile)
        batchcmds:set_depmtime(os.mtime(objectfile))
        batchcmds:set_depcache(target:dependfile(objectfile))
    end)
rule_end()

target("llaisys-device-iluvatar")
    set_kind("static")
    add_deps("llaisys-utils")

    set_languages("cxx17")
    set_warnings("all", "error")
    add_cxflags("-fPIC", "-Wno-unknown-pragmas")

    add_includedirs("/usr/local/corex/include")
    add_linkdirs("/usr/local/corex/lib64", {public = true})
    add_syslinks("cudart", {public = true})
    add_files("../src/device/iluvatar/*.cpp")

    on_install(function (target) end)
target_end()
