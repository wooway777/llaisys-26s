
option("nv-vendor")
    set_default("auto")
    set_showmenu(true)
    set_values("auto", "corex", "nvcc", "musa", "maca")
    set_description("CUDA-like vendor to build for (default: auto-detect)")
option_end()

local COREX_HOME = os.getenv("COREX_HOME") or "/usr/local/corex"
local MACA_HOME = os.getenv("MACA_PATH") or os.getenv("MACA_HOME") or "/opt/maca"
local CUCC_HOME = os.getenv("CUCC_PATH") or path.join(MACA_HOME, "tools", "cu-bridge")
local MUSA_HOME = os.getenv("MUSA_HOME") or "/usr/local/musa"

local function detect_vendor()
    local forced = get_config("nv-vendor")
    if forced and forced ~= "auto" then
        return forced
    end
    if os.isdir(COREX_HOME) and os.isfile(path.join(COREX_HOME, "bin", "clang++")) then
        return "corex"
    end
    if os.isfile(path.join(CUCC_HOME, "bin", "cucc")) then
        return "maca"
    end
    if os.isdir(MUSA_HOME) then
        return "musa"
    end
    return "nvcc"
end

local VENDOR = detect_vendor()


local STRIP_SYSLINKS = {cudadevrt = true, cudart_static = true}
local function strip_cuda_env_syslinks(target)
    local syslinks = target:get("syslinks")
    if syslinks then
        local kept = {}
        for _, link in ipairs(syslinks) do
            if not STRIP_SYSLINKS[link] then
                table.insert(kept, link)
            end
        end
        target:set("syslinks", kept)
    end
end


local function add_cu_compile_rule(rulename, driver, extra_flags)
    rule(rulename)
        set_extensions(".cu")
        on_build_file(function (target, sourcefile, opt)
            import("core.project.depend")
            local objectfile = target:objectfile(sourcefile)
            table.insert(target:objectfiles(), objectfile)
            depend.on_changed(function ()
                os.mkdir(path.directory(objectfile))
                local args = {"-c", "-O2", "-fPIC", "-std=c++17"}
                for _, flag in ipairs(extra_flags) do
                    table.insert(args, flag)
                end
                table.insert(args, "-I")
                table.insert(args, path.absolute("include", os.projectdir()))
                table.insert(args, "-o")
                table.insert(args, objectfile)
                table.insert(args, sourcefile)
                os.execv(driver, args)
            end, {files = sourcefile})
        end)
    rule_end()
end

if VENDOR == "corex" then
  
    add_cu_compile_rule("ivcore.cu", path.join(COREX_HOME, "bin", "clang++"), {
        "-x", "ivcore",
        "--cuda-gpu-arch=ivcore11",
        "-I", path.join(COREX_HOME, "include")})
elseif VENDOR == "maca" then
    add_cu_compile_rule("maca.cu", path.join(CUCC_HOME, "bin", "cucc"), {
        "-x", "cu",
        "-I", path.join(CUCC_HOME, "include")})
elseif VENDOR == "musa" then
        raise("nv-vendor 'musa' SDK detected but its build rule is not implemented yet.\n" ..
          "      Fill in the extension block in xmake/nvidia.lua (search for EXTENSION POINT).")
end

local function add_nvidia_target(name, fileglob, libs)
    target(name)
        set_kind("static")
        add_deps("llaisys-utils")
        set_languages("cxx17")
        set_warnings("all", "error")

        add_files(fileglob)
        add_values("cuda.rdc", false)
        add_defines("LLAISYS_CUDA_VENDOR_" .. VENDOR:upper())

        if VENDOR == "corex" then
            add_rules("ivcore.cu")
            add_links(table.unpack(libs))
            add_linkdirs(path.join(COREX_HOME, "lib64"))
            add_rpathdirs(path.join(COREX_HOME, "lib64"))
            on_config(strip_cuda_env_syslinks)
        elseif VENDOR == "maca" then
            add_rules("maca.cu")
            add_links(table.unpack(libs))
            add_linkdirs(path.join(MACA_HOME, "lib"))
            add_rpathdirs(path.join(MACA_HOME, "lib"))
            on_config(strip_cuda_env_syslinks)
        elseif VENDOR == "nvcc" then
            if not is_plat("windows") then
                add_cuflags("-Xcompiler -fPIC")
            end
            add_cugencodes("native")
            add_links(table.unpack(libs))
        else
            raise("no build rule for nv-vendor '" .. VENDOR .. "'")
        end

        on_install(function (target) end)
    target_end()
end

local devlibs = {"cudart"}
local oplibs = {"cublas", "cudart"}
if VENDOR == "maca" then
    devlibs = {"runtime_cu", "mcruntime"}
    oplibs = {"mcblas", "runtime_cu", "mcruntime"}
end

add_nvidia_target("llaisys-device-nvidia", "../src/device/nvidia/*.cu", devlibs)
add_nvidia_target("llaisys-ops-nvidia", "../src/ops/*/nvidia/*.cu", oplibs)
