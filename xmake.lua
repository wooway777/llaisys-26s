add_rules("mode.debug", "mode.release")
set_encodings("utf-8")

add_includedirs("include")

-- CPU --
includes("xmake/cpu.lua")

-- NVIDIA --
option("nv-gpu")
    set_default(false)
    set_showmenu(true)
    set_description("Whether to compile implementations for Nvidia GPU")
option_end()

-- MetaX --
option("metax-gpu")
    set_default(false)
    set_showmenu(true)
    set_description("Whether to compile implementations for MetaX GPU")
option_end()

if has_config("nv-gpu") and has_config("metax-gpu") then
    raise("NVIDIA and MetaX backends use the same CUDA-compatible device slot and cannot be enabled together")
end

local is_corex = false
if has_config("nv-gpu") then
    if not get_config("cuda") and os.getenv("CUDA_PATH") then
        set_config("cuda", os.getenv("CUDA_PATH"))
    end

    local cuda_sdk = get_config("cuda") or os.getenv("CUDA_PATH")
    is_corex = cuda_sdk and os.isfile(path.join(cuda_sdk, "lib64", "libixml.so"))

    add_defines("ENABLE_NVIDIA_API")
    add_defines("LLAISYS_PLATFORM_NVIDIA")
    includes("xmake/nvidia.lua")
end

if has_config("metax-gpu") then
    add_defines("ENABLE_NVIDIA_API")
    add_defines("LLAISYS_PLATFORM_METAX")
    includes("xmake/metax.lua")
end

target("llaisys-utils")
    set_kind("static")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    add_files("src/utils/*.cpp")

    on_install(function (target) end)
target_end()


target("llaisys-device")
    set_kind("static")
    add_deps("llaisys-utils")
    add_deps("llaisys-device-cpu")
    if has_config("nv-gpu") or has_config("metax-gpu") then
        add_deps("llaisys-device-nvidia")
    end

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    add_files("src/device/*.cpp")

    on_install(function (target) end)
target_end()

target("llaisys-core")
    set_kind("static")
    add_deps("llaisys-utils")
    add_deps("llaisys-device")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    add_files("src/core/*/*.cpp")

    on_install(function (target) end)
target_end()

target("llaisys-tensor")
    set_kind("static")
    add_deps("llaisys-core")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    add_files("src/tensor/*.cpp")

    on_install(function (target) end)
target_end()

target("llaisys-ops")
    set_kind("static")
    add_deps("llaisys-ops-cpu")
    if has_config("nv-gpu") or has_config("metax-gpu") then
        add_deps("llaisys-ops-nvidia")
    end

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end
    
    add_files("src/ops/*/*.cpp")

    on_install(function (target) end)
target_end()

target("llaisys")
    set_kind("shared")
    add_deps("llaisys-utils")
    add_deps("llaisys-device")
    add_deps("llaisys-core")
    add_deps("llaisys-tensor")
    add_deps("llaisys-ops")

    if has_config("nv-gpu") or has_config("metax-gpu") then
        add_deps("llaisys-device-nvidia", "llaisys-ops-nvidia")
        add_links("llaisys-ops-nvidia", "llaisys-device-nvidia")
        add_linkorders("llaisys-ops", "llaisys-ops-nvidia",
                       "llaisys-device", "llaisys-device-nvidia")
    end

    set_languages("cxx17")
    set_warnings("all", "error")
    add_files("src/llaisys/*.cc")
    add_files("src/llaisys/models/*.cc")
    set_installdir(".")

    if has_config("nv-gpu") then
        if not is_corex then
            add_rules("cuda")
        end
        add_links("cudart", "cublas")
    end

    if has_config("metax-gpu") then
        add_linkdirs("/opt/maca/lib")
        add_links("mcblas", "mcruntime")
        add_rpathdirs("/opt/maca/lib")
    end

    
    after_install(function (target)
        -- copy shared library to python package
        print("Copying llaisys to python/llaisys/libllaisys/ ..")
        if is_plat("windows") then
            os.cp("bin/*.dll", "python/llaisys/libllaisys/")
        end
        if is_plat("linux") then
            os.cp("lib/*.so", "python/llaisys/libllaisys/")
        end
        if is_plat("macosx") then
            os.cp("lib/*.dylib", "python/llaisys/libllaisys/")
        end
    end)
target_end()