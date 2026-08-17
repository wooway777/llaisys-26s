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

if has_config("nv-gpu") then
    add_defines("ENABLE_NVIDIA_API")
    includes("xmake/nvidia.lua")
end

-- MetaX (曦云 C500) --
option("mx-gpu")
    set_default(false)
    set_showmenu(true)
    set_description("Whether to compile implementations for MetaX GPU (native MXMACA)")
option_end()

if has_config("mx-gpu") then
    add_defines("ENABLE_METAX_API")
    includes("xmake/metax.lua")
end

-- Iluvatar CoreX (天数智芯) --
option("corex-gpu")
    set_default(false)
    set_showmenu(true)
    set_description("Whether to compile implementations for Iluvatar CoreX GPU")
option_end()

if has_config("corex-gpu") then
    add_defines("ENABLE_COREX_API")
    includes("xmake/corex.lua")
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
    if has_config("nv-gpu") then
        add_deps("llaisys-device-nvidia")
    end
    if has_config("mx-gpu") then
        add_deps("llaisys-device-metax")
    end
    if has_config("corex-gpu") then
        add_deps("llaisys-device-corex")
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
    if has_config("nv-gpu") then
        add_deps("llaisys-ops-nvidia")
    end
    if has_config("mx-gpu") then
        add_deps("llaisys-ops-metax")
    end
    if has_config("corex-gpu") then
        add_deps("llaisys-ops-corex")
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

    if has_config("mx-gpu") then
        add_deps("llaisys-device-metax")
        add_deps("llaisys-ops-metax")
    end

    if has_config("corex-gpu") then
        local corex_root = os.getenv("COREX_HOME") or os.getenv("COREX_ROOT") or "/usr/local/corex"
        add_deps("llaisys-device-corex")
        add_deps("llaisys-ops-corex")
        add_linkdirs(path.join(corex_root, "lib64"))
        add_rpathdirs(path.join(corex_root, "lib64"))
        add_syslinks("cublas", "cudart")
    end

    set_languages("cxx17")
    set_warnings("all", "error")
    add_files("src/llaisys/*.cc")
    add_files("src/models/*/*.cpp")
    set_installdir(".")

    
    after_build(function (target)
        -- copy shared library to python package
        print("Copying llaisys to python/llaisys/libllaisys/ ..")
        os.cp(target:targetfile(), "python/llaisys/libllaisys/")
    end)
target_end()
