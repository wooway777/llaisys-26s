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

-- CoreX（天垓国产卡）--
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
        add_syslinks("cudart")                          -- 算子里用到的 cuda 运行时符号
        add_linkdirs(_llaisys_cuda_libdir())
    end
    if has_config("corex-gpu") then
        add_deps("llaisys-ops-corex")
        add_syslinks("cublas", "cudart")                -- linear 用到 cuBLAS
        add_linkdirs("/usr/local/corex/lib64")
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
    if has_config("nv-gpu") then
        add_syslinks("cudart")                          -- 最终共享库也要链接 CUDA 运行时
        add_linkdirs(_llaisys_cuda_libdir())
        -- CUDA 设备代码(核函数)的注册符号要靠 nvcc 的 device-link 阶段生成，
        -- g++ 直接链接会缺 __cudaRegisterLinkedBinary_*，所以最终链接改用 nvcc。
        set_toolset("sh", "nvcc")
        add_shflags("-shared")                          -- nvcc 作为 sh 工具时 xmake 不自动加，需手动
        add_shflags("-allow-unsupported-compiler")      -- 本机 gcc 太新，nvcc 链接同样要放开版本检查
    end
    if has_config("corex-gpu") then
        add_syslinks("cublas", "cudart")                -- CoreX 也是 CUDA 兼容，链接天垓的 cublas/cudart
        add_linkdirs("/usr/local/corex/lib64")
        add_rpathdirs("/usr/local/corex/lib64")         -- 运行时能找到天垓的 .so
    end

    set_languages("cxx17")
    set_warnings("all", "error")
    add_files("src/llaisys/*.cc")
    set_installdir(".")

    
    after_install(function (target)
        -- copy shared library to python package
        print("Copying llaisys to python/llaisys/libllaisys/ ..")
        if is_plat("windows") then
            os.cp("bin/*.dll", "python/llaisys/libllaisys/")
        end
        if is_plat("linux") then
            os.cp("lib/*.so", "python/llaisys/libllaisys/")
        end
    end)
target_end()