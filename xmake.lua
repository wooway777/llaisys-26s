add_rules("mode.debug", "mode.release")
set_encodings("utf-8")

add_includedirs("include")

-- ====== 构建系统结构 ======
-- 分层静态库（utils → device → core → tensor → ops）最后链接为单一共享库 libllaisys.so
-- 各 target 独立编译，修改某层只需重新编译该层及上层
-- device 层支持按设备拆分子库：CPU 始终编译，NVIDIA 由 --nv-gpu=y 控制开关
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

target("llaisys-utils")
    set_kind("static")

    set_languages("cxx17")
    set_warnings("all", "error") -- 全部警告视为编译错误
    if not is_plat("windows") then
        -- -fPIC：生成位置无关代码
        -- 静态库本身不需要PIC；但如果后续这个.a要链接进动态库(.so)，则静态库必须是-fPIC编译出来的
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

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    add_files("src/ops/*/*.cpp")

    on_install(function (target) end)
target_end()

target("llaisys-models")
    set_kind("static")
    add_deps("llaisys-ops")

    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
    end

    add_files("src/models/*/*.cpp")

    on_install(function (target) end)
target_end()

target("llaisys")
    set_kind("shared")
    add_deps("llaisys-utils")
    add_deps("llaisys-device")
    add_deps("llaisys-core")
    add_deps("llaisys-tensor")
    add_deps("llaisys-ops")
    add_deps("llaisys-models")

    if has_config("nv-gpu") then
        -- 共享库 target 自身也需要 CUDA 规则：
        -- libllaisys.so 链接了 llaisys-ops-nvidia / llaisys-device-nvidia 等
        -- 含 CUDA 目标文件的静态库，最终 .so 里会有 GPU 符号，必须由 nvcc 链接器
        -- 处理（否则报 "undefined symbol" 等 runtime 加载错误）。
        -- 不加 add_rules("cuda")：xmake 会用普通 ld 链接，跳过 cudart / cudadevrt。
        add_rules("cuda")
        -- 关闭 RDC（Relocatable Device Code）分离编译模式。
        -- 不关闭：xmake 默认开启 RDC，需要 cudadevrt 链接并做 device link，
        -- 跨 target 链接时容易出现 "redefinition of" 之类的错误。
        set_values("cuda.rdc", false)
        -- 显式链接 cudart 运行时库。
        -- 不加：链接可能通过（静态库不强制），但加载 .so 时报
        -- "undefined symbol" 等运行时符号缺失。
        add_syslinks("cudart")
    end

    set_languages("cxx17")
    set_warnings("all", "error")
    add_files("src/llaisys/*.cc")
    add_files("src/llaisys/models/*.cc")
    set_installdir(".")

    --  最终产物：libllaisys.so（或 .dll / .dylib）
    --  链接所有静态库，对外暴露 include/ 中 __export 标记的 C API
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