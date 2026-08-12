-- xmake/nvidia.lua
-- NVIDIA CUDA 后端构建规则

target("llaisys-device-nvidia")
    set_kind("static")
    add_deps("llaisys-utils")

    set_languages("cxx17")
    add_rules("cuda")
    -- 显式关闭 xmake 的 CUDA RDC（Relocatable Device Code）分离编译机制。
    -- 不关闭：xmake 默认 cuda.rdc=true，会用 -dc 编译 + -dlink 做 device 链接，
    -- 多 target 跨静态库合并时易出现 "redefinition of" / "duplicate"。
    set_values("cuda.rdc", false)

    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        -- 把 -fPIC 透传给 NVCC 背后的 host 编译器（gcc）。
        -- {force=true}：覆盖 xmake cuda 规则默认拼接的 -Xcompiler 行为，
        -- 避免 -fPIC 被拆成两个独立参数导致 NVCC 报 "unknown argument"。
        -- 不传 -fPIC：.a 链接进 libllaisys.so 时会报 "recompile with -fPIC"。
        add_cuflags("-Xcompiler -fPIC", {force = true})
        -- 强制 NVCC 禁用分离编译，生成独立自包含的 CUDA 目标文件。
        -- 与 set_values("cuda.rdc", false) 双保险：xmake 某些版本仍会注入 -dc，
        -- 这里直接把 -rdc=false 传给 NVCC，确保不做 device 侧重定位。
        add_cuflags("-rdc=false", {force = true})
    end

    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    add_deps("llaisys-utils")

    set_languages("cxx17")
    add_rules("cuda")
    -- 显式关闭 xmake 的 CUDA RDC 机制（理由同 llaisys-device-nvidia）
    set_values("cuda.rdc", false)

    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        -- 把 -fPIC 透传给 NVCC 背后的 host 编译器，{force=true} 覆盖默认拼接
        add_cuflags("-Xcompiler -fPIC", {force = true})
        -- 强制 NVCC 禁用分离编译，生成独立自包含的 CUDA 目标文件
        add_cuflags("-rdc=false", {force = true})
    end

    add_files("../src/ops/*/nvidia/*.cu")

    on_install(function (target) end)
target_end()