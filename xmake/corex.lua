-- 作业4（国产卡部分）：天垓 CoreX 平台构建配置（xmake f --corex-gpu=y 时启用）。
-- 天垓 CoreX SDK 装在 /usr/local/corex，提供与 CUDA 兼容的 clang++ 编译器：
--   以 -x ivcore 把 .cpp 当设备代码编译，--cuda-path 指向 SDK 根目录。
-- 源文件是 .cpp/.cuh（不像 NVIDIA 用 .cu），最终链接仍走 g++（.o 自带设备注册符号）。

local corex_root = "/usr/local/corex"
local corex_compiler = path.join(corex_root, "bin", "clang++")

local function configure_corex_target()
    set_kind("static")
    set_toolset("cxx", corex_compiler)
    set_languages("cxx17")
    set_warnings("all", "error")
    add_includedirs(path.join(corex_root, "include"))
    add_cxflags(
        "-x", "ivcore",
        "--cuda-path=" .. corex_root,
        "--offload-arch=native",
        "-fPIC",
        {force = true}
    )
    on_install(function (target) end)
end

-- 设备层：CoreX runtime API（corex_runtime_api.cpp 等）
target("llaisys-device-corex")
    configure_corex_target()
    add_files("../src/device/corex/*.cpp")
target_end()

-- 算子层：7 个算子的 CoreX 核函数
target("llaisys-ops-corex")
    configure_corex_target()
    add_deps("llaisys-tensor")
    add_deps("llaisys-device-corex")
    add_files("../src/ops/*/corex/*.cpp")
target_end()
