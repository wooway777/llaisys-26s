-- 作业4：NVIDIA CUDA 平台构建配置（xmake f --nv-gpu=y 时启用）
-- 需要本机装有 CUDA Toolkit（nvcc 在 PATH 中，如 /usr/local/cuda/bin 或 conda 环境）。

-- 由 nvcc 所在路径推导 CUDA 根目录（/xx/bin/nvcc → /xx，例如 /usr/local/cuda 或 conda 环境根）。
-- 注意：xmake 配置脚本跑在受限沙箱里，不能用 os.iorun 执行命令，只能用环境变量 + 文件探测。
function _llaisys_cuda_dir()
    -- ① 显式指定：CUDA_PATH 环境变量（最可控）
    local p = os.getenv("CUDA_PATH")
    if p ~= nil and p ~= "" and os.isfile(p .. "/bin/nvcc") then
        return p
    end
    -- ② 常见安装路径
    for _, cand in ipairs({"/usr/local/cuda", "/opt/cuda", "/usr/cuda"}) do
        if os.isfile(cand .. "/bin/nvcc") then
            return cand
        end
    end
    -- ③ 从 PATH 里找 nvcc（conda 环境/自定义安装），/xx/bin/nvcc → 根目录 /xx
    local path = os.getenv("PATH") or ""
    for dir in path:gmatch("[^:]+") do
        if os.isfile(dir .. "/nvcc") then
            return dir:gsub("/bin$", "")
        end
    end
    -- 都找不到就退回默认，之后 nvcc 编译会失败并报清楚错误
    return "/usr/local/cuda"
end

-- CUDA 库目录：优先 lib64（常规安装），否则 lib（conda 环境）
function _llaisys_cuda_libdir()
    local dir = _llaisys_cuda_dir()
    if os.isdir(dir .. "/lib64") then
        return dir .. "/lib64"
    end
    return dir .. "/lib"
end

-- CUDA 运行时资源（nvidia_runtime_api.cu 等）
target("llaisys-device-nvidia")
    set_kind("static")
    add_deps("llaisys-utils")
    set_languages("cxx17")
    add_files("../src/device/nvidia/*.cu")
    add_includedirs(_llaisys_cuda_dir() .. "/include")
    set_toolchains("cuda")
    add_cuflags("-allow-unsupported-compiler")   -- 本机 gcc 比 nvcc 支持的新，需要放开版本检查
    add_cuflags("-Xcompiler=-fPIC")              -- 静态库要进最终 .so，必须位置无关
    on_install(function (target) end)
target_end()

-- 各算子的 CUDA 核函数（src/ops/*/nvidia/*.cu）
target("llaisys-ops-nvidia")
    set_kind("static")
    add_deps("llaisys-utils")
    set_languages("cxx17")
    add_files("../src/ops/*/nvidia/*.cu")
    add_includedirs(_llaisys_cuda_dir() .. "/include")
    set_toolchains("cuda")
    add_cuflags("-allow-unsupported-compiler")   -- 本机 gcc 比 nvcc 支持的新，需要放开版本检查
    add_cuflags("-Xcompiler=-fPIC")              -- 静态库要进最终 .so，必须位置无关
    on_install(function (target) end)
target_end()
