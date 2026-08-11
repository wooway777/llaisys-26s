local cuda_sdk = get_config("cuda") or os.getenv("CUDA_PATH")
local is_corex = cuda_sdk and os.isfile(path.join(cuda_sdk, "lib64", "libixml.so"))

if is_corex then
    toolchain("llaisys_corex")
        set_toolset("cxx", "clang@" .. path.join(os.projectdir(), "scripts", "corex-clang-wrapper.sh"))
        add_runenvs("LLAISYS_COREX_PATH", cuda_sdk)
    toolchain_end()

    rule("llaisys.corex.links")
        add_deps("cuda.env")
        after_load(function (target)
            local syslinks = {}
            for _, link in ipairs(target:get("syslinks") or {}) do
                if link ~= "cudadevrt" then
                    table.insert(syslinks, link)
                end
            end
            target:set("syslinks", syslinks)
        end)
    rule_end()
end

local function configure_cuda_target()
    set_languages("cxx17")
    set_warnings("all", "error")

    if is_corex then
        -- CoreX 4.4 的 nvcc 仅用于向构建系统报告 CUDA 兼容版本，真正的
        -- 设备编译器是 SDK 自带的 clang++。将 .cu 作为普通 C++ 源文件交给
        -- 包装器处理；Xmake 仍会自动加载 cuda.env，上面的后置规则会过滤
        -- CoreX SDK 不提供的 NVIDIA cudadevrt，且显式关闭 device-link。
        add_rules("llaisys.corex.links", "utils.inherit.links")
        set_toolchains("llaisys_corex")
        set_values("cuda.rdc", false)
        set_policy("build.cuda.devlink", false)
        set_values("cuda.build.devlink", false)
        add_cxflags("--cuda-path=" .. cuda_sdk, "-std=c++17", "-fPIC", {force = true})
        add_includedirs(path.join(cuda_sdk, "include"))
        add_linkdirs(path.join(cuda_sdk, "lib64"), {public = true})
        add_rpathdirs(path.join(cuda_sdk, "lib64"), {public = true})
    else
        add_rules("cuda")
        set_policy("build.cuda.devlink", false)
        set_values("cuda.rdc", false)
        set_values("cuda.build.devlink", false)
        if not is_plat("windows") then
            add_cuflags("--expt-relaxed-constexpr", "-Xcompiler=-fPIC")
        end
    end
end

target("llaisys-device-nvidia")
    set_kind("static")
    configure_cuda_target()

    if is_corex then
        add_files("../src/device/nvidia/*.cu", {sourcekind = "cxx"})
    else
        add_files("../src/device/nvidia/*.cu")
    end
    add_links("cudart", "cublas")

    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    configure_cuda_target()
    add_deps("llaisys-tensor")
    add_deps("llaisys-device-nvidia")

    if is_corex then
        add_files("../src/ops/*/nvidia/*.cu", {sourcekind = "cxx"})
    else
        add_files("../src/ops/*/nvidia/*.cu")
    end
    add_links("cudart", "cublas")

    on_install(function (target) end)
target_end()
