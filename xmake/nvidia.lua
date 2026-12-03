local cuda_path = os.getenv("CUDA_PATH") or "/usr/local/cuda"

target("llaisys")
    add_rules("cuda")
    add_files("../src/device/nvidia/*.cu")
    add_files("../src/ops/*/nvidia/*.cu")
    add_cugencodes("native")
    if cuda_path then
        add_includedirs(path.join(cuda_path, "include"))
        if is_plat("windows") then
            add_linkdirs(path.join(cuda_path, "lib", "x64"))
            add_links("cudart")
            set_policy("check.auto_ignore_flags", false)
            add_cuflags("-Xcompiler", "/MD")
        else
            add_linkdirs(path.join(cuda_path, "lib64"))
            add_links("cudart")
        end
    end
target_end()
