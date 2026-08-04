target("llaisys-device-nvidia")
    set_kind("static")
    set_languages("cxx17")
    set_warnings("all", "error")

    add_files("../src/device/nvidia/*.cu")

    -- Add CUDA SDK includes and libraries
    add_includedirs("/usr/local/cuda/include", {public = true})
    add_linkdirs("/usr/local/cuda/lib64", {public = true})
    add_links("cudart", {public = true})

    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    add_deps("llaisys-tensor")
    set_languages("cxx17")
    set_warnings("all", "error")

    add_files("../src/ops/*/nvidia/*.cu")

    add_includedirs("/usr/local/cuda/include", {public = true})
    add_linkdirs("/usr/local/cuda/lib64", {public = true})
    add_links("cudart", {public = true})

    on_install(function (target) end)
target_end()
