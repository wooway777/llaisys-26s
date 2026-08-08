-- NVIDIA / CUDA device support (enabled via `xmake f --nv-gpu=y`).
-- Mirrors cpu.lua: one static lib per layer that owns the .cu sources.
--
-- cuda.rdc=false keeps nvcc in the default (non-relocatable) device code mode:
-- each .cu is self-contained, so no separate `-dlink` device-link step is needed
-- when the .cu static libraries are later linked into the shared `llaisys` lib.

target("llaisys-device-nvidia")
    set_kind("static")
    set_languages("cxx17")
    set_values("cuda.rdc", false)
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler", "-fPIC", {force = true})
        add_cuflags("-std=c++17")
    end

    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

target("llaisys-ops-nvidia")
    set_kind("static")
    set_languages("cxx17")
    set_values("cuda.rdc", false)
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler", "-fPIC", {force = true})
        add_cuflags("-std=c++17")
    end

    add_files("../src/ops/*/nvidia/*.cu")

    on_install(function (target) end)
target_end()
