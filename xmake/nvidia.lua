target("llaisys-device-nvidia")
    set_kind("shared")
    add_rules("cuda")
    add_cugencodes("native")
    set_languages("cxx17")
    if not is_plat("windows") then
        add_cflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("--compiler-options=-fPIC")
    end
    add_syslinks("cudart")

    -- NOTE: xmake's cuda rule compiles with -rdc=true, which requires a device
    -- link step. Device linking is only performed for binary/shared targets,
    -- so this target must be a shared library (not static).
    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

-- CUDA operators
target("llaisys-ops-nvidia")
    set_kind("shared")
    add_rules("cuda")
    add_cugencodes("native")
    set_languages("cxx17")
    if not is_plat("windows") then
        add_cflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("--compiler-options=-fPIC")
    end
    add_syslinks("cudart", "cublas")

    -- Shared (not static) for the same reason as llaisys-device-nvidia:
    -- xmake only performs the required cuda device-link step on shared/binary targets.
    add_files("../src/ops/*/nvidia/*.cu")

    on_install(function (target) end)
target_end()
