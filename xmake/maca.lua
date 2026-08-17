-- MetaX (MACA) device support, enabled via `xmake f --mx-gpu=y --cuda=<sdk>`.
--
-- Assignment #4 requires two CUDA-like platforms. On a MetaX (MACA) host the
-- cu-bridge SDK (/opt/maca-<ver>/tools/cu-bridge) provides a CUDA-compatible
-- compiler driver (cucc) and cuda_runtime.h headers, so the SAME CUDA sources
-- as the NVIDIA platform (src/device/nvidia, src/ops/*/nvidia) compile and run
-- on MetaX hardware. This mirrors nvidia.lua with the MetaX-specific fixes:
--
--   * build.cuda.devlink=false  -- cucc .o files are self-contained
--     (cuda.rdc=false); the nvcc-only `-dlink` device-link step does not exist
--     in the MetaX toolchain.
--   * syslinks replaced         -- cucc host code links against the MACA
--     CUDA-compat runtime (libruntime_cu) instead of nvcc's static
--     cudadevrt/cudart_static, which are not shipped with the MetaX toolkit.
--
-- Build-host prerequisites:
--   * MACA toolkit at ${MACA_PATH:-/opt/maca} (mxcc driver, libruntime_cu)
--   * a cu-bridge SDK dir: copy ${MACA_PATH}/tools/cu-bridge somewhere
--     writable, then rename bin/cucc -> bin/nvcc so xmake's CUDA SDK probe
--     accepts it; pass that directory via `--cuda=<sdk>`.
--     (cucc resolves its own location to find conf.json / gomxccbin, so the
--     copy must keep the whole cu-bridge layout and be executed by its real
--     absolute path — symlinks break it.)

-- Shared MetaX on_config: replace the nvcc-only static runtime syslinks with
-- the MACA CUDA-compat runtime and point cucc at the toolkit/SDK paths.
local function apply_maca_links(target)
    -- cucc host code links against the MACA CUDA-compat runtime.
    target:set("syslinks", {"rt", "pthread", "dl"})
    local maca_path = os.getenv("MACA_PATH") or "/opt/maca"
    target:add("links", "runtime_cu")
    target:add("linkdirs", path.join(maca_path, "lib"))
    -- cucc locates the MACA toolkit and cu-bridge headers via these env vars.
    if os.getenv("MACA_PATH") == nil then
        os.setenv("MACA_PATH", maca_path)
    end
    if os.getenv("CUDA_PATH") == nil then
        os.setenv("CUDA_PATH", get_config("cuda") or "/opt/mx-cuda-sdk")
    end
end

target("llaisys-device-maca")
    set_kind("static")
    set_languages("cxx17")
    set_values("cuda.rdc", false)
    set_policy("build.cuda.devlink", false)
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler", "-fPIC", {force = true})
        add_cuflags("-std=c++17")
    end

    add_files("../src/device/nvidia/*.cu")

    on_config(apply_maca_links)

    on_install(function (target) end)
target_end()

target("llaisys-ops-maca")
    set_kind("static")
    set_languages("cxx17")
    set_values("cuda.rdc", false)
    set_policy("build.cuda.devlink", false)
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler", "-fPIC", {force = true})
        add_cuflags("-std=c++17")
    end

    add_files("../src/ops/*/nvidia/*.cu")

    on_config(apply_maca_links)

    on_install(function (target) end)
target_end()
