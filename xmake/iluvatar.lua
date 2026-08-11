local corex_home = os.getenv("COREX_HOME")
    or os.getenv("COREX_ROOT")
    or "/usr/local/corex"

local corex_compiler = path.join(corex_home, "bin", "clang++")
local corex_include = path.join(corex_home, "include")

local function configure_iluvatar_target()
    set_kind("static")
    set_languages("cxx17")

    -- Xmake schedules these files as C++, while CoreX Clang compiles
    -- them as Iluvatar device sources through "-x ivcore".
    set_toolset("cxx", corex_compiler)

    add_includedirs(
        path.join(os.projectdir(), "include"),
        corex_include
    )

    add_cxxflags(
        "-x", "ivcore",
        "-std=c++17",
        "--cuda-path=" .. corex_home,
        "--offload-arch=native",
        "-fPIC",
        {force = true}
    )

    on_install(function (target) end)
end

target("llaisys-device-iluvatar")
    configure_iluvatar_target()

    add_files("../src/device/iluvatar/*.cpp")
target_end()

target("llaisys-ops-iluvatar")
    configure_iluvatar_target()

    add_deps("llaisys-tensor")
    add_deps("llaisys-device-iluvatar")

    add_files("../src/ops/*/iluvatar/*.cpp")
target_end()
