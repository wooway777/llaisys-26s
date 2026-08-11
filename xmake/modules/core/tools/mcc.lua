-- xmake/modules/core/tools/mcc.lua
-- Custom tool class for the Moore Threads MUSA compiler driver (mcc).
-- mcc is clang-based and nvcc-compatible; we inherit the clang tool class so
-- xmake knows how to build the command line, but override add_sourceflags() so
-- .mu sources are compiled in MUSA mode (-x musa) instead of the "-x c++" that
-- xmake injects when a file is forced to the cxx sourcekind.

inherit("core.tools.clang")

function add_sourceflags(self, sourcefile, fileconfig, target, targetkind)
    return "-x musa"
end
