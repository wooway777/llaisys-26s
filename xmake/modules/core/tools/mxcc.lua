-- xmake/modules/core/tools/mxcc.lua
-- Custom tool class for the MetaX MXMACA compiler driver (mxcc).
-- mxcc is LLVM/clang-based and nvcc-compatible; we inherit the gcc tool class
-- (not clang: clang's init() would inject -Qunused-arguments, which mxcc
-- rejects) so xmake builds a normal gcc-style command line. We override
-- add_sourceflags() so .maca sources are compiled in MXMACA mode (-x maca)
-- instead of the "-x c++" that xmake injects when a file is forced to the
-- cxx sourcekind. That injection makes mxcc treat .maca as plain host C++,
-- and blockIdx/threadIdx/<<<>>> all fail to compile.

inherit("core.tools.gcc")

function add_sourceflags(self, sourcefile, fileconfig, target, targetkind)
    local sourcekind = fileconfig.sourcekind
    if sourcekind == "cxx" and sourcefile:endswith(".maca") then
        return {"-x", "maca"}
    end
    local maps = {cc = "-x c", cxx = "-x c++"}
    return maps[sourcekind]
end