-- xmake/modules/detect/tools/find_mxcc.lua
-- Locate the MetaX MXMACA compiler driver (mxcc).
-- Having this module registered lets xmake map the "mxcc" program name to the
-- custom core.tools.mxcc tool class.

import("lib.detect.find_program")
import("lib.detect.find_programver")

function main(opt)
    opt = opt or {}
    opt.norunfile = true
    local program = find_program(opt.program or "mxcc", opt)
    local version = nil
    if program and opt and opt.version then
        version = find_programver(program, opt)
    end
    return program, version
end