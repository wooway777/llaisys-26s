-- xmake/modules/detect/tools/find_mcc.lua
-- Locate the Moore Threads MUSA compiler driver (mcc).
-- Having this module registered lets xmake map the "mcc" program name to the
-- custom core.tools.mcc tool class.

import("lib.detect.find_program")
import("lib.detect.find_programver")

function main(opt)
    opt = opt or {}
    opt.norunfile = true
    local program = find_program(opt.program or "mcc", opt)
    local version = nil
    if program and opt and opt.version then
        version = find_programver(program, opt)
    end
    return program, version
end
