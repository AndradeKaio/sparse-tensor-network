#!/usr/bin/env python3

import ctypes
import os
import signal
import sys

cmd = sys.argv[1:]
if not cmd:
    sys.exit("memwrap: no command")

pid = os.fork()
if pid == 0:
    try:
        os.setpgrp()
    except OSError:
        pass
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)
    except Exception:
        pass
    if os.getppid() == 1:
        os._exit(1)
    try:
        os.execvp(cmd[0], cmd)
    except OSError as e:
        os.write(2, f"memwrap: exec failed: {e}\n".encode())
        os._exit(127)


def _term(_sig, _frm):
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    os._exit(143)


signal.signal(signal.SIGTERM, _term)
signal.signal(signal.SIGINT, _term)

_, status, ru = os.wait4(pid, 0)
sys.stderr.write(f"__MEM_KB__ {ru.ru_maxrss}\n")
sys.stderr.flush()
sys.exit(os.waitstatus_to_exitcode(status))
