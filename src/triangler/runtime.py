"""Check JIT availability without importing a second Symbolica kernel."""

import os
import subprocess
import sys
from functools import cache


@cache
def jit_supported() -> bool:
    """Probe SymJIT's aligned heap allocation and executable-memory transition."""
    if os.name != "posix":
        return False
    probe = """
import ctypes, mmap, sys
libc = ctypes.CDLL(None, use_errno=True)
libc.posix_memalign.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_size_t]
libc.posix_memalign.restype = ctypes.c_int
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.mprotect.restype = ctypes.c_int
libc.free.argtypes = [ctypes.c_void_p]
address = ctypes.c_void_p()
if libc.posix_memalign(ctypes.byref(address), mmap.PAGESIZE, mmap.PAGESIZE):
    sys.exit(1)
result = libc.mprotect(address, mmap.PAGESIZE, mmap.PROT_READ | mmap.PROT_EXEC)
if result == 0:
    if libc.mprotect(address, mmap.PAGESIZE, mmap.PROT_READ | mmap.PROT_WRITE):
        sys.exit(1)
libc.free(address)
sys.exit(0 if result == 0 else 1)
"""
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, check=False
    )
    return result.returncode == 0
