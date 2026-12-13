import ctypes
from ctypes import wintypes
import os
import sys

dbghelp = ctypes.windll.dbghelp
kernel32 = ctypes.windll.kernel32

SYMOPT_UNDNAME = 0x00000002
SYMOPT_DEFERRED_LOADS = 0x00000004
MAX_SYM_NAME = 2000

class SYMBOL_INFO(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", wintypes.ULONG),
        ("TypeIndex", wintypes.ULONG),
        ("Reserved", ctypes.c_uint64 * 2),
        ("Index", wintypes.ULONG),
        ("Size", wintypes.ULONG),
        ("ModBase", ctypes.c_uint64),
        ("Flags", wintypes.ULONG),
        ("Value", ctypes.c_uint64),
        ("Address", ctypes.c_uint64),
        ("Register", wintypes.ULONG),
        ("Scope", wintypes.ULONG),
        ("Tag", wintypes.ULONG),
        ("NameLen", wintypes.ULONG),
        ("MaxNameLen", wintypes.ULONG),
        ("Name", ctypes.c_char * MAX_SYM_NAME),
    ]

ENUM_CB = ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.POINTER(SYMBOL_INFO), wintypes.ULONG, ctypes.c_void_p)

dbghelp.SymSetOptions.argtypes = [wintypes.DWORD]
dbghelp.SymSetOptions.restype = wintypes.DWORD
dbghelp.SymInitialize.argtypes = [wintypes.HANDLE, ctypes.c_char_p, wintypes.BOOL]
dbghelp.SymInitialize.restype = wintypes.BOOL
dbghelp.SymLoadModuleEx.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
dbghelp.SymLoadModuleEx.restype = ctypes.c_uint64
dbghelp.SymEnumSymbols.argtypes = [wintypes.HANDLE, ctypes.c_uint64, ctypes.c_char_p, ENUM_CB, ctypes.c_void_p]
dbghelp.SymEnumSymbols.restype = wintypes.BOOL
dbghelp.SymCleanup.argtypes = [wintypes.HANDLE]
dbghelp.SymCleanup.restype = wintypes.BOOL

def dump_syms(dll_path, mask="*"):
    hproc = kernel32.GetCurrentProcess()
    dbghelp.SymSetOptions(SYMOPT_UNDNAME)
    if not dbghelp.SymInitialize(hproc, os.path.dirname(dll_path).encode(), False):
        raise OSError("SymInitialize failed")
    base = dbghelp.SymLoadModuleEx(hproc, None, dll_path.encode(), None, 0x10000000, 0, None, 0)
    if not base:
        dbghelp.SymCleanup(hproc)
        raise OSError(f"SymLoadModuleEx failed for {dll_path}")
    syms = []
    def cb(p_sym, sym_size, ctx):
        s = p_sym.contents
        name = s.Name[:s.NameLen].decode("utf-8", errors="replace")
        syms.append((s.Address - base, sym_size, s.Tag, name))
        return True
    cb_ptr = ENUM_CB(cb)
    dbghelp.SymEnumSymbols(hproc, base, mask.encode(), cb_ptr, None)
    dbghelp.SymCleanup(hproc)
    return syms

if __name__ == "__main__":
    mode = sys.argv[1]
    targets = sys.argv[2:]
    if mode == "hot":
        pats = ["simulate_inner", "solver_arrays", "solve_coherent_block_fields_dual", "effective_roughness", "PySmatrixContext", "bridge_producer_consumer"]
        for t in targets:
            dll = rf"D:\navette_rebench\{t}\release\_navette.dll"
            syms = dump_syms(dll)
            print(f"=== {t} ({len(syms)} syms) ===")
            for rva, sz, tag, name in sorted(syms):
                if any(p in name for p in pats):
                    print(f"  0x{rva:08x} (mod64={rva%64:2d}) sz={sz:6d} {name[:120]}")
    elif mode == "data":
        # Compare symbols in .data region (RVA >= 0x800000)
        res = {}
        for t in targets:
            dll = rf"D:\navette_rebench\{t}\release\_navette.dll"
            syms = dump_syms(dll)
            # Find symbols with RVA in .data (around 0x880000..0x900000)
            data_syms = [(rva, sz, name) for rva, sz, tag, name in syms if rva >= 0x880000 and rva < 0x900000]
            res[t] = data_syms
            print(f"=== {t}: {len(data_syms)} syms in 0x880000..0x900000 ===")
            for rva, sz, name in sorted(data_syms):
                if any(k in name.lower() for k in ["rayon", "mi_", "mimalloc", "pool", "registry", "thread", "lock", "global", "interlayer", "once"]):
                    print(f"  0x{rva:08x} (mod64={rva%64:2d}) sz={sz:5d} {name[:110]}")
        if len(targets) == 2:
            s0 = {name for _, _, name in res[targets[0]]}
            s1 = {name for _, _, name in res[targets[1]]}
            print(f"=== ONLY IN {targets[1]} ===")
            for rva, sz, name in sorted(res[targets[1]]):
                if name not in s0:
                    print(f"  0x{rva:08x} sz={sz:5d} {name[:110]}")
            print(f"=== ONLY IN {targets[0]} ===")
            for rva, sz, name in sorted(res[targets[0]]):
                if name not in s1:
                    print(f"  0x{rva:08x} sz={sz:5d} {name[:110]}")
