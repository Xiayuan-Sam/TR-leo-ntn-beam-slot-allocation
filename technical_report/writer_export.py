"""Single-use Linux Writer export via the stable LibreOfficeKit C interface."""
import ctypes as ffi
import os
from pathlib import Path
import sys


def export(docx, pdf):
    program = Path("/usr/lib/libreoffice/program")
    if not (program / "libmergedlo.so").exists():
        raise RuntimeError("Install LibreOffice Writer or build main.tex with Tectonic.")
    os.environ.update(HOME=str(pdf.parent), SAL_USE_VCLPLUGIN="svp", GSETTINGS_BACKEND="memory")
    ptr, string = ffi.c_void_p, ffi.c_char_p
    engine = ffi.CDLL(str(program / "libmergedlo.so"), mode=ffi.RTLD_GLOBAL)
    hook = engine.libreofficekit_hook_2
    hook.restype = ptr
    hook.argtypes = [string, string]
    office = hook(bytes(program), (pdf.parent / "kit-profile").as_uri().encode())
    if not office:
        raise RuntimeError("Could not initialize LibreOfficeKit")

    def call(obj, index, result_type, *args):
        # The stable class prefix starts with nSize, destroy, then load/saveAs.
        methods = ffi.cast(obj, ffi.POINTER(ffi.POINTER(ptr)))[0]
        fn = ffi.CFUNCTYPE(result_type, ptr, *([string] * len(args)))(methods[index])
        return fn(obj, *args)

    document = call(office, 2, ptr, docx.as_uri().encode())
    if not document or not call(document, 2, ffi.c_int, pdf.as_uri().encode(), b"pdf", None):
        raise RuntimeError(call(office, 3, string))


if __name__ == "__main__":
    export(*(Path(name).resolve() for name in sys.argv[1:]))
    # saveAs is synchronous. This isolated worker owns the entire office runtime.
    os._exit(0)
