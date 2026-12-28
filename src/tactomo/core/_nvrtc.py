"""Small, lazy NVRTC binding shared with the optional offline builder."""

import ctypes as ct
import os
import sys
from ctypes.util import find_library
from pathlib import Path

if __package__:
    from ._cuda_sources import NUFFT, OPTIONS, SOURCES, source_module
else:
    # tools/build_cuda_images.py runs without importing PyTorch or TacTomo.
    import runpy

    _catalog = runpy.run_path(str(Path(__file__).with_name("_cuda_sources.py")))
    source_module = _catalog["source_module"]
    SOURCES, OPTIONS, NUFFT = _catalog["SOURCES"], _catalog["OPTIONS"], _catalog["NUFFT"]


def _directories(major):
    # Match the CUDA major used by PyTorch in environments with both pip
    # layouts. CUDA 13 moved headers and libraries to a shared nvidia/cu13.
    layouts = {
        "13": ("nvidia/cu13", "nvidia/cuda_nvrtc"),
        "12": ("nvidia/cuda_nvrtc",),
    }
    for path in sys.path:
        if not path or not isinstance(path, str):
            continue
        for folder in (*layouts.get(major, layouts["13"]), "torch"):
            base = Path(path) / folder
            if os.name == "nt":
                yield base / "bin" / "x86_64"
                yield base / "bin"
            yield base / "lib"
    for variable in ("CUDA_PATH", "CUDA_HOME"):
        if root := os.environ.get(variable):
            base = Path(root)
            if os.name == "nt":
                yield base / "bin" / "x86_64"
                yield base / "bin"
            else:
                yield base / "lib64"
                yield base / "lib"


def find_nvrtc():
    torch_version = getattr(sys.modules.get("torch"), "version", None)
    major = (getattr(torch_version, "cuda", None) or "").split(".")[0]
    pattern = f"nvrtc64_{major}*.dll" if os.name == "nt" else f"libnvrtc.so.{major}*"
    for folder in _directories(major):
        for library in sorted(folder.glob(pattern)):
            if ".alt." not in library.name and library.is_file():
                return str(library.resolve())
    library = find_library("nvrtc")
    if library:
        return library
    if major in ("12", "13"):
        # Already-loaded DLLs and shared objects on PATH / LD_LIBRARY_PATH
        # need not have a development symlink or ldconfig registration.
        return f"nvrtc64_{major}0_0.dll" if os.name == "nt" else f"libnvrtc.so.{major}"
    raise RuntimeError("NVRTC is unavailable. Use nvidia-cuda-nvrtc-cu12 or nvidia-cuda-nvrtc (CUDA 13).")


class MissingBuiltins(RuntimeError):
    """An incomplete runtime installation, distinct from a source error."""


class NVRTC:
    def __init__(self, path=None):
        lib = self.lib = ct.CDLL(path or find_nvrtc())
        # NVRTC uses opaque program pointers and returns status codes. Declare
        # the complete ABI so ctypes cannot narrow a pointer to its default int.
        handle, string = ct.c_void_p, ct.c_char_p
        strings, ints = ct.POINTER(string), ct.POINTER(ct.c_int)
        lib.nvrtcGetErrorString.argtypes = (ct.c_int,)
        lib.nvrtcGetErrorString.restype = string
        lib.nvrtcVersion.argtypes = (ints, ints)
        lib.nvrtcGetNumSupportedArchs.argtypes = (ints,)
        lib.nvrtcGetSupportedArchs.argtypes = (ints,)
        lib.nvrtcCreateProgram.argtypes = (ct.POINTER(handle), string, string, ct.c_int, strings, strings)
        lib.nvrtcDestroyProgram.argtypes = (ct.POINTER(handle),)
        lib.nvrtcCompileProgram.argtypes = (handle, ct.c_int, strings)
        lib.nvrtcAddNameExpression.argtypes = (handle, string)
        lib.nvrtcGetLoweredName.argtypes = (handle, string, strings)
        for kind in ("PTX", "CUBIN", "ProgramLog"):
            getattr(lib, f"nvrtcGet{kind}Size").argtypes = (handle, ct.POINTER(ct.c_size_t))
            getattr(lib, f"nvrtcGet{kind}").argtypes = (handle, ct.POINTER(ct.c_char))
        major, minor = ct.c_int(), ct.c_int()
        self.check(self.lib.nvrtcVersion(ct.byref(major), ct.byref(minor)))
        self.version = f"{major.value}.{minor.value}"
        count = ct.c_int()
        self.check(self.lib.nvrtcGetNumSupportedArchs(ct.byref(count)))
        architectures = (ct.c_int * count.value)()
        self.check(self.lib.nvrtcGetSupportedArchs(architectures))
        self.supported = set(architectures)

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.nvrtcGetErrorString(status).decode())

    def read(self, program, kind):
        size = ct.c_size_t()
        self.check(getattr(self.lib, f"nvrtcGet{kind}Size")(program, ct.byref(size)))
        buffer = ct.create_string_buffer(size.value)
        self.check(getattr(self.lib, f"nvrtcGet{kind}")(program, buffer))
        return buffer.raw if kind == "CUBIN" else buffer.value

    def compile(self, module, source, target):
        """Compile one CUDA source and copy symbols before destroying its program."""
        program = ct.c_void_p()
        name = SOURCES[source_module(module)].encode()
        self.check(self.lib.nvrtcCreateProgram(ct.byref(program), source, name, 0, None, None))
        try:
            expressions = NUFFT if module == "mri/nufft" else ()
            for expr in expressions:
                self.check(self.lib.nvrtcAddNameExpression(program, expr.encode()))
            options = (*OPTIONS, f"--gpu-architecture={target}")
            args = (ct.c_char_p * len(options))(*(opt.encode() for opt in options))
            status = self.lib.nvrtcCompileProgram(program, len(args), args)
            if status:
                log = self.read(program, "ProgramLog").decode(errors="replace")
                error = self.lib.nvrtcGetErrorString(status).decode()
                if "failed to open" in log.lower() and "nvrtc-builtins" in log.lower():
                    raise MissingBuiltins(log)
                raise RuntimeError(f"{module} ({target}) failed to compile: {error}\n{log}")
            symbols = {}
            for expr in expressions:
                lowered = ct.c_char_p()
                self.check(self.lib.nvrtcGetLoweredName(program, expr.encode(), ct.byref(lowered)))
                symbols[expr] = lowered.value.decode()
            data = self.read(program, "CUBIN" if target.startswith("sm_") else "PTX")
            return data, symbols
        finally:
            self.check(self.lib.nvrtcDestroyProgram(ct.byref(program)))
