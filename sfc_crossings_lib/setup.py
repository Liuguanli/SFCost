from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ROOT = Path(__file__).resolve().parent
sources = sorted((ROOT / "csrc").glob("*.c"))
fingerprint = sha256()
for path in sorted((*sources, *(ROOT / "csrc").glob("*.h"),
                    ROOT / "pyproject.toml", ROOT / "setup.py")):
    fingerprint.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
    fingerprint.update(path.read_bytes())
SOURCE_SHA256 = fingerprint.hexdigest()


class C11Int128BuildExt(build_ext):
    """Use GCC/Clang on Windows because MSVC cl.exe lacks unsigned __int128."""

    def build_extension(self, ext):
        if sys.platform != "win32":
            super().build_extension(ext)
            return

        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError(
                "Building sfc_crossings._native on Windows requires 64-bit gcc or clang "
                "(supporting unsigned __int128) on PATH."
            )
        out_path = Path(self.get_ext_fullpath(ext.name))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        py_inc = sysconfig.get_path("include")
        ver_tag = f"python{sys.version_info.major}{sys.version_info.minor}"
        py_dll = Path(sys.base_prefix) / f"{ver_tag}.dll"
        py_libs = Path(sys.base_prefix) / "libs"
        cmd = [
            cc,
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-shared",
            "-DMS_WIN64",
            f'-DSFC_SOURCE_SHA256="{SOURCE_SHA256}"',
            f"-I{ROOT / 'csrc'}",
            f"-I{py_inc}",
            *[str(ROOT / s) for s in ext.sources],
        ]
        if "gcc" in Path(cc).name.lower():
            cmd.append("-static-libgcc")
        if py_dll.exists():
            cmd.append(str(py_dll))
        else:
            cmd.extend([f"-L{py_libs}", f"-l{ver_tag}"])
        cmd.extend(["-o", str(out_path)])
        subprocess.run(cmd, check=True)


setup(
    cmdclass={"build_ext": C11Int128BuildExt},
    ext_modules=[
        Extension(
            "sfc_crossings._native",
            sources=[path.relative_to(ROOT).as_posix() for path in sources],
            include_dirs=["csrc"],
            depends=[path.relative_to(ROOT).as_posix()
                     for path in (ROOT / "csrc").glob("*.h")],
            define_macros=[("SFC_SOURCE_SHA256", '"' + SOURCE_SHA256 + '"')],
            extra_compile_args=["-std=c11", "-Wall", "-Wextra"],
        )
    ],
)
