from hashlib import sha256
from pathlib import Path

from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent
sources = sorted((ROOT / "csrc").glob("*.c"))
fingerprint = sha256()
for path in sorted((*sources, *(ROOT / "csrc").glob("*.h"),
                    ROOT / "pyproject.toml", ROOT / "setup.py")):
    fingerprint.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
    fingerprint.update(path.read_bytes())

setup(
    ext_modules=[
        Extension(
            "sfc_crossings._native",
            sources=[path.relative_to(ROOT).as_posix() for path in sources],
            include_dirs=["csrc"],
            depends=[path.relative_to(ROOT).as_posix()
                     for path in (ROOT / "csrc").glob("*.h")],
            define_macros=[("SFC_SOURCE_SHA256", '"' + fingerprint.hexdigest() + '"')],
            extra_compile_args=["-std=c11", "-Wall", "-Wextra"],
        )
    ],
)
