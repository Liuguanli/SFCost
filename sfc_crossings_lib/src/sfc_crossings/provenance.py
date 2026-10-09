"""Source and loaded-build checks for repository experiment snapshots."""

from hashlib import sha256
from pathlib import Path

from ._api import backend_info


def repository_source_names(root):
    root = Path(root).resolve()
    project = root / "sfc_crossings_lib"
    files = (
        project / "pyproject.toml", project / "setup.py",
        *sorted((project / "csrc").glob("*.c")),
        *sorted((project / "csrc").glob("*.h")),
        *sorted((project / "src/sfc_crossings").glob("*.py")),
    )
    if not all(path.is_file() for path in files) or not (project / "csrc/sfc_crossings.c").is_file():
        raise FileNotFoundError("expected sfc_crossings_lib sources under the repository root")
    return tuple(path.relative_to(root).as_posix() for path in files)


def repository_backend(root):
    root = Path(root).resolve()
    project = root / "sfc_crossings_lib"
    repository_source_names(root)
    fingerprint = sha256()
    files = sorted((
        *(project / "csrc").glob("*.c"), *(project / "csrc").glob("*.h"),
        project / "pyproject.toml", project / "setup.py",
    ))
    for path in files:
        fingerprint.update(path.relative_to(project).as_posix().encode() + b"\0")
        fingerprint.update(path.read_bytes())
    info = backend_info()
    if fingerprint.hexdigest() != info["source_sha256"]:
        raise RuntimeError(
            "Loaded SFC extension does not match repository C/build sources. "
            "Rebuild with: python -m pip install -e ./sfc_crossings_lib"
        )
    for name in ("__init__.py", "_api.py", "provenance.py"):
        if (Path(__file__).with_name(name).read_bytes()
                != (project / "src/sfc_crossings" / name).read_bytes()):
            raise RuntimeError("Installed SFC Python package differs from repository sources; reinstall it")
    return info
