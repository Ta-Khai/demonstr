"""Collect current torchvision's indirectly loaded native extensions.

The installed PyInstaller hook names legacy torchvision._C; this wheel loads
_C_stable via torch.ops.load_library instead. Keep the real wheel binaries.
"""
import importlib.util
from pathlib import Path
import shutil
from app.config import resource_root
from scripts.release_paths import distribution_dir


def main():
    package = Path(importlib.util.find_spec("torchvision").origin).parent
    dest = distribution_dir()/"_internal/torchvision"
    for p in package.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".pyd", ".dll"):
            target = dest/p.relative_to(package)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)


if __name__ == "__main__":
    main()
