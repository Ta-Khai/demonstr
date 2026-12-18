import importlib.metadata as md
from pathlib import Path
import shutil
from app.config import resource_root
from scripts.release_paths import distribution_dir


def main():
    root = resource_root()
    dest = distribution_dir()/"THIRD_PARTY"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("numpy", "scipy", "PyWavelets", "torch", "torchvision", "PySide6", "PySide6_Essentials", "shiboken6", "pyserial", "psutil", "pillow", "sympy", "networkx", "fsspec", "filelock", "jinja2", "MarkupSafe"):
        dist = md.distribution(name)
        sub = dest/name
        sub.mkdir(exist_ok=True)
        (sub/"METADATA.txt").write_text(dist.read_text("METADATA") or name, encoding="utf-8")
        for f in dist.files or []:
            if any(s in str(f).lower() for s in ("license", "copying", "notice")):
                source = Path(dist.locate_file(f))
                if source.is_file():
                    target = sub/str(f).replace("..", "_")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
    (dest/"REFERENCE_SOURCE.txt").write_text("Model architectures derive from the supplied project ZIP and the reviewed checkpoint implementation snapshot. See PROVENANCE.json for source revision/hashes and adapter scope. Historical training revision remains unknown. Reference source and original archive remain in the development workspace.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
