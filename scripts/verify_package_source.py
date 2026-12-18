"""Verify frozen application bytecode and embedded source hashes against this checkout."""
import json
from pathlib import Path
import types
from PyInstaller.archive.readers import CArchiveReader
from app.config import digest, resource_root
from scripts.release_paths import distribution_dir


def code_shape(c):
    def value(v):
        if isinstance(v, types.CodeType):
            return code_shape(v)
        if isinstance(v, tuple):
            return tuple(value(x) for x in v)
        return v
    return (c.co_code, c.co_exceptiontable, c.co_linetable, c.co_firstlineno,
            c.co_argcount, c.co_posonlyargcount, c.co_kwonlyargcount, c.co_flags,
            c.co_names, c.co_varnames, c.co_freevars, c.co_cellvars,
            tuple(value(v) for v in c.co_consts))


def main():
    root = resource_root()
    folder = distribution_dir()
    info = json.loads((folder/"_internal/build-info.json").read_text())
    mismatch = [p for p, h in info["application_sha256"].items() if digest(root/p) != h]
    assert not mismatch, f"Embedded source hashes mismatch: {mismatch}"
    archive = CArchiveReader(str(folder/"BearingDiagnostics.exe"))
    pyz_name = next(n for n in archive.toc if n.endswith(".pyz"))
    pyz = archive.open_embedded_archive(pyz_name)
    checked = []
    for file in sorted((root/"app").rglob("*.py")):
        parts = list(file.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        module = ".".join(parts)
        frozen = pyz.extract(module)
        current = compile(file.read_text(encoding="utf-8-sig"), frozen.co_filename, "exec", dont_inherit=True, optimize=0)
        assert code_shape(frozen) == code_shape(current), f"Frozen bytecode differs from current source: {module}"
        checked.append(module)
    result = {"exe_sha256": digest(folder/"BearingDiagnostics.exe"), "app_version": info["app_version"],
              "source_hashes_match": True, "frozen_bytecode_matches": checked}
    (root/"docs/package-source-check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
