"""Remove unused PyWavelets test/sample assets from this newly built distribution."""
from scripts.release_paths import distribution_dir


def main():
    folder = distribution_dir().resolve()
    package = folder/"_internal/pywt"
    candidates = []
    tests = package/"tests"
    if tests.exists():
        candidates.extend(p for p in tests.rglob("*") if p.is_file())
    data = package/"data"
    if data.exists():
        candidates.extend(p for p in data.rglob("*") if p.is_file() and p.suffix not in (".py", ".pyi"))
    for p in candidates:
        if not p.resolve().is_relative_to(package.resolve()) or not p.resolve().is_relative_to(folder):
            raise ValueError("Runtime trim escaped new distribution")
    for p in candidates:
        p.unlink()
    if tests.exists():
        for p in sorted((p for p in tests.rglob("*") if p.is_dir()), key=lambda p:len(p.parts), reverse=True):
            p.rmdir()
        tests.rmdir()
    print(f"Removed {len(candidates)} unused library test/sample assets; runtime extensions/modules retained")


if __name__ == "__main__":
    main()
