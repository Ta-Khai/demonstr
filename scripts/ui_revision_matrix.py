import json
import subprocess
import sys
from app.config import resource_root


def main():
    root = resource_root()
    cases = []
    for screen in ("1366x768", "1920x1080"):
        for scale in (1., 1.25, 1.5):
            command = [sys.executable, "-m", "scripts.ui_revision_capture", "--screen", screen, "--scale", str(scale)]
            subprocess.run(command, check=True, cwd=root, timeout=90)
            folder = root/"docs/ui_revision"/f"{screen}_{round(scale*100)}"
            cases.append(json.loads((folder/"report.json").read_text()))
    (root/"docs/ui_revision/matrix.json").write_text(json.dumps({"cases": cases, "scope": "Six Qt offscreen simulations. Physical Windows scaling settings were not changed."}, indent=2))


if __name__ == "__main__":
    main()
