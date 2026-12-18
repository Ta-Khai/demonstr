"""Report the current catalog and configuration; makes no runtime parity claims."""
from app.config import resource_root, load_json, digest


def main():
    root = resource_root()
    catalog = load_json(root / "configs/model/catalog.json")
    rows = []
    for entry in catalog["models"]:
        path = root / "configs/model" / entry["manifest"]
        manifest = load_json(path)
        if manifest.get("transfer_manifest"):
            transfer = path.parent / manifest["transfer_manifest"]
            if digest(transfer) != manifest["transfer_manifest_sha256"]:
                raise ValueError("Transfer manifest SHA256 mismatch")
        rows.append(f"| {entry['id']} | {manifest['architecture']} | `{entry['manifest']}` |")
    text = "\n".join([
        "# Model / sensor configuration report", "",
        "This report describes the current source configuration. It does not certify local weights, inference, hardware capture or model accuracy.", "",
        "| Selection | Architecture | Manifest |", "| --- | --- | --- |", *rows, "",
        "The default selection is EXP0054, backed by the existing Rig Extra Trees v1 manifest. Its original joblib and portable NumPy paths and SHA256 values remain unchanged. The runtime uses the portable forest without unpickling joblib.", "",
        "The four DL selections retain their original weight paths and hashes. The shared transfer metadata includes only those four bundles and is hash-pinned by each DL manifest.", "",
        "Model, signal and operational diagnostic text is available in Details. QC checks, prediction eligibility and recorded errors remain active.", "",
        "Rig inference requires the existing calibration and a passing same-mount baseline. Validation remains limited to the scope recorded in each manifest.", "",
    ])
    output = root / "docs/MODEL_SENSOR_INTEGRATION_REPORT.md"
    output.write_text(text, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
