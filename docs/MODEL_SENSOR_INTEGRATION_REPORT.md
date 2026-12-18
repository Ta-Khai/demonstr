# Model / sensor configuration report

This report describes the current source configuration. It does not certify local weights, inference, hardware capture or model accuracy.

| Selection | Architecture | Manifest |
| --- | --- | --- |
| EXP0054 | Rig Extra Trees v1 | `rig_extra_trees_v1/manifest.json` |
| EXP0018 | ResNet18 | `selected/EXP0018.manifest.json` |
| EXP0058 | Zhou-CNN-ViT | `selected/EXP0058.manifest.json` |
| EXP0059 | WDCNN | `selected/EXP0059.manifest.json` |
| EXP0063 | Fca-ResNet34 | `selected/EXP0063.manifest.json` |

The default selection is EXP0054, backed by the existing Rig Extra Trees v1 manifest. Its original joblib and portable NumPy paths and SHA256 values remain unchanged. The runtime uses the portable forest without unpickling joblib.

The four DL selections retain their original weight paths and hashes. The shared transfer metadata includes only those four bundles and is hash-pinned by each DL manifest.

Model, signal and operational diagnostic text is available in Details. QC checks, prediction eligibility and recorded errors remain active.

Rig inference requires the existing calibration and a passing same-mount baseline. Validation remains limited to the scope recorded in each manifest.
