import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = PROJECT_ROOT / "results" / "experiment_summary.csv"

# Keep one row per run. JSON columns preserve complete augmentation/imbalance configs.
FIELDS = [
    "experiment_id",
    "created_at",
    "model",
    "pretrained",
    "input_type",
    "active_sources",
    "split_mode",
    "seed",
    "window_size",
    "overlap",
    "image_size",
    "cwt_wavelet",
    "batch_size",
    "learning_rate",
    "epochs",
    "patience",
    "augmentation_enabled",
    "augmentation_config",
    "imbalance_method",
    "use_class_weights",
    "class_imbalance_config",
    "best_epoch",
    "best_train_loss",
    "best_train_accuracy",
    "best_val_loss",
    "best_val_accuracy",
    "checkpoint_path",
    "status",
    "evaluated_at",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "evaluation_results",
    "error",
]


def _read_rows():
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SUMMARY_PATH.exists():
        return []
    with SUMMARY_PATH.open("r", newline="", encoding="utf-8-sig") as f:
        old_rows = list(csv.DictReader(f))
    # Preserve old experiment rows when the schema gains new columns.
    return [{field: row.get(field, "") for field in FIELDS} for row in old_rows]


def _write_rows(rows):
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = SUMMARY_PATH.with_suffix(".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(SUMMARY_PATH)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True) if value is not None else "{}"


def create_experiment(
    model: str, input_type: str, seed: int, checkpoint_path: str, config: Optional[dict] = None
) -> str:
    rows = _read_rows()
    existing_ids = [
        int(row["experiment_id"].replace("EXP", "")) for row in rows if row.get("experiment_id", "").startswith("EXP")
    ]
    experiment_id = f"EXP{max(existing_ids, default=0) + 1:04d}"
    cfg = config or {}
    data = cfg.get("data", {})
    training = cfg.get("training", {})
    imbalance = training.get("class_imbalance", {}) or {}
    augmentation = training.get("augmentation", {}) or {}
    imbalance_method = imbalance.get("method", "weighted_loss" if training.get("use_class_weights", False) else "none")
    row = {field: "" for field in FIELDS}
    row.update(
        {
            "experiment_id": experiment_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "pretrained": cfg.get("model", {}).get("pretrained", ""),
            "input_type": input_type,
            "active_sources": _json(data.get("active_sources", [])),
            "split_mode": cfg.get("split", {}).get("mode", ""),
            "seed": seed,
            "window_size": data.get("window_size", ""),
            "overlap": data.get("overlap", ""),
            "image_size": data.get("image_size", ""),
            "cwt_wavelet": data.get("cwt", {}).get("wavelet", ""),
            "batch_size": training.get("batch_size", ""),
            "learning_rate": training.get("learning_rate", ""),
            "epochs": training.get("epochs", ""),
            "patience": training.get("patience", ""),
            "augmentation_enabled": any(v.get("enabled", False) for v in augmentation.values() if isinstance(v, dict)),
            "augmentation_config": _json(augmentation),
            "imbalance_method": imbalance_method,
            "use_class_weights": training.get("use_class_weights", False),
            "class_imbalance_config": _json(imbalance),
            "checkpoint_path": checkpoint_path,
            "status": "Training",
        }
    )
    rows.append(row)
    _write_rows(rows)
    return experiment_id


def update_experiment(experiment_id: str, updates: Dict[str, Any]) -> None:
    rows = _read_rows()
    for row in rows:
        if row["experiment_id"] == experiment_id:
            for key, value in updates.items():
                if key in FIELDS:
                    row[key] = value
            _write_rows(rows)
            return
    raise ValueError(f"Experiment not found: {experiment_id}")


def get_experiment(experiment_id: str) -> Dict[str, str]:
    for row in _read_rows():
        if row["experiment_id"] == experiment_id:
            return row
    raise ValueError(f"Experiment not found: {experiment_id}")
