import argparse
import copy
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import yaml

# Allow both `python src/evaluate.py` and `python -m src.evaluate` (sibling modules live in src/).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import setup_system, setup_logger
from models import build_model
from data_loader import get_test_dataloader, get_val_dataloader
from data_ready import ensure_processed
from experiment_tracker import get_experiment, update_experiment
from val_noise import val_condition_names

logger = logging.getLogger(__name__)


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def evaluate_on_loader(model, data_loader, device):
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)

            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    return compute_metrics(
        np.array(all_targets),
        np.array(all_preds),
    )


def get_evaluation_conditions(config):
    eval_cfg = config.get("evaluation", {})

    snr_list = eval_cfg.get(
        "snr_db_list",
        [0, -2, -4, -6, -8, -10, -12],
    )

    nonstat_cfg = eval_cfg.get(
        "nonstationary",
        {"enabled": True, "snr_base_db": -8},
    )

    conditions = ["clean"]

    for snr in snr_list:
        conditions.append(f"snr_{snr}")

    if nonstat_cfg.get("enabled", True):
        base_snr = int(nonstat_cfg.get("snr_base_db", -8))
        conditions.append(f"nonstat_{base_snr}")

    return conditions


def evaluate_val_conditions(config, model, device):
    """Evaluate on the VALIDATION files: clean + AWGN at evaluation.val_snr_db_list (noise seed != test seed).

    Used only to choose between configurations. Returns {condition: metrics}."""
    results = {}
    for condition in val_condition_names(config):
        logger.info("Evaluating VAL condition: %s", condition)
        loader = get_val_dataloader(config, condition=condition)
        metrics = evaluate_on_loader(model, loader, device)
        results[condition] = metrics
        logger.info(
            "VAL %s | Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f",
            condition,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )
    return results


SELECTION_METRIC = "f1"  # macro-F1: accuracy rewards collapsing onto the majority class (OR) at low SNR


def selection_score(val_results, metric: str = SELECTION_METRIC):
    """Selection score = mean Val macro-F1 over clean + every noisy Val condition (0..1; x100 = percentage points)."""
    return float(np.mean([m[metric] for m in val_results.values()]))


def save_val_results(results_dir, val_results):
    """Write val_summary_metrics.csv + val_detailed_metrics.json (incl. the selection score)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    score = selection_score(val_results)
    accuracy = selection_score(val_results, "accuracy")
    rows = [{"condition": c, **m} for c, m in val_results.items()]
    pd.DataFrame(rows).to_csv(results_dir / "val_summary_metrics.csv", index=False)
    payload = {
        "selection_metric": "macro_f1",
        "selection_score": score,
        "selection_accuracy": accuracy,
        "conditions": list(val_results),
        "metrics": val_results,
    }
    with open(results_dir / "val_detailed_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
    logger.info(
        "VAL selection score (mean macro-F1 over %d conditions) = %.4f | mean accuracy = %.4f",
        len(val_results), score, accuracy,
    )
    return score, accuracy


def evaluation_stages(run_val, run_test):
    """Processed-data stages needed by an evaluation run (trainval = clean validation arrays)."""
    stages = []
    if run_test:
        stages.append("test")
    if run_val:
        stages += ["trainval", "valnoise"]
    return tuple(stages)


def load_checkpoint(model, checkpoint_path, device):
    try:
        state_dict = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        state_dict = torch.load(
            checkpoint_path,
            map_location=device,
        )

    model.load_state_dict(state_dict)

    return model


def _torch_load_checkpoint(checkpoint_path, device):
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:  # old torch without weights_only
        return torch.load(checkpoint_path, map_location=device)
    except Exception as exc:  # e.g. numpy scalars pickled inside the metadata
        logger.warning(
            "weights_only load failed (%s); retrying with weights_only=False "
            "(only do this for files you trained yourself).",
            exc,
        )
        return torch.load(checkpoint_path, map_location=device, weights_only=False)


def split_checkpoint(ck):
    """Return (state_dict, meta). Accepts a plain state_dict or the Kaggle notebook dict
    {"state_dict", "model", "input_type", "num_classes", "best_epoch", ...}."""
    if isinstance(ck, dict) and isinstance(ck.get("state_dict"), dict):
        return ck["state_dict"], {k: v for k, v in ck.items() if k != "state_dict"}
    return ck, {}


def load_state_dict_flexible(model, state_dict):
    """Load a state_dict whose keys may differ from the repo model by a 'backbone.' prefix
    (Kaggle notebook uses bare torchvision models; repo wraps them in TorchvisionBackbone).
    Keys and shapes are verified before loading. Returns the mapping that worked."""
    model_sd = model.state_dict()
    candidates = [
        ("as-is", dict(state_dict)),
        ("add 'backbone.' prefix", {f"backbone.{k}": v for k, v in state_dict.items()}),
        (
            "strip 'backbone.' prefix",
            {k[len("backbone.") :] if k.startswith("backbone.") else k: v for k, v in state_dict.items()},
        ),
    ]
    problems = []
    for name, sd in candidates:
        missing = sorted(set(model_sd) - set(sd))
        unexpected = sorted(set(sd) - set(model_sd))
        bad_shape = [k for k in set(sd) & set(model_sd) if tuple(sd[k].shape) != tuple(model_sd[k].shape)]
        if not (missing or unexpected or bad_shape):
            model.load_state_dict(sd, strict=True)
            return name
        problems.append(
            f"  [{name}] missing={len(missing)} unexpected={len(unexpected)} shape_mismatch={len(bad_shape)}"
            + (
                f" e.g. {bad_shape[0]}: ckpt {tuple(sd[bad_shape[0]].shape)} vs model {tuple(model_sd[bad_shape[0]].shape)}"
                if bad_shape
                else ""
            )
        )
    raise RuntimeError(
        "Checkpoint does not match the model built from the current code:\n"
        + "\n".join(problems)
        + "\nCheck --model / --input-type (channel count of conv1 must match the input_type)."
    )


def evaluate_checkpoint(
    checkpoint_path, device, base_config, model_name=None, input_type=None, out_dir=None, run_val=True, run_test=True
):
    """Evaluate a standalone .pt/.pth checkpoint (e.g. trained on Kaggle) on every test condition.

    model / input_type / num_classes are read from the checkpoint metadata when present
    (Kaggle format); otherwise pass model_name and input_type explicitly.
    """
    project_root = Path(__file__).resolve().parents[1]
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state_dict, meta = split_checkpoint(_torch_load_checkpoint(checkpoint_path, "cpu"))
    model_name = model_name or meta.get("model")
    input_type = input_type or meta.get("input_type")
    if not model_name or not input_type:
        raise ValueError("Checkpoint has no metadata: pass --model and --input-type.")

    config = copy.deepcopy(base_config)
    config["model"] = {**config.get("model", {}), "name": model_name, "pretrained": False}
    config["data"] = {**config["data"], "input_type": input_type}
    n_cls_cfg = len(config.get("labels", {"Normal": 0, "B": 1, "IR": 2, "OR": 3}))
    if meta.get("num_classes") not in (None, n_cls_cfg):
        raise ValueError(f"Checkpoint num_classes={meta['num_classes']} != config labels ({n_cls_cfg}).")

    logger.info("=" * 70)
    logger.info("Checkpoint: %s", checkpoint_path)
    logger.info("Model: %s | Input: %s", model_name, input_type)
    if meta:
        logger.info(
            "Trained on Kaggle: seed=%s best_epoch=%s best_val_loss=%s best_val_acc=%s",
            meta.get("seed"),
            meta.get("best_epoch"),
            meta.get("best_val_loss"),
            meta.get("best_val_acc"),
        )
    logger.info("=" * 70)

    ensure_processed(config, project_root, stages=evaluation_stages(run_val, run_test))  # raw1d builds in memory
    model = build_model(config).to(device)
    mapping = load_state_dict_flexible(model, state_dict)
    logger.info("Weights loaded (key mapping: %s).", mapping)

    results_dir = Path(out_dir) if out_dir else project_root / "results" / "kaggle_eval" / checkpoint_path.stem
    results_dir.mkdir(parents=True, exist_ok=True)
    if run_val:
        save_val_results(results_dir, evaluate_val_conditions(config, model, device))
    if not run_test:
        return None

    rows, detailed = [], {}
    for condition in get_evaluation_conditions(config):
        loader = get_test_dataloader(config, condition=condition)
        metrics = evaluate_on_loader(model, loader, device)
        detailed[condition] = metrics
        rows.append({"condition": condition, **metrics})
        logger.info(
            "%s | Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f",
            condition,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(results_dir / "summary_metrics.csv", index=False)
    with open(results_dir / "detailed_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "model": model_name,
                "input_type": input_type,
                "train_meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str))},
                "metrics": detailed,
            },
            f,
            indent=4,
        )
    logger.info("Results saved to: %s", results_dir)
    return summary_df


def evaluate_experiment(experiment_id, device, run_val=True, run_test=True):
    project_root = Path(__file__).resolve().parents[1]

    experiment = get_experiment(experiment_id)

    if experiment["status"] not in ("Trained", "Evaluated"):
        raise ValueError(
            f"Experiment {experiment_id} is not ready for evaluation. Current status: {experiment['status']}"
        )

    checkpoint_path = Path(experiment["checkpoint_path"])

    if not checkpoint_path.is_absolute():
        checkpoint_path = project_root / checkpoint_path

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_config.yaml")

    if not config_path.exists():
        raise FileNotFoundError(f"Checkpoint config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_name = experiment["model"]
    input_type = experiment["input_type"]

    logger.info("=" * 70)
    logger.info("Evaluating Experiment: %s", experiment_id)
    logger.info("Model: %s | Input: %s", model_name, input_type)
    logger.info("Checkpoint: %s", checkpoint_path)
    logger.info("=" * 70)

    ensure_processed(config, project_root, stages=evaluation_stages(run_val, run_test))  # raw1d builds in memory
    model = build_model(config).to(device)
    model = load_checkpoint(model, checkpoint_path, device)

    results_dir = project_root / "results" / experiment_id
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- VALIDATION (clean + noisy): used only to choose between configurations -------------------
    if run_val:
        val_results = evaluate_val_conditions(config, model, device)
        score, accuracy = save_val_results(results_dir, val_results)
        update_experiment(
            experiment_id,
            {
                "val_selection_score": score,
                "val_selection_accuracy": accuracy,
                "val_f1_by_condition": json.dumps({c: m["f1"] for c, m in val_results.items()}),
                "val_accuracy_by_condition": json.dumps({c: m["accuracy"] for c, m in val_results.items()}),
            },
        )
    if not run_test:
        logger.info("Experiment %s: validation evaluation completed (test skipped).", experiment_id)
        return None

    # --- TEST (clean + noisy): the numbers reported in the thesis ---------------------------------
    conditions = get_evaluation_conditions(config)

    condition_results = {}

    for condition in conditions:
        logger.info("Evaluating condition: %s", condition)

        test_loader = get_test_dataloader(
            config,
            condition=condition,
        )

        metrics = evaluate_on_loader(
            model,
            test_loader,
            device,
        )

        condition_results[condition] = metrics

        logger.info(
            "%s | Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f",
            condition,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )

    # Save results separately for each experiment
    summary_rows = []

    for condition, metrics in condition_results.items():
        summary_rows.append(
            {
                "condition": condition,
                **metrics,
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        results_dir / "summary_metrics.csv",
        index=False,
    )

    with open(
        results_dir / "detailed_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            condition_results,
            f,
            indent=4,
        )

    # Use the clean-condition metrics as the headline test result
    clean_metrics = condition_results["clean"]

    update_experiment(
        experiment_id,
        {
            "status": "Evaluated",
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "test_accuracy": clean_metrics["accuracy"],
            "test_precision": clean_metrics["precision"],
            "test_recall": clean_metrics["recall"],
            "test_f1": clean_metrics["f1"],
            "evaluation_results": str(results_dir),
            "error": "",
        },
    )

    logger.info(
        "Experiment %s evaluation completed.",
        experiment_id,
    )

    logger.info("Results saved to: %s", results_dir)

    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained experiment.")

    parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
        help="Experiment ID, for example EXP0001.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        nargs="+",
        default=None,
        help="One or more standalone .pt/.pth files (e.g. trained on Kaggle). "
        "Model/input_type are read from the checkpoint when it was saved by the Kaggle notebook.",
    )
    parser.add_argument(
        "--model", type=str, default=None, help="Only for plain state_dict checkpoints: model name, e.g. ResNet18-CBAM."
    )
    parser.add_argument(
        "--input-type", type=str, default=None, help="Only for plain state_dict checkpoints: e.g. gasf_gadf_cwt."
    )

    parser.add_argument(
        "--skip-val",
        action="store_true",
        help="Do not evaluate the noisy validation conditions (default: evaluate Val and Test in one run).",
    )
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Only evaluate the validation conditions (e.g. runs that already have test results). Test files are untouched.",
    )

    args = parser.parse_args()
    if bool(args.experiment_id) == bool(args.checkpoint):
        parser.error("Provide exactly one of --experiment-id or --checkpoint.")
    if args.skip_val and args.val_only:
        parser.error("--skip-val and --val-only are mutually exclusive.")
    run_val, run_test = (not args.skip_val), (not args.val_only)

    config, device, root_dir = setup_system(
        module_name="evaluation",
        use_wandb=False,
    )

    if args.checkpoint:
        for ckpt in args.checkpoint:
            evaluate_checkpoint(
                ckpt, device, config, model_name=args.model, input_type=args.input_type, run_val=run_val, run_test=run_test
            )
        return

    experiment_dir = root_dir / "results" / args.experiment_id
    setup_logger(experiment_dir / "logs" / "evaluation.log")
    logger.info("Evaluation started for %s", args.experiment_id)
    try:
        evaluate_experiment(
            experiment_id=args.experiment_id,
            device=device,
            run_val=run_val,
            run_test=run_test,
        )
    except Exception:
        logger.exception("Evaluation failed for %s", args.experiment_id)
        raise


if __name__ == "__main__":
    main()

