import copy
import logging
import sys
from pathlib import Path
from typing import Optional, Tuple
import torch
import torch.nn as nn
import wandb
import yaml

# Allow both `python src/train.py` and `python -m src.train` (sibling modules live in src/).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import setup_system, set_seed, setup_logger
from data_ready import STAGES, ensure_processed, train_noise_cfg
from models import build_model
from data_loader import get_dataloaders, get_split_mode, INPUT_TYPE_LABELS
from experiment_tracker import create_experiment, update_experiment
from augmentations import apply_batch_augmentations
from imbalance import make_class_weights

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    aug_cfg: Optional[dict] = None,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        if aug_cfg:
            # Train-only augmentation (Gaussian noise, random erasing, ...).
            inputs = apply_batch_augmentations(inputs, aug_cfg)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return (total_loss / max(total, 1), correct / max(total, 1))


def evaluate_split(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return (total_loss / max(total, 1), correct / max(total, 1))


def train_model(
    config: dict, device: torch.device, save_checkpoint: bool = True, custom_checkpoint_name: Optional[str] = None
) -> Tuple[nn.Module, dict]:
    project_root = Path(__file__).resolve().parents[1]
    checkpoint_dir = project_root / config["training"].get("checkpoint_dir", "models")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Build data/processed for this split.mode only if it is missing or out of date (raw1d: nothing to build).
    # signal_awgn needs the precomputed AWGN copies of the train set ("trainnoise" stage).
    ensure_processed(config, project_root, stages=STAGES + (("trainnoise",) if train_noise_cfg(config) else ()))
    model_name = config["model"]["name"]
    input_type = config["data"]["input_type"]
    lr = float(config["training"]["learning_rate"])
    epochs = int(config["training"]["epochs"])
    patience = int(config["training"].get("patience", 10))
    logger.info(
        "Building model: %s | Feature: %s | Split mode: %s",
        model_name,
        INPUT_TYPE_LABELS[input_type],
        get_split_mode(config),
    )
    model = build_model(config).to(device)
    total_params = sum((p.numel() for p in model.parameters()))
    trainable_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    logger.info("Parameters: %.2f M | Trainable: %.2f M", total_params / 1000000, trainable_params / 1000000)
    train_loader, val_loader, _ = get_dataloaders(config)
    aug_cfg = config["training"].get("augmentation") or {}
    num_classes = len(config.get("labels", {}))
    imbalance_cfg = config["training"].get("class_imbalance", {})
    imbalance_method = imbalance_cfg.get(
        "method", "weighted_loss" if config["training"].get("use_class_weights", False) else "none"
    )

    valid_methods = {"none", "weighted_sampler", "weighted_loss", "combined"}
    if imbalance_method not in valid_methods:
        raise ValueError(
            f"Invalid training.class_imbalance.method='{imbalance_method}'. Choose from {sorted(valid_methods)}."
        )

    class_weights = None
    if imbalance_method in ("weighted_loss", "combined"):
        # Weights are computed from TRAIN labels only; validation uses unweighted CE.
        class_weights, counts = make_class_weights(train_loader.dataset.labels, num_classes, device)
        logger.info(
            "Class weights (train labels): %s | counts=%s",
            class_weights.tolist(),
            counts,
        )

    logger.info("Class imbalance method: %s", imbalance_method)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    val_criterion = nn.CrossEntropyLoss()
    if aug_cfg:
        logger.info("Train augmentation enabled: %s", aug_cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    if wandb.run is not None:
        wandb.watch(model, criterion, log="all", log_freq=10)
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_train_loss = 0.0
    best_train_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    checkpoint_filename = custom_checkpoint_name or f"best_{model_name}_{input_type}.pth"
    checkpoint_path = checkpoint_dir / checkpoint_filename
    has_alpha = hasattr(model, "alpha_logit")  # GASF + GADF (Weighted Sum)
    logger.info("Starting training for %d epochs", epochs)
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, aug_cfg=aug_cfg)
        val_loss, val_acc = evaluate_split(model, val_loader, val_criterion, device)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        alpha_msg = f" | alpha(GASF): {model.alpha:.4f}" if has_alpha else ""
        logger.info(
            "Epoch [%d/%d] | LR: %.6f | Train Loss: %.4f (Acc: %.4f) | Val Loss: %.4f (Acc: %.4f)%s",
            epoch,
            epochs,
            current_lr,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            alpha_msg,
        )
        if wandb.run is not None:
            log_dict = {
                "epoch": epoch,
                "learning_rate": current_lr,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
            if has_alpha:
                log_dict["alpha_gasf"] = model.alpha
            wandb.log(log_dict)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_train_loss = train_loss
            best_train_acc = train_acc
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
            logger.info("Best checkpoint updated at epoch %d", epoch)
            if save_checkpoint:
                torch.save(best_weights, checkpoint_path)
                config_save_path = checkpoint_dir / f"{checkpoint_path.stem}_config.yaml"
                with open(config_save_path, "w", encoding="utf-8") as f:
                    yaml.dump(config, f, sort_keys=False)
        else:
            patience_counter += 1
            logger.info("Early stopping counter: %d/%d", patience_counter, patience)
        if patience_counter >= patience:
            logger.info("Early stopping triggered at epoch %d", epoch)
            break
    model.load_state_dict(best_weights)
    history["best_epoch"] = best_epoch
    history["best_train_loss"] = best_train_loss
    history["best_train_acc"] = best_train_acc
    history["best_val_loss"] = best_val_loss
    history["best_val_acc"] = best_val_acc
    history["checkpoint_path"] = str(checkpoint_path)
    if has_alpha:
        history["alpha_gasf"] = model.alpha
        logger.info(
            "Learned fusion weights (best epoch) -> alpha(GASF) = %.4f | 1 - alpha(GADF) = %.4f",
            model.alpha,
            1.0 - model.alpha,
        )
        if wandb.run is not None:
            wandb.summary["alpha_gasf"] = model.alpha
    logger.info(
        "Training completed | Best Epoch: %d | Val Loss: %.4f | Val Acc: %.4f", best_epoch, best_val_loss, best_val_acc
    )
    return (model, history)


def main():
    config, device, root_dir = setup_system(module_name="training", use_wandb=False)
    model_name = config["model"]["name"]
    input_type = config["data"]["input_type"]
    seed = int(config.get("seed", 42))
    set_seed(seed)
    experiment_id = create_experiment(
        model=model_name,
        input_type=input_type,
        seed=seed,
        checkpoint_path="",
        config=config,
    )
    experiment_dir = root_dir / "results" / experiment_id
    log_path = experiment_dir / "logs" / "training.log"
    setup_logger(log_path)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    with (experiment_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    logger.info("Experiment ID: %s", experiment_id)
    logger.info("Model=%s | input_type=%s | split=%s | seed=%s", model_name, input_type, get_split_mode(config), seed)
    logger.info("Augmentation config: %s", config.get("training", {}).get("augmentation") or {})
    logger.info("Class imbalance config: %s", config.get("training", {}).get("class_imbalance") or {})
    checkpoint_name = f"{experiment_id}_{input_type}-{model_name.lower()}_{get_split_mode(config)}_seed{seed}.pth"
    checkpoint_path = root_dir / config["training"].get("checkpoint_dir", "models") / checkpoint_name
    update_experiment(experiment_id, {"checkpoint_path": str(checkpoint_path)})
    logger.info("Checkpoint destination: %s", checkpoint_path)
    try:
        model, history = train_model(
            config=config, device=device, save_checkpoint=True, custom_checkpoint_name=checkpoint_name
        )
        update_experiment(
            experiment_id,
            {
                "best_epoch": history["best_epoch"],
                "best_train_loss": history["best_train_loss"],
                "best_train_accuracy": history["best_train_acc"],
                "best_val_loss": history["best_val_loss"],
                "best_val_accuracy": history["best_val_acc"],
                "checkpoint_path": history["checkpoint_path"],
                "status": "Trained",
            },
        )
        logger.info("Experiment %s saved successfully.", experiment_id)
    except Exception as e:
        update_experiment(experiment_id, {"status": "Failed", "error": str(e)})
        logger.exception("Training failed.")
        raise
    finally:
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
