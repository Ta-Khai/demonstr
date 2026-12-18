"""
Utility functions and system setup for CWRU Bearing Diagnosis Project.
Provides:
- Reproducibility: set_seed
- Dynamic logging with Auto-Tagger filter
- System initialization and hardware discovery: setup_system
"""

from datetime import datetime
import logging
from pathlib import Path
import random
from typing import Optional, Tuple

import numpy as np
import torch
import wandb
import yaml


class TaggingFilter(logging.Filter):
    """Filter that automatically tags log records based on the originating filename."""

    def filter(self, record: logging.LogRecord) -> bool:
        filename = record.filename.lower()
        if "data" in filename:
            record.tag = "DATA"
        elif "model" in filename:
            record.tag = "MODEL"
        elif "train" in filename:
            record.tag = "TRAIN"
        elif "eval" in filename:
            record.tag = "EVAL"
        elif "utils" in filename:
            record.tag = "SYSTEM"
        else:
            record.tag = "GENERAL"
        return True


def set_seed(seed: int = 42) -> None:
    """Set global random seed for complete reproducibility across CPU and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.info("Random seed has been fixed to %d.", seed)


def setup_logger(log_path: Optional[Path] = None) -> None:
    """Configure console logging and, when supplied, an experiment-specific file."""
    log_filepath = Path(log_path) if log_path else None
    if log_filepath is not None:
        log_filepath.parent.mkdir(parents=True, exist_ok=True)

    # Clear existing handlers to prevent duplicate log outputs
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] [%(tag)s] %(message)s")
    tag_filter = TaggingFilter()

    # File Handler (optional; logs are stored inside results/EXPxxxx/logs/)
    if log_filepath is not None:
        file_handler = logging.FileHandler(log_filepath, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(tag_filter)
        logging.root.addHandler(file_handler)

    # Stream Handler (Terminal output)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(tag_filter)

    logging.root.setLevel(logging.INFO)
    logging.root.addHandler(stream_handler)


def setup_system(
    module_name: str = "experiment",
    use_wandb: bool = False,
    run_name: Optional[str] = None,
    tags: Optional[list] = None,
    notes: Optional[str] = None,
) -> Tuple[dict, torch.device, Path]:

    root_dir = Path(__file__).resolve().parents[1]
    config_path = root_dir / "configs" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")

    # The experiment ID is assigned later by train.py/evaluate.py. Start with
    # console-only logging, then attach the corresponding EXPxxxx log file.
    setup_logger()

    logging.info("STARTING MODULE: %s", module_name.upper())

    seed = int(config.get("seed", 42))
    set_seed(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logging.info("Hardware computing device selected: %s", device.type.upper())

    if use_wandb:
        try:
            final_run_name = f"{run_name}_{current_time}" if run_name else f"{module_name}_{current_time}"

            wandb.init(
                project=config.get("project_name", "bearing_gaf_hybrid"),
                config=config,
                name=final_run_name,
                tags=tags,
                notes=notes,
            )

            logging.info("W&B activated: %s", final_run_name)

        except Exception as e:
            logging.error("Failed to initialize W&B: %s", e)

    return config, device, root_dir


if __name__ == "__main__":
    cfg, dev, root = setup_system(module_name="test_utils", use_wandb=False)
    logging.info("System setup test completed successfully. Project root: %s", root)
