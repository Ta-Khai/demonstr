"""
Run the 5 experiments of the project end-to-end (train -> evaluate -> manifest).

  Exp 1  Feature representation   : GASF | GADF | CWT | stack | weighted-sum | dual-branch   (ResNet18)
  Exp 2  Data-leakage analysis    : P1 window->random split  vs  P2 recording-independent split
  Exp 3  Augmentation ablation    : DA00..DA04      (src/run_ablation.py --group augmentation)
  Exp 4  Class-imbalance ablation : CI00..CI03      (src/run_ablation.py --group imbalance)
  Exp 5  Backbone benchmark       : VGG16 | ResNet18 | ResNet50 | EfficientNet-B0 | MobileNetV3

Run from the project root:
  python scripts/run_experiments.py --dry-run                      # show the plan, run nothing
  python scripts/run_experiments.py --exp 1                        # Exp 1 only
  python scripts/run_experiments.py --exp 2 3 4 5 --input-type gasf_gadf_stack   # after Exp 1 picked the best feature
  python scripts/run_experiments.py                                # everything

Outputs:
  results/experiments/manifest.csv        one row per run: which experiment / variant / seed -> EXP id
  results/experiments/exp3_augmentation/  ablation CSVs for Exp 3 (exp4_imbalance/ for Exp 4)
  results/EXPxxxx/ , results/experiment_summary.csv   written by src/train.py + src/evaluate.py
Then:  python scripts/make_report.py   ->  results/report.html

Re-running is safe: runs already marked "done" in the manifest are skipped (resume after a crash).
configs/config.yaml is edited temporarily for each run and ALWAYS restored at the end.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_backbone_benchmark import (  # noqa: E402  (reuse the tracker helpers)
    ALL_MODELS,
    CONFIG_PATH,
    DEFAULT_MODELS,
    find_new_experiment_id,
    read_experiment_ids,
)

OUT_DIR = ROOT / "results" / "experiments"
MANIFEST = OUT_DIR / "manifest.csv"
MANIFEST_FIELDS = ["exp", "variant", "seed", "experiment_id", "model", "input_type", "split_mode", "status", "error"]

EXP1_FEATURES = ["gasf", "gadf", "cwt", "gasf_gadf_stack", "gasf_gadf_wsum", "gasf_gadf_dual"]
EXP2_VARIANTS = {"P1_window_level": "window_level", "P2_file_level": "file_level"}
ABLATION_EXPS = {3: ("augmentation", "exp3_augmentation"), 4: ("imbalance", "exp4_imbalance")}


# ----------------------------------------------------------------------------- plan
def build_jobs(args, base):
    """Flatten the requested experiments into a list of jobs (one job = one train+eval, or one ablation group)."""
    common = {"model": args.model, "input_type": args.input_type, "split_mode": args.split_mode}
    jobs = []
    for exp in args.exp:
        if exp == 1:
            for feature in EXP1_FEATURES:
                for seed in args.seeds:
                    jobs.append(
                        {
                            "kind": "train",
                            "exp": 1,
                            "variant": feature,
                            "seed": seed,
                            **{**common, "input_type": feature},
                        }
                    )
        elif exp == 2:
            for variant, mode in EXP2_VARIANTS.items():
                for seed in args.seeds:
                    jobs.append(
                        {"kind": "train", "exp": 2, "variant": variant, "seed": seed, **{**common, "split_mode": mode}}
                    )
        elif exp in ABLATION_EXPS:
            group, out_name = ABLATION_EXPS[exp]
            jobs.append(
                {
                    "kind": "ablation",
                    "exp": exp,
                    "variant": group,
                    "seed": "all",
                    "group": group,
                    "out_name": out_name,
                    **common,
                }
            )
        elif exp == 5:
            for model in args.models:
                for seed in args.seeds:
                    jobs.append(
                        {"kind": "train", "exp": 5, "variant": model, "seed": seed, **{**common, "model": model}}
                    )
    return jobs


def evaluation_conditions(base):
    cfg = base.get("evaluation", {})
    conds = ["clean"] + [f"snr_{s}" for s in cfg.get("snr_db_list", [0, -2, -4, -6, -8, -10, -12])]
    nonstat = cfg.get("nonstationary", {"enabled": True, "snr_base_db": -8})
    if nonstat.get("enabled", True):
        conds.append(f"nonstat_{int(nonstat.get('snr_base_db', -8))}")
    return conds


def check_processed_data(jobs, base):
    """Check every offline file required by the selected legacy/composite input type."""
    processed = ROOT / base["data"]["processed_path"]
    conditions = evaluation_conditions(base)
    problems = set()
    cwt_wavelet = base["data"].get("cwt", {}).get("wavelet", "cmor100-1")
    for job in jobs:
        input_type = job["input_type"]
        tokens = input_type.split("_")
        composite = len(tokens) >= 2 and all(t in {"gasf", "gadf", "fusion", "cwt"} for t in tokens)
        if composite:
            suffixes = ["win.npy"]
            if "cwt" in tokens:
                suffixes.append(f"cwt_{cwt_wavelet}.npy")
        elif input_type == "cwt":
            suffixes = [f"cwt_{cwt_wavelet}.npy"]
        else:
            suffixes = ["gaf.npy"]

        for source in base["data"]["active_sources"]:
            need = []
            for suffix in suffixes:
                need.extend(
                    [
                        processed / source / job["split_mode"] / f"train_{suffix}",
                        processed / source / job["split_mode"] / f"val_{suffix}",
                    ]
                )
            conds = conditions if job["kind"] == "train" else [base.get("ablation", {}).get("test_condition", "clean")]
            for condition in conds:
                for suffix in suffixes:
                    need.append(processed / source / f"test_{condition}_{suffix}")
            for path in need:
                if not path.exists():
                    hint = " (run python src/prepare_data.py to generate all configured features)"
                    problems.add(f"missing {path.relative_to(ROOT)}{hint}")
    return sorted(problems)


# ----------------------------------------------------------------------------- manifest
def load_done():
    if not MANIFEST.exists():
        return set()
    with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
        return {
            (int(r["exp"]), r["variant"], str(r["seed"]), r["split_mode"], r["input_type"], r["model"])
            for r in csv.DictReader(f)
            if r["status"] == "done"
        }


def job_key(job):
    return (job["exp"], job["variant"], str(job["seed"]), job["split_mode"], job["input_type"], job["model"])


def record(job, experiment_id, status, error=""):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "exp": job["exp"],
                "variant": job["variant"],
                "seed": job["seed"],
                "experiment_id": experiment_id,
                "model": job["model"],
                "input_type": job["input_type"],
                "split_mode": job["split_mode"],
                "status": status,
                "error": error,
            }
        )


# ----------------------------------------------------------------------------- execution
def run(command):
    print("\n>", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run_train_job(job, base_text, args):
    cfg = yaml.safe_load(base_text)
    cfg["seed"] = int(job["seed"])
    cfg["model"]["name"] = job["model"]
    cfg["model"]["pretrained"] = bool(args.pretrained)
    cfg["data"]["input_type"] = job["input_type"]
    cfg["split"]["mode"] = job["split_mode"]
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    before = read_experiment_ids()
    run([sys.executable, "-m", "src.train"])
    experiment_id = find_new_experiment_id(before, job["model"], job["input_type"], int(job["seed"]))
    job["experiment_id"] = experiment_id  # kept even if evaluate fails, for debugging
    run([sys.executable, "-m", "src.evaluate", "--experiment-id", experiment_id])
    return experiment_id


def run_ablation_job(job, base_text, args):
    cfg = yaml.safe_load(base_text)
    cfg["model"]["name"] = job["model"]
    cfg["model"]["pretrained"] = bool(args.pretrained)
    cfg["data"]["input_type"] = job["input_type"]
    cfg["split"]["mode"] = job["split_mode"]
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    cfg.setdefault("ablation", {})
    cfg["ablation"]["seeds"] = [int(s) for s in args.seeds]
    cfg["ablation"]["output_dir"] = f"results/experiments/{job['out_name']}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_config = OUT_DIR / f"_{job['out_name']}_config.yaml"  # kept for reproducibility
    tmp_config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    run([sys.executable, "src/run_ablation.py", "--config", str(tmp_config), "--group", job["group"]])
    return ""


def main():
    parser = argparse.ArgumentParser(description="Run the 5 experiments and record them in a manifest.")
    parser.add_argument("--exp", type=int, nargs="+", default=[1, 2, 3, 4, 5], choices=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--input-type",
        default="gasf_gadf_stack",
        help="Input for Exp 2-5 (use the best feature found in Exp 1). Exp 1 sweeps all inputs.",
    )
    parser.add_argument(
        "--model", default="ResNet18", choices=ALL_MODELS, help="Backbone for Exp 1-4 (Exp 5 sweeps --models)."
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=ALL_MODELS, help="Backbones for Exp 5.")
    parser.add_argument(
        "--split-mode",
        default="file_level",
        choices=["file_level", "window_level"],
        help="Split for Exp 1,3,4,5 (Exp 2 always runs both). file_level = no leakage.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--pretrained", action="store_true", help="ImageNet weights for all runs.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    base_text = CONFIG_PATH.read_text(encoding="utf-8")
    base = yaml.safe_load(base_text)
    jobs = build_jobs(args, base)
    n_train = sum(j["kind"] == "train" for j in jobs)

    print("=" * 78)
    print(
        f"EXPERIMENTS {args.exp} | seeds {args.seeds} | model {args.model} | input {args.input_type} | split {args.split_mode}"
    )
    print(
        f"{n_train} train+evaluate runs, {len(jobs) - n_train} ablation groups "
        f"({len(args.seeds)} seeds each: augmentation=5 variants, imbalance=4 variants)"
    )
    print("=" * 78)
    for i, job in enumerate(jobs, 1):
        print(
            f"[{i:>3}/{len(jobs)}] exp{job['exp']} | {job['variant']:<24} | seed={job['seed']} | "
            f"{job['model']} | {job['input_type']} | {job['split_mode']}"
        )

    problems = check_processed_data(jobs, base)
    if problems:
        print("\nPROCESSED DATA PROBLEMS:")
        print("\n".join(f"  - {p}" for p in problems))
        if not args.dry_run:
            sys.exit("Fix the data problems above first (nothing was run).")
    if args.dry_run:
        return

    done = load_done()
    failures = []
    try:
        for i, job in enumerate(jobs, 1):
            label = f"[{i}/{len(jobs)}] exp{job['exp']} {job['variant']} seed={job['seed']}"
            if job_key(job) in done:
                print(f"\n{label}: already done, skipping.")
                continue
            print(f"\n{'#' * 78}\n# {label}\n{'#' * 78}", flush=True)
            try:
                runner = run_train_job if job["kind"] == "train" else run_ablation_job
                experiment_id = runner(job, base_text, args)
                record(job, experiment_id, "done")
            except (subprocess.CalledProcessError, RuntimeError) as exc:
                record(job, job.get("experiment_id", ""), "failed", str(exc))
                failures.append(f"{label}: {exc}")
                print(
                    f"\n!!! FAILED: {label}\n    {exc}\n    (see the traceback above; continuing with the next run)",
                    flush=True,
                )
    finally:
        CONFIG_PATH.write_text(base_text, encoding="utf-8")
        print("\nRestored original configs/config.yaml.", flush=True)

    print(f"\nFinished. Manifest: {MANIFEST.relative_to(ROOT)}")
    if failures:
        print(f"{len(failures)} run(s) FAILED (re-run the same command to retry only those):")
        print("\n".join(f"  - {f}" for f in failures))
        sys.exit(1)
    print("Next: python scripts/make_report.py")


if __name__ == "__main__":
    main()
