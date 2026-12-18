"""Explicit evaluation of saved held-out sessions; never infers truth from filenames."""
import argparse
from collections import Counter
import json
from pathlib import Path


def evaluate(paths):
    labels = None
    per_session, excluded = [], []
    matrix = None
    fingerprint = None
    for path in paths:
        path = Path(path)
        meta = json.loads((path/"session.json").read_text())
        specimen = meta.get("specimen", {})
        if not meta.get("finished_utc") or meta.get("summary", {}).get("error"):
            excluded.append({"session": meta["id"], "reason": "Incomplete/error session"})
            continue
        if specimen.get("evaluation_split") != "held-out evaluation" or specimen.get("true_label") in (None, "unknown", ""):
            excluded.append({"session": meta["id"], "reason": "Requires explicit held-out evaluation split and known true_label"})
            continue
        model = meta.get("model")
        if not model:
            excluded.append({"session": meta["id"], "reason": "No checkpoint"})
            continue
        m = model["manifest"]
        order = m["label_order"]
        sig = (m["sha256"], json.dumps(model["feature_config"], sort_keys=True), tuple(order))
        if fingerprint is not None and sig != fingerprint:
            raise ValueError("Mixed checkpoints/configs/class orders: evaluate separately")
        fingerprint = sig
        if labels is None:
            labels = order
            matrix = [[0 for _ in order] for _ in order]
        true = specimen["true_label"]
        if true not in labels:
            raise ValueError(f"Unknown ground-truth label {true}")
        votes, statuses = Counter(), Counter()
        for line in (path/"windows.jsonl").read_text().splitlines():
            r = json.loads(line)
            statuses[r["status"]] += 1
            if r["status"] == "predicted":
                pred = r["prediction"]["class"]
                if pred not in labels:
                    raise ValueError("Undeclared predicted class")
                votes[pred] += 1
                matrix[labels.index(true)][labels.index(pred)] += 1
        winners = [k for k, v in votes.items() if v == max(votes.values())] if votes else []
        per_session.append({"session": meta["id"], "specimen_id": specimen.get("specimen_id", "unknown"),
                            "true_label": true, "window_votes": dict(votes), "status_counts": dict(statuses),
                            "majority_winners": winners, "session_correct": winners[0] == true if len(winners) == 1 else None})
    labels = labels or []
    metrics = {}
    for i, label in enumerate(labels):
        support = sum(matrix[i])
        metrics[label] = {"window_support": support, "window_recall": matrix[i][i]/support if support else None,
                          "status": "evaluated" if support else "not evaluated",
                          "independent_sessions": sum(s["true_label"] == label for s in per_session)}
    return {"scope": "Model predictions on explicitly labeled held-out sessions; overlapping windows correlated; no acceptance threshold assumed",
            "label_order": labels, "window_confusion_matrix_rows_true_columns_predicted": matrix,
            "per_class": metrics, "sessions": per_session, "excluded": excluded,
            "session_aggregation": "majority vote; tied/no-prediction sessions have null correctness"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evaluate(args.sessions), indent=2))


if __name__ == "__main__":
    main()
