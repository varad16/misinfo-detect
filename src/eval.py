"""Evaluation harness. Supply your own labeled data; this prints REAL metrics.

Do NOT claim metrics you haven't measured with this (or an equivalent) harness.
"""
import argparse
import csv
from collections import Counter
from src.pipeline import Pipeline


def evaluate(csv_path: str, text_col: str = "text", label_col: str = "label"):
    """
    CSV columns: text, label (where label is TRUE, FALSE, PARTIALLY_TRUE, UNVERIFIED)
    Prints accuracy and per-class F1.
    """
    pipeline = Pipeline()
    preds, golds = [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            out = pipeline.run(row[text_col])
            preds.append(out.fact_check.verdict)
            golds.append(row[label_col].upper().strip())

    n = len(golds)
    correct = sum(p == g for p, g in zip(preds, golds))
    print(f"Samples: {n}")
    print(f"Accuracy: {correct / n:.3f}" if n else "No samples.")

    classes = set(golds) | set(preds)
    for c in sorted(classes):
        tp = sum(p == c and g == c for p, g in zip(preds, golds))
        fp = sum(p == c and g != c for p, g in zip(preds, golds))
        fn = sum(p != c and g == c for p, g in zip(preds, golds))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"  {c}: P={prec:.3f} R={rec:.3f} F1={f1:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    args = ap.parse_args()
    evaluate(args.csv_path, args.text_col, args.label_col)
