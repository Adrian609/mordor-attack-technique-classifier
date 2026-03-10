from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, ensure_project_dirs  # type: ignore
else:
    from .config import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, ensure_project_dirs


def compute_evaluation(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    true_labels = y_true.astype(str)
    pred_labels = pd.Series(y_pred).astype(str)
    labels = sorted(set(true_labels.tolist()) | set(pred_labels.tolist()))

    metrics = {
        "macro_f1": float(f1_score(true_labels, pred_labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(true_labels, pred_labels, average="weighted", zero_division=0)
        ),
        "support": int(len(true_labels)),
    }

    report = classification_report(
        true_labels,
        pred_labels,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for label in labels:
        stats = report.get(label, {})
        per_class_rows.append(
            {
                "technique_id": label,
                "precision": float(stats.get("precision", 0.0)),
                "recall": float(stats.get("recall", 0.0)),
                "f1_score": float(stats.get("f1-score", 0.0)),
                "support": int(stats.get("support", 0)),
            }
        )

    per_class_df = pd.DataFrame(per_class_rows).sort_values("technique_id").reset_index(drop=True)

    cm = confusion_matrix(true_labels, pred_labels, labels=labels)
    confusion_df = pd.DataFrame(cm, index=labels, columns=labels)
    confusion_df.index.name = "true_label"
    confusion_df.columns.name = "predicted_label"
    return metrics, per_class_df, confusion_df


def _plot_confusion_matrix(confusion_df: pd.DataFrame, out_path: Path) -> None:
    labels = confusion_df.columns.tolist()
    matrix = confusion_df.values

    fig_size = max(6, len(labels) * 1.25)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            ax.text(col_idx, row_idx, int(matrix[row_idx, col_idx]), ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_evaluation_artifacts(
    metrics: dict[str, Any],
    per_class_df: pd.DataFrame,
    confusion_df: pd.DataFrame,
    output_prefix: str = "test",
    results_dir: Path = RESULTS_DIR,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / f"{output_prefix}_metrics.json"
    per_class_path = results_dir / f"{output_prefix}_per_class.csv"
    confusion_csv_path = results_dir / f"{output_prefix}_confusion_matrix.csv"
    confusion_png_path = results_dir / f"{output_prefix}_confusion_matrix.png"

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    per_class_df.to_csv(per_class_path, index=False)
    confusion_df.to_csv(confusion_csv_path)
    _plot_confusion_matrix(confusion_df, confusion_png_path)

    print(f"[OK] Wrote {metrics_path}")
    print(f"[OK] Wrote {per_class_path}")
    print(f"[OK] Wrote {confusion_csv_path}")
    print(f"[OK] Wrote {confusion_png_path}")


def _load_test_features(input_path: Path | None = None) -> pd.DataFrame:
    if input_path is not None:
        if not input_path.exists():
            raise FileNotFoundError(f"Test feature file not found: {input_path}")
        if input_path.suffix.lower() == ".parquet":
            return pd.read_parquet(input_path)
        if input_path.suffix.lower() == ".csv":
            return pd.read_csv(input_path)
        raise ValueError("Unsupported test input format. Use .parquet or .csv.")

    parquet_path = PROCESSED_DATA_DIR / "test_features.parquet"
    csv_path = PROCESSED_DATA_DIR / "test_features.csv"

    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)

    raise FileNotFoundError("No held-out test split found. Run `python -m src.train` first.")


def _enforce_saved_test_split(test_df: pd.DataFrame) -> pd.DataFrame:
    test_ids_path = RESULTS_DIR / "test_window_ids.csv"
    if not test_ids_path.exists() or "window_id" not in test_df.columns:
        return test_df

    expected = pd.read_csv(test_ids_path)
    if "window_id" not in expected.columns:
        return test_df

    expected_ids = expected["window_id"].astype(str).tolist()
    expected_set = set(expected_ids)

    actual_df = test_df.copy()
    actual_df["window_id"] = actual_df["window_id"].astype(str)
    actual_set = set(actual_df["window_id"])

    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)[:10]
        extra = sorted(actual_set - expected_set)[:10]
        raise ValueError(
            "Test split mismatch: provided test data does not match saved clean split IDs. "
            f"Missing sample={missing}, extra sample={extra}"
        )

    # Reorder to saved split order for deterministic reporting.
    return actual_df.set_index("window_id").loc[expected_ids].reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained ATT&CK technique classifier.")
    parser.add_argument(
        "--model",
        type=Path,
        default=MODELS_DIR / "logreg_ttp_classifier.joblib",
        help="Path to trained model (.joblib).",
    )
    parser.add_argument(
        "--test-input",
        type=Path,
        default=None,
        help="Optional test feature file path (.parquet or .csv).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="test",
        help="Prefix for evaluation artifacts (e.g. test_metrics.json).",
    )
    args = parser.parse_args()

    ensure_project_dirs()

    model_path = args.model
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    test_df = _load_test_features(args.test_input)
    test_df = _enforce_saved_test_split(test_df)
    if "technique_id" not in test_df.columns:
        raise ValueError("Test feature file is missing `technique_id`.")

    y_true = test_df["technique_id"].astype(str)
    x_test = test_df.drop(columns=["technique_id"])

    model = joblib.load(model_path)
    y_pred = model.predict(x_test)

    metrics, per_class_df, confusion_df = compute_evaluation(y_true, pd.Series(y_pred))
    save_evaluation_artifacts(metrics, per_class_df, confusion_df, output_prefix=args.output_prefix)

    print("\n========== EVALUATION ==========")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
