from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, ensure_project_dirs  # type: ignore
else:
    from .config import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, ensure_project_dirs


def _load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)

    raise ValueError("Unsupported input format. Use .parquet or .csv.")


def _save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError("Unsupported output format. Use .parquet or .csv.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict MITRE ATT&CK technique IDs for window features.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROCESSED_DATA_DIR / "window_features.parquet",
        help="Input feature table (.parquet or .csv).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODELS_DIR / "logreg_ttp_classifier.joblib",
        help="Path to trained model.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "predictions.csv",
        help="Output predictions file (.parquet or .csv).",
    )
    parser.add_argument(
        "--include-proba",
        action="store_true",
        help="Include max class probability if the model supports predict_proba().",
    )
    args = parser.parse_args()

    ensure_project_dirs()

    features_df = _load_table(args.input)
    model = joblib.load(args.model)

    x_input = features_df.drop(columns=["technique_id"], errors="ignore")
    predictions = model.predict(x_input)

    output_cols = [col for col in ["window_id", "scenario_name", "technique_id"] if col in features_df.columns]
    output_df = features_df[output_cols].copy()
    output_df["predicted_technique_id"] = predictions

    if args.include_proba and hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_input)
        output_df["predicted_probability"] = proba.max(axis=1)

    _save_table(output_df, args.output)
    print(f"[OK] Wrote {args.output}")
    print(f"Rows predicted: {len(output_df)}")


if __name__ == "__main__":
    main()
