from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # type: ignore
        DEFAULT_PURGE_GAP_WINDOWS,
        FEATURE_METADATA_COLUMNS,
        MIN_TEST_WINDOWS_PER_CLASS,
        MODELS_DIR,
        PROCESSED_DATA_DIR,
        RANDOM_STATE,
        RESULTS_DIR,
        TRAIN_FRACTION,
        WINDOW_SIZE,
        WINDOW_STRIDE,
        ensure_project_dirs,
    )
    from src.evaluate import compute_evaluation, save_evaluation_artifacts  # type: ignore
    from src.splitting import purged_contiguous_split  # type: ignore
else:
    from .config import (
        DEFAULT_PURGE_GAP_WINDOWS,
        FEATURE_METADATA_COLUMNS,
        MIN_TEST_WINDOWS_PER_CLASS,
        MODELS_DIR,
        PROCESSED_DATA_DIR,
        RANDOM_STATE,
        RESULTS_DIR,
        TRAIN_FRACTION,
        WINDOW_SIZE,
        WINDOW_STRIDE,
        ensure_project_dirs,
    )
    from .evaluate import compute_evaluation, save_evaluation_artifacts
    from .splitting import purged_contiguous_split


def _load_feature_table(input_path: Path | None = None) -> pd.DataFrame:
    if input_path is not None:
        if not input_path.exists():
            raise FileNotFoundError(f"Feature table not found: {input_path}")
        if input_path.suffix.lower() == ".parquet":
            return pd.read_parquet(input_path)
        if input_path.suffix.lower() == ".csv":
            return pd.read_csv(input_path)
        raise ValueError("Unsupported feature input format. Use .parquet or .csv.")

    parquet_path = PROCESSED_DATA_DIR / "window_features.parquet"
    csv_path = PROCESSED_DATA_DIR / "window_features.csv"

    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)

    raise FileNotFoundError("Feature table not found. Run `python -m src.build_features` first.")


def _load_window_metadata() -> pd.DataFrame:
    parquet_path = PROCESSED_DATA_DIR / "event_windows.parquet"
    csv_path = PROCESSED_DATA_DIR / "event_windows.csv"
    if parquet_path.exists():
        windows_df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        windows_df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError("Event windows not found. Run `python -m src.build_windows` first.")

    keep_cols = [
        "window_id",
        "scenario_name",
        "technique_id",
        "scenario_window_index",
        "window_start_idx",
        "window_end_idx",
    ]
    present_cols = [col for col in keep_cols if col in windows_df.columns]
    return windows_df[present_cols].copy()


def _ensure_split_metadata(features_df: pd.DataFrame) -> pd.DataFrame:
    df = features_df.copy()

    if "window_start_idx" not in df.columns and "start_offset" in df.columns:
        df["window_start_idx"] = df["start_offset"]
    if "window_end_idx" not in df.columns and "end_offset" in df.columns:
        df["window_end_idx"] = df["end_offset"]

    required = {"window_id", "scenario_name", "technique_id", "window_start_idx", "window_end_idx"}
    missing = [col for col in required if col not in df.columns]
    if missing:
        windows_meta = _load_window_metadata()
        overlap_cols = [col for col in windows_meta.columns if col in df.columns and col != "window_id"]
        if overlap_cols:
            df = df.drop(columns=overlap_cols, errors="ignore")
        df = df.merge(windows_meta, on="window_id", how="left")

    if "window_start_idx" not in df.columns and "start_offset" in df.columns:
        df["window_start_idx"] = df["start_offset"]
    if "window_end_idx" not in df.columns and "end_offset" in df.columns:
        df["window_end_idx"] = df["end_offset"]

    missing_after = [col for col in required if col not in df.columns]
    if missing_after:
        raise ValueError(
            "Unable to construct split metadata columns after merge: "
            f"{missing_after}. Re-run build_windows/build_features."
        )

    df["window_start_idx"] = pd.to_numeric(df["window_start_idx"], errors="raise").astype("int64")
    df["window_end_idx"] = pd.to_numeric(df["window_end_idx"], errors="raise").astype("int64")
    return df


def _print_split_counts(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    print("\nSplit counts by technique_id")
    print("TRAIN:")
    print(train_df["technique_id"].value_counts().to_string())
    print("TEST:")
    print(test_df["technique_id"].value_counts().to_string())

    print("\nSplit counts by scenario_name")
    print("TRAIN:")
    print(train_df["scenario_name"].value_counts().to_string())
    print("TEST:")
    print(test_df["scenario_name"].value_counts().to_string())


def _save_split_artifacts(
    split_result: Any,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    split_summary: dict[str, Any],
) -> None:
    train_ids_path = RESULTS_DIR / "train_window_ids.csv"
    test_ids_path = RESULTS_DIR / "test_window_ids.csv"
    purged_ids_path = RESULTS_DIR / "purged_window_ids.csv"
    split_summary_path = RESULTS_DIR / "split_summary.json"
    scenario_counts_path = RESULTS_DIR / "split_per_scenario_counts.csv"

    split_result.train_windows[
        ["window_id", "scenario_name", "technique_id", "scenario_window_index", "window_start_idx", "window_end_idx"]
    ].to_csv(train_ids_path, index=False)
    split_result.test_windows[
        ["window_id", "scenario_name", "technique_id", "scenario_window_index", "window_start_idx", "window_end_idx"]
    ].to_csv(test_ids_path, index=False)
    split_result.purged_windows[
        ["window_id", "scenario_name", "technique_id", "scenario_window_index", "window_start_idx", "window_end_idx"]
    ].to_csv(purged_ids_path, index=False)
    split_result.scenario_summary.to_csv(scenario_counts_path, index=False)
    split_summary_path.write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    print(f"[OK] Wrote {train_ids_path}")
    print(f"[OK] Wrote {test_ids_path}")
    print(f"[OK] Wrote {purged_ids_path}")
    print(f"[OK] Wrote {scenario_counts_path}")
    print(f"[OK] Wrote {split_summary_path}")

    overlap_count = len(set(train_df["window_id"]) & set(test_df["window_id"]))
    if overlap_count > 0:
        raise AssertionError(f"Leakage detected: {overlap_count} window_id values shared by train and test.")


def _build_model(numeric_columns: list[str]) -> Pipeline:
    transformers: list[tuple[str, object, object]] = [
        (
            "cmdline_tfidf",
            TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2),
            "command_line_text",
        )
    ]
    if numeric_columns:
        transformers.append(("numeric", "passthrough", numeric_columns))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    classifier = LogisticRegression(
        max_iter=3000,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        solver="saga",
        tol=1e-3,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the baseline ATT&CK technique classifier.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional feature table path (.parquet or .csv). Defaults to data/processed/window_features.*",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=MODELS_DIR / "logreg_ttp_classifier.joblib",
        help="Where to save the trained model.",
    )
    parser.add_argument(
        "--results-prefix",
        type=str,
        default="holdout",
        help="Prefix for holdout evaluation outputs (e.g. holdout_metrics.json).",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=TRAIN_FRACTION,
        help="Per-scenario contiguous fraction assigned to train before purge.",
    )
    parser.add_argument(
        "--purge-gap-windows",
        type=int,
        default=DEFAULT_PURGE_GAP_WINDOWS,
        help="Number of windows purged on each side of the boundary per scenario.",
    )
    parser.add_argument(
        "--min-test-windows-per-class",
        type=int,
        default=MIN_TEST_WINDOWS_PER_CLASS,
        help="Warn when a class has fewer than this many test windows.",
    )
    args = parser.parse_args()

    ensure_project_dirs()
    features_df = _load_feature_table(args.input)

    if features_df.empty:
        raise ValueError("Feature table is empty.")
    if "technique_id" not in features_df.columns:
        raise ValueError("Feature table is missing `technique_id`.")

    working_df = features_df.dropna(subset=["technique_id"]).copy()
    working_df["technique_id"] = working_df["technique_id"].astype(str)
    if "command_line_text" not in working_df.columns:
        working_df["command_line_text"] = ""
    working_df["command_line_text"] = working_df["command_line_text"].fillna("").astype(str)

    working_df = _ensure_split_metadata(working_df)

    class_count = working_df["technique_id"].nunique()
    if class_count < 2:
        raise ValueError("Need at least 2 classes to train a classifier.")

    split_base = working_df[
        [
            "window_id",
            "scenario_name",
            "technique_id",
            "window_start_idx",
            "window_end_idx",
            "scenario_window_index",
        ]
    ].drop_duplicates(subset=["window_id"])

    split_result = purged_contiguous_split(
        windows_df=split_base,
        train_fraction=args.train_fraction,
        purge_gap_windows=args.purge_gap_windows,
        window_size=WINDOW_SIZE,
        window_stride=WINDOW_STRIDE,
    )

    train_ids = set(split_result.train_windows["window_id"].astype(str))
    test_ids = set(split_result.test_windows["window_id"].astype(str))

    window_ids = working_df["window_id"].astype(str)
    train_df = working_df.loc[window_ids.isin(train_ids)].copy()
    test_df = working_df.loc[window_ids.isin(test_ids)].copy()

    train_df = train_df.sort_values(["scenario_name", "window_start_idx", "window_end_idx"]).reset_index(drop=True)
    test_df = test_df.sort_values(["scenario_name", "window_start_idx", "window_end_idx"]).reset_index(drop=True)

    metadata_cols = set(FEATURE_METADATA_COLUMNS)
    numeric_cols = sorted(
        col for col in working_df.columns if col not in metadata_cols and col != "technique_id"
    )

    model = _build_model(numeric_cols)
    model.fit(train_df.drop(columns=["technique_id"]), train_df["technique_id"])

    model_path = args.model_output
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"[OK] Wrote {model_path}")

    train_out_parquet = PROCESSED_DATA_DIR / "train_features.parquet"
    test_out_parquet = PROCESSED_DATA_DIR / "test_features.parquet"
    train_out_csv = PROCESSED_DATA_DIR / "train_features.csv"
    test_out_csv = PROCESSED_DATA_DIR / "test_features.csv"

    try:
        train_df.to_parquet(train_out_parquet, index=False)
        test_df.to_parquet(test_out_parquet, index=False)
        print(f"[OK] Wrote {train_out_parquet}")
        print(f"[OK] Wrote {test_out_parquet}")
    except Exception as exc:
        print(f"[WARN] Could not write parquet splits: {exc}")

    train_df.to_csv(train_out_csv, index=False)
    test_df.to_csv(test_out_csv, index=False)
    print(f"[OK] Wrote {train_out_csv}")
    print(f"[OK] Wrote {test_out_csv}")

    test_counts = test_df["technique_id"].value_counts()
    small_classes = test_counts[test_counts < args.min_test_windows_per_class]
    if not small_classes.empty:
        print(
            "[WARN] Some test classes are small for stable estimates:\n"
            f"{small_classes.to_string()}"
        )

    x_test = test_df.drop(columns=["technique_id"])
    y_true = test_df["technique_id"]
    y_pred = model.predict(x_test)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_test)
        max_probability = probabilities.max(axis=1)
    else:
        max_probability = [None] * len(test_df)

    prediction_base_cols = [col for col in ["window_id", "scenario_name"] if col in test_df.columns]
    predictions_df = test_df[prediction_base_cols].copy()
    predictions_df["true_technique_id"] = y_true.values
    predictions_df["predicted_technique_id"] = y_pred
    predictions_df["predicted_probability"] = max_probability
    predictions_path = RESULTS_DIR / f"{args.results_prefix}_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    print(f"[OK] Wrote {predictions_path}")

    metrics, per_class_df, confusion_df = compute_evaluation(
        y_true.reset_index(drop=True),
        pd.Series(y_pred),
    )
    save_evaluation_artifacts(
        metrics=metrics,
        per_class_df=per_class_df,
        confusion_df=confusion_df,
        output_prefix=args.results_prefix,
        results_dir=RESULTS_DIR,
    )

    split_summary = dict(split_result.split_summary)
    split_summary.update(
        {
            "rows_train_features": int(len(train_df)),
            "rows_test_features": int(len(test_df)),
            "rows_purged_windows": int(len(split_result.purged_windows)),
        }
    )
    _save_split_artifacts(split_result, train_df, test_df, split_summary)
    _print_split_counts(train_df, test_df)

    training_summary = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "num_classes": int(class_count),
        "classes": sorted(working_df["technique_id"].unique().tolist()),
        "numeric_feature_count": int(len(numeric_cols)),
        "model_path": str(model_path),
        "split_method": "purged_contiguous_per_scenario",
        "train_fraction": float(args.train_fraction),
        "purge_gap_windows": int(args.purge_gap_windows),
        "window_size": int(WINDOW_SIZE),
        "window_stride": int(WINDOW_STRIDE),
    }
    summary_path = RESULTS_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(training_summary, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {summary_path}")

    print("\n========== TRAINING ==========")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
