from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pandas as pd

from .config import (
    FEATURE_METADATA_COLUMNS,
    PROCESSED_DATA_DIR,
    SUSPICIOUS_EXECUTABLES,
    ensure_project_dirs,
)


def _load_windows() -> pd.DataFrame:
    parquet_path = PROCESSED_DATA_DIR / "event_windows.parquet"
    csv_path = PROCESSED_DATA_DIR / "event_windows.csv"

    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)

    raise FileNotFoundError("Event windows not found. Run `python -m src.build_windows` first.")


def _parse_json_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]

    text = str(value).strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(v) for v in parsed if str(v).strip()]
    except json.JSONDecodeError:
        pass

    return [chunk for chunk in text.split() if chunk]


def _safe_token(value: str) -> str:
    token = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    return token.strip("_") or "unknown"


def _image_basename(path_value: str) -> str:
    candidate = path_value.strip().strip('"').lower()
    candidate = candidate.replace("/", "\\")
    return candidate.split("\\")[-1] if "\\" in candidate else candidate


def build_feature_table(windows_df: pd.DataFrame) -> pd.DataFrame:
    if windows_df.empty:
        return pd.DataFrame(columns=FEATURE_METADATA_COLUMNS)

    rows: list[dict[str, Any]] = []

    for _, row in windows_df.iterrows():
        event_ids = _parse_json_list(row.get("event_ids_json"))
        channels = _parse_json_list(row.get("channels_json"))
        images = _parse_json_list(row.get("images_json"))
        command_lines = _parse_json_list(row.get("command_lines_json"))

        event_counts = Counter(event_ids)
        channel_counts = Counter(channels)

        image_names = {_image_basename(image) for image in images if image.strip()}
        combined_text = " ".join(images + command_lines).lower()

        feature_row: dict[str, Any] = {col: row.get(col) for col in FEATURE_METADATA_COLUMNS}
        feature_row["command_line_text"] = str(row.get("command_line_text") or "")
        feature_row["event_count"] = int(row.get("event_count") or len(event_ids))
        feature_row["unique_image_count"] = int(len(image_names))

        for event_id, count in event_counts.items():
            feature_row[f"event_id_count__{_safe_token(str(event_id))}"] = int(count)

        for channel, count in channel_counts.items():
            feature_row[f"channel_count__{_safe_token(str(channel))}"] = int(count)

        suspicious_hits = 0
        for executable in SUSPICIOUS_EXECUTABLES:
            indicator = int(executable in combined_text)
            feature_row[f"suspicious__{_safe_token(executable)}"] = indicator
            suspicious_hits += indicator

        feature_row["suspicious_exec_count"] = suspicious_hits
        feature_row["has_any_suspicious_exec"] = int(suspicious_hits > 0)
        rows.append(feature_row)

    features_df = pd.DataFrame(rows)

    for meta_col in FEATURE_METADATA_COLUMNS:
        if meta_col not in features_df.columns:
            features_df[meta_col] = pd.NA

    numeric_cols = [col for col in features_df.columns if col not in FEATURE_METADATA_COLUMNS]
    for col in numeric_cols:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce").fillna(0)

    ordered_cols = FEATURE_METADATA_COLUMNS + sorted(
        [col for col in features_df.columns if col not in FEATURE_METADATA_COLUMNS]
    )
    return features_df[ordered_cols]


def save_features(df: pd.DataFrame) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    parquet_path = PROCESSED_DATA_DIR / "window_features.parquet"
    csv_path = PROCESSED_DATA_DIR / "window_features.csv"

    try:
        df.to_parquet(parquet_path, index=False)
        print(f"[OK] Wrote {parquet_path}")
    except Exception as exc:
        print(f"[WARN] Could not write parquet ({parquet_path}): {exc}")

    df.to_csv(csv_path, index=False)
    print(f"[OK] Wrote {csv_path}")


def main() -> None:
    ensure_project_dirs()
    windows_df = _load_windows()
    features_df = build_feature_table(windows_df)

    print("\n========== FEATURE SUMMARY ==========")
    print(f"Rows: {len(features_df)}")
    print(f"Columns: {len(features_df.columns)}")
    if not features_df.empty:
        print("\nTechnique counts:")
        print(features_df["technique_id"].value_counts(dropna=False).to_string())

    save_features(features_df)


if __name__ == "__main__":
    main()
