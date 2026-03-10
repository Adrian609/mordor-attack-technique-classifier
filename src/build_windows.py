from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .config import (
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    WINDOW_COLUMNS,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    ensure_project_dirs,
    technique_for_scenario,
)


def _load_parsed_events() -> pd.DataFrame:
    parquet_path = INTERIM_DATA_DIR / "parsed_events.parquet"
    csv_path = INTERIM_DATA_DIR / "parsed_events.csv"

    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)

    raise FileNotFoundError("Parsed events not found. Run `python -m src.parse_events` first.")


def _clean_list(values: pd.Series) -> list[str]:
    out: list[str] = []
    for value in values.tolist():
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            out.append(text)
    return out


def _json_dump(items: list[str]) -> str:
    return json.dumps(items, ensure_ascii=False)


def build_event_windows(
    events_df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
) -> pd.DataFrame:
    if events_df.empty:
        return pd.DataFrame(columns=WINDOW_COLUMNS)

    rows: list[dict[str, Any]] = []
    window_counter = 0

    sort_cols = [col for col in ["timestamp", "source_file", "event_index"] if col in events_df.columns]

    for scenario_name, scenario_df in events_df.groupby("scenario_name", sort=True):
        ordered = scenario_df.sort_values(sort_cols, na_position="last").reset_index(drop=True)
        total_events = len(ordered)

        if total_events < window_size:
            print(
                f"[WARN] Skipping scenario {scenario_name}: "
                f"{total_events} events < window size ({window_size})"
            )
            continue

        scenario_window_index = 0
        for start in range(0, total_events - window_size + 1, stride):
            end = start + window_size
            chunk = ordered.iloc[start:end]

            techniques = chunk["technique_id"].dropna()
            if techniques.empty:
                technique_id = technique_for_scenario(scenario_name)
            else:
                technique_id = techniques.mode().iloc[0]

            event_ids = _clean_list(chunk["event_id"])
            channels = _clean_list(chunk["channel"])
            images = _clean_list(chunk["image"])
            command_lines = _clean_list(chunk["command_line"])

            rows.append(
                {
                    "window_id": f"w{window_counter:06d}",
                    "scenario_name": scenario_name,
                    "technique_id": technique_id,
                    "scenario_window_index": scenario_window_index,
                    "window_start_idx": start,
                    "window_end_idx": end - 1,
                    # Backward-compatible aliases
                    "start_offset": start,
                    "end_offset": end - 1,
                    "start_timestamp": chunk["timestamp"].iloc[0] if "timestamp" in chunk else pd.NaT,
                    "end_timestamp": chunk["timestamp"].iloc[-1] if "timestamp" in chunk else pd.NaT,
                    "event_count": len(chunk),
                    "event_ids_json": _json_dump(event_ids),
                    "channels_json": _json_dump(channels),
                    "images_json": _json_dump(images),
                    "command_lines_json": _json_dump(command_lines),
                    "command_line_text": " ".join(command_lines),
                }
            )
            window_counter += 1
            scenario_window_index += 1

    windows_df = pd.DataFrame(rows, columns=WINDOW_COLUMNS)

    if not windows_df.empty:
        windows_df["start_timestamp"] = pd.to_datetime(
            windows_df["start_timestamp"], errors="coerce", utc=True
        )
        windows_df["end_timestamp"] = pd.to_datetime(
            windows_df["end_timestamp"], errors="coerce", utc=True
        )

    return windows_df


def save_windows(df: pd.DataFrame) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    parquet_path = PROCESSED_DATA_DIR / "event_windows.parquet"
    csv_path = PROCESSED_DATA_DIR / "event_windows.csv"

    try:
        df.to_parquet(parquet_path, index=False)
        print(f"[OK] Wrote {parquet_path}")
    except Exception as exc:
        print(f"[WARN] Could not write parquet ({parquet_path}): {exc}")

    df.to_csv(csv_path, index=False)
    print(f"[OK] Wrote {csv_path}")


def main() -> None:
    ensure_project_dirs()
    events_df = _load_parsed_events()
    windows_df = build_event_windows(events_df)

    print("\n========== WINDOW SUMMARY ==========")
    print(f"Windows created: {len(windows_df)}")
    if not windows_df.empty:
        print("\nTechnique counts:")
        print(windows_df["technique_id"].value_counts(dropna=False).to_string())

    save_windows(windows_df)


if __name__ == "__main__":
    main()
