from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import RESULTS_DIR, ensure_project_dirs
from .load_mordor import build_manifest
from .parse_events import detect_json_format, iter_json_events


def first_event_keys(path: Path, limit: int = 25) -> list[str]:
    for event in iter_json_events(path):
        if isinstance(event, dict):
            return sorted(event.keys())[:limit]
    return []


def inspect_files() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for scenario in build_manifest():
        for json_file in scenario.json_files:
            rows.append(
                {
                    "scenario_name": scenario.scenario_name,
                    "canonical_name": scenario.canonical_name,
                    "technique_id": scenario.technique_id,
                    "file_path": str(json_file),
                    "size_mb": round(json_file.stat().st_size / (1024 * 1024), 3),
                    "json_format_guess": detect_json_format(json_file),
                    "sample_keys": json.dumps(first_event_keys(json_file)),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "scenario_name",
                "canonical_name",
                "technique_id",
                "file_path",
                "size_mb",
                "json_format_guess",
                "sample_keys",
            ]
        )

    return pd.DataFrame(rows).sort_values(["scenario_name", "file_path"]).reset_index(drop=True)


def main() -> None:
    ensure_project_dirs()
    df = inspect_files()

    if df.empty:
        print("No files found to inspect.")
        return

    print(df[["scenario_name", "technique_id", "json_format_guess", "size_mb"]].to_string(index=False))

    csv_path = RESULTS_DIR / "dataset_inspection.csv"
    json_path = RESULTS_DIR / "dataset_inspection.json"
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)

    print(f"\n[OK] Wrote {csv_path}")
    print(f"[OK] Wrote {json_path}")


if __name__ == "__main__":
    main()
