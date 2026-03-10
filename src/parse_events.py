from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json
import re

import pandas as pd


RAW_DATA_DIR = Path("data/raw/mordor")
INTERIM_DATA_DIR = Path("data/interim")

DATASET_LABELS = {
    "execution_empire_launcher_vbs": "T1059",
    "discovery_empire_shell_net_local_users": "T1087",
    "defense_evasion_cmd_mshta_vbscript_execute_psh": "T1218",
    "persistence_run_keys_standard_user": "T1547",
    "credential_access_mimikatz_logonpasswords": "T1003",
}


def normalize_key(key: str) -> str:
    """Normalize keys for loose matching."""
    return re.sub(r"[^a-z0-9]", "", key.lower())


def get_value_ci(obj: dict[str, Any], target_key: str) -> Any:
    """Case-insensitive key lookup with loose normalization."""
    target_norm = normalize_key(target_key)
    for k, v in obj.items():
        if normalize_key(k) == target_norm:
            return v
    return None


def get_nested_ci(obj: Any, *path_options: str) -> Any:
    """
    Try several dotted key paths against nested dicts with case-insensitive matching.
    Example paths:
      - "TimeCreated"
      - "winlog.event_id"
      - "event_data.CommandLine"
    """
    for path in path_options:
        current = obj
        ok = True
        for part in path.split("."):
            if not isinstance(current, dict):
                ok = False
                break
            current = get_value_ci(current, part)
            if current is None:
                ok = False
                break
        if ok:
            return current
    return None


def read_json_events(path: Path) -> list[dict[str, Any]]:
    """
    Read one JSON file robustly.
    Supports:
      - JSONL (one JSON object per line)
      - one JSON array of objects
      - one JSON object
    """
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []

    # Try full-file JSON first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass

    # Fallback to JSONL
    events: list[dict[str, Any]] = []
    for line_num, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                events.append(item)
        except json.JSONDecodeError:
            print(f"[WARN] Skipping malformed JSON line {line_num} in {path}")
    return events


def extract_user(event: dict[str, Any]) -> Any:
    user_candidates = [
        "User",
        "TargetUserName",
        "SubjectUserName",
        "AccountName",
        "winlog.user.name",
        "user.name",
        "event_data.User",
        "event_data.TargetUserName",
        "event_data.SubjectUserName",
    ]
    return get_nested_ci(event, *user_candidates)


def extract_row(
    event: dict[str, Any],
    scenario_name: str,
    source_file: Path,
    technique_id: str | None,
) -> dict[str, Any]:
    """
    Flatten one event into a stable schema.
    """
    timestamp = get_nested_ci(
        event,
        "TimeGenerated",
        "TimeCreated",
        "@timestamp",
        "timestamp",
        "winlog.time_created",
    )

    event_id = get_nested_ci(
        event,
        "EventID",
        "event_id",
        "winlog.event_id",
    )

    channel = get_nested_ci(
        event,
        "Channel",
        "channel",
        "winlog.channel",
    )

    provider = get_nested_ci(
        event,
        "Provider",
        "EventSourceName",
        "winlog.provider_name",
    )

    computer = get_nested_ci(
        event,
        "Computer",
        "host.hostname",
        "winlog.computer_name",
    )

    image = get_nested_ci(
        event,
        "Image",
        "event_data.Image",
        "winlog.event_data.Image",
        "process.executable",
    )

    command_line = get_nested_ci(
        event,
        "CommandLine",
        "event_data.CommandLine",
        "winlog.event_data.CommandLine",
        "process.command_line",
    )

    parent_image = get_nested_ci(
        event,
        "ParentImage",
        "event_data.ParentImage",
        "winlog.event_data.ParentImage",
        "process.parent.executable",
    )

    parent_command_line = get_nested_ci(
        event,
        "ParentCommandLine",
        "event_data.ParentCommandLine",
        "winlog.event_data.ParentCommandLine",
        "process.parent.command_line",
    )

    process_guid = get_nested_ci(
        event,
        "ProcessGuid",
        "event_data.ProcessGuid",
        "winlog.event_data.ProcessGuid",
    )

    parent_process_guid = get_nested_ci(
        event,
        "ParentProcessGuid",
        "event_data.ParentProcessGuid",
        "winlog.event_data.ParentProcessGuid",
    )

    message = get_nested_ci(
        event,
        "Message",
        "message",
    )

    task = get_nested_ci(
        event,
        "Task",
        "task",
        "winlog.task",
    )

    user_value = extract_user(event)

    return {
        "timestamp": timestamp,
        "event_id": str(event_id) if event_id is not None else None,
        "channel": channel,
        "provider": provider,
        "computer": computer,
        "user": user_value,
        "image": image,
        "command_line": command_line,
        "parent_image": parent_image,
        "parent_command_line": parent_command_line,
        "process_guid": process_guid,
        "parent_process_guid": parent_process_guid,
        "task": task,
        "message": message,
        "technique_id": technique_id,
        "scenario_name": scenario_name,
        "source_file": str(source_file),
    }


def iter_scenario_dirs(root_dir: Path) -> Iterable[Path]:
    """
    Treat each top-level extracted folder under data/raw/mordor as one scenario.
    Skips zip folders/files.
    """
    for path in sorted(root_dir.iterdir()):
        if path.is_dir() and path.name.lower() != "zips":
            yield path


def parse_scenario_dir(scenario_dir: Path) -> list[dict[str, Any]]:
    scenario_name = scenario_dir.name
    technique_id = DATASET_LABELS.get(scenario_name)

    rows: list[dict[str, Any]] = []
    json_files = sorted(scenario_dir.rglob("*.json"))

    if not json_files:
        print(f"[WARN] No JSON files found in {scenario_dir}")
        return rows

    print(f"[INFO] Parsing {scenario_name} ({len(json_files)} json files)")

    for json_file in json_files:
        events = read_json_events(json_file)
        for event in events:
            row = extract_row(
                event=event,
                scenario_name=scenario_name,
                source_file=json_file,
                technique_id=technique_id,
            )
            rows.append(row)

    return rows


def build_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)

    if df.empty:
        return df

    # Normalize timestamps where possible
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    # String cleanup for common text fields
    text_cols = [
        "channel",
        "provider",
        "computer",
        "user",
        "image",
        "command_line",
        "parent_image",
        "parent_command_line",
        "task",
        "message",
        "technique_id",
        "scenario_name",
        "source_file",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype("string")

    # Sort for later sliding-window creation
    sort_cols = [c for c in ["scenario_name", "timestamp"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    return df


def save_dataframe(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / "parsed_events.parquet"
    csv_path = out_dir / "parsed_events.csv"

    try:
        df.to_parquet(parquet_path, index=False)
        print(f"[OK] Wrote {parquet_path}")
    except Exception as exc:
        print(f"[WARN] Could not write parquet: {exc}")

    df.to_csv(csv_path, index=False)
    print(f"[OK] Wrote {csv_path}")


def main() -> None:
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW_DATA_DIR}")

    all_rows: list[dict[str, Any]] = []

    for scenario_dir in iter_scenario_dirs(RAW_DATA_DIR):
        rows = parse_scenario_dir(scenario_dir)
        all_rows.extend(rows)

    df = build_dataframe(all_rows)

    print("\n========== SUMMARY ==========")
    print(f"Rows parsed: {len(df)}")
    if not df.empty:
        print("Columns:", list(df.columns))
        print("\nTechnique counts:")
        print(df["technique_id"].value_counts(dropna=False))
        print("\nScenario counts:")
        print(df["scenario_name"].value_counts(dropna=False))

    save_dataframe(df, INTERIM_DATA_DIR)


if __name__ == "__main__":
    main()