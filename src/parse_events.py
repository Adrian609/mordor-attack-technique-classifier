from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

from .config import INTERIM_DATA_DIR, PARSED_EVENT_COLUMNS, RAW_DATA_DIR, ensure_project_dirs
from .load_mordor import build_manifest

_MESSAGE_KV_PATTERN = re.compile(r"^\s*([A-Za-z0-9_.\-/ ]+):\s*(.*)$")
_CONTAINER_KEYS = ("events", "records", "data", "items", "logs", "results")


def normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def get_value_ci(obj: dict[str, Any], target_key: str) -> Any:
    target_norm = normalize_key(target_key)
    for key, value in obj.items():
        if normalize_key(key) == target_norm:
            return value
    return None


def get_nested_ci(obj: Any, *path_options: str) -> Any:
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


def _peek_nonempty_lines(path: Path, max_lines: int = 2) -> list[str]:
    lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            lines.append(stripped)
            if len(lines) >= max_lines:
                break
    return lines


def _looks_like_jsonl(lines: list[str]) -> bool:
    if len(lines) < 2:
        return False
    return lines[0].startswith("{") and lines[1].startswith("{")


def detect_json_format(path: Path) -> str:
    lines = _peek_nonempty_lines(path, max_lines=2)
    if not lines:
        return "empty"
    if _looks_like_jsonl(lines):
        return "jsonl"
    first = lines[0][:1]
    if first == "[":
        return "json_array"
    if first == "{":
        return "json_object"
    return "unknown"


def _iter_payload_events(payload: Any) -> Iterator[dict[str, Any]]:
    if isinstance(payload, dict):
        for key in _CONTAINER_KEYS:
            nested = get_value_ci(payload, key)
            if isinstance(nested, list):
                for item in nested:
                    if isinstance(item, dict):
                        yield item
                return
            if isinstance(nested, dict):
                yield nested
                return
        yield payload
        return

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item


def _iter_jsonl_events(path: Path) -> Iterator[dict[str, Any]]:
    warn_count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_num, line in enumerate(handle, start=1):
            payload = line.strip()
            if not payload or payload in {"[", "]"}:
                continue
            if payload.endswith(","):
                payload = payload[:-1].strip()
            if not payload:
                continue

            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                warn_count += 1
                if warn_count <= 5:
                    print(f"[WARN] Skipping malformed JSON line {line_num} in {path}")
                continue

            yield from _iter_payload_events(parsed)


def iter_json_events(path: Path) -> Iterator[dict[str, Any]]:
    lines = _peek_nonempty_lines(path, max_lines=2)
    if _looks_like_jsonl(lines):
        yield from _iter_jsonl_events(path)
        return

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"[WARN] Could not read {path}: {exc}")
        return

    text = text.strip()
    if not text:
        return

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        yield from _iter_jsonl_events(path)
        return

    yield from _iter_payload_events(parsed)


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    text = str(value).strip()
    return text or None


def _parse_message_fields(message: str | None) -> dict[str, str]:
    if not message:
        return {}

    extracted: dict[str, str] = {}
    for raw_line in message.splitlines():
        match = _MESSAGE_KV_PATTERN.match(raw_line)
        if not match:
            continue
        key = normalize_key(match.group(1))
        value = match.group(2).strip()
        if key and value and key not in extracted:
            extracted[key] = value
    return extracted


def _from_event_or_message(
    event: dict[str, Any],
    message_fields: dict[str, str],
    event_paths: Iterable[str],
    message_keys: Iterable[str] = (),
) -> str | None:
    value = get_nested_ci(event, *event_paths)
    if value is not None:
        return _string_or_none(value)

    for key in message_keys:
        msg_value = message_fields.get(normalize_key(key))
        if msg_value:
            return _string_or_none(msg_value)

    return None


def extract_row(
    event: dict[str, Any],
    scenario_name: str,
    technique_id: str | None,
    source_file: Path,
    event_index: int,
) -> dict[str, Any]:
    message = _from_event_or_message(
        event=event,
        message_fields={},
        event_paths=("Message", "message", "winlog.message", "event.original"),
    )
    message_fields = _parse_message_fields(message)

    row = {
        "timestamp": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "@timestamp",
                "timestamp",
                "EventTime",
                "EventReceivedTime",
                "TimeCreated",
                "TimeGenerated",
                "UtcTime",
                "winlog.time_created",
                "event.created",
            ),
            message_keys=("UtcTime",),
        ),
        "event_id": _from_event_or_message(
            event,
            message_fields,
            event_paths=("EventID", "EventId", "event_id", "winlog.event_id"),
            message_keys=("EventID",),
        ),
        "channel": _from_event_or_message(
            event,
            message_fields,
            event_paths=("Channel", "channel", "winlog.channel", "LogName"),
        ),
        "provider": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "Provider",
                "ProviderName",
                "SourceName",
                "EventSourceName",
                "winlog.provider_name",
            ),
        ),
        "computer": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "Computer",
                "Hostname",
                "host.name",
                "host.hostname",
                "winlog.computer_name",
            ),
        ),
        "user": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "User",
                "AccountName",
                "TargetUserName",
                "SubjectUserName",
                "winlog.user.name",
                "user.name",
                "event_data.User",
                "event_data.TargetUserName",
                "event_data.SubjectUserName",
            ),
            message_keys=("User", "AccountName", "TargetUserName", "SubjectUserName"),
        ),
        "image": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "Image",
                "SourceImage",
                "event_data.Image",
                "winlog.event_data.Image",
                "process.executable",
            ),
            message_keys=("Image", "SourceImage"),
        ),
        "command_line": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "CommandLine",
                "event_data.CommandLine",
                "winlog.event_data.CommandLine",
                "process.command_line",
            ),
            message_keys=("CommandLine",),
        ),
        "parent_image": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "ParentImage",
                "event_data.ParentImage",
                "winlog.event_data.ParentImage",
                "process.parent.executable",
            ),
            message_keys=("ParentImage",),
        ),
        "parent_command_line": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "ParentCommandLine",
                "event_data.ParentCommandLine",
                "winlog.event_data.ParentCommandLine",
                "process.parent.command_line",
            ),
            message_keys=("ParentCommandLine",),
        ),
        "process_guid": _from_event_or_message(
            event,
            message_fields,
            event_paths=("ProcessGuid", "event_data.ProcessGuid", "winlog.event_data.ProcessGuid"),
            message_keys=("ProcessGuid",),
        ),
        "parent_process_guid": _from_event_or_message(
            event,
            message_fields,
            event_paths=(
                "ParentProcessGuid",
                "event_data.ParentProcessGuid",
                "winlog.event_data.ParentProcessGuid",
            ),
            message_keys=("ParentProcessGuid",),
        ),
        "message": message,
        "technique_id": technique_id,
        "scenario_name": scenario_name,
        "source_file": str(source_file),
        "event_index": event_index,
    }

    if row["event_id"] is not None:
        row["event_id"] = str(row["event_id"])
    return row


def parse_all_events(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for scenario in build_manifest(raw_data_dir):
        if not scenario.json_files:
            print(f"[WARN] No JSON files found in {scenario.directory}")
            continue

        print(
            f"[INFO] Parsing {scenario.scenario_name} "
            f"({len(scenario.json_files)} files, label={scenario.technique_id})"
        )

        for json_file in scenario.json_files:
            for idx, event in enumerate(iter_json_events(json_file)):
                rows.append(
                    extract_row(
                        event=event,
                        scenario_name=scenario.scenario_name,
                        technique_id=scenario.technique_id,
                        source_file=json_file,
                        event_index=idx,
                    )
                )

    if not rows:
        return pd.DataFrame(columns=PARSED_EVENT_COLUMNS)

    df = pd.DataFrame(rows)

    for col in PARSED_EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[PARSED_EVENT_COLUMNS]
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    string_cols = [col for col in PARSED_EVENT_COLUMNS if col not in {"timestamp", "event_index"}]
    for col in string_cols:
        df[col] = df[col].astype("string")

    df["event_index"] = pd.to_numeric(df["event_index"], errors="coerce").fillna(-1).astype("int64")

    df = df.sort_values(
        ["scenario_name", "timestamp", "source_file", "event_index"],
        na_position="last",
    ).reset_index(drop=True)

    return df


def save_parsed_events(df: pd.DataFrame, out_dir: Path = INTERIM_DATA_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / "parsed_events.parquet"
    csv_path = out_dir / "parsed_events.csv"

    try:
        df.to_parquet(parquet_path, index=False)
        print(f"[OK] Wrote {parquet_path}")
    except Exception as exc:
        print(f"[WARN] Could not write parquet ({parquet_path}): {exc}")

    df.to_csv(csv_path, index=False)
    print(f"[OK] Wrote {csv_path}")


def main() -> None:
    ensure_project_dirs()
    df = parse_all_events()

    print("\n========== PARSE SUMMARY ==========")
    print(f"Rows parsed: {len(df)}")
    if not df.empty:
        print("\nTechnique counts:")
        print(df["technique_id"].value_counts(dropna=False).to_string())
        print("\nScenario counts:")
        print(df["scenario_name"].value_counts(dropna=False).to_string())

    save_parsed_events(df)


if __name__ == "__main__":
    main()
