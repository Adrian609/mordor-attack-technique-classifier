from __future__ import annotations

from math import ceil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "mordor"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

WINDOW_SIZE = 20
WINDOW_STRIDE = 5

TEST_SIZE = 0.2
TRAIN_FRACTION = 0.8
RANDOM_STATE = 42
MIN_TEST_WINDOWS_PER_CLASS = 10
# Purge windows around the train/test boundary to avoid overlap leakage.
# For overlapping windows, minimum safe gap in windows is ceil(window_size / stride) - 1.
DEFAULT_PURGE_GAP_WINDOWS = max(0, ceil(WINDOW_SIZE / WINDOW_STRIDE) - 1)

BASE_DATASET_LABELS = {
    "execution_empire_launcher_vbs": "T1059",
    "discovery_empire_shell_net_local_users": "T1087",
    "defense_evasion_cmd_mshta_vbscript_execute_psh": "T1218",
    "persistence_run_keys_standard_user": "T1547",
    "credential_access_mimikatz_logonpasswords": "T1003",
}

SCENARIO_ALIASES = {
    "defense_evasion_mshta_vbscript_execute_psh": "defense_evasion_cmd_mshta_vbscript_execute_psh",
}

DATASET_LABELS = {
    **BASE_DATASET_LABELS,
    **{
        alias: BASE_DATASET_LABELS[canonical]
        for alias, canonical in SCENARIO_ALIASES.items()
        if canonical in BASE_DATASET_LABELS
    },
}

SUSPICIOUS_EXECUTABLES = (
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "wscript.exe",
    "cscript.exe",
    "mshta.exe",
    "rundll32.exe",
    "regsvr32.exe",
    "certutil.exe",
    "wmic.exe",
    "bitsadmin.exe",
    "mimikatz.exe",
)

PARSED_EVENT_COLUMNS = [
    "timestamp",
    "event_id",
    "channel",
    "provider",
    "computer",
    "user",
    "image",
    "command_line",
    "parent_image",
    "parent_command_line",
    "process_guid",
    "parent_process_guid",
    "message",
    "technique_id",
    "scenario_name",
    "source_file",
    "event_index",
]

WINDOW_COLUMNS = [
    "window_id",
    "scenario_name",
    "technique_id",
    "scenario_window_index",
    "window_start_idx",
    "window_end_idx",
    "start_offset",
    "end_offset",
    "start_timestamp",
    "end_timestamp",
    "event_count",
    "event_ids_json",
    "channels_json",
    "images_json",
    "command_lines_json",
    "command_line_text",
]

FEATURE_METADATA_COLUMNS = [
    "window_id",
    "scenario_name",
    "technique_id",
    "scenario_window_index",
    "window_start_idx",
    "window_end_idx",
    "command_line_text",
]


def canonical_scenario_name(name: str) -> str:
    return SCENARIO_ALIASES.get(name, name)


def technique_for_scenario(name: str) -> str | None:
    return DATASET_LABELS.get(name) or DATASET_LABELS.get(canonical_scenario_name(name))


def ensure_project_dirs() -> None:
    for path in (INTERIM_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, NOTEBOOKS_DIR):
        path.mkdir(parents=True, exist_ok=True)
