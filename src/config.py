from pathlib import Path

PROJECT_ROOT = Path(".")
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "mordor"
INTERIM_DATA_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

WINDOW_SIZE = 20
WINDOW_STRIDE = 5

DATASET_LABELS = {
    "execution_empire_launcher_vbs": "T1059",
    "discovery_empire_shell_net_local_users": "T1087",
    "defense_evasion_cmd_mshta_vbscript_execute_psh": "T1218",
    "persistence_run_keys_standard_user": "T1547",
    "credential_access_mimikatz_logonpasswords": "T1003",
}