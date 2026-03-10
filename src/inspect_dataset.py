from pathlib import Path
import json

DATASET_DIR = Path("data/raw/mordor/execution_empire_launcher_vbs")

json_files = list(DATASET_DIR.rglob("*.json"))
print(f"Found {len(json_files)} JSON files")

if json_files:
    sample = json_files[0]
    print(f"Sample file: {sample}")

    with open(sample, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == "{":
            data = json.load(f)
            print(type(data))
            if isinstance(data, dict):
                print("Top-level keys:", list(data.keys())[:20])
        elif first_char == "[":
            data = json.load(f)
            print(type(data))
            if isinstance(data, list) and data:
                print("First item type:", type(data[0]))
                if isinstance(data[0], dict):
                    print("First item keys:", list(data[0].keys())[:20])
        else:
            first_line = f.readline()
            print("Looks like JSONL or text")
            print(first_line[:500])