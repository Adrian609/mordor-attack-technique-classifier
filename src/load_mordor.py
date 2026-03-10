from pathlib import Path

def find_json_files(root_dir: str):
    root = Path(root_dir)
    return sorted(root.rglob("*.json"))

if __name__ == "__main__":
    files = find_json_files("data/raw/mordor")
    print(f"Found {len(files)} JSON files total")
    for path in files[:10]:
        print(path)