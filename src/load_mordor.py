from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import RAW_DATA_DIR, RESULTS_DIR, canonical_scenario_name, technique_for_scenario


@dataclass(frozen=True)
class ScenarioManifest:
    scenario_name: str
    canonical_name: str
    technique_id: str | None
    directory: Path
    json_files: tuple[Path, ...]


def discover_json_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}
    )


def iter_scenario_dirs(raw_data_dir: Path = RAW_DATA_DIR) -> list[Path]:
    if not raw_data_dir.exists():
        return []
    return sorted(
        path
        for path in raw_data_dir.iterdir()
        if path.is_dir() and path.name.lower() != "zips"
    )


def build_manifest(raw_data_dir: Path = RAW_DATA_DIR) -> list[ScenarioManifest]:
    manifest: list[ScenarioManifest] = []
    for scenario_dir in iter_scenario_dirs(raw_data_dir):
        scenario_name = scenario_dir.name
        canonical_name = canonical_scenario_name(scenario_name)
        manifest.append(
            ScenarioManifest(
                scenario_name=scenario_name,
                canonical_name=canonical_name,
                technique_id=technique_for_scenario(scenario_name),
                directory=scenario_dir,
                json_files=tuple(discover_json_files(scenario_dir)),
            )
        )
    return manifest


def manifest_to_dataframe(manifest: list[ScenarioManifest]) -> pd.DataFrame:
    rows = []
    for item in manifest:
        total_bytes = sum(path.stat().st_size for path in item.json_files)
        rows.append(
            {
                "scenario_name": item.scenario_name,
                "canonical_name": item.canonical_name,
                "technique_id": item.technique_id,
                "json_files": len(item.json_files),
                "total_size_mb": round(total_bytes / (1024 * 1024), 3),
                "directory": str(item.directory),
            }
        )

    return pd.DataFrame(rows).sort_values("scenario_name").reset_index(drop=True)


def main() -> None:
    manifest = build_manifest()
    if not manifest:
        raise FileNotFoundError(f"No scenario folders found under: {RAW_DATA_DIR}")

    df = manifest_to_dataframe(manifest)
    print(df.to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "dataset_manifest.csv"
    df.to_csv(out_path, index=False)
    print(f"\n[OK] Wrote manifest to {out_path}")


if __name__ == "__main__":
    main()
