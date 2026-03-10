from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupKFold


REQUIRED_SPLIT_COLUMNS = [
    "window_id",
    "scenario_name",
    "technique_id",
    "window_start_idx",
    "window_end_idx",
]


@dataclass(frozen=True)
class PurgedSplitResult:
    train_windows: pd.DataFrame
    test_windows: pd.DataFrame
    purged_windows: pd.DataFrame
    scenario_summary: pd.DataFrame
    split_summary: dict[str, Any]


def _validate_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_SPLIT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "Split metadata is missing required columns: "
            f"{missing}. Rebuild windows/features before training."
        )


def _ordered_scenario_windows(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = [col for col in ["window_start_idx", "window_end_idx", "window_id"] if col in df.columns]
    ordered = df.sort_values(sort_cols).reset_index(drop=True).copy()
    if "scenario_window_index" not in ordered.columns:
        ordered["scenario_window_index"] = range(len(ordered))
    return ordered


def find_boundary_overlap_violations(
    train_windows: pd.DataFrame,
    test_windows: pd.DataFrame,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    scenarios = sorted(set(train_windows["scenario_name"]) & set(test_windows["scenario_name"]))

    for scenario_name in scenarios:
        train_part = train_windows[train_windows["scenario_name"] == scenario_name]
        test_part = test_windows[test_windows["scenario_name"] == scenario_name]
        if train_part.empty or test_part.empty:
            continue

        max_train_end = int(train_part["window_end_idx"].max())
        min_test_start = int(test_part["window_start_idx"].min())
        if max_train_end >= min_test_start:
            violations.append(
                {
                    "scenario_name": scenario_name,
                    "max_train_window_end_idx": max_train_end,
                    "min_test_window_start_idx": min_test_start,
                }
            )

    return violations


def purged_contiguous_split(
    windows_df: pd.DataFrame,
    train_fraction: float,
    purge_gap_windows: int,
    window_size: int,
    window_stride: int,
) -> PurgedSplitResult:
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"train_fraction must be in (0, 1). Received: {train_fraction}")
    if purge_gap_windows < 0:
        raise ValueError(f"purge_gap_windows must be >= 0. Received: {purge_gap_windows}")
    if window_size <= 0 or window_stride <= 0:
        raise ValueError("window_size and window_stride must both be > 0.")

    _validate_required_columns(windows_df)
    df = windows_df.copy()

    for col in ["window_start_idx", "window_end_idx"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    purged_parts: list[pd.DataFrame] = []
    scenario_rows: list[dict[str, Any]] = []

    for scenario_name, scenario_df in df.groupby("scenario_name", sort=True):
        ordered = _ordered_scenario_windows(scenario_df)
        total = len(ordered)

        if total < 2:
            raise ValueError(
                f"Scenario '{scenario_name}' has only {total} windows; cannot create train/test split."
            )

        raw_boundary = int(total * train_fraction)
        raw_boundary = min(max(raw_boundary, 1), total - 1)

        # Keep at least one window on each side after purge.
        max_gap = max(0, min(raw_boundary - 1, total - raw_boundary - 1))
        effective_gap = min(purge_gap_windows, max_gap)

        train_end = raw_boundary - effective_gap
        test_start = raw_boundary + effective_gap

        extra_boundary_purged = 0
        while (
            train_end > 0
            and test_start < total
            and int(ordered.iloc[train_end - 1]["window_end_idx"])
            >= int(ordered.iloc[test_start]["window_start_idx"])
        ):
            # Remove nearest test-boundary windows first, preserving >=1 test row.
            if total - (test_start + 1) >= 1:
                test_start += 1
                extra_boundary_purged += 1
            elif train_end - 1 >= 1:
                train_end -= 1
                extra_boundary_purged += 1
            else:
                raise ValueError(
                    f"Could not resolve boundary overlap for scenario '{scenario_name}'. "
                    "Try smaller window_size or larger stride."
                )

        train_part = ordered.iloc[:train_end].copy()
        purged_part = ordered.iloc[train_end:test_start].copy()
        test_part = ordered.iloc[test_start:].copy()

        if train_part.empty or test_part.empty:
            raise ValueError(
                f"Scenario '{scenario_name}' ended with empty split: "
                f"train={len(train_part)}, test={len(test_part)}, purged={len(purged_part)}"
            )

        train_parts.append(train_part)
        purged_parts.append(purged_part)
        test_parts.append(test_part)

        scenario_rows.append(
            {
                "scenario_name": scenario_name,
                "technique_id": str(train_part["technique_id"].iloc[0]),
                "total_windows": int(total),
                "raw_boundary_index": int(raw_boundary),
                "effective_purge_gap_windows": int(effective_gap),
                "extra_boundary_purged_windows": int(extra_boundary_purged),
                "train_windows": int(len(train_part)),
                "purged_windows": int(len(purged_part)),
                "test_windows": int(len(test_part)),
                "train_last_window_end_idx": int(train_part["window_end_idx"].max()),
                "test_first_window_start_idx": int(test_part["window_start_idx"].min()),
            }
        )

    train_windows = pd.concat(train_parts, ignore_index=True)
    test_windows = pd.concat(test_parts, ignore_index=True)
    purged_windows = pd.concat(purged_parts, ignore_index=True)
    scenario_summary = pd.DataFrame(scenario_rows).sort_values("scenario_name").reset_index(drop=True)

    train_ids = set(train_windows["window_id"].astype(str))
    test_ids = set(test_windows["window_id"].astype(str))
    overlap_ids = train_ids & test_ids
    if overlap_ids:
        sample = sorted(list(overlap_ids))[:10]
        raise AssertionError(
            f"Leakage detected: {len(overlap_ids)} window_id values appear in both splits. Sample: {sample}"
        )

    violations = find_boundary_overlap_violations(train_windows, test_windows)
    if violations:
        raise AssertionError(
            "Leakage detected after purge: train/test boundaries still overlap by event indices. "
            f"Violations: {violations}"
        )

    split_summary: dict[str, Any] = {
        "rows_total": int(len(df)),
        "rows_train": int(len(train_windows)),
        "rows_test": int(len(test_windows)),
        "rows_purged": int(len(purged_windows)),
        "scenarios_total": int(df["scenario_name"].nunique()),
        "train_fraction": float(train_fraction),
        "purge_gap_windows_requested": int(purge_gap_windows),
        "window_size": int(window_size),
        "window_stride": int(window_stride),
        "technique_counts_train": {
            str(k): int(v) for k, v in train_windows["technique_id"].value_counts().to_dict().items()
        },
        "technique_counts_test": {
            str(k): int(v) for k, v in test_windows["technique_id"].value_counts().to_dict().items()
        },
        "scenario_counts_train": {
            str(k): int(v) for k, v in train_windows["scenario_name"].value_counts().to_dict().items()
        },
        "scenario_counts_test": {
            str(k): int(v) for k, v in test_windows["scenario_name"].value_counts().to_dict().items()
        },
    }

    return PurgedSplitResult(
        train_windows=train_windows,
        test_windows=test_windows,
        purged_windows=purged_windows,
        scenario_summary=scenario_summary,
        split_summary=split_summary,
    )


def grouped_cv_splits(
    df: pd.DataFrame,
    group_col: str = "scenario_name",
    n_splits: int = 5,
) -> list[tuple[pd.Index, pd.Index]]:
    if group_col not in df.columns:
        raise ValueError(f"Missing group column for grouped CV: {group_col}")
    groups = df[group_col].astype(str)
    unique_groups = groups.nunique()
    if unique_groups < 2:
        raise ValueError("Grouped CV requires at least 2 unique groups.")

    effective_splits = min(n_splits, unique_groups)
    splitter = GroupKFold(n_splits=effective_splits)

    splits: list[tuple[pd.Index, pd.Index]] = []
    for train_idx, test_idx in splitter.split(df, groups=groups):
        splits.append((pd.Index(train_idx), pd.Index(test_idx)))
    return splits
