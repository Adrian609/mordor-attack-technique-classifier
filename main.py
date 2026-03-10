from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    name: str
    module: str


PIPELINE_STEPS = [
    Step("inspect", "src.inspect_dataset"),
    Step("parse", "src.parse_events"),
    Step("windows", "src.build_windows"),
    Step("features", "src.build_features"),
    Step("train", "src.train"),
    Step("evaluate", "src.evaluate"),
    Step("predict", "src.predict"),
]


def _run_module(module: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, "-m", module]
    if extra_args:
        cmd.extend(extra_args)
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Mordor ATT&CK classifier pipeline.")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "inspect", "parse", "windows", "features", "train", "evaluate", "predict"],
        help="Stage to run. Default: all",
    )
    parser.add_argument(
        "--include-proba",
        action="store_true",
        help="Only used with predict/all: include max predicted probability in outputs.",
    )
    args = parser.parse_args()

    if args.stage == "all":
        selected = PIPELINE_STEPS
    else:
        selected = [step for step in PIPELINE_STEPS if step.name == args.stage]

    for step in selected:
        step_args = ["--include-proba"] if step.name == "predict" and args.include_proba else []
        _run_module(step.module, extra_args=step_args)


if __name__ == "__main__":
    main()
