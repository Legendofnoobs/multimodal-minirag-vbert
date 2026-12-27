"""Single-command end-to-end demo & evaluation runner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(label: str, args: list[str]) -> None:
    print(f"\n=== {label} ===")
    res = subprocess.run([sys.executable] + args, cwd=str(ROOT), check=False)
    if res.returncode != 0:
        raise SystemExit(f"Step failed: {label} (exit code {res.returncode})")


def main() -> None:
    if not (ROOT / "data" / "eval_queries.json").exists():
        run_step("Step 1/3: Prepare ViDoRe dataset subset", ["-m", "scripts.setup_data"])
    else:
        print("\n=== Step 1/3: Dataset already prepared (skipping download) ===")

    run_step("Step 2/3: Run full ablation evaluation", ["-m", "src.evaluate"])
    run_step("Step 3/3: Generate matplotlib plots", ["-m", "scripts.plot_results"])
    print("\nDone! Outputs saved to results/ablation_table.md and results/plots/")


if __name__ == "__main__":
    main()
