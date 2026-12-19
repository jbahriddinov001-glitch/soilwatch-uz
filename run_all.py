#!/usr/bin/env python
"""SaltWatch UZ orchestrator.

  python run_all.py --mode preflight   # authenticate + inspect datasets -> DATASET_AUDIT.md
  python run_all.py --mode pilot       # 100 points/basin end to end
  python run_all.py --mode full        # FULL_POINTS_PER_BASIN points/basin end to end
  python run_all.py --mode viz         # redraw figures, map, dashboard + reports (no retraining)
  python run_all.py --mode reports     # rebuild fact sheet + study guide from saved outputs

Exit codes: 0 = success, 2 = blocked (needs human action), 1 = error.
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd  # noqa: E402

from src import config, data_checks, explain_and_viz, preflight, reporting, train_eval  # noqa: E402
from src.config import Paths  # noqa: E402


def run_pipeline(mode: str, paths: Paths, reuse: bool) -> None:
    specs = preflight.load_specs(paths)
    task = specs["salinity"]["target_kind"]
    samples = paths.processed / f"samples_{mode}.csv"
    sens = specs["years"].get("sensitivity_year")
    recent_file = paths.processed / f"samples_{mode}_recent_{sens}.csv"
    if reuse and samples.exists():
        print(f"[run] reusing {samples} (--reuse-samples)")
    else:
        from src import gee_pipeline
        gee_pipeline.run(mode, specs, paths)
    df = pd.read_csv(samples)
    recent = pd.read_csv(recent_file) if sens and recent_file.exists() else None
    df, _ = data_checks.run_checks(df, paths, task=task, label=mode)
    train_eval.run(df, paths, task, mode=mode, recent=recent, specs=specs)
    explain_and_viz.run(df, paths)
    reporting.write_reports(paths)
    from src import dashboard
    dashboard.write(paths)


def redraw(paths: Paths, source: str) -> None:
    """Figures, map, dashboard and reports from saved outputs - no Earth Engine, no training."""
    from src import boundaries, dashboard
    specs = preflight.load_specs(paths)
    if boundaries.load(paths)[0] is None:
        boundaries.fetch(paths)
    df = pd.read_csv(paths.processed / f"samples_{source}.csv")
    df, _ = data_checks.run_checks(df, paths, task=specs["salinity"]["target_kind"], label=source)
    explain_and_viz.run(df, paths)
    reporting.write_reports(paths)
    dashboard.write(paths)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["preflight", "pilot", "full", "viz", "reports"])
    ap.add_argument("--from", dest="source", default="full", choices=["pilot", "full"],
                    help="for --mode viz: which sample set the saved results came from")
    ap.add_argument("--reuse-samples", action="store_true",
                    help="skip Earth Engine sampling if data/processed/samples_<mode>.csv exists")
    a = ap.parse_args(argv)
    paths = Paths().ensure()
    try:
        if a.mode == "preflight":
            preflight.run(paths)
        elif a.mode == "reports":
            reporting.write_reports(paths)
        elif a.mode == "viz":
            redraw(paths, a.source)
        else:
            if not paths.specs.exists():
                print("[run] no preflight specs yet - running preflight first")
                preflight.run(paths)
            run_pipeline(a.mode, paths, a.reuse_samples)
    except preflight.PreflightBlocked as blk:
        print(blk.render(), file=sys.stderr)
        reporting.write_reports(paths)
        return 2
    except data_checks.DataCheckError as exc:
        print(f"\n[DATA CHECK FAILED] {exc}\nNothing was trained. Inspect "
              f"data/processed/ and reports/DATASET_AUDIT.md.", file=sys.stderr)
        return 1
    print(f"[run] mode={a.mode} finished OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
