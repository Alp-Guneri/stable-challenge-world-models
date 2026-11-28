"""Plots and tables for the InfoNCE experiments: the ablation's report with this experiment's panels and colors.

    .venv/bin/python experiments/infonce/report.py --name weights
    .venv/bin/python experiments/infonce/report.py --name contrastive

Writes experiments/infonce/results/<name>/report/ (same files as experiments/ablations/report.py, the grouped figures
being training_by_loss_cnn-mlp.png and top1_by_horizon_by_loss_cnn-mlp.png).
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The ablation's folder first: its report.py and presets.py, not this script.
sys.path.insert(0, str(HERE.parent / "ablations"))
sys.path.insert(1, str(HERE))
import report as ablation_report  # noqa: E402  (experiments/ablations/report.py)
import json  # noqa: E402

from infonce_presets import SUITE_GROUPS, SUITE_STYLE, SUITES  # noqa: E402


def main():
    assert Path(ablation_report.__file__).parent.name == "ablations"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="<results-root>/<name>/")
    p.add_argument("--results-root", type=Path, default=HERE / "results")
    p.add_argument("--smooth", type=int, default=None, help="rolling-mean window in steps (default: run length/200)")
    p.add_argument("--suite", choices=SUITES, default=None,
                   help="panels and colors of this suite (default: the one the run was launched with)")
    args = p.parse_args()
    results = args.results_root / args.name
    suite = args.suite or suite_of(results, args.name)
    ablation_report.report(results, args.smooth, combo_order=SUITES[suite], loss_style=SUITE_STYLE[suite],
                           loss_groups=SUITE_GROUPS[suite])


def suite_of(results, name):
    """The suite a run was launched with (its jobs.json); else the suite named like the run; else "weights"."""
    try:
        suite = json.loads((results / "jobs.json").read_text())["args"]["suite"]
        if suite in SUITES:
            return suite
    except (OSError, ValueError, KeyError):
        pass
    return name if name in SUITES else "weights"


if __name__ == "__main__":
    main()
