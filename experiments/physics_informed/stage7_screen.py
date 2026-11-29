"""Export and screen Stage 7 checkpoints with the unchanged Stage 6 protocol."""
import argparse

from final_screen import screen, watch
from stage7_config import RUN, SEEDS


def compare():
    from stage7_report import build

    build()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", nargs=2, metavar=("CANDIDATE", "STEP"))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.screen:
        name, step = args.screen
        screen(name, int(step), RUN, SEEDS[name])
    elif args.report:
        compare()
    else:
        watch(RUN, SEEDS, compare, __file__, "g7")
