"""Train with the default settings below, resuming from the run's latest checkpoint if it has one.

    python run.py                                     # corpus/ next to this folder, results in ./results/default/
    python run.py --corpus /data/corpus --workers 4   # flags added here replace the matching default setting

RECIPE holds the settings: seed 0, 32,768 updates of batch 128 on one cosine schedule, FP32 with TF32 off,
checkpoints at 4,096 / 8,192 / 16,384 / 24,576 / 32,768 and a recovery checkpoint every 2,048 updates. Flags given on
the command line come after RECIPE, and when a flag appears twice the last one wins.
"""
import sys

import train

RECIPE = ["--seeds", "1", "--first-seed", "0", "--steps", "32768",
          "--milestones", "4096", "8192", "16384", "24576", "32768", "--recovery-interval", "2048",
          "--batch-size", "128", "--val-frac", ".1", "--precision", "32-true", "--disable-tf32",
          "--workers", "2"]


def main(argv=None):
    args = train.parse_args(RECIPE + list(sys.argv[1:] if argv is None else argv))
    run_dir = train.run_directory(args, args.first_seed)
    if (run_dir / f"step_{args.steps:05d}" / "training.ckpt").exists():
        print(f"training already complete: {run_dir}", file=sys.stderr)
        return
    if args.resume_checkpoint is None and not (run_dir / "done.json").exists():
        args.resume_checkpoint = train.latest_checkpoint(run_dir)
        if args.resume_checkpoint:
            print(f"resuming from {args.resume_checkpoint}", file=sys.stderr)
    train.run(args)


if __name__ == "__main__":
    main()
