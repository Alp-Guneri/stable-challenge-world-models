"""Measure the memory cost of the real SIGReg batch, including backward."""
import sys

import torch

import train_lewm

if __name__ == "__main__":
    try:
        train_lewm.main()
    finally:
        if torch.cuda.is_initialized():
            mib = 2 ** 20
            print(
                f"CUDA peak allocated {torch.cuda.max_memory_allocated() / mib:.0f} MiB, "
                f"reserved {torch.cuda.max_memory_reserved() / mib:.0f} MiB",
                file=sys.stderr,
                flush=True,
            )
