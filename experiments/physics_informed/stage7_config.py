"""Stage 7 training slots and seed assignments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "corpus/experiments/campaign-stage7"
SEEDS = {"G1": 0, "G2": 1, "G3": 1, "G4": 1, "G5": 0, "G6": 0, "G7": 0}
NODES = {
    "gpu1902": ("245508_3", "geforce_gtx_2080_ti", ("G1",)),
    "gpu2301": ("245607", "nvidia_l40", ("G2",)),
    "gpu1904": ("245609", "geforce_gtx_2080_ti", ("G3",)),
    "gpu1901": ("245511", "geforce_gtx_2080_ti", ("G4",)),
    "gpu2002": ("245611", "geforce_gtx_2080_ti", ("G5",)),
    "gpu2003": ("245510", "geforce_gtx_2080_ti", ("G6",)),
    "braves": (None, None, ("G7",)),
}
