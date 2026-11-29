"""Shared Stage 1 corpus, split and output paths."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIAGNOSTICS = ROOT / "experiments/state_diagnostics"
sys.path[:0] = [str(ROOT), str(DIAGNOSTICS)]

from data import CACHE, CFG, SCENES, load, prepare

STAGE = ROOT / "corpus/experiments/campaign-stage1"
REF = STAGE / "reference/cnn-mlp-ref/seed0"
CORPUS = ROOT / "corpus"
MILESTONES = [4096, 8192, 16384, 24576, 32768]
DEV_END, HOLDOUT_START = CFG["split_starts"][1:]
SEED = 61427
BOOTSTRAP_MODEL = CORPUS / "experiments/20261120-cnn-ablations/reference.onnx"
ANCHORS = {"floor": ROOT / "floor.onnx", "reference_anchor": ROOT / "ref_holdout.onnx"}
PUBLISHED_SPLIT = HERE / "configs/episode_split.json"


def windows_path():
    previous = CACHE / "windows.npz"
    return previous if previous.is_file() else STAGE / "windows.npz"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def create_split():
    stages = {}
    with np.load(windows_path()) as windows:
        held_out = windows["tags"][windows["tags"][:, 3] == 2]
    rng = np.random.default_rng(SEED)
    for label, scene in enumerate(SCENES):
        episodes = np.unique(held_out[held_out[:, 2] == label, 0])
        permutation = rng.permutation(episodes)
        cut = (len(episodes) + 1) // 2
        stages[scene] = {"screen": sorted(permutation[:cut].tolist()), "confirm": sorted(permutation[cut:].tolist())}
    split = {"seed": SEED, "world_model_fit_episode_range": [0, HOLDOUT_START - 1],
             "probe_fit_episode_range": [0, DEV_END - 1],
             "probe_validation_episode_range": [DEV_END, HOLDOUT_START - 1], "episodes_by_scene": stages}
    assert sorted(e for scene in stages.values() for ids in scene.values() for e in ids) == sorted(np.unique(held_out[:, 0]))
    if split != json.loads(PUBLISHED_SPLIT.read_text()):
        raise ValueError(f"The generated split differs from {PUBLISHED_SPLIT}")
    STAGE.mkdir(parents=True, exist_ok=True)
    path = STAGE / "split.json"
    if path.exists():
        assert json.loads(path.read_text()) == split
    else:
        write_json(path, split)
    return split


if __name__ == "__main__":
    if not windows_path().exists():
        prepare(cache=STAGE, result=None)
    print(STAGE / "split.json")
    create_split()
