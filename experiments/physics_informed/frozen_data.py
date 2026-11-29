"""Validate and read the frozen training cache without exposing future state as an input."""
import argparse
from pathlib import Path

import numpy as np

from shared import CORPUS, HOLDOUT_START, STAGE, load, write_json

FIELDS = ("episode","step","absolute_index","scene","action","latent","position_px",
          "velocity_px_per_step","previous_action_target","steps_remaining")
SOURCE = STAGE / "frozen/bootstrap_reference_s0"


def open_cache(directory=SOURCE):
    shards = sorted(directory.glob("ep*.npz"))
    if not shards:
        raise FileNotFoundError(f"No frozen cache shards in {directory}")
    rows = {key: [] for key in FIELDS}
    for path in shards:
        if path.name.endswith(".partial.npz"):
            continue
        with np.load(path) as shard:
            for key in FIELDS:
                rows[key].append(shard[key])
    return {key: np.concatenate(values) for key, values in rows.items()}


def predictor_batch(cache, rows):
    """Permitted features are z[t] and five blocks of raw controls. Future encodings are targets."""
    rows = np.asarray(rows,dtype=np.int64)
    if np.any((rows < 0) | (rows >= len(cache["episode"]))) or np.any(cache["steps_remaining"][rows] < 25):
        raise ValueError("A predictor window would cross an episode boundary")
    inputs = {"current":cache["latent"][rows],
              "actions":cache["action"][rows[:,None] + np.arange(25)].reshape(-1,5,10)}
    future = rows[:,None] + np.arange(1,26)
    targets = {"latent_each_step":cache["latent"][future], "position_px":cache["position_px"][future],
               "velocity_px_per_step":cache["velocity_px_per_step"][future]}
    return inputs, targets


def verify(directory):
    import json
    c = load(CORPUS)
    shards = sorted(directory.glob("ep*.json"))
    stats = [json.loads(p.read_text()) for p in shards]
    hashes = {x["sha256"] for x in stats}
    assert len(hashes) == 1
    rows = open_cache(directory)
    episodes = np.repeat(np.arange(HOLDOUT_START),c.lengths[:HOLDOUT_START]-10)
    np.testing.assert_array_equal(rows["episode"],episodes)
    np.testing.assert_array_equal(rows["absolute_index"],c.offsets[episodes]+rows["step"])
    np.testing.assert_array_equal(rows["action"],c.actions[rows["absolute_index"]])
    np.testing.assert_array_equal(rows["previous_action_target"],c.actions[rows["absolute_index"]-1])
    np.testing.assert_array_equal(rows["steps_remaining"],c.lengths[episodes]-1-rows["step"])
    assert rows["latent"].shape == (len(episodes),256)
    assert all(np.isfinite(rows[key]).all() for key in ("latent","position_px","velocity_px_per_step"))
    possible = np.flatnonzero(rows["steps_remaining"] >= 25)
    sample = np.random.default_rng(394).choice(possible,64,replace=False)
    x,y = predictor_batch(rows,sample)
    assert x["actions"].shape==(64,5,10) and y["latent_each_step"].shape==(64,25,256)
    np.testing.assert_array_equal(rows["episode"][sample],rows["episode"][sample+25])
    np.testing.assert_array_equal(x["actions"][:,0,0:2],rows["action"][sample])
    np.testing.assert_array_equal(y["latent_each_step"][:,4],rows["latent"][sample+5])
    np.testing.assert_array_equal(y["latent_each_step"][:,24],rows["latent"][sample+25])
    report = {"episodes":HOLDOUT_START,"rows":len(episodes),"possible_rollout_starts":len(possible),
              "sha256":hashes.pop(),"shards":stats,"max_absolute_export_error":max(r["max_absolute_export_error"] for r in stats)}
    write_json(directory/"verified.json",report)
    print({k:v for k,v in report.items() if k!="shards"},flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=SOURCE)
    verify(parser.parse_args().directory)
