"""Calibrate X8 corruption scale from T1 on development windows."""
import numpy as np
import torch

from diagnose_structured import screen_data
from shared import ROOT, CORPUS, load, write_json
from final_candidates import build_candidate
from variants import reference
from warm_variants import scene_from_frame

CALIBRATION = ROOT / "corpus/experiments/breakthrough_campaign/validation/X8/corruption.json"


def calibrate():
    torch.set_num_threads(2)
    tags, _, actions, _, _, dev = screen_data()
    model = build_candidate("T1").eval()
    checkpoint = (ROOT / "corpus/experiments/structured_dynamics_improvement/training/T1"
                  / "cnn-mlp-ref_nce8x/seed0/step_24576/training.ckpt")
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.removeprefix("backbone."): v for k, v in data.items() if k.startswith("backbone.")})
    corpus = load(CORPUS)
    offsets = np.arange(-10, 26, 5)
    pred, target, scene = [], [], []
    with torch.inference_mode():
        for indices in np.array_split(dev, max(1, (len(dev)+63)//64)):
            frames = reference.to_model_frames(torch.from_numpy(corpus.frames[tags[indices, -1, None] + offsets]))
            encoded = model.encode_training(frames)
            predicted = model.rollout(encoded[:, :1], torch.from_numpy(actions[indices]), frames[:, 2])
            pred.append(predicted[..., :32])
            target.append(encoded[:, 1:, :32])
            scene.append(scene_from_frame(frames[:, 2]))
    p, t, classes = map(torch.cat, (pred, target, scene))
    ratios = []
    for group in (False, True):
        values = t[classes == group].reshape(-1, 5, 2, 16)
        error = (p[classes == group] - t[classes == group]).reshape_as(values)
        rms = error.square().mean((0, 3)).sqrt()
        scale = (values - values.mean(0)).square().mean((0, 3)).sqrt().clamp_min(1e-5)
        ratios.append((rms / scale).tolist())
    CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CALIBRATION.with_suffix(".npz"), error=(p-t).numpy(), scene=classes.numpy(),
                        development_rows=dev)
    write_json(CALIBRATION, {"relative_rms": ratios, "development_windows": len(dev),
                             "checkpoint": str(checkpoint.relative_to(ROOT)), "scale_ceiling_multiple": 2})


if __name__ == "__main__":
    calibrate()
