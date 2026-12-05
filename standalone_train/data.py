"""Memory-mapped corpus, training windows and the resumable window sampler."""
import itertools
import os
import zipfile

import numpy as np
import torch

from contract import ACTION_DIM, HORIZON, SKIP, SPAN_BACK, SPAN_FWD


def _mmap_npz(path):
    """Memory-map every array of an *uncompressed* npz."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{info.filename} in {path} is compressed; it cannot be memory-mapped")
            with open(path, "rb") as f:
                f.seek(info.header_offset)
                header = f.read(30)
                name_len = int.from_bytes(header[26:28], "little")
                extra_len = int.from_bytes(header[28:30], "little")
                start = info.header_offset + 30 + name_len + extra_len
                f.seek(start)
                version = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = read(f)
                offset = f.tell()
            out[info.filename[:-4]] = np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset,
                                                order="F" if fortran else "C")
    return out


class Corpus:
    """``train.npz`` (or a directory holding it): frames, actions and episode offsets, memory-mapped."""

    def __init__(self, root):
        path = os.path.join(root, "train.npz") if os.path.isdir(root) else root
        a = _mmap_npz(path)
        self.frames, self.actions, self.offsets = a["frames"], a["actions"], np.asarray(a["offsets"])
        self.lengths = np.diff(self.offsets)

    def __len__(self):
        return len(self.lengths)


def episode_split(corpus, val_frac):
    """Reserve the last fraction of the already shuffled episodes for evaluation."""
    if not 0 <= val_frac < 1:
        raise ValueError("val_frac must be in [0, 1)")
    n_val = round(len(corpus) * val_frac)
    n_train = len(corpus) - n_val
    if not n_train:
        raise ValueError("the split leaves no training episodes")
    return np.arange(n_train), np.arange(n_train, len(corpus))


class Windows(torch.utils.data.Dataset):
    """Every (episode, t) with HIST context frames before t and HORIZON steps after it.

    Returns frames uint8 [HIST + HORIZON, 64, 64, 3] at t - SPAN_BACK, ..., t + SPAN_FWD (SKIP apart) and the
    SPAN_FWD actions from t, grouped SKIP per step: [HORIZON, 2*SKIP].
    """

    def __init__(self, corpus, episodes):
        self.c = corpus
        starts, ts = [], []
        for i in episodes:
            n = self.c.lengths[i]
            t = np.arange(SPAN_BACK, n - SPAN_FWD)
            starts.append(np.full(len(t), self.c.offsets[i]))
            ts.append(t)
        self.index = np.stack([np.concatenate(starts), np.concatenate(ts)], 1)
        # weight windows so every episode is drawn equally often, whatever its length
        self.weights = np.concatenate([np.full(len(t), 1.0 / len(t)) for t in ts])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s, t = self.index[i]
        rows = s + t + np.arange(-SPAN_BACK, SPAN_FWD + 1, SKIP)
        frames = torch.from_numpy(np.asarray(self.c.frames[rows]))
        actions = np.asarray(self.c.actions[s + t : s + t + SPAN_FWD]).reshape(HORIZON, ACTION_DIM * SKIP)
        return {"frames": frames, "actions": torch.from_numpy(actions.copy())}


def to_model_frames(u8):
    """uint8 [..., 64, 64, 3] -> float [..., 3, 64, 64] in [0, 1], as the evaluator feeds them."""
    return u8.float().div(255).movedim(-1, -3)


class RemainingWindows(torch.utils.data.WeightedRandomSampler):
    """Skip consumed windows while retaining the epoch length Lightning restored."""

    def __init__(self, weights, total, generator, consumed):
        super().__init__(weights, total, replacement=True, generator=generator)
        self.consumed = consumed

    def __iter__(self):
        return itertools.islice(super().__iter__(), self.consumed, None)
