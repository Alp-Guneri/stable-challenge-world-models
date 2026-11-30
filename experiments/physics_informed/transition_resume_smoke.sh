#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset LD_LIBRARY_PATH
root=corpus/experiments/structured_dynamics_improvement/smoke/resume
mkdir -p "$root"
args=(.venv/bin/python -u experiments/ablations/train.py --encoder cnn --predictor mlp --candidate T4
      --loss ref_nce8x --seeds 1 --steps 4 --batch-size 4 --workers 0 --disable-tf32
      --skip-eval --milestones 2 4 --results-root "$root")
"${args[@]}" --name full
"${args[@]}" --name resumed --resume-checkpoint "$root/full/cnn-mlp-ref_nce8x/seed0/step_00002/training.ckpt"
.venv/bin/python - "$root" <<'PY'
import sys
from pathlib import Path
import torch

root = Path(sys.argv[1])
full, resumed = [torch.load(root / name / "cnn-mlp-ref_nce8x/seed0/step_00004/training.ckpt",
                            map_location="cpu", weights_only=False) for name in ("full","resumed")]
assert full["global_step"] == resumed["global_step"] == 4
for name in ("state_dict","optimizer_states","lr_schedulers"):
    torch.testing.assert_close(full[name], resumed[name], rtol=0, atol=0)
(root / "passed.txt").write_text("Exact model, optimizer and scheduler parity after resuming at update 2.\n")
PY
