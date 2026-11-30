# X7 completion and campaign supervision status

## X7 recovery diagnosis

The log tail that ended at update 21,900 was a stale progress snapshot; X7 did not stop there. Its Slurm training process continued independently of the SSH-launched supervisor and completed all 24,576 optimizer updates in 5,698.8 seconds (about 95 minutes, 4.3 updates/s). The final recovery checkpoint, final checkpoint, weights, and ONNX export are present. The final ONNX is 6.10 MiB and passed the local submission checker. Its SHA-256 is `85d433aa96ffe460046f0bb810baa34ed81f704f80a8cb78d1b6bc2866ecaeec`.

No resume was needed; restarting X7 would have duplicated completed work. The supervisor itself was absent after the SSH disconnection, so its termination signal/cause is not recorded. The training processes were still independent Slurm steps.

## Final screening retrieval

Each value is pooled cross-episode Top-1 averaged over horizons +5, +10, +15, +20, and +25, using the same 668 screening windows / 167 episodes. X7's exact final screening evaluation is at `corpus/experiments/breakthrough_campaign/evaluation/screen/X7_24576/`.

| Exploratory model | Retrieval Top-1 | Relative to previous 85.51% single-model best |
|---|---:|---:|
| X4: T1 hard-negative InfoNCE | 86.65% | +1.14 pp |
| X3: spatial CNN + local prediction loss | 86.38% | +0.87 pp |
| X6: T1 direct multi-horizon correction | 85.66% | +0.15 pp |
| X1: action-conditioned spatial CNN | 85.06% | −0.45 pp |
| X8: T1 targeted state corruption | 85.24% | −0.27 pp |
| X5: F5 hard-negative InfoNCE | 83.95% | −1.56 pp |
| **X7: T1 fine-grained single-action recurrence** | **82.52%** | **−2.99 pp** |
| X2: T1 with spatial residual dynamics | 4.46% | −81.05 pp |

These are screening results, not official evaluator scores. X7 retrieval falls from 94.16% at +5 to 72.60% at +25. At +25, green-maze predicted displacement RMSE is 8.08 px and red-wall RMSE is 5.41 px (MLP physical-state readout). Its high action-ranking score at long horizons does not compensate for its weaker retrieval and rollout accuracy. The additional single-action transitions therefore did not improve this T1 run.

## Current processes and supervision

The supervisor has been restarted in tmux session `breakthrough_campaign`. It is polling the existing checkpoints and schedules CPU screening evaluations as new milestones appear. The session was present after startup and remained alive on verification.

L1–L4 were verified running on gpu2003, gpu1901, gpu2301, and gpu1902 respectively. Each node showed one training leader with its three expected data-loader worker processes. No second training leader was launched for any of them. Exploratory runs X1–X8 have final 24,576-update checkpoints; their screening evaluations are recorded above.

Useful paths:

- Supervisor log: `corpus/experiments/breakthrough_campaign/logs/supervisor.log`
- Dispatch/evaluation journal: `corpus/experiments/breakthrough_campaign/logs/dispatch.jsonl`
- X7 metrics: `corpus/experiments/breakthrough_campaign/evaluation/screen/X7_24576/metrics.csv`
- X7 physical transition diagnostics: `corpus/experiments/breakthrough_campaign/evaluation/screen/X7_24576/structured_transitions.csv`
- X7 ONNX checker record: `corpus/experiments/breakthrough_campaign/training/X7/cnn-mlp-ref_nce8x/seed0/step_24576/submission_passed.json`

Attach to the monitor with `tmux attach -t breakthrough_campaign`; detach with `Ctrl-b`, then `d`.
