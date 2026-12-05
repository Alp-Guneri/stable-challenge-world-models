# Standalone training

This folder trains a world model for the challenge and exports it to ONNX. Nothing else is needed. With the settings in `run.py`, it reproduces a submitted model that scored **1.163939** officially. On that scale the challenge's reference model scores 1.0.

The submitted model was trained by the original research code, and this folder reproduces that training exactly. With the same seed and settings, it gives the same initial weights and the same losses, gradients and updates. It reads and writes checkpoints in the same format. This was checked on CPU against the original code.

## How it differs from the reference model

The reference model is the one in the challenge's `example_train.py`.

| | Reference model | This model |
|---|---|---|
| Latent | 256 numbers from one CNN over the 3 stacked frames | 256 numbers in four parts: keypoint positions (16), their motion (16), a slowly changing environment code (32), and a 192-number residual from the reference CNN |
| Predictor | One residual MLP: `z + MLP([z, actions])` | Five independent predictors; the output is their average. Each is conditioned on the actions by a small temporal convolution and on the current scene. Each updates motion and the residual, moves the positions from the new motion, and leaves the environment code unchanged |
| Loss | 25 × MSE + InfoNCE + VCReg (plain and time-centered) | 25 × MSE + 8 × InfoNCE + VCReg on motion and residual, spread floors on positions and the environment code, environment consistency over time, a separate 25 × position MSE, and a noise-recovery term (below) |
| Training | 6,000 updates, one AdamW optimizer, bf16 on GPU, all episodes | 32,768 updates, separate AdamW optimizers for encoder and predictors, FP32, last 10% of episodes held out |
| Size | 1.49 M parameters | 4.31 M parameters; 16.8 MiB ONNX |
| Official score | 1.0 (by definition) | 1.163939 |

Both models use the same data windows, the same batch size (128), learning rate (1e-3), weight decay (1e-4) and cosine schedule.

**Noise recovery.** At forecast steps 1–4, each sample's latent is perturbed by the prediction error of a random sample from the same scene. The perturbation is scaled down to at most the calibrated size in `corruption.json`, and applied to the positions, the motion, both or neither. The predictor then has to step from the noisy latent to the next true latent. This trains it to recover from its own rollout errors.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Training reads `train.npz` from a corpus directory. The default is `corpus/` next to this folder; use `--corpus` to point elsewhere. The last 10% of episodes are never trained on.

## Running

```bash
python run.py                         # train with the default settings
python run.py --corpus /data/corpus   # same settings, with the corpus somewhere else
python train.py --help                # list every setting you can change
```

`run.py` is the script to use. It holds the default settings in `RECIPE` and passes them to `train.py`, which does the training. A flag you add to `run.py` replaces just that one setting and keeps the rest. Running `train.py` directly fills in none of these settings, so you would have to give them all yourself.

| Setting | Value |
|---|---|
| Seed | 0 |
| Updates | 32,768 |
| Batch size | 128 |
| Precision | FP32, TF32 off |
| Learning-rate schedule | One cosine schedule over all updates |
| Milestone checkpoints | 4,096 / 8,192 / 16,384 / 24,576 / 32,768 |
| Recovery checkpoint | Every 2,048 updates |
| DataLoader workers | 2 |

The worker count does not change the results. Training is one process using one GPU; the original run took 3.4 hours on an RTX 2080 Ti.

If the run folder already has a checkpoint, `run.py` resumes from the newest one. Resubmitting an interrupted job therefore continues it, with the same windows and the same random state. If the final checkpoint already exists, `run.py` does nothing.

## Outputs

The run folder is `results/default/seed0/`. It contains:

| File | Contents |
|---|---|
| `model.onnx` | The submission model |
| `weights.pt` | The model's `state_dict` |
| `settings.json` | The settings, written at the start of the run |
| `config.json` | Settings, parameter counts, timing and environment, written at the end |
| `metrics.csv` | Every logged loss term at every update |
| `step_NNNNN/training.ckpt` | Full Lightning checkpoints, with the per-step metrics |
| `recovery.ckpt` | The latest recovery checkpoint |
| `done.json` | Written when the run finishes |

## Files

| File | Contents |
|---|---|
| `contract.py` | The submission's input and output shapes |
| `data.py` | Memory-mapped corpus, training windows, episode split, resumable sampler |
| `layers.py` | Reference CNN, temporal action encoder, StateFiLM, scene label, InfoNCE, SIGReg |
| `model.py` | Structured encoder, structured predictor, five-predictor ensemble (`WorldModel`) |
| `loss.py` | The structured loss and noise recovery, per predictor, averaged |
| `corruption.json` | Calibrated noise sizes for noise recovery (sha256 `5280c614adbd48f8…`) |
| `train.py` | Command-line training, checkpoints, resume, ONNX export |
| `run.py` | The default settings, with auto-resume |

`SIGReg` is never used by the loss. The training module keeps it only so that checkpoints have the same keys as the original code's checkpoints, and either code can resume the other's.
