# Exact run metadata

Each campaign JSON stores the original archive-relative path, SHA-256 and UTF-8 text of the recoverable run metadata. This includes training and optimizer configuration, validation results, loss calibration, launch and evaluation state, and checkpoint decisions. Paths inside each original record may refer to the training cluster. The archived file content preserves that context.

Use a separate checkout or artifact mirror to restore one campaign's small JSON records:

```bash
python experiments/physics_informed/provenance/restore.py breakthrough_campaign --destination /path/to/checkout
```

The restore command compares each original digest and refuses to overwrite different local data. This metadata cannot restore dataset arrays, model weights, or precomputed latents. See the [artifact layout](../../ARTIFACTS.md) for prerequisites. For a fresh training run, use a clean output directory. Some historical dispatchers interpret restored completion markers as a completed experiment.
