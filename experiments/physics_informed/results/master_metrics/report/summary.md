# World model master metrics

23/23 models have standardized metrics. 0 metric values are unavailable. 22 of 414 archive comparisons exceed the audit tolerance or could not be reproduced. Differences are logged with their original metric names and retained separately. The exceptions are Top-1 retrieval. The largest environment/horizon discrepancy is 0.676 percentage points. Where the archive retained per-query hits, changed hits are audited with their recomputed cosine margin.

The official scores were supplied by the user. All 23 local exports were identified by SHA-256 and checked against their archived screening identity. The latest 14 also match the prepared download copies. No independent upload digest was supplied. Reference long overlaps both entire local evaluation splits. Confirmation episodes were inspected in earlier work.

The main CSV contains 23 model rows in official-score order. The two legacy models lack matched native training checkpoint files. Their teacher forcing uses isolated transition slices of the exact exported ONNX, verified against the saved autoregressive rollout. The long CSV preserves the split, environment, horizon, representation, probe training source, probe family, sample counts and available episode-bootstrap intervals. Raw inputs and outputs are in the checkpoint manifest and the corpus artifact directory. Missing metrics are tracked separately.

- [Interactive report](evaluation_report.html)
- [Wide metrics](master_metrics.csv)
- [Detailed metrics](detailed_metrics.csv)
- [Checkpoint manifest](checkpoint_manifest.csv)
- [Metric dictionary](metric_dictionary.md)
- [Consistency audit](consistency_checks.csv)
- [Missing metrics](missing_metrics.csv)
