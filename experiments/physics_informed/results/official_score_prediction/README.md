# Official score prediction

[Read the full Markdown analysis](report/analysis_report.md), [open the HTML version](report/analysis_report.html), or [read the summary](report/summary.md).

The primary population is 22 officially scored models. The three architecture families and eight lineage groups were recorded in the experiment configuration before validation ran. Reference Long is present only in the overlap sensitivity case. Within a fold, feature values for a model are never copied into another model's outcome. Evaluation splits are paired measurements of the same model.

## Reproduction

Run these commands from the repository root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python experiments/physics_informed/official_score_explore.py
for dataset in mean screen confirm mean_with_ref_long screen_archived; do
  .venv/bin/python experiments/physics_informed/official_score_cv.py "$dataset"
done
.venv/bin/python experiments/physics_informed/official_score_report.py
```

The reproduction commands can use the committed metric tables without mounting the model archive. The loader verifies mounted ONNX files by SHA-256. The historical-screen sensitivity case reads the archived source metrics when mounted, or uses the published [verified replacements](report/archived_screen_replacements.csv). For fresh inference and artifact verification, use the [master evaluation workflow](../master_metrics/README.md).

The exploratory script uses all eligible outcomes to describe association and redundancy. Validation never reads its outputs. It consumes only the completed master metrics, verified metadata and the predeclared [configuration](../../configs/official_score_prediction.json).

The final JSON stores the fitted coefficients, transforms, feature ranges, input file digests, and residual information. Its score estimates are provisional. Preserve the saved equation for a prospective test.
