# Archive scope and provenance

The package preserves aggregate CSV tables, JSON protocols, feature assessments and original archived figures from the supplied research archive. The 285-cell Colab notebook is supplied with outputs and cell metadata removed; source cells are unchanged. The final benchmark engine was extracted from notebook cell index 279, with its root path made portable. Its 18-run schedule was reconstructed from the saved final subsets following cell 277. The plotting script was extracted from cell 284 with portable output paths. The legacy recovery script is preserved for reference and requires the original Colab Drive layout and checkpoints; it is not a standalone runner. The original notebook is a historical, interactive workflow, not a clean run-all pipeline. The original raw experiment checkpoints, per-run detection results and final benchmark predictions were not supplied in this archive; the available aggregate outputs are preserved without inventing missing records. Group assignments and masks have been omitted from this repository package. The original figure files are preserved; the manuscript may contain separately formatted versions. No experiments were rerun in preparing this package.

## Files intentionally excluded from supplied archive
- `models/RF_Preprocessor.joblib`
- `models/LR_Preprocessor.joblib`
- `results/UNSW_NB15_Research_Results.zip`
- `models/Logistic_Regression_Baseline.joblib`
- `results/RF_Test_Predictions.csv`
- `validation/Test_Overlap_Mask.csv`
- `results/LR_Test_Predictions.csv`
- `validation/Group_Validation_Assignments.csv`
- `models/Random_Forest_Baseline.joblib`

## Packaging checks

The aggregate verification script passed. The plotting script ran successfully and regenerated all 15 figure files from saved results. The final benchmark engine was syntax-checked, but its training replay was not executed.

## Documentation revision — 28 November 2026

The README, citation metadata and methodology clarification were updated to reflect the revised unpublished manuscript. Two explanatory diagrams were added; no numerical data, experimental code or archived empirical figures were changed. The checksum manifest was regenerated against the supplied package plus these changes. The saved-results verification script passed again without training; both ranking rules reproduced all 30 validation groups and all six full-training ranking groups. This remains an aggregate and ranking consistency check, not independent end-to-end reproduction.
