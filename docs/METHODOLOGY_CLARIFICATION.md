# Methodology clarification (28 November 2026)

This documentation update aligns the repository with the revised manuscript. No model was retrained and no saved numerical result or experimental code was changed.

## Ranking implementation

For each original predictor, let U be entropy-normalised mutual information with the attack label, P be entropy-normalised mutual information with the service label, and S = U - λP.

- Grouped five-fold validation: sort by decreasing S, then ascending feature name.
- Full-training ranking for the final benchmark: sort by decreasing S, then decreasing U, then ascending feature name.

A read-only check of `feature_assessment/Table_9_Exposure_Aware_Feature_Rankings.csv` (30 fold–penalty groups, 41 features each) reproduced the recorded feature order using either rule for all 30 groups. The same check on `feature_assessment/Table_26_Full_Training_Feature_Rankings.csv` reproduced the recorded order for all six penalty groups under either rule. The difference in tie-breaking therefore did not change the recorded ranks in these tables. The two rules are documented separately to match the historical implementation, not to suggest a change to the experimental procedure.

The 12- and 27-feature counts were specified in the initial draft protocol. They represent fixed levels of reduction relative to the 41 eligible predictors, not proven optimal subset sizes. The final benchmark uses the saved training-derived feature subsets.

## Interpretation and scope

The results are descriptive, benchmark-specific and exploratory: the official test file was inspected in preliminary work. The service label is a proxy for information exposure, not proof of personal-data disclosure. A maximum over the two tested inference models is not an upper bound on adversarial capability. The common non-overlapping population is a subset of the official test set, not a new independent holdout. Feature removal at the model-input layer is not necessarily data minimisation throughout the lifecycle.

The two new diagrams are explanatory documentation, not newly generated experimental evidence. The governance framework is conceptual and has not been validated by Ghanaian institutions. Refer to `ARCHIVE_SCOPE.md` for the scope and omissions of the package.
