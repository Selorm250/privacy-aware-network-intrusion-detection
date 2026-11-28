# Privacy-Aware Network Intrusion Detection

**Research title:** Operationalising Data Minimality in Network Intrusion Detection: A Privacy–Utility Assessment Informed by Ghana's Data Protection Framework

**Author:** Selorm Kwame Dzikunu  
**Status:** Completed experimental study; manuscript in preparation for journal submission. Private research repository.

## Overview

Network traffic features can help detect intrusions but can also reveal unintended information about network services. This research evaluates an exposure-aware feature ranking method using entropy-normalised mutual information. The score combines attack detection utility and a penalty for network service inferability. The study is informed by Ghana's data minimality principle and is not a legal compliance assessment or a deployment study in Ghana.

- Dataset: UNSW-NB15 official training and testing partitions (257,673 records total).
- 288 core model experiments: 140 grouped-validation detection runs, 130 grouped-validation service inference runs, and 18 final benchmark runs.
- Models: Random Forest and Logistic Regression.
- Eligible network features: 41, with the service label held out from the predictors for the primary comparisons.
- Primary exposure measure: maximum known-service inference macro F1 across the two tested adversarial model families; lower is preferable under this threat model.

## Key results

Full official test population, comparing matched feature counts:

| Configuration | Features | Detection F1 | Exposure macro F1 | FPR |
|---|---:|---:|---:|---:|
| FB-41 | 41 | 0.8929 | 0.8074 | 27.21% |
| CS-12 | 12 | 0.8921 | 0.8663 | 25.04% |
| EA-12 (λ=2) | 12 | 0.8592 | 0.4102 | 38.06% |
| CS-27 | 27 | 0.8865 | 0.8332 | 27.12% |
| EA-27 (λ=2) | 27 | 0.8699 | 0.5597 | 32.65% |
| EA-27 (λ=1) | 27 | 0.8838 | 0.8012 | 28.55% |

EA-12 (λ=2) reduces eligible feature count by 70.73%, reduces measured service inference macro F1 by 52.64% relative to CS-12, and retains 96.31% of CS-12's detection F1. Its false positive rate increases by 13.03 percentage points. On the common non-overlapping test population, corresponding exposure reduction is 47.33% and detection F1 retention is 93.38%. These are descriptive results, not proof of privacy or legal compliance.

![Privacy–utility trade-off](figures/Final_Figure_03_Privacy_Utility_Tradeoff.png)

## Repository guide

| Path | Content |
|---|---|
| `notebooks/` | Original interactive Colab notebook, outputs stripped |
| `src/` | Extracted benchmark engine, optional runner, result check and plotting code |
| `data/` | Dataset acquisition instructions |
| `datasets/` | Local ignored dataset directory |
| `protocol/` | Original draft protocol and locked final benchmark protocol |
| `feature_assessment/` | Saved mutual information results, rankings and feature subsets |
| `results/`, `tables/` | Original archived aggregate metrics and comparisons |
| `figures/` | Original figures in PNG, PDF and/or SVG |
| `validation/` | Available checksums and aggregate integrity/quality checks |
| `experiments/final_benchmark/` | Reconstructed final schedule; local outputs ignored |
| `docs/` | Scope and provenance of this package |

## Verify results without training

From the repository root, with Python 3 installed:

```bash
python src/verify_saved_results.py
```

This checks the saved aggregate arithmetic and schedule, not model reproducibility. No data download or dependencies required.

## Optional reproduction

The original software environment is recorded in `validation/Software_Environment.json`. Create an isolated environment using Python 3.13 where feasible, and install `requirements.txt`. Some secondary dependency versions were not recorded. Installation and full replay have not been tested during packaging.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

To recreate the saved plots without training, run `python src/generate_figures.py`. Output goes into `generated_figures/`.

To reproduce the 18 final benchmark runs, download and verify the data as described in `data/README.md`, then explicitly invoke:

```bash
python src/run_final_benchmark.py --run
```

Use `--max-runs 1` for a single new run. The engine resumes completed checkpoints and writes outputs into ignored local directories under `experiments/final_benchmark/`. This can be computationally expensive; it is not required to review the existing results. It uses the saved training-derived feature subsets. The notebook documents the earlier validation and feature-ranking stages, but its interactive historical workflow depends on saved intermediate state. See `docs/ARCHIVE_SCOPE.md` for omissions and limitations.

## Scientific limitations

Research Scope and Limitations

This study evaluates the trade-off between intrusion detection performance and unintended information exposure using the UNSW-NB15 benchmark dataset.
The evaluation incorporates grouped cross-validation, feature-pattern overlap assessment and sensitivity analysis. The official test dataset was previously used in preliminary experiments.
Network service inference is used as a measurable indicator of information exposure rather than a comprehensive privacy guarantee.
The findings provide technical insights relevant to Ghana's data protection framework. Further validation using real-world network traffic is recommended before operational deployment.

## Citation and rights

Use `CITATION.cff` for the software package citation. The work is currently unpublished. See `NOTICE.md` for rights and publication status. Dataset redistribution and the repository's public licensing should be reviewed before release.
