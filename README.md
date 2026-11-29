# Privacy-Aware Network Intrusion Detection

**Research title:** Operationalising Data Minimality in Network Intrusion Detection: A Privacy–Utility Assessment Informed by Ghana's Data Protection Framework

**Author:** Selorm Kwame Dzikunu  
**Status:** Completed experimental study; manuscript revised for journal submission; not published. Private research repository.

## Overview

Network traffic features can help detect intrusions but can also reveal unintended information about network services. This research evaluates an exposure-aware feature ranking method using entropy-normalised mutual information. The score combines attack detection utility and a penalty for network service inferability. The study is informed by Ghana's data minimality principle and is not a legal compliance assessment or a deployment study in Ghana.

- Dataset: UNSW-NB15 official training and testing partitions (257,673 records total).
- 288 core model fits: 140 grouped-validation detection fits, 130 grouped-validation service inference fits, and 18 final benchmark fits. These are not 288 independent experiments; dummy, pilot and exploratory fits are excluded.
- Models: Random Forest and Logistic Regression.
- Eligible network features: 41, with the service label held out from the predictors for the primary comparisons.
- Primary exposure measure: maximum known-service inference macro F1 across the two tested adversarial model families; lower is preferable under this threat model.

## Methodology and contributions

The ranking score is `S = U - λP`, where `U` is mutual information with the binary attack label divided by its entropy, and `P` is mutual information with the service label divided by its entropy. The penalty λ is an engineering parameter, not a privacy or legal threshold. Conventional selection uses λ=0; exposure-aware selection uses positive λ. The 12- and 27-feature counts were specified in the initial protocol, not established as optimal. The main detector and inference models receive the same selected predictors, with the direct service label excluded. The hypothetical adversary has access to retained feature records and representative labelled training data.

![Methodology workflow](figures/methodology_workflow.png)

The study contributes:

- An empirical demonstration that fewer features need not reduce measured adversarial inferability.
- An interpretable two-target feature ranking, evaluated against conventional selection at matched feature counts.
- Joint reporting of detection F1, false positive costs and service inference across full and overlap-sensitive test populations.
- A conceptual governance process informed by Ghana's Data Protection Act, 2012 (Act 843), and Cybersecurity Act, 2020 (Act 1038), without claiming regulatory endorsement or compliance.

See [methodological clarification](docs/METHODOLOGY_CLARIFICATION.md) for the validation and full-training ranking rules.

## Key results

Full official test population (82,332 records). FB = full baseline; CS = conventional selection; EA = exposure-aware selection; λ = exposure penalty; FPR = false positive rate. Detection F1 is attack-positive F1; exposure is the maximum known-service inference macro F1 across the two evaluated adversaries.

| Configuration | Features | Detection F1 | Exposure macro F1 | FPR |
|---|---:|---:|---:|---:|
| FB-41 | 41 | 0.8929 | 0.8074 | 27.21% |
| CS-12 | 12 | 0.8921 | 0.8663 | 25.04% |
| EA-12 (λ=2) | 12 | 0.8592 | 0.4102 | 38.06% |
| CS-27 | 27 | 0.8865 | 0.8332 | 27.12% |
| EA-27 (λ=2) | 27 | 0.8699 | 0.5597 | 32.65% |
| EA-27 (λ=1) | 27 | 0.8838 | 0.8012 | 28.55% |

EA-12 (λ=2) reduces eligible feature count by 70.73%, reduces measured service inference macro F1 by 52.64% relative to CS-12, and retains 96.31% of CS-12's detection F1. Its false positive rate increases by 13.03 percentage points. On the common non-overlapping test population, corresponding exposure reduction is 47.33% and detection F1 retention is 93.38%. These are descriptive results, not proof of privacy or legal compliance. Conventional 12-feature selection actually increases measured inferability compared with FB-41 (0.8663 versus 0.8074). A smaller deterministic representation does not increase Shannon mutual information; the observation concerns the empirical performance of fitted classifiers.

| Population | EA configuration | Detection F1 retained | Relative exposure reduction | FPR change (pp) |
|---|---|---:|---:|---:|
| Full | EA-12 λ=2 | 96.31% | 52.64% | +13.03 |
| Full | EA-27 λ=2 | 98.12% | 32.82% | +5.53 |
| Full | EA-27 λ=1 | 99.69% | 3.84% | +1.43 |
| Common non-overlap | EA-12 λ=2 | 93.38% | 47.33% | +12.26 |
| Common non-overlap | EA-27 λ=2 | 96.47% | 22.41% | +5.98 |
| Common non-overlap | EA-27 λ=1 | 99.09% | 3.32% | +2.36 |

Each comparison uses the conventional subset of the same size on the same population; pp = percentage points. Detection F1 retention is a ratio, not accuracy. The exposure reduction is a relative change in inference macro F1, not a percentage improvement in privacy. The common population contains 45,030 records, of which 14,695 have named services; its attack prevalence is 35.50% versus 55.06% in the full test population. EA-27 λ=1 has higher exposure than FB-41 on the common population (0.7493 versus 0.7390). No configuration is universally optimal or validated for immediate deployment.

![Privacy–utility trade-off](figures/Final_Figure_03_Privacy_Utility_Tradeoff.png)

## Proposed governance framework

The conceptual six-stage process connects purpose specification, inventory, measurement, comparison, implementation and review. It does not establish Ghanaian deployment performance or legal compliance. Reducing the model inputs does not necessarily minimise upstream collection or retention; complementary lifecycle controls remain essential.

![Proposed feature-level minimality governance framework](figures/governance_framework.png)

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
| `figures/` | Original figures in PNG, PDF and/or SVG, plus two explanatory diagrams |
| `validation/` | Available checksums and aggregate integrity/quality checks |
| `experiments/final_benchmark/` | Reconstructed final schedule; local outputs ignored |
| `docs/` | Scope, provenance and methodology clarification |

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

The official test data were inspected in preliminary work and are not an untouched confirmatory holdout. Feature-pattern overlap was examined using grouped validation and common/configuration-specific non-overlap populations. The common population changes the class mix. The study uses service inference as an information exposure proxy, not a direct measure of personal privacy or a formal privacy guarantee, and evaluates two attacker model families. Marginal mutual information does not capture all joint dependencies. The primary macro F1 averages twelve named service classes (including an absent class in the common population); unspecified services are excluded from primary evaluation but retained in training. Fixed model settings and one historical dataset constrain generalisability; no inferential significance testing or external replication is claimed. The common non-overlap population is a sensitivity analysis, not an independent dataset. Ghanaian deployment, governance framework validation and statutory compliance have not been established.

## Research transparency

OpenAI ChatGPT was used to assist with manuscript drafting, language refinement, research organization, technical support and document preparation. The author directed the research process, reviewed AI-generated outputs and takes full responsibility for the research methodology, verification of results, interpretation of findings and final manuscript content. No external funding was received and the author declares no competing interests. The study uses publicly available benchmark data and documents; no new network traffic or human-participant data were collected. No formal ethics committee exemption is claimed.

## Citation and rights

Use `CITATION.cff` for the software package citation. The work is currently unpublished; reviewer access is to be arranged through the journal. The manuscript and cover letter are not distributed here. See `NOTICE.md` for rights and publication status. Dataset redistribution and the repository's public licensing should be reviewed before release.
