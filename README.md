# Explainable Machine Learning for Building Heating and Cooling Load Prediction: A Comparative Analysis of Ensemble and Kernel-Based Models

**Concept DOI (all versions)** [10.5281/zenodo.25163171](https://doi.org/10.5281/zenodo.25163171)

Manuscript submitted to *Applied Computational Intelligence and Soft Computing* (Wiley)

We compared six machine learning models for predicting heating and cooling loads across 768 simulated building designs in ENB2012. Protocol A used shuffled five-fold cross-validation, while Protocol B used five-fold GroupKFold to hold out entire geometries across 12 groups. For both loads, the multilayer perceptron (MLP) had the lowest mean RMSE under Protocol A and ridge regression had the lowest under Protocol B. The MLP’s mean heating-load RMSE rose from 0.4126 to 10.2018 when entire geometries were held out. These results and the SHAP explanations describe predictive associations and do not establish causality.

## Repository structure

- `code/` contains the analysis, SHAP, plotting and export scripts.
- `records/` contains fold assignments, predictions, metrics, statistical tests, SHAP summaries and run logs.
- `supplementary/` contains the archived hyperparameter workbook and figure package.
- `figures/` contains manuscript Figures 2–5 at 600 DPI.

## Reproduction

The original analysis used Python 3.12.14. A Windows run with Python 3.12.16 reproduced the results at manuscript precision.

The ENB2012 dataset is not redistributed here. Obtain it from the [UCI Machine Learning Repository](https://doi.org/10.24432/C51307) under its original terms. Place the unchanged `ENB2012_data.xlsx` workbook in the repository root.

Use a fresh Python 3.12 virtual environment and run these commands from the repository root. Use a separate clone if you want to compare runs, as the script overwrites `records/`.

```bash
python -m pip install -r requirements.txt
python reproduce.py ENB2012_data.xlsx
```

The script writes the regenerated workbook, PDF and the original v1.0.0 Figures 2–4 to the repository root. Intermediate outputs go to `code/analysis_outputs/` and `code/figures/`. Check the input SHA-256 in `records/run_log.txt` before comparing runs. Hardware and numerical libraries can affect L-BFGS.

## Supplementary analyses after v1.0.0

Use the archived A/B records in a fresh checkout. Run the following from the repository root with the same environment and source workbook.

```bash
python code/review.py ENB2012_data.xlsx
python code/make_figures.py --review
python code/review_files.py
```

The first command calculates Protocol B geometry errors, Protocol C (12-fold leave-one-geometry-out), paired MLP iteration limits and TreeSHAP for the 100 recorded KernelSHAP rows per target. Protocol A XGBoost fits use the original training indices and are checked against the archived predictions. Spearman uses average ranks for ties. The original A/B records remain in place.

The second command renders the revised Figure 3, Figure 4 and supplementary panels at 600 DPI. The third updates the files in `supplementary/` and `figures/`. The revised Figure 3 supersedes the archived Figure 3 for the review analyses. The original `reproduce.py` workflow remains available for v1.0.0.

In a Git clone with the v1.0.0 tag, run `python code/verify_review.py` to regenerate [the verification report](VERIFICATION_REPORT_v1.1.md). Use a byte-preserving checkout (core.autocrlf=false) for SHA-256 checks. The supplementary analyses are included in v1.1.0.

## Manuscript ↔ repository

| Manuscript | Repository file |
|---|---|
| Figure 2 | [`Figure2_correlation.png`](figures/Figure2_correlation.png) |
| Figure 3 | [`Figure3_mlp_oof_A_vs_B.png`](figures/Figure3_mlp_oof_A_vs_B.png) |
| Figure 4 | [`Figure5_geometry_rmse.png`](figures/Figure5_geometry_rmse.png) |
| Figure 5 | [`Figure4_shap_summary.png`](figures/Figure4_shap_summary.png) |
| Table 6 | [`summary_metrics_protocolC.csv`](records/summary_metrics_protocolC.csv) (Protocol C) + [`summary_metrics.csv`](records/summary_metrics.csv) (Protocol B pooled) |
| Table 7 | [`wilcoxon_holm.csv`](records/wilcoxon_holm.csv) |
| Table 8 | [`shap_mean_abs.csv`](records/shap_mean_abs.csv) |

[`Figure3_mlp_oof.png`](figures/Figure3_mlp_oof.png) is the original Figure 3 from v1.0.0.

- Table 1 is an author-curated literature review. Figure 1 is an independently prepared workflow diagram.
- code/run_analysis.py defines Table 2 estimators, computes Table 3 descriptive statistics, Tables 4–5 cross-validation results and Table 7 paired tests, and draws Figure 2. Each model pipeline learns transformations on training data only.
- Table 8 combines TreeSHAP from run_analysis.py with KernelSHAP from code/explain_mlp.py. Dummy contributions are summed before absolute values. KernelSHAP operates on the eight original inputs. The two explanation scales are not directly comparable.
- code/make_figures.py draws Figures 3–5 across both workflows. code/export.py assembles records, the four workbook sheets and the supplementary plates.

## Record conventions

A uses shuffled five-fold CV. B holds out complete geometries. Input indices start at zero. Folds start at one. Geometry IDs in the B split file run from 1 to 12. OOF predictions use the original target scale. Summary means give each fold equal weight with sample SD. Pooled scores use all held-out predictions. The paired difference is model A minus model B in each named pair. Holm adjustment covers both targets together. Folds share training observations, so tests are exploratory.

The parameter sheet lists estimator settings including defaults. Parameters listed as None are resolved by XGBoost's internal defaults. See `records/all_parameters.json` for the full pipelines. The fitted booster configuration files are absent from the repository. Running `reproduce.py` generates them in `code/analysis_outputs/`. Warnings include MLP refits for KernelSHAP.

## How to cite

- Manuscript: Saray, U. Explainable Machine Learning for Building Heating and Cooling Load Prediction: A Comparative Analysis of Ensemble and Kernel-Based Models. Manuscript submitted for publication. Article DOI pending acceptance.
- Software: Saray, U. (2026). ENB2012 validation design and explainable machine learning (v1.1.0). Zenodo. Version DOI [10.5281/zenodo.25164308](https://doi.org/10.5281/zenodo.25164308). Concept DOI for all versions [10.5281/zenodo.25163171](https://doi.org/10.5281/zenodo.25163171).

## License

The code is available under the [MIT License](LICENSE).
