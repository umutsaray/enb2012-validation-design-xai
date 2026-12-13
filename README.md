# Explainable Machine Learning for Building Heating and Cooling Load Prediction: A Comparative Analysis of Ensemble and Kernel-Based Models

Manuscript submitted to *Applied Computational Intelligence and Soft Computing* (Wiley)

## How to cite

- Manuscript: Saray, U. Explainable Machine Learning for Building Heating and Cooling Load Prediction: A Comparative Analysis of Ensemble and Kernel-Based Models. Manuscript submitted for publication. Article DOI pending acceptance.
- Software: Saray, U. (2026). ENB2012 validation design and explainable machine learning (v1.0.0). Zenodo. Version DOI pending. Concept DOI pending.

## Reproduction

The ENB2012 dataset is not redistributed here; obtain it from the UCI Machine Learning Repository (DOI 10.24432/C51307) under its original terms.

Python 3.12.16 reproduced the original Python 3.12.14 results at manuscript precision. The supplementary/ and figures/ directories contain archived files. Regenerated XLSX, PDF and PNG files are written to the repository root.


Reproduce the fixed six-estimator experiment and its supporting files. Unpack into a writable directory. Preserve the archived records separately if comparing runs. Tested on Windows with CPython 3.12.16 (original study 3.12.14). Install in a fresh Python 3.12 virtual environment.

    python -m pip install -r requirements.txt

Download the [UCI Energy Efficiency dataset](https://archive.ics.uci.edu/dataset/242/energy+efficiency) by Tsanas and Xifara (DOI 10.24432/C51307). Extract ENB2012_data.xlsx unchanged. The workbook is excluded from this archive. Pass its local path as the only argument.

    python reproduce.py ENB2012_data.xlsx

The driver regenerates records/, the workbook, the PDF and Figures 2–4. Intermediate files remain in code/analysis_outputs and code/figures. Check SHA-256 in records/run_log.txt before comparing runs. Hardware and numerical libraries can affect L-BFGS.

## Manuscript map

- Table 1 is an author-curated literature review. Figure 1 is an independently prepared workflow diagram.
- code/run_analysis.py defines Table 2 estimators, computes Table 3 descriptive statistics, Tables 4–5 cross-validation results and Table 6 paired tests, and draws Figure 2. Each model pipeline learns transformations on training data only.
- Table 7 combines TreeSHAP from run_analysis.py with KernelSHAP from code/explain_mlp.py. Dummy contributions are summed before absolute values. KernelSHAP operates on the eight original inputs. The two explanation scales are not directly comparable.
- code/make_figures.py draws Figures 3 and 4 only. code/export.py assembles records, the four workbook sheets and the supplementary plates.

## Record conventions

A uses shuffled five-fold CV. B holds out complete geometries. Input indices start at zero. Folds start at one. Geometry IDs in the B split file run from 1 to 12. OOF predictions use the original target scale. Summary means give each fold equal weight with sample SD. Pooled scores use all held-out predictions. The paired difference is model A minus model B in each named pair. Holm adjustment covers both targets together. Folds share training observations, so tests are exploratory.

The parameter sheet lists estimator settings including defaults. None may delegate to XGBoost defaults. See all_parameters.json for the full pipelines and the generated booster configuration files for fitted settings. Warnings include MLP refits for KernelSHAP.

Code is released under the MIT License. The source dataset retains its UCI terms.
