# Retinal Biomarkers for Early Alzheimer's Disease Detection

This repository contains the analysis code of a study that examines retinal optical coherence tomography (OCT) measurements as features associated with future Alzheimer's disease (AD) and all-cause dementia in the UK Biobank.

## Overview

The analysis has six steps:

1. **Initial cohort.** UK Biobank participants with OCT imaging are filtered by image quality and eligibility (`Data Cleaning/create_data.ipynb`).
2. **Control sampling.** Cognitively normal (CN) controls are sampled for the participants who developed dementia or AD with a missingness-aware matching strategy, with and without age matching. The sampling is repeated with ten random seeds, which gives ten unmatched and ten age-matched datasets (`Data Cleaning/data_preprocessing.ipynb`).
3. **Cross-validation, imputation and classification.** Each dataset is split into five folds. Within each split, missing values are imputed with K-nearest neighbors (KNN) or random case sampling (RCS), and XGBoost classifiers are trained for two tasks (dementia vs CN, AD vs CN) with a core and an extended feature set.
4. **Interpretability.** Features are ranked by XGBoost gain importance and by SHAP values.
5. **Statistical analyses in the sampled datasets.** A multivariable Cox model pooled with Rubin's rules, Nelson-Aalen cumulative hazard curves and Spearman correlations.
6. **Analyses in the initial cohort.** Age-adjusted group comparisons and adjusted Cox models, without control sampling or imputation.

## Repository structure

```
.
├── Data Cleaning/
│   ├── create_data.ipynb                 # UK Biobank field processing, initial cohort (results/df.csv)
│   └── data_preprocessing.ipynb          # missingness-aware matching, with and without age matching (run with SEED = 1..10)
├── Fix Imbalance/
│   ├── common.py                         # constants, data loaders, model settings, DeLong test
│   ├── imputation.py                     # KNN and RCS imputation with a separate reference pool
│   ├── run_classification.py             # fold-wise imputation, XGBoost models, DeLong tests, gain importance, SHAP
│   ├── summary_tables.py                 # performance, AUC confidence intervals, DeLong and reference-model tables
│   ├── fold_stability.py                 # AUC across test folds, consistency of the feature rankings
│   ├── build_fold_datasets.py            # the 50 imputed age-matched datasets used by the survival analyses
│   ├── survival.py                       # follow-up definition, Cox with Rubin's rules, Nelson-Aalen, plots
│   ├── run_survival.py                   # multivariable Cox model and Nelson-Aalen curves
│   ├── adjusted_cox.py                   # adjusted Cox models in the initial cohort, exclusion of early follow-up
│   ├── ph_tests.py                       # proportional hazards tests (scaled Schoenfeld residuals)
│   ├── group_comparisons.py              # age-adjusted group comparisons in the initial cohort
│   ├── spearman_folds.py                 # Spearman correlations on the imputed datasets, heatmaps
│   ├── table_matched_characteristics.py  # characteristics and SMDs of the matched datasets
│   ├── table_feature_summary.py          # summary of the 15 highest-ranked features
│   ├── fig_roc.py                        # mean ROC curves
│   ├── fig_importance_shap.py            # feature importance bar plots and SHAP beeswarm plots
│   ├── fig_waterfall.py                  # SHAP waterfall plots for individual participants
│   └── make_fig2_histogram.py            # time from baseline to AD diagnosis
├── requirements.txt
└── README.md
```

## Methods implemented

### Missingness-aware matching (`Data Cleaning/data_preprocessing.ipynb`)

Diagnostic participants are divided into those with complete and those with incomplete data. Ten CN controls with complete data are sampled for each diagnostic participant with complete data. One CN control with missing values in the same variables is sampled for each diagnostic participant with missing values. The age-matched design also requires the controls to fall within the same one-year age bin (the window is widened once by ±2 years when no control is available). The notebook writes the datasets without imputation.

### Imputation within cross-validation (`Fix Imbalance/imputation.py`)

Both imputation methods are applied within each fold of the stratified five-fold cross-validation (10 datasets x 5 folds = 50 splits per design). The reference pool is drawn from the training fold only, and the same pool is used to impute the training and the test participants of that fold. The diagnostic label of a test participant is not used when the values of that participant are imputed.

- **RCS:** a balanced reference pool is built for each variable from up to one hundred participants with an observed value in each diagnostic group, and each missing value is drawn at random from this pool.
- **KNN:** candidate neighbors are complete on the variables to be imputed and on all numerical features, and up to one hundred are sampled per diagnostic group. Similarity is the cosine distance over the available numerical variables after standardization with the means and SDs of the training fold. Numerical values are imputed as the mean of the five nearest neighbors and categorical values by majority vote.

### Classification (`Fix Imbalance/run_classification.py`)

XGBoost is trained with fixed hyperparameters (`learning_rate = 0.1`, `max_depth = 3`, `n_estimators = 100`, no tuning). The test-fold predictions are pooled within each dataset. The script trains the core-feature and extended-feature models, an age-only model, a model with the demographic and clinical variables only, and the same models without age. AUCs are compared within each dataset with DeLong's test, and the 95% confidence interval of each AUC is computed with DeLong's method. SHAP values (TreeExplainer) are computed for the test fold and averaged per participant across the datasets in which the participant was included.

### Survival analyses (`build_fold_datasets.py`, `run_survival.py`, `ph_tests.py`)

The multivariable Cox model includes all features of the extended set. It is fitted separately to each of the 50 imputed age-matched datasets (training and test folds as imputed for each split), and the log hazard ratios are pooled with Rubin's rules. Numerical features are standardized and a ridge penalty of 0.01 is used. Follow-up starts at the baseline OCT examination and ends at the first recorded diagnosis, the recorded date of death, or the end of data collection (July 2023). Follow-up time is in whole years. Nelson-Aalen curves compare participants below and above the median of a measurement. The proportional hazards assumption is tested with the scaled Schoenfeld residual test.

### Analyses in the initial cohort (`adjusted_cox.py`, `group_comparisons.py`)

The adjusted Cox models examine the OCT-derived measurements ranked among the top 15 features by XGBoost in the age-matched analysis, together with mGCIPL and mRNFL thickness. Each measurement is fitted unadjusted, adjusted for age, in Model 1 (age, sex, educational status, spherical equivalent), in Model 2 (Model 1 plus BMI, diabetes, alcohol consumption, smoking status, antihypertensive use, systolic and diastolic blood pressure), and, for the measurements outside the core set, in Model 2 with mGCIPL and mRNFL thickness. All models of a measurement include the same participants. Hazard ratios are per SD decrease. The models are repeated after exclusion of the first 2, 4, 6 and 8 years of follow-up. The group comparisons between AD and CN are adjusted for age with analysis of covariance (continuous features) and logistic regression (categorical features).

## Requirements

- Python 3.10+

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Figures embed **Arial** as a Type-42 (TrueType) font. If Arial is not installed, matplotlib falls back to another sans-serif face. See the header of `requirements.txt` for how to install the Microsoft core fonts.

## Usage

1. Run `Data Cleaning/create_data.ipynb`. It imports a local `fields` module that holds the UK Biobank field-code and ICD-10 definitions and writes `Data Cleaning/results/df.csv`.
2. Run `Data Cleaning/data_preprocessing.ipynb` ten times with `SEED = 1..10`. Each run writes `Data Cleaning/results_<SEED>/missing_matched_missing.csv` (unmatched design) and `missing_matched_age_matched_missing.csv` (age-matched design).
3. Run the scripts from `Fix Imbalance/` in this order:

```bash
cd "Fix Imbalance"
python run_classification.py            # about 15 minutes on 12 cores
python summary_tables.py
python fold_stability.py
python fig_roc.py
python fig_importance_shap.py
python fig_waterfall.py
python build_fold_datasets.py
python run_survival.py
python adjusted_cox.py
python ph_tests.py
python group_comparisons.py
python spearman_folds.py
python table_matched_characteristics.py
python table_feature_summary.py
```

The survival scripts also need these UK Biobank exports in `Fix Imbalance/`: `ad_years.csv` and `d_years.csv` (years from the baseline examination to the first recorded AD or dementia diagnosis) and `death_record_table.csv` (recorded dates of death). The examination dates (`cohort_examination_years.csv`) are written by `create_data.ipynb`. The locations of the inputs and outputs can be changed with the environment variables described in `common.py`.

All outputs are written to `Fix Imbalance/results/`. Outputs and data files are excluded from version control because they contain participant-level information.

### Outputs and the corresponding results

| Script | Main outputs | Reported as |
|---|---|---|
| `run_classification.py`, `summary_tables.py` | `table_performance.csv`, `table_auc_ci.csv`, `table_delong.csv`, `table_reference_models.csv`, `table_predictive_values.csv` | AUC and TPR table; supplementary tables on AUC confidence intervals, DeLong comparisons and reference models |
| `fig_roc.py` | `roc_<imputation>_<design>_<task>.pdf` | mean ROC curves |
| `fig_importance_shap.py` | `importance_*.pdf`, `shap_beeswarm_*.pdf` | XGBoost feature importance and SHAP beeswarm figures (main text and supplement) |
| `fig_waterfall.py` | `waterfall_<a-d>.pdf` | supplementary SHAP waterfall plots |
| `fold_stability.py` | `fold_stability_auc.csv`, `fold_stability_ranking.csv` | stability of the AUC and consistency of the feature rankings (supplement) |
| `run_survival.py` | `cox_pooled.csv`, `cox_forest_<task>.pdf`, `nelson_aalen_*.pdf` | forest plots and Nelson-Aalen figures |
| `adjusted_cox.py` | `adjusted_cox.csv`, `adjusted_cox_lag.csv` | adjusted Cox model tables for AD and dementia; exclusion of the first years of follow-up |
| `ph_tests.py` | `ph_test_*.csv`, `adjusted_cox_sex_strata.csv` | proportional hazards tests (supplement) |
| `group_comparisons.py` | `group_comparisons_age_adjusted.csv` | age-adjusted group comparisons |
| `spearman_folds.py` | `spearman_<design>_<task>.csv`, `.pdf` | correlation matrices |
| `table_matched_characteristics.py` | `table_matched_characteristics.csv` | characteristics of the unmatched and age-matched datasets (supplement) |
| `table_feature_summary.py` | `table_feature_summary.csv` | summary table of the 15 highest-ranked features |

## Data availability

The data are subject to UK Biobank access restrictions and can be obtained only through the official application process on the [UK Biobank website](https://www.ukbiobank.ac.uk/). No participant-level data are included in this repository.
