"""Summary tables of the classification results (arithmetic on performance_per_dataset.csv only).

    table_performance.csv            mean and SD across the ten datasets of the AUC and of the TPR at FPR 0.15
    table_auc_ci.csv                 mean AUC and the ranges of the lower and upper limits of the ten DeLong 95% CIs
    table_delong.csv                 DeLong's test within each dataset for every pair of models: number of datasets in
                                     which the second model had the higher AUC, number with p < 0.05, median p
    table_reference_models.csv       mean AUC of the age-only, non-retinal, core and extended models, and of the
                                     models trained without age
    table_predictive_values.csv      positive and negative predictive values at a specificity of 0.85, at the
                                     proportion of cases in the initial cohort and in the analysis dataset

Run from this folder (after run_classification.py):  python summary_tables.py
"""
import pandas as pd

import common as C
from run_classification import DELONG_PAIRS

N_INITIAL_COHORT = 43934
SPECIFICITY = 0.85
KEYS = ["design", "task", "imp"]
MODELS = ["age", "nonret", "core", "ext", "nonret_noage", "core_noage", "ext_noage"]

if __name__ == "__main__":
    d = pd.read_csv(C.out_path("performance_per_dataset.csv")); g = d.groupby(KEYS, sort=False)
    assert (g.size() == C.N_DATASETS).all()

    perf = pd.concat([g[[f"{m}_{fs}" for m in ["auc", "tpr15"] for fs in ["core", "ext"]]].mean().add_suffix("_mean"),
                      g[[f"{m}_{fs}" for m in ["auc", "tpr15"] for fs in ["core", "ext"]]].std(ddof=0).add_suffix("_sd")], axis=1)
    perf.sort_index(axis=1).reset_index().to_csv(C.out_path("table_performance.csv"), index=False)

    ci = [dict(zip(KEYS, k), features=fs, auc=x[f"auc_{fs}"].mean(), lo_min=x[f"lo_{fs}"].min(), lo_max=x[f"lo_{fs}"].max(),
               hi_min=x[f"hi_{fs}"].min(), hi_max=x[f"hi_{fs}"].max()) for k, x in g for fs in ["core", "ext"]]
    pd.DataFrame(ci).to_csv(C.out_path("table_auc_ci.csv"), index=False)

    dl = [dict(zip(KEYS, k), model_1=a, model_2=b, auc_1=x[f"auc_{a}"].mean(), auc_2=x[f"auc_{b}"].mean(),
               n_model_2_higher=int((x[f"auc_{b}"] > x[f"auc_{a}"]).sum()), n_significant=int((x[f"p_{a}__{b}"] < 0.05).sum()),
               median_p=x[f"p_{a}__{b}"].median()) for k, x in g for a, b in DELONG_PAIRS]
    pd.DataFrame(dl).to_csv(C.out_path("table_delong.csv"), index=False)

    g[[f"auc_{m}" for m in MODELS]].mean().reset_index().to_csv(C.out_path("table_reference_models.csv"), index=False)

    rows = []
    for _, r in d.iterrows():
        for fs in ["core", "ext"]:
            s = r[f"tpr15_{fs}"]
            for where, p in [("initial cohort", r.n_case / N_INITIAL_COHORT), ("analysis dataset", r.n_case / r.n)]:
                rows.append(dict(imp=r.imp, design=r.design, task=r.task, ds=r.ds, feature_set=fs, prevalence_of=where, prevalence=p, sensitivity=s,
                                 ppv=s * p / (s * p + (1 - SPECIFICITY) * (1 - p)), npv=SPECIFICITY * (1 - p) / (SPECIFICITY * (1 - p) + (1 - s) * p)))
    pv = pd.DataFrame(rows).groupby(["prevalence_of", "imp", "design", "task", "feature_set"]).agg(
        prevalence=("prevalence", "mean"), sensitivity=("sensitivity", "mean"), ppv=("ppv", "mean"), npv=("npv", "mean"))
    pv.reset_index().to_csv(C.out_path("table_predictive_values.csv"), index=False)
    pd.set_option("display.width", 220); print(perf.round(3).to_string())
