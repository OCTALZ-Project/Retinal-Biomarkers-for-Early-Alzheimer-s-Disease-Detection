"""Spearman correlations among the highest-ranked features on the imputed datasets (KNN imputation).

For each design and task the Spearman correlation matrix (all features and the outcome) is computed in each of the
50 imputed datasets (ten datasets x five cross-validation splits; training and test folds as imputed for that
split) and the 50 matrices are averaged. The figures show the features ranked in the top 15 by XGBoost, followed by
the features ranked in the top 15 by SHAP that are not already listed, and the outcome.

Input: feature_importance_shap.csv (run_classification.py), for the selection of the features shown.
Outputs (OCT_RESULTS_DIR): spearman_<design>_<task>.csv (mean matrix), spearman_<design>_<task>.pdf (heatmap).
Run from this folder:  python spearman_folds.py
"""
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import common as C
from imputation import impute_split

warnings.filterwarnings("ignore")
OUTCOME_LABEL = {"AD": "AD vs CN", "Dementia": "Dementia vs CN"}


def job(a):
    design, S, task = a
    raw = C.load_matched(design, S); t = C.task_df(raw, task); y = t["Status"].values; ids = t.index
    extra = raw.loc[raw.index.difference(ids)]; mats = []
    for _, tr, te in C.cv_splits(len(t), y, S):
        tr_i, te_i = impute_split(raw, ids[tr], ids[te], extra, "knn", S)
        full = pd.concat([tr_i, te_i]).loc[ids]; full["Status"] = t["Status"]
        assert not full.isna().any().any()
        mats.append(full.corr(method="spearman"))
    return a, mats


def heatmap(mean, design, task):
    e = pd.read_csv(C.out_path("feature_importance_shap.csv")); e = e[(e.imp == "knn") & (e.design == design) & (e.task == task)]
    xgb = e[e.gain_rank <= 15].sort_values("gain_rank").feature.tolist(); shp = e[e.shap_rank <= 15].sort_values("shap_rank").feature.tolist()
    feats = xgb + [f for f in shp if f not in xgb] + ["Status"]; lab = OUTCOME_LABEL[task]
    m = mean.loc[feats, feats].rename(index={"Status": lab}, columns={"Status": lab})
    with plt.rc_context(C.PLOT_STYLE):
        fig, ax = plt.subplots(); fig.set_size_inches(25, 23)
        sns.heatmap(m, cmap="coolwarm", annot=True, annot_kws={"size": 14.5, "weight": "bold"}, fmt=".2f", linewidths=0.5, linecolor="black")
        plt.xticks(rotation=90, fontsize=18, fontweight="bold"); plt.yticks(rotation=0, fontsize=18, fontweight="bold"); plt.tight_layout()
        plt.savefig(C.out_path(f"spearman_{design}_{task}.pdf"), dpi=300); plt.close()


if __name__ == "__main__":
    jobs = [(design, S, task) for design in C.DESIGNS for task in C.TASKS for S in range(1, C.N_DATASETS + 1)]
    store = {}
    with Pool(C.NPROC) as pool:
        for n, (a, mats) in enumerate(pool.imap_unordered(job, jobs), 1):
            store.setdefault((a[0], a[2]), []).extend(mats); print(n, len(jobs), a, flush=True)
    for (design, task), mats in sorted(store.items()):
        assert len(mats) == C.N_DATASETS * C.N_FOLDS
        cols = mats[0].columns; arr = np.stack([x.loc[cols, cols].values for x in mats])
        mean = pd.DataFrame(arr.mean(axis=0), index=cols, columns=cols)
        mean.to_csv(C.out_path(f"spearman_{design}_{task}.csv")); heatmap(mean, design, task)
    print("done")
