"""Stability of the AUC across test folds and consistency of the XGBoost feature rankings across models.

Arithmetic on performance_per_fold.csv and importance_per_fold.csv (run_classification.py): the 50 individual
test folds and the 50 extended-feature models of every analysis (ten datasets x five splits).

    fold_stability_auc.csv       range and SD of the test-fold AUC, number of folds with AUC < 0.5, mean SD between
                                 folds of the same dataset and SD between datasets
    fold_stability_ranking.csv   for the 15 features with the highest mean gain: median rank and number of models in
                                 which the feature ranked first, in the top 5 and in the top 15
The script also prints the mean number of top-15 features shared by two models.

Run from this folder:  python fold_stability.py
"""
import itertools

import numpy as np
import pandas as pd

import common as C

KEYS = ["imp", "design", "task"]

if __name__ == "__main__":
    A = pd.read_csv(C.out_path("performance_per_fold.csv")); F = pd.read_csv(C.out_path("importance_per_fold.csv"))
    F["rank"] = F.groupby(KEYS + ["ds", "fold"])["gain"].rank(ascending=False, method="first").astype(int)

    def auc_summary(g):
        return pd.Series(dict(n_folds=len(g), mean_core=g.auc_core.mean(), mean_ext=g.auc_ext.mean(), sd=g.auc_ext.std(), min=g.auc_ext.min(), max=g.auc_ext.max(),
                              n_below_0_5=int((g.auc_ext < 0.5).sum()), sd_within_dataset=g.groupby("ds").auc_ext.std().mean(), sd_between_datasets=g.groupby("ds").auc_ext.mean().std()))
    auc = A.groupby(KEYS).apply(auc_summary, include_groups=False); auc.reset_index().to_csv(C.out_path("fold_stability_auc.csv"), index=False)
    pd.set_option("display.width", 220); print(auc.round(3).to_string())

    rows = []
    for key, g in F.groupby(KEYS):
        top = g.groupby("feature").gain.mean().sort_values(ascending=False).index[:15]
        r = g.pivot_table(index=["ds", "fold"], columns="feature", values="rank"); R = r.values
        overlap = [((R[a] <= 15) & (R[b] <= 15)).sum() for a, b in itertools.combinations(range(len(R)), 2)]
        print(key, "models", len(R), "| top-15 features shared by two models: mean %.1f, min %d, max %d" % (np.mean(overlap), min(overlap), max(overlap)))
        for i, c in enumerate(top, 1):
            x = r[c]; rows.append(dict(zip(KEYS, key), rank_of_mean_gain=i, feature=c, median_rank=x.median(), n_rank_1=int((x == 1).sum()),
                                       n_top_5=int((x <= 5).sum()), n_top_15=int((x <= 15).sum()), n_models=len(x)))
    pd.DataFrame(rows).to_csv(C.out_path("fold_stability_ranking.csv"), index=False)
