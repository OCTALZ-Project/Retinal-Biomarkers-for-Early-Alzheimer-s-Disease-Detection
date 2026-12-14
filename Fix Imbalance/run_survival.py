"""Multivariable Cox model and Nelson-Aalen cumulative hazard on the 50 imputed age-matched datasets.

Cox: all features of the extended set in one model, fitted separately to each of the 50 datasets
(ten datasets x five splits, KNN imputation) and pooled with Rubin's rules; numerical features standardized
(hazard ratios per SD), penalizer 0.01. Nelson-Aalen: thin (below the median) vs thick groups of the key
measurements, averaged over the 50 datasets.

Input: fold_datasets_<task>.csv (build_fold_datasets.py).
Outputs (OCT_RESULTS_DIR): cox_pooled.csv, nelson_aalen.csv, and for each task the forest plot
(cox_forest_<task>.pdf), the mean cumulative hazard curves (nelson_aalen_curves_<task>.pdf) and the risk table
(nelson_aalen_risk_table_<task>.pdf).

Run from this folder:  python build_fold_datasets.py && python run_survival.py
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import pandas as pd

import common as C
import survival as S

warnings.filterwarnings("ignore")

KEY_FEATURES = ["mGCIPL thickness", "mRNFL thickness", "Average RPE thickness"]

if __name__ == "__main__":
    cox, na = [], []
    for task in C.TASKS:
        ldf = S.load_fold_datasets(task); dur = S.DURATION[task]
        agg = S.fit_cox_rubin(ldf, dur)
        print(task, "datasets", len(ldf), "participants", len(ldf[0]), "events", int(ldf[0].Status.sum()),
              "| p < 0.05:", sorted(agg.index[agg.p < 0.05]), flush=True)
        cox.append(agg.reset_index().assign(task=task))
        na.append(S.nelson_aalen_summary(ldf, KEY_FEATURES, dur).assign(task=task))
        S.plot_cox_forest(agg, C.out_path(f"cox_forest_{task}.pdf"))
        S.plot_mean_cumulative_hazard(ldf, KEY_FEATURES, dur, C.out_path(f"nelson_aalen_curves_{task}.pdf"))
        S.plot_risk_table(ldf, KEY_FEATURES, dur, C.out_path(f"nelson_aalen_risk_table_{task}.pdf"))
    pd.concat(cox).to_csv(C.out_path("cox_pooled.csv"), index=False)
    pd.concat(na).to_csv(C.out_path("nelson_aalen.csv"), index=False)
    print("done")
