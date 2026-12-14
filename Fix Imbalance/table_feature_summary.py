"""Summary of the 15 features ranked highest by XGBoost in the age-matched AD analysis (KNN imputation).

For each feature: XGBoost and SHAP ranks with the direction of the SHAP association, Nelson-Aalen result, significance
in the multivariable Cox model, the age-adjusted group comparison, the Spearman correlations with AD and with age,
and the number of analyses that support the feature (XGBoost top 15, SHAP top 15, Cox p < 0.05, age-adjusted p < 0.05).

Inputs (OCT_RESULTS_DIR): feature_importance_shap.csv, cox_pooled.csv, nelson_aalen.csv,
group_comparisons_age_adjusted.csv, spearman_age_matched_AD.csv.
Output: table_feature_summary.csv
Run from this folder:  python table_feature_summary.py
"""
import numpy as np
import pandas as pd

import common as C

if __name__ == "__main__":
    e = pd.read_csv(C.out_path("feature_importance_shap.csv")); e = e[(e.imp == "knn") & (e.design == "age_matched") & (e.task == "AD")].set_index("feature")
    cox = pd.read_csv(C.out_path("cox_pooled.csv")); cox = cox[cox.task == "AD"].set_index("feature")
    na = pd.read_csv(C.out_path("nelson_aalen.csv")); na = na[na.task == "AD"].set_index("feature")
    adj = pd.read_csv(C.out_path("group_comparisons_age_adjusted.csv")).set_index("feature")
    sp = pd.read_csv(C.out_path("spearman_age_matched_AD.csv"), index_col=0)
    rows = []
    for f in e.index[e.gain_rank <= 15]:
        rho = e.shap_direction_rho[f]
        r = dict(feature=f, xgboost_rank=int(e.gain_rank[f]), shap_rank=int(e.shap_rank[f]),
                 shap_direction="none" if abs(rho) < 0.1 else ("higher value, higher risk" if rho > 0 else "lower value, higher risk"))
        if f in C.MULTI:   # multi-category variable: smallest p among its categories
            r["cox_p"] = cox[cox.index.str.startswith(f + "_")].p.min(); r["cox_hr"] = np.nan
        else:
            r["cox_p"] = cox.p.get(f, np.nan); r["cox_hr"] = cox["exp(coef)"].get(f, np.nan)
        r["age_adjusted_p"] = np.nan if f == "Age" else adj.p_age_adjusted[f]
        r["age_adjusted_direction"] = np.sign(adj.or_age_adjusted[f] - 1) if pd.notna(adj.or_age_adjusted.get(f)) else np.sign(adj.diff_age_adjusted_in_sd.get(f, np.nan))
        r["nelson_aalen"] = ("thin higher" if na.n_thin_higher[f] > na.n_sets[f] / 2 else "thick higher") if f in na.index else ""
        r["corr_with_ad"] = sp.loc[f, "Status"]; r["corr_with_age"] = sp.loc[f, "Age"]; rows.append(r)
    d = pd.DataFrame(rows).sort_values("xgboost_rank")
    d["n_supporting_analyses"] = 1 + (d.shap_rank <= 15).astype(int) + (d.cox_p < 0.05).astype(int) + (d.age_adjusted_p < 0.05).astype(int)
    d.to_csv(C.out_path("table_feature_summary.csv"), index=False)
    pd.set_option("display.width", 250); print(d.round(3).to_string(index=False))
