"""Tests of the proportional hazards assumption (scaled Schoenfeld residual test, lifelines).

    multivariable   multivariable Cox model for AD and for dementia, tested for every term in each of the 50
                    imputed age-matched datasets (fold_datasets_<task>.csv from build_fold_datasets.py)
    adjusted        adjusted Cox models in the initial cohort (adjusted_cox.py), refitted with lifelines; also
                    reports the largest difference between the lifelines hazard ratios and those of adjusted_cox.csv
    sex_strata      Model 1, Model 2 and Model 2 + core layers refitted with sex as a stratification variable
                    instead of a covariate

Outputs (OCT_RESULTS_DIR): ph_test_multivariable_<task>.csv (per dataset and term), ph_test_multivariable_<task>_summary.csv
(per term: number of datasets with p < 0.05 and median p), ph_test_adjusted.csv (per model),
ph_test_adjusted_terms.csv (per model and term), adjusted_cox_sex_strata.csv.

Run from this folder:  python ph_tests.py [multivariable|adjusted|sex_strata]   (no argument: all three)
"""
import sys
import warnings

import numpy as np
import pandas as pd

import common as C
import survival as S
from adjusted_cox import cohort, design, model_frame, models_for, usable
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

warnings.filterwarnings("ignore")
TRANSFORMS = ["rank", "km"]


def multivariable():
    for task in C.TASKS:
        ldf = S.load_fold_datasets(task); dur = S.DURATION[task]; cat = S.categorical_terms(ldf[0]); rows = []
        for i, df in enumerate(ldf):
            x = S.standardize(df, cat, dur)
            cph = CoxPHFitter(penalizer=0.01).fit(x, dur, event_col="Status")
            ph = {tt: proportional_hazard_test(cph, x, time_transform=tt).summary for tt in TRANSFORMS}
            for f in cph.summary.index:
                rows.append(dict(dataset=i // C.N_FOLDS + 1, fold=i % C.N_FOLDS + 1, feature=f, coef=cph.summary.coef[f],
                                 p_rank=ph["rank"].p[f], p_km=ph["km"].p[f]))
        t = pd.DataFrame(rows); t.to_csv(C.out_path(f"ph_test_multivariable_{task}.csv"), index=False)
        g = t.groupby("feature")
        out = pd.DataFrame({"n_sets": g.size(), "sets_p_lt_05_rank": g.p_rank.apply(lambda v: int((v < 0.05).sum())), "median_p_rank": g.p_rank.median(),
                            "sets_p_lt_05_km": g.p_km.apply(lambda v: int((v < 0.05).sum())), "median_p_km": g.p_km.median()}).sort_values("median_p_rank")
        out.to_csv(C.out_path(f"ph_test_multivariable_{task}_summary.csv"))
        print(task, "terms", len(out), "datasets", len(ldf)); print(out.round(4).head(12).to_string(), flush=True)


def _adjusted_models(models=None):
    """Yield (task, measurement, model name, lifelines data frame, row of adjusted_cox.csv) for every adjusted model."""
    own = pd.read_csv(C.out_path("adjusted_cox.csv")).set_index(["task", "feature", "model"])
    for task in C.TASKS:
        sel = list(dict.fromkeys(own.loc[task].index.get_level_values("feature")))
        ts, T, ev = cohort(task, sel)
        for f in sel:
            x, ext = model_frame(ts, f)
            for model, covs in models_for(ext):
                if models and model not in models:
                    continue
                X = design(x, usable(x, covs))
                yield task, f, model, X.assign(T=T.loc[x.index].values, E=ev.loc[x.index].values.astype(int)), own.loc[(task, f, model)]


def adjusted():
    rows, terms = [], []
    for task, f, model, df, o in _adjusted_models():
        m = CoxPHFitter().fit(df, "T", "E"); s = m.summary.loc["f"]
        r = dict(task=task, feature=f, model=model, n=len(df), events=int(df.E.sum()), hr_table=o.hr_per_sd_lower, hr_lifelines=np.exp(-s["coef"]))
        for tt in TRANSFORMS:
            ph = proportional_hazard_test(m, df, time_transform=tt).summary; oth = ph.drop(index="f")
            r[f"ph_p_feature_{tt}"] = ph.loc["f", "p"]
            r[f"ph_min_p_cov_{tt}"] = oth["p"].min() if len(oth) else np.nan; r[f"ph_min_cov_{tt}"] = oth["p"].idxmin() if len(oth) else ""
            r[f"ph_n_cov_lt05_{tt}"] = int((oth["p"] < 0.05).sum())
            if tt == "rank":
                terms += [dict(task=task, feature=f, model=model, term=term, p_rank=p) for term, p in ph["p"].items()]
        rows.append(r)
    r = pd.DataFrame(rows); r.to_csv(C.out_path("ph_test_adjusted.csv"), index=False)
    pd.DataFrame(terms).to_csv(C.out_path("ph_test_adjusted_terms.csv"), index=False)
    print("adjusted models", len(r), "| max |HR difference, own implementation vs lifelines|", (r.hr_table - r.hr_lifelines).abs().max(),
          "| measurement term with p < 0.05:", int((r.ph_p_feature_rank < 0.05).sum()), flush=True)


def sex_strata():
    rows = []
    for task, f, model, df, o in _adjusted_models(models=("m1", "m2", "m2core")):
        s = CoxPHFitter().fit(df, "T", "E", strata=["Sex"]).summary.loc["f"]
        rows.append(dict(task=task, feature=f, model=model, hr_table=o.hr_per_sd_lower, lo_table=o.lo, hi_table=o.hi, hr_strata=np.exp(-s["coef"]),
                         lo_strata=np.exp(-s["coef upper 95%"]), hi_strata=np.exp(-s["coef lower 95%"]), p_table=o.p, p_strata=s["p"]))
    r = pd.DataFrame(rows); r.to_csv(C.out_path("adjusted_cox_sex_strata.csv"), index=False)
    print("sex-stratified models", len(r), "| max |HR difference|", (r.hr_table - r.hr_strata).abs().max(), flush=True)


if __name__ == "__main__":
    steps = {"multivariable": multivariable, "adjusted": adjusted, "sex_strata": sex_strata}
    for name in (sys.argv[1:] or list(steps)):
        steps[name]()
