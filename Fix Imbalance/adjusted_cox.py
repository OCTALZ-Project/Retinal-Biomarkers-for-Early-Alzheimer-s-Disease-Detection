"""Adjusted Cox models in the initial cohort (no control sampling, no imputation).

For AD and for dementia separately, the OCT-derived measurements ranked among the top 15 features by XGBoost in the
corresponding age-matched analysis (KNN imputation) are examined together with mGCIPL and mRNFL thickness. For each
measurement a sequence of Cox proportional hazards models is fitted:

    crude    unadjusted
    age      adjusted for age
    m1       Model 1: age, sex, educational status, spherical equivalent
    m2       Model 2: Model 1 + BMI, diabetes, alcohol consumption, smoking status, antihypertensive use,
             systolic and diastolic blood pressure
    m2core   Model 2 + mGCIPL and mRNFL thickness (measurements outside the core feature set only)

All models of a measurement include the same participants: those with complete data for the measurement and for
all covariates. Follow-up is defined as in survival.add_follow_up; the AD models leave out participants with another
type of dementia. Hazard ratios are per SD decrease of the measurement. Follow-up time is in whole years, so tied
event times are handled with the Efron approximation; the partial likelihood is maximised by Newton-Raphson
(`cox_fit`). ph_tests.py refits every model with lifelines and reports the difference.

A binary covariate is left out of a model when fewer than 20 participants are in one of its categories.

Input: feature_importance_shap.csv (run_classification.py).
Outputs (OCT_RESULTS_DIR): adjusted_cox.csv; adjusted_cox_lag.csv (Model 2 and the age-adjusted model for mGCIPL
and mRNFL thickness after exclusion of the first 2, 4, 6 and 8 years of follow-up: participants diagnosed or
censored before the end of the excluded period are removed).

Run from this folder:  python adjusted_cox.py
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import common as C

warnings.filterwarnings("ignore")

CASE_LABELS = {"AD": ["AD"], "Dementia": ["AD", "dementia"]}
LAGS = [0, 2, 4, 6, 8]


def cox_fit(T, E, X, max_iter=50):
    """Cox partial likelihood with Efron ties. Returns coefficients and standard errors."""
    T = np.asarray(T, float); E = np.asarray(E, bool); X = np.asarray(X, float); b = np.zeros(X.shape[1]); times = np.unique(T[E])
    for _ in range(max_iter):
        w = np.exp(X @ b); g = np.zeros_like(b); H = np.zeros((len(b), len(b)))
        for t in times:
            R = T >= t; D = E & (T == t); d = int(D.sum()); XR = X[R]; wR = w[R]; XD = X[D]; wD = w[D]
            S0 = wR.sum(); S1 = XR.T @ wR; S2 = XR.T @ (XR * wR[:, None]); D0 = wD.sum(); D1 = XD.T @ wD; D2 = XD.T @ (XD * wD[:, None]); g += XD.sum(0)
            for l in range(d):
                f = l / d; den = S0 - f * D0; m = (S1 - f * D1) / den; g -= m; H += (S2 - f * D2) / den - np.outer(m, m)
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-9:
            break
    else:
        raise RuntimeError("no convergence")
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def design(x, covs):
    """Design matrix: measurement `f` and continuous covariates per SD, multi-category covariates one-hot encoded."""
    X = pd.DataFrame({"f": (x["f"] - x["f"].mean()) / x["f"].std()}, index=x.index)
    for c in covs:
        if c in C.MULTI:
            X = X.join(pd.get_dummies(x[c].astype(int), prefix=c, drop_first=True, dtype=float))
        else:
            X[c] = (x[c] - x[c].mean()) / x[c].std() if x[c].nunique() > 2 else x[c].astype(float)
    return X.loc[:, X.nunique() > 1]


def usable(x, covs):
    return [c for c in covs if not (x[c].nunique() == 2 and x[c].value_counts().min() < 20)]


def models_for(extended):
    return [("crude", []), ("age", ["Age"]), ("m1", C.M1), ("m2", C.M2)] + ([("m2core", C.M2 + C.CORE_RET)] if extended else [])


def selected_measurements(task):
    """OCT-derived measurements among the top 15 XGBoost features of the age-matched analysis, plus both core layers."""
    e = pd.read_csv(C.out_path("feature_importance_shap.csv"))
    e = e[(e.imp == "knn") & (e.design == "age_matched") & (e.task == task) & (e.gain_rank <= 15)].sort_values("gain_rank")
    sel = [f for f in e.feature if f not in C.M2]
    return [f for f in C.CORE_RET if f not in sel] + sel


def cohort(task, features):
    """Participants of the initial cohort with complete Model 2 covariates, with follow-up time and event."""
    d = C.load_initial_cohort(list(features) + C.CORE_RET + C.M2)
    exam = pd.read_csv(os.path.join(C.DATA_DIR, "results", "cohort_examination_years.csv"), index_col="eid", parse_dates=["examination year"])["examination year"]
    death = pd.read_csv(os.path.join(C.FOLLOWUP_DIR, "death_record_table.csv"), parse_dates=["Date of death"]).rename(columns={"Participant ID": "eid"}).drop_duplicates("eid").set_index("eid")["Date of death"]
    years = pd.read_csv(os.path.join(C.FOLLOWUP_DIR, "ad_years.csv" if task == "AD" else "d_years.csv"), index_col="eid")["ad_after0" if task == "AD" else "ad_after"]
    censor = (death.reindex(d.index).fillna(C.END_OF_FOLLOW_UP) - exam.reindex(d.index)).dt.days // 365
    t = d[d.Status.isin(CASE_LABELS[task] + ["healthy"])].dropna(subset=C.M2)
    ev = t.Status.isin(CASE_LABELS[task]); T = censor.loc[t.index].astype(float); T[ev] = years.reindex(t.index)[ev].astype(float)
    keep = T.between(0, C.MAX_FOLLOW_UP_YEARS)
    return t[keep], T, ev


def hazard_ratio(x, T, ev, covs):
    ok = usable(x, covs); X = design(x, ok)
    b, se = cox_fit(T.loc[x.index], ev.loc[x.index], X.values); j = list(X.columns).index("f")
    return dict(n=len(x), n_case=int(ev.loc[x.index].sum()), dropped=",".join(sorted(set(covs) - set(ok))),
                hr_per_sd_lower=np.exp(-b[j]), lo=np.exp(-b[j] - 1.96 * se[j]), hi=np.exp(-b[j] + 1.96 * se[j]),
                p=2 * stats.norm.sf(abs(b[j] / se[j])))


def model_frame(ts, f):
    """Rows with complete data for measurement `f` (renamed to `f`), the Model 2 covariates and, for the
    measurements outside the core set, both core layers."""
    ext = f not in C.CORE_RET
    return ts[[f] + C.M2 + (C.CORE_RET if ext else [])].rename(columns={f: "f"}).dropna(), ext


if __name__ == "__main__":
    # check of cox_fit on simulated data: true log hazard ratios 0.5 and -0.3, discretised time (ties)
    rng = np.random.RandomState(0); Z = rng.normal(size=(20000, 2)); t0 = rng.exponential(1 / (0.02 * np.exp(Z @ [0.5, -0.3]))); c0 = rng.uniform(0, 13, 20000)
    print("simulation check, expected about [0.5, -0.3]:", cox_fit(np.floor(np.minimum(t0, c0)), t0 <= c0, Z)[0].round(3), flush=True)

    rows, lag = [], []
    for task in C.TASKS:
        sel = selected_measurements(task); ts, T, ev = cohort(task, sel)
        print(task, "participants", len(ts), "events", int(ev.loc[ts.index].sum()), "| measurements:", sel, flush=True)
        for f in sel:
            x, ext = model_frame(ts, f)
            for model, covs in models_for(ext):
                rows.append(dict(task=task, feature=f, set="extended" if ext else "core", model=model, **hazard_ratio(x, T, ev, covs)))
        for L in LAGS:
            tl = ts[T.loc[ts.index] >= L]
            for f in C.CORE_RET:
                x, _ = model_frame(tl, f)
                for model, covs in [("age", ["Age"]), ("m2", C.M2)]:
                    lag.append(dict(task=task, lag_years=L, feature=f, model=model, **hazard_ratio(x, T, ev, covs)))
    r = pd.DataFrame(rows); r.to_csv(C.out_path("adjusted_cox.csv"), index=False)
    pd.DataFrame(lag).rename(columns={"n_case": "events"}).to_csv(C.out_path("adjusted_cox_lag.csv"), index=False)
    pd.set_option("display.width", 250)
    for task, x in r.groupby("task"):
        v = x.assign(v=x.apply(lambda a: f"{a.hr_per_sd_lower:.2f} ({a.lo:.2f}-{a.hi:.2f}) p={a.p:.3f}", axis=1))
        print(task); print(v.pivot(index="feature", columns="model", values="v").loc[list(dict.fromkeys(x.feature)), ["crude", "age", "m1", "m2", "m2core"]].to_string())
