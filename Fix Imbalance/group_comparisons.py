"""Age-adjusted comparisons between the AD and CN groups in the initial cohort.

No control sampling and no imputation; participants with complete data for the demographic and clinical covariates.
For every feature: the unadjusted test (Student's t-test or chi-square test) and the comparison adjusted for age:

    continuous features      analysis of covariance: the group term of feature ~ group + age
    binary features          logistic regression of AD on the feature and age (Wald test)
    multi-category features  logistic regression of AD on the feature and age (likelihood-ratio test)

Output (OCT_RESULTS_DIR): group_comparisons_age_adjusted.csv
Run from this folder:  python group_comparisons.py
"""
import numpy as np
import pandas as pd
from scipy import stats

import common as C


def ancova_group(x, g, age):
    """t-test of the group term in x ~ 1 + group + age. Returns the coefficient (AD minus CN at equal age), SE and p."""
    A = np.column_stack([np.ones(len(x)), g, age]).astype(float); b, *_ = np.linalg.lstsq(A, x, rcond=None)
    res = x - A @ b; df = len(x) - A.shape[1]; cov = np.linalg.inv(A.T @ A) * (res @ res / df); se = np.sqrt(cov[1, 1])
    return b[1], se, 2 * stats.t.sf(abs(b[1] / se), df)


def logit(y, A, max_iter=100):
    """Logistic regression by Newton-Raphson. Returns coefficients, standard errors and the log-likelihood."""
    A = np.asarray(A, float); y = np.asarray(y, float); b = np.zeros(A.shape[1]); b[0] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(max_iter):
        pr = 1 / (1 + np.exp(-A @ b)); H = A.T @ (A * (pr * (1 - pr))[:, None]); step = np.linalg.solve(H, A.T @ (y - pr)); b += step
        if np.abs(step).max() < 1e-10:
            break
    pr = 1 / (1 + np.exp(-A @ b)); ll = np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))
    return b, np.sqrt(np.diag(np.linalg.inv(H))), ll


def chi2_p(x, g):
    return stats.chi2_contingency(pd.crosstab(x, g).values)[1]


if __name__ == "__main__":
    z = lambda v: (v - v.mean()) / v.std()
    feats = C.features_of(C.load_matched("age_matched", 1))
    d = C.load_initial_cohort(feats); d = d[d.Status.isin(["AD", "healthy"])]; t = d.dropna(subset=C.M2)
    print("participants", len(d), "| with complete covariates", len(t), "| AD", int((t.Status == "AD").sum()), flush=True)
    rows = []
    for f in feats:
        x = t[[f, "Age", "Status"]].dropna() if f != "Age" else t[["Age", "Status"]]
        g = (x.Status == "AD").values; v = x[f].values.astype(float); age = z(x["Age"].values.astype(float)); one = np.ones(len(x))
        r = dict(feature=f, n=len(x), n_ad=int(g.sum()), mean_ad=v[g].mean(), mean_cn=v[~g].mean())
        if f in C.MULTI:
            D = pd.get_dummies(x[f].astype(int), drop_first=True, dtype=float).values
            lr = 2 * (logit(g, np.column_stack([one, age, D]))[2] - logit(g, np.column_stack([one, age]))[2])
            r.update(test="chi-square / likelihood ratio", p_unadjusted=chi2_p(v, g), p_age_adjusted=stats.chi2.sf(lr, D.shape[1]))
        elif set(np.unique(v)) <= {0, 1}:
            b, se, _ = logit(g, np.column_stack([one, v, age]))
            r.update(test="chi-square / logistic", p_unadjusted=chi2_p(v, g), p_age_adjusted=2 * stats.norm.sf(abs(b[1] / se[1])), or_age_adjusted=np.exp(b[1]))
        else:
            r.update(test="t-test / ANCOVA", p_unadjusted=stats.ttest_ind(v[g], v[~g]).pvalue)
            if f != "Age":
                c, se, p = ancova_group(v, g, age)
                r.update(diff_age_adjusted_in_sd=c / v.std(), p_age_adjusted=p)
        rows.append(r)
    out = pd.DataFrame(rows); out.to_csv(C.out_path("group_comparisons_age_adjusted.csv"), index=False)
    pd.set_option("display.width", 220); print(out[out.p_age_adjusted < 0.05].round(4).to_string(index=False))
