"""Characteristics of diagnostic participants and CN controls in the unmatched and age-matched datasets.

Observed values only (before imputation), averaged across the ten datasets (the diagnostic participants are the same
in every dataset, the controls are resampled). Continuous variables: mean (SD); binary variables: proportion.
Standardized mean difference (SMD) = (m1 - m0) / sqrt((v1 + v0) / 2); for variables with more than two categories
the SMD of Yang and Dalton (2012) is used (unsigned). The script also prints the number of unique participants over
the ten datasets of each design.

Output (OCT_RESULTS_DIR): table_matched_characteristics.csv
Run from this folder:  python table_matched_characteristics.py
"""
import numpy as np
import pandas as pd

import common as C

# covariate, kind (c = continuous, b = binary, m = multi-category)
ROWS = [("Age", "c"), ("Sex", "b"), ("Educational status", "m"), ("Spherical equivalent", "c"), ("BMI", "c"), ("Diabetes", "b"),
        ("Alcohol Consumption", "m"), ("Smoking Status", "m"), ("Antihypertensive usage", "b"), ("Systolic blood pressure", "c"),
        ("Diastolic blood pressure", "c"), ("mRNFL thickness", "c"), ("mGCIPL thickness", "c")]
CASES = {"AD": ["AD"], "Dementia": ["AD", "dementia"]}


def smd(a, b, kind):
    a = a.dropna(); b = b.dropna()
    if kind != "m":
        return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    lev = sorted(set(a) | set(b))[1:]; p1 = np.array([(a == l).mean() for l in lev]); p0 = np.array([(b == l).mean() for l in lev])
    S = (np.diag(p1) - np.outer(p1, p1) + np.diag(p0) - np.outer(p0, p0)) / 2; d = p1 - p0
    return float(np.sqrt(d @ np.linalg.pinv(S) @ d))


if __name__ == "__main__":
    rec = []; ids = {k: set() for k in C.DESIGNS}; sizes = {k: set() for k in C.DESIGNS}
    for ds in range(1, C.N_DATASETS + 1):
        for design in C.DESIGNS:
            d = C.load_matched(design, ds); ids[design] |= set(d.index); sizes[design].add(len(d)); ctrl = d[d.Status == "healthy"]
            for task, lab in CASES.items():
                case = d[d.Status.isin(lab)]
                for c, k in ROWS:
                    rec.append(dict(ds=ds, design=design, task=task, covariate=c, kind=k, n_case=len(case), n_control=len(ctrl), case_mean=case[c].mean(),
                                    case_sd=case[c].std(), control_mean=ctrl[c].mean(), control_sd=ctrl[c].std(), smd=smd(case[c], ctrl[c], k)))
    g = pd.DataFrame(rec).groupby(["task", "design", "covariate", "kind"], as_index=False, sort=False).mean(numeric_only=True).drop(columns="ds")
    g.to_csv(C.out_path("table_matched_characteristics.csv"), index=False)
    for design in C.DESIGNS:
        print(design, "unique participants over the ten datasets:", len(ids[design]), "| participants per dataset:", sorted(sizes[design]))
    pd.set_option("display.width", 220); print(g.round(3).to_string(index=False))
