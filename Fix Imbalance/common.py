"""Shared constants, data loaders and statistics for the analysis scripts.

All scripts are run from this folder. Input and output locations can be changed with environment variables:

    OCT_DATA_DIR      folder that holds `results/` (initial cohort) and `results_1` ... `results_10` (matched
                      datasets), as written by the notebooks in `Data Cleaning/`   (default: ../Data Cleaning)
    OCT_FOLLOWUP_DIR  folder that holds ad_years.csv, d_years.csv and death_record_table.csv   (default: .)
    OCT_RESULTS_DIR   folder for the outputs of the scripts                                     (default: ./results)
    OCT_NPROC         number of worker processes                                               (default: CPUs - 2)

None of these files is part of the repository: they contain UK Biobank participant data.
"""
import datetime as _datetime
import os

if not hasattr(_datetime, "UTC"):  # lifelines expects datetime.UTC (Python >= 3.11)
    _datetime.UTC = _datetime.timezone.utc

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

DATA_DIR = os.environ.get("OCT_DATA_DIR", os.path.join("..", "Data Cleaning"))
FOLLOWUP_DIR = os.environ.get("OCT_FOLLOWUP_DIR", ".")
RESULTS_DIR = os.environ.get("OCT_RESULTS_DIR", "results")
NPROC = int(os.environ.get("OCT_NPROC", max(1, (os.cpu_count() or 2) - 2)))

N_DATASETS = 10          # control sampling repeated with ten seeds
N_FOLDS = 5              # stratified five-fold cross-validation
BASE_SEED = 41
END_OF_FOLLOW_UP = pd.Timestamp("2023-07-01")
MAX_FOLLOW_UP_YEARS = 13
DESIGNS = {"unmatched": "", "age_matched": "age_matched_"}   # design -> infix of the dataset file name
TASKS = ["AD", "Dementia"]

# Variables handled as categorical by the imputers and by XGBoost (age is recorded in whole years).
CAT = ["Age", "Sex", "Educational status", "Diabetes", "Alcohol Consumption", "Smoking Status", "Antihypertensive usage"]
CORE = ["Age", "Sex", "Educational status", "Diabetes", "Spherical equivalent", "Systolic blood pressure",
        "Diastolic blood pressure", "Antihypertensive usage", "Alcohol Consumption", "Smoking Status", "BMI",
        "mRNFL thickness", "mGCIPL thickness"]
CORE_RET = ["mGCIPL thickness", "mRNFL thickness"]
NONRET = [c for c in CORE if c not in CORE_RET]              # demographic and clinical variables only
MULTI = ["Educational status", "Alcohol Consumption", "Smoking Status"]
BINARY = ["Sex", "Diabetes", "Antihypertensive usage"]
LABEL_MAPS = {"Educational status": {0.0: "Higher", 1.0: "Upper secondary", 2.0: "Lower secondary", 3.0: "Vocational", 4.0: "Other"},
              "Alcohol Consumption": {0.0: "Daily", 1.0: "3 or 4 /week", 2.0: "1 or 2/week", 3.0: "1-3/month", 4.0: "Special occasions", 5.0: "Never"},
              "Smoking Status": {0.0: "Never", 1.0: "Previous", 2.0: "Current"}}
# Covariates of the adjusted Cox models
M1 = ["Age", "Sex", "Educational status", "Spherical equivalent"]
M2 = M1 + ["BMI", "Diabetes", "Alcohol Consumption", "Smoking Status", "Antihypertensive usage",
           "Systolic blood pressure", "Diastolic blood pressure"]

PLOT_STYLE = {"text.usetex": False, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
              "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
              "mathtext.fontset": "dejavusans", "mathtext.default": "regular"}


def out_path(name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)


# ---------------------------------------------------------------- data
def load_matched(design, dataset):
    """Matched dataset `dataset` (1..10) of a design, before imputation; `Status` is healthy / dementia / AD."""
    path = os.path.join(DATA_DIR, f"results_{dataset}", f"missing_matched_{DESIGNS[design]}missing.csv")
    raw = pd.read_csv(path, index_col="eid")
    assert raw.index.is_unique
    return raw


def features_of(raw):
    return [c for c in raw.columns if c != "Status"]


def load_initial_cohort(columns=None):
    """Initial cohort (one row per participant), no control sampling and no imputation."""
    d = pd.read_csv(os.path.join(DATA_DIR, "results", "df.csv"))
    if columns is not None:
        d = d[list(dict.fromkeys(list(columns) + ["eid", "Status"]))]
    return d.drop_duplicates("eid").set_index("eid")


def load_followup():
    """Examination dates, years from examination to diagnosis (AD, dementia) and recorded dates of death."""
    exam = pd.read_csv(os.path.join(DATA_DIR, "results", "cohort_examination_years.csv"), index_col="eid", parse_dates=["examination year"])
    ad_years = pd.read_csv(os.path.join(FOLLOWUP_DIR, "ad_years.csv"), index_col="eid", usecols=["eid", "ad_after0"]).rename(columns={"ad_after0": "ad_after"})
    d_years = pd.read_csv(os.path.join(FOLLOWUP_DIR, "d_years.csv"), index_col="eid", usecols=["eid", "ad_after"]).rename(columns={"ad_after": "d_after"})
    death = pd.read_csv(os.path.join(FOLLOWUP_DIR, "death_record_table.csv"), parse_dates=["Date of death"]).drop(columns="dnx_death_id").rename(columns={"Participant ID": "eid"})
    return exam, ad_years, d_years, death


def task_df(df, task):
    """Binary outcome for a task. AD vs CN leaves out participants with another type of dementia."""
    df = df.copy()
    if task == "AD":
        df = df[df["Status"] != "dementia"]
        df["Status"] = df["Status"].map({"healthy": 0, "AD": 1})
    else:
        df["Status"] = df["Status"].map({"healthy": 0, "dementia": 1, "AD": 1})
    return df


def cv_splits(n, y, dataset):
    """Stratified five-fold split of dataset `dataset` (1..10); yields (fold number, train positions, test positions)."""
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=BASE_SEED + dataset - 1)
    for fold, (tr, te) in enumerate(skf.split(np.zeros(n), y), start=1):
        yield fold, tr, te


# ---------------------------------------------------------------- model
def scale_features(Xtr, Xte, feats):
    """Min-max scaling of the numerical features with the minimum and maximum of the training fold."""
    Xtr = Xtr[feats].copy(); Xte = Xte[feats].copy()
    num = [c for c in feats if c not in CAT]
    if num:
        mn, mx = Xtr[num].min(), Xtr[num].max()
        Xtr[num] = (Xtr[num] - mn) / (mx - mn + 1e-9); Xte[num] = (Xte[num] - mn) / (mx - mn + 1e-9)
    return Xtr, Xte


def make_model(seed):
    return XGBClassifier(random_state=seed, n_estimators=100, max_depth=3, learning_rate=0.1, objective="binary:logistic",
                         eval_metric="logloss", enable_categorical=True, n_jobs=1)


def model_seed(dataset, fold):
    return BASE_SEED + dataset - 1 + fold


def patch_shap_base_score():
    """Newer XGBoost versions store base_score in brackets ("[0.29]"); shap reads it with float()."""
    import shap
    decode = shap.explainers._tree.decode_ubjson_buffer
    if getattr(decode, "_strips_brackets", False):
        return

    def patched(fd):
        result = decode(fd)
        try:
            bs = result["learner"]["learner_model_param"]["base_score"]
            if isinstance(bs, str) and bs.startswith("[") and bs.endswith("]"):
                result["learner"]["learner_model_param"]["base_score"] = bs.strip("[]")
        except (KeyError, TypeError):
            pass
        return result

    patched._strips_brackets = True
    shap.explainers._tree.decode_ubjson_buffer = patched


# ---------------------------------------------------------------- statistics
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    T2 = np.empty(N); T2[J] = T
    return T2


def delong(y, preds):
    """Fast DeLong algorithm (Sun and Xu 2014). preds: (k, n). Returns the k AUCs and their covariance matrix."""
    y = np.asarray(y); order = np.argsort(-y); m = int(y.sum())
    P = np.asarray(preds)[:, order]; n = P.shape[1] - m; k = P.shape[0]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(P[r, :m]); ty[r] = _midrank(P[r, m:]); tz[r] = _midrank(P[r])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_test(y, p1, p2):
    """DeLong's test for two correlated AUCs. Returns AUC 1, AUC 2, z and the two-sided p-value."""
    a, c = delong(y, np.vstack([p1, p2]))
    var = c[0, 0] + c[1, 1] - 2 * c[0, 1]
    z = (a[1] - a[0]) / np.sqrt(var) if var > 0 else 0.0
    return a[0], a[1], z, 2 * stats.norm.sf(abs(z))


def auc_ci(y, p):
    """AUC with its 95% confidence interval (DeLong)."""
    a, c = delong(y, np.atleast_2d(p)); se = np.sqrt(c[0, 0])
    return a[0], a[0] - 1.96 * se, a[0] + 1.96 * se


def tpr_at(y, p, fpr_t=0.15):
    """Sensitivity at a fixed false positive rate."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_t, fpr, tpr))


def one_hot(df):
    """One-hot encoding of the multi-category variables with labelled categories (first category = reference)."""
    df = df.copy()
    for col, mp in LABEL_MAPS.items():
        df[col] = pd.Categorical(df[col].map(mp), categories=list(mp.values()), ordered=False)
    return pd.get_dummies(df, columns=MULTI, drop_first=True, dtype=float)
