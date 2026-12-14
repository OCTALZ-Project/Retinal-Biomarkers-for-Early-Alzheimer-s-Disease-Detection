"""XGBoost classification with fold-wise imputation: performance, DeLong tests, feature importance and SHAP.

For each imputation method (KNN, RCS), design (unmatched, age-matched), dataset (1..10) and task (AD vs CN,
dementia vs CN): stratified five-fold cross-validation; within each split the missing values of the training and
test folds are imputed from the training fold (imputation.impute_split) and XGBoost classifiers are trained on

    core           core feature set
    ext            extended feature set (includes the core set)
    age            age only
    nonret         demographic and clinical variables of the core set (no mRNFL / mGCIPL thickness)
    *_noage        nonret, core and ext without age

The test-fold predictions are pooled within each dataset. Outputs (OCT_RESULTS_DIR):

    performance_per_dataset.csv    AUC with DeLong 95% CI and TPR at FPR 0.15 of every model, DeLong tests between models
    performance_per_fold.csv       test-fold AUC of the core and extended models in every split
    importance_per_fold.csv        XGBoost gain importance of the extended model in every split
    feature_importance_shap.csv    gain (mean over folds, then datasets) and mean |SHAP| with ranks
    predictions_<imp>_<design>_<task>.csv   pooled test-fold predictions (participant level, local use only)
    shap_<imp>_<design>_<task>.npz          SHAP values and feature values per unique participant (local use only)

SHAP values (TreeExplainer) are computed for the test fold of the extended model. They are averaged per participant
across the datasets in which the participant was included before the mean absolute value is taken.

Run from this folder:  python run_classification.py
"""
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

import common as C
from imputation import impute_split

warnings.filterwarnings("ignore")

C.patch_shap_base_score()

IMPUTATIONS = ["knn", "rcs"]
DELONG_PAIRS = [("core", "ext"), ("nonret", "core"), ("nonret", "ext"), ("age", "nonret"), ("age", "core"), ("age", "ext"),
                ("nonret", "nonret_noage"), ("core", "core_noage"), ("ext", "ext_noage"), ("core_noage", "ext_noage")]


def feature_sets(ext):
    fs = {"age": ["Age"], "nonret": C.NONRET, "core": C.CORE, "ext": ext}
    fs.update({k + "_noage": [c for c in fs[k] if c != "Age"] for k in ["nonret", "core", "ext"]})
    return fs


def fit_predict(tr_i, ytr, te_i, feats, seed, explain=False):
    """Train on the imputed training fold and predict the imputed test fold. With explain=True also returns the
    gain importances, the SHAP values of the test fold and the (scaled) feature values behind them."""
    Xtr, Xte = C.scale_features(tr_i, te_i, feats)
    m = C.make_model(seed); m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
    if not explain:
        return p
    sv = shap.TreeExplainer(m)(Xte)
    return p, m.feature_importances_, sv.values, np.asarray(sv.data, dtype=float)


def job(args):
    imp, design, S = args
    raw = C.load_matched(design, S); EXT = C.features_of(raw); FS = feature_sets(EXT)
    perf, folds, gains, expl, preds = [], [], [], {}, {}
    for task in C.TASKS:
        t = C.task_df(raw, task); y = t["Status"].values; ids = t.index
        extra = raw.loc[raw.index.difference(ids)]
        P = {n: np.zeros(len(t)) for n in FS}; fold_of = np.zeros(len(t), dtype=int)
        imps, svs, dats, eids = [], [], [], []
        for f, tr, te in C.cv_splits(len(t), y, S):
            tr_i, te_i = impute_split(raw, ids[tr], ids[te], extra, imp, S)
            assert not tr_i[EXT].isna().any().any() and not te_i[EXT].isna().any().any()
            seed = C.model_seed(S, f); fold_of[te] = f
            for n, feats in FS.items():
                if n == "ext":
                    P[n][te], fi, sv, dat = fit_predict(tr_i, y[tr], te_i, feats, seed, explain=True)
                    imps.append(fi); svs.append(sv); dats.append(dat); eids += list(ids[te])
                    gains += [dict(imp=imp, design=design, task=task, ds=S, fold=f, feature=c, gain=g) for c, g in zip(EXT, fi)]
                else:
                    P[n][te] = fit_predict(tr_i, y[tr], te_i, feats, seed)
            folds.append(dict(imp=imp, design=design, task=task, ds=S, fold=f, n_test=len(te), cases_test=int(y[te].sum()),
                              auc_core=roc_auc_score(y[te], P["core"][te]), auc_ext=roc_auc_score(y[te], P["ext"][te])))
        r = dict(imp=imp, design=design, task=task, ds=S, n=len(t), n_case=int(y.sum()))
        for n, p in P.items():
            r[f"auc_{n}"], r[f"lo_{n}"], r[f"hi_{n}"] = C.auc_ci(y, p); r[f"tpr15_{n}"] = C.tpr_at(y, p)
        for a, b in DELONG_PAIRS:
            _, _, r[f"z_{a}__{b}"], r[f"p_{a}__{b}"] = C.delong_test(y, P[a], P[b])
        perf.append(r)
        expl[task] = dict(gain=np.mean(imps, axis=0), shap=np.vstack(svs).astype(np.float32), data=np.vstack(dats).astype(np.float32),
                          eids=np.array(eids), feats=EXT)
        preds[task] = pd.DataFrame({"eid": ids, "ds": S, "fold": fold_of, "y": y, **{f"p_{n}": p for n, p in P.items()}})
    return args, perf, folds, gains, expl, preds


def aggregate(store):
    """Gain: mean over folds, then over datasets. SHAP: mean per unique participant, then mean absolute value."""
    rows = []
    for (imp, design, task), d in sorted(store.items()):
        feats = d[1]["feats"]; ds = sorted(d)
        gain = np.mean([d[i]["gain"] for i in ds], axis=0)
        sv = np.vstack([d[i]["shap"] for i in ds]); dat = np.vstack([d[i]["data"] for i in ds]); eid = np.concatenate([d[i]["eids"] for i in ds])
        g = pd.DataFrame(sv, columns=feats).groupby(eid).mean(); gd = pd.DataFrame(dat, columns=feats).groupby(eid).mean()
        np.savez_compressed(C.out_path(f"shap_{imp}_{design}_{task}.npz"), shap=g.values, data=gd.values, features=np.array(feats))
        mabs = g.abs().mean(axis=0).values
        rho = [gd[c].corr(g[c], method="spearman") for c in feats]   # > 0: higher values push the prediction toward the case class
        rows += [dict(imp=imp, design=design, task=task, feature=c, gain=gain[j], shap=mabs[j], shap_direction_rho=rho[j]) for j, c in enumerate(feats)]
    E = pd.DataFrame(rows); k = ["imp", "design", "task"]
    E["gain_rank"] = E.groupby(k)["gain"].rank(ascending=False, method="first").astype(int)
    E["shap_rank"] = E.groupby(k)["shap"].rank(ascending=False, method="first").astype(int)
    return E


if __name__ == "__main__":
    jobs = [(imp, design, S) for imp in IMPUTATIONS for design in C.DESIGNS for S in range(1, C.N_DATASETS + 1)]
    perf, folds, gains, store, preds = [], [], [], {}, {}
    with Pool(C.NPROC) as pool:
        for n, (a, pf, fo, ga, ex, pr) in enumerate(pool.imap_unordered(job, jobs), 1):
            perf += pf; folds += fo; gains += ga
            for task in C.TASKS:
                store.setdefault((a[0], a[1], task), {})[a[2]] = ex[task]
                preds.setdefault((a[0], a[1], task), []).append(pr[task])
            print(n, len(jobs), a, flush=True)
    k = ["imp", "design", "task", "ds"]
    pd.DataFrame(perf).sort_values(k).to_csv(C.out_path("performance_per_dataset.csv"), index=False)
    pd.DataFrame(folds).sort_values(k + ["fold"]).to_csv(C.out_path("performance_per_fold.csv"), index=False)
    pd.DataFrame(gains).sort_values(k + ["fold"]).to_csv(C.out_path("importance_per_fold.csv"), index=False)
    for (imp, design, task), p in preds.items():
        pd.concat(p).sort_values(["ds", "fold"]).to_csv(C.out_path(f"predictions_{imp}_{design}_{task}.csv"), index=False)
    aggregate(store).to_csv(C.out_path("feature_importance_shap.csv"), index=False)
    print("done")
