"""Build the 50 imputed age-matched datasets (KNN imputation) used by the survival analyses.

For each of the ten age-matched datasets and each of the five cross-validation splits, the training-fold and the
test-fold participants are taken as they were imputed for that split (reference pool = training fold) and combined
into one complete dataset. This gives 10 x 5 = 50 imputed datasets per task, the data the classifiers saw.
Follow-up time and event are added (survival.add_follow_up) and the multi-category variables are one-hot encoded.

Output (OCT_RESULTS_DIR, participant-level data, local use only): fold_datasets_AD.csv, fold_datasets_Dementia.csv
with the columns `dataset` and `fold`.

Run from this folder:  python build_fold_datasets.py
"""
import warnings
from multiprocessing import Pool

import pandas as pd

import common as C
from imputation import impute_split

warnings.filterwarnings("ignore")


def imputed_folds(args):
    """The five imputed versions of one matched dataset for one task (original three-level `Status` kept)."""
    design, S, task = args
    raw = C.load_matched(design, S)
    t = C.task_df(raw, task); y = t["Status"].values; ids = t.index
    extra = raw.loc[raw.index.difference(ids)]
    out = []
    for _, tr, te in C.cv_splits(len(t), y, S):
        tr_i, te_i = impute_split(raw, ids[tr], ids[te], extra, "knn", S)
        full = pd.concat([tr_i, te_i]).loc[ids]; full["Status"] = raw.loc[ids, "Status"]
        assert not full.isna().any().any()
        out.append(full)
    return args, out


if __name__ == "__main__":
    from survival import DROP_COLS, add_follow_up
    exam, ad_years, d_years, death = C.load_followup()
    years = {"AD": ad_years, "Dementia": d_years}
    jobs = [("age_matched", S, task) for S in range(1, C.N_DATASETS + 1) for task in C.TASKS]
    with Pool(C.NPROC) as pool:
        res = dict(pool.imap_unordered(imputed_folds, jobs))
    for task in C.TASKS:
        parts = []
        for S in range(1, C.N_DATASETS + 1):
            for k, d in enumerate(res[("age_matched", S, task)], 1):
                x = C.one_hot(add_follow_up(d, task, death, years[task], exam))
                x = x.drop(columns=[c for c in DROP_COLS if c in x.columns])
                x.insert(0, "dataset", S); x.insert(1, "fold", k); parts.append(x)
        pd.concat(parts).to_csv(C.out_path(f"fold_datasets_{task}.csv"), index=False)
        print(task, "datasets", len(parts), "participants", len(parts[0]), "events", int(parts[0].Status.sum()), flush=True)
