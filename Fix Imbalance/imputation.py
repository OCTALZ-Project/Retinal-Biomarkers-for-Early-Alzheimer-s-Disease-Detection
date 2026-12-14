"""Imputation of the missing values that remain after missingness-aware matching.

Both methods take the participants to be imputed (`target`) and a separate reference pool (`donors`). In the
analyses the reference pool is the training fold of a cross-validation split, and the same pool is used for the
training and the test participants of that split (`impute_split`).

    knn_impute  K-nearest neighbors: cosine distance over the available numerical variables after standardization
                with the means and SDs of the reference pool; numerical values = mean of the five nearest
                neighbors, categorical values = majority vote.
    rcs_impute  Random case sampling: every missing value is drawn at random from observed values of the same
                variable in a reference pool balanced across the diagnostic groups.
"""
import random

import numpy as np
import pandas as pd

from common import BASE_SEED, CAT

_NOT_FEATURES = ("Status", "eid")


def _numeric(df):
    return [c for c in df.columns if c not in CAT and c not in _NOT_FEATURES]


def knn_impute(target, donors, seed, k=5, pool_size=100):
    num = _numeric(target); feats = [c for c in target.columns if c not in _NOT_FEATURES]
    out = target.copy(); pools = {}
    mu = donors[num].mean(); sd = donors[num].std().replace(0, 1)
    isna = target[feats].isna()
    for idx in target.index[isna.any(axis=1)]:
        row = target.loc[idx]; miss = tuple(isna.columns[isna.loc[idx]])
        if miss not in pools:
            # candidates: complete on the variables to be imputed and on all numerical variables;
            # up to `pool_size` of them are sampled per diagnostic group
            need = list(dict.fromkeys(list(miss) + num))
            cand = donors[donors[need].notna().all(axis=1)]
            parts = []
            for s in cand["Status"].unique():
                g = cand[cand["Status"] == s]
                parts.append(g.sample(pool_size if len(g) >= pool_size else len(g), random_state=seed))
            pools[miss] = pd.concat(parts) if parts else cand
        pool = pools[miss]
        r = row[num].astype(float); valid = ~r.isna()
        C = pool[num].loc[:, valid].astype(float); rv = r[valid]
        C = (C - mu[valid]) / sd[valid]; rv = (rv - mu[valid]) / sd[valid]
        dist = 1 - np.dot(C, rv) / (np.linalg.norm(rv) * np.linalg.norm(C, axis=1) + 1e-9)
        nearest = pool.loc[pd.Series(dist, index=pool.index).sort_values(ascending=True).index[:k]]
        for col in miss:
            out.at[idx, col] = nearest[col].mean() if col in num else nearest[col].mode().iloc[0]
    return out


def rcs_impute(target, donors, seed, pool_size=100):
    out = target.copy(); rnd = random.Random(seed)
    for col in [c for c in target.columns if c not in _NOT_FEATURES]:
        m = out[col].isna()
        if not m.any():
            continue
        pool = []
        for s in donors["Status"].unique():
            v = donors.loc[donors["Status"] == s, col].dropna()
            if len(v) > pool_size:
                v = v.sample(n=pool_size, random_state=seed)
            pool.extend(v.tolist())
        out.loc[m, col] = rnd.choices(pool, k=int(m.sum()))
    return out


IMPUTERS = {"knn": knn_impute, "rcs": rcs_impute}


def impute_split(raw, train_ids, test_ids, extra, method, dataset):
    """Impute the training and the test participants of one cross-validation split.

    raw        matched dataset before imputation, with the three-level `Status` (healthy / dementia / AD)
    extra      rows that belong to the dataset but not to the task (participants with another type of dementia in
               the AD task); they are part of the reference pool only
    The reference pool holds the training fold and `extra`, never the test fold. The diagnostic group of a test
    participant is therefore not used when the values of that participant are imputed.
    """
    fn = IMPUTERS[method]; seed = BASE_SEED + dataset
    donors = pd.concat([raw.loc[train_ids], extra])
    return fn(raw.loc[train_ids], donors, seed), fn(raw.loc[test_ids], donors, seed)
