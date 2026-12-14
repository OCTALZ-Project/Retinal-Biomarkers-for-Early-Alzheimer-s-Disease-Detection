"""Survival helpers: follow-up definition, multivariable Cox model pooled with Rubin's rules, forest plot,
mean Nelson-Aalen curves and risk table."""
import common as C  # noqa: F401  (also makes datetime.UTC available for lifelines on Python 3.10)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, NelsonAalenFitter
from scipy import stats as scipy_stats
from sklearn.preprocessing import StandardScaler

DURATION = {"AD": "ad_after", "Dementia": "d_after"}
DROP_COLS = ["eid", "Date of death", "examination year"]
RISK_TABLE_YEARS = np.array([0, 3, 5, 7, 9, 11, 13])


def add_follow_up(df, task, death, years, exam):
    """Binary event and follow-up time in whole years for one dataset.

    Follow-up starts at the baseline OCT examination. For participants with the diagnosis it ends at the first
    recorded diagnosis; for the others it ends at the recorded date of death or at the end of data collection,
    whichever comes first. Follow-up outside 0 to 13 years is dropped. The AD analysis leaves out participants with
    another type of dementia.
    """
    dur = DURATION[task]
    d = df.copy()
    if task == "AD":
        d = d[d["Status"] != "dementia"]
        d["Status"] = d["Status"].map({"healthy": 0, "AD": 1})
    else:
        d["Status"] = d["Status"].map({"healthy": 0, "dementia": 1, "AD": 1})
    d = d.merge(death, on="eid", how="left")
    d["Date of death"] = d["Date of death"].fillna(C.END_OF_FOLLOW_UP)
    d = d.merge(years, on="eid", how="left").merge(exam, on="eid", how="left")
    censored = d[dur].isna()
    d.loc[censored, dur] = (d.loc[censored, "Date of death"] - d.loc[censored, "examination year"]).dt.days // 365
    return d[(d[dur] >= 0) & (d[dur] <= C.MAX_FOLLOW_UP_YEARS)]


def load_fold_datasets(task):
    """The 50 imputed age-matched datasets written by build_fold_datasets.py, as a list of data frames."""
    a = pd.read_csv(C.out_path(f"fold_datasets_{task}.csv"))
    ldf = [d.drop(columns=["dataset", "fold"]).reset_index(drop=True) for _, d in a.groupby(["dataset", "fold"], sort=True)]
    assert len(ldf) == C.N_DATASETS * C.N_FOLDS
    return ldf


def categorical_terms(df):
    return C.BINARY + [c for c in df.columns if any(c.startswith(x + "_") for x in C.MULTI)]


def standardize(df, cat, duration_col, event_col="Status"):
    """Numerical features to mean 0 and SD 1, so that hazard ratios are per SD."""
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    num = df.columns.difference(list(cat) + [event_col, duration_col])
    df[num] = StandardScaler().fit_transform(df[num])
    return df


def combine_rubin(summaries):
    """Pool Cox summaries (lifelines `summary` frames with a `feature` column) with Rubin's rules."""
    combined = pd.concat(summaries); m = len(summaries); g = combined.groupby("feature")
    coef = g["coef"].mean()
    within = g["se(coef)"].apply(lambda x: (x ** 2).mean())
    between = g["coef"].var(ddof=1)
    se = np.sqrt(within + (1 + 1 / m) * between)
    z = coef / se; lo = coef - 1.96 * se; hi = coef + 1.96 * se
    out = pd.DataFrame({"coef": coef, "exp(coef)": np.exp(coef), "se(coef)": se, "coef lower 95%": lo, "coef upper 95%": hi,
                        "exp(coef) lower 95%": np.exp(lo), "exp(coef) upper 95%": np.exp(hi), "z": z,
                        "p": 2 * (1 - scipy_stats.norm.cdf(np.abs(z)))})
    out.index.name = "feature"
    return out


def fit_cox_rubin(ldf, duration_col, event_col="Status", penalizer=0.01):
    """Multivariable Cox model fitted to each imputed dataset and pooled with Rubin's rules.

    Numerical features are standardized; binary and one-hot encoded variables are used as they are. A small ridge
    penalty is applied because the number of features is large relative to the number of events."""
    cat = categorical_terms(ldf[0]); summaries = []
    for df in ldf:
        cph = CoxPHFitter(penalizer=penalizer).fit(standardize(df, cat, duration_col, event_col), duration_col, event_col=event_col)
        s = cph.summary.copy(); s["feature"] = s.index; summaries.append(s)
    return combine_rubin(summaries).round(4)


def plot_cox_forest(agg, save_path, figsize=(20, 25)):
    """Forest plot of the pooled log hazard ratios with 95% CIs; red diamonds mark p < 0.05."""
    d = agg.sort_values("coef"); y = np.arange(len(d)); sig = (d["p"] < 0.05).values
    with plt.style.context("seaborn-v0_8-whitegrid"):
        fig, ax = plt.subplots(figsize=figsize)
        ax.errorbar(x=d["coef"], y=y, xerr=[d["coef"] - d["coef lower 95%"], d["coef upper 95%"] - d["coef"]], fmt="none",
                    ecolor="darkgray", elinewidth=2.5, capsize=3)
        ax.scatter(d["coef"][~sig], y[~sig], marker="o", s=45, color="dimgray", zorder=3)
        ax.scatter(d["coef"][sig], y[sig], marker="D", s=80, color="tab:red", label="p < 0.05", zorder=4)
        ax.axvline(x=0, color="black", lw=1); ax.set_yticks(y); ax.set_yticklabels(d.index, fontsize=18, fontweight="bold")
        ax.set_xlabel("log(HR) with 95% CI", fontsize=19); ax.grid(True, axis="x", linestyle="--", linewidth=0.5)
        ax.legend(frameon=False, loc="upper right", fontsize=13); plt.tight_layout()
        fig.savefig(save_path, dpi=300); plt.close(fig)


def nelson_aalen_summary(ldf, features, duration_col, event_col="Status"):
    """Final cumulative hazard of the thin (below the median) and thick groups, averaged over the datasets."""
    rows = []
    for f in features:
        thin, thick = [], []
        for df in ldf:
            T, E = df[duration_col], df[event_col]; low = df[f] < df[f].median()
            thin.append(NelsonAalenFitter().fit(T[low], event_observed=E[low]).cumulative_hazard_.iloc[-1, 0])
            thick.append(NelsonAalenFitter().fit(T[~low], event_observed=E[~low]).cumulative_hazard_.iloc[-1, 0])
        thin, thick = np.array(thin), np.array(thick)
        rows.append(dict(feature=f, thin=thin.mean(), thick=thick.mean(), n_sets=len(thin), n_thin_higher=int((thin > thick).sum())))
    return pd.DataFrame(rows)


def plot_mean_cumulative_hazard(ldf, features, duration_col, save_path, event_col="Status"):
    """Mean Nelson-Aalen cumulative hazard curves of the thin and thick groups of each feature."""
    colors = ["green", "blue", "brown", "purple", "red", "magenta", "brown", "orange", "yellow", "pink"]
    markers = ["d", "|", "p", "s", "o", "^", "v", "<", ">", "x"]
    with plt.style.context("seaborn-v0_8-whitegrid"), plt.rc_context({**C.PLOT_STYLE, "xtick.labelsize": 18, "ytick.labelsize": 18}):
        fig, ax = plt.subplots(figsize=(16, 10)); labels = []
        for i, f in enumerate(features):
            low_curves, high_curves = [], []
            for df in ldf:
                T, E = df[duration_col], df[event_col]; low = df[f] < df[f].median()
                low_curves.append(NelsonAalenFitter().fit(T[low], event_observed=E[low]).cumulative_hazard_.iloc[:, 0])
                high_curves.append(NelsonAalenFitter().fit(T[~low], event_observed=E[~low]).cumulative_hazard_.iloc[:, 0])
            # align the curves on a common timeline (forward fill), then average
            mean_low = pd.concat(low_curves, axis=1).sort_index().ffill().fillna(0).mean(axis=1)
            mean_high = pd.concat(high_curves, axis=1).sort_index().ffill().fillna(0).mean(axis=1)
            color = colors[i % len(colors)]; marker = markers[i % len(markers)]
            ax.plot(mean_low.index, mean_low.values, linestyle="--", marker=marker, markersize=5, color=color, label=f"{f} - thin")
            ax.plot(mean_high.index, mean_high.values, linestyle="-", marker=marker, markersize=5, color=color, label=f"{f} - thick")
            x = max(mean_low.index[-1], mean_high.index[-1]) + 0.1
            labels.append(dict(x=x, y=mean_low.iloc[-1], text=f"{f} - thin", color=color, fontsize=13))
            labels.append(dict(x=x, y=mean_high.iloc[-1], text=f"{f} - thick", color=color, fontsize=12))
        labels.sort(key=lambda item: item["y"])
        sep = (ax.get_yticks().max() - ax.get_yticks().min()) / 80   # keep neighbouring curve labels apart
        for prev, cur in zip(labels, labels[1:]):
            if cur["y"] - prev["y"] < sep:
                cur["y"] += sep / 2; prev["y"] -= sep / 2
        for l in labels:
            ax.text(l["x"], l["y"], l["text"], fontsize=l["fontsize"], color=l["color"], va="center", ha="left")
        ax.set_xlim(0, 21); ax.set_xticks(RISK_TABLE_YEARS); ax.set_xlabel("Years", fontsize=19); ax.set_ylabel("Mean Cumulative Hazard", fontsize=19)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4); ax.tick_params(axis="x", length=0); fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight"); plt.close(fig)


def plot_risk_table(ldf, features, duration_col, save_path, event_col="Status"):
    """Mean number of participants at risk (T >= t) and mean cumulative number of events (T <= t) per group."""
    xt = RISK_TABLE_YEARS; rows = []
    for f in features:
        st = {"thin": {"at": [], "ev": []}, "thick": {"at": [], "ev": []}}
        for df in ldf:
            T, E = df[duration_col], df[event_col]; low = df[f] < df[f].median()
            for name, m in [("thin", low), ("thick", ~low)]:
                st[name]["at"].append([(T[m] >= t).sum() for t in xt]); st[name]["ev"].append([((T[m] <= t) & (E[m] == 1)).sum() for t in xt])
        for name in ["thin", "thick"]:
            rows.append((f"{f} - {name}", np.round(np.mean(st[name]["at"], axis=0)).astype(int), np.round(np.mean(st[name]["ev"], axis=0)).astype(int)))
    with plt.rc_context(C.PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(16, 8)); fig.subplots_adjust(left=0, right=1, bottom=0, top=1); ax.axis("off")
        ax.set_xlim(-4.2, 14.2); ax.set_ylim(-(3.7 * len(rows)) - 0.2, 2.5)
        for t in xt:
            ax.text(t, 1.5, f"After {t} Years", ha="center", va="center", fontsize=13, fontweight="bold")
        for i, (lab, at, ev) in enumerate(rows):
            y = -3.7 * i
            ax.text(-0.25, y, lab, ha="right", va="center", fontsize=13)
            ax.text(-0.75, y - 1, "At risk", ha="right", va="center", fontsize=13); ax.text(-0.75, y - 2, "Events", ha="right", va="center", fontsize=13)
            for t, a_, e_ in zip(xt, at, ev):
                ax.text(t, y - 1, str(a_), ha="center", va="center", fontsize=13); ax.text(t, y - 2, str(e_), ha="center", va="center", fontsize=13)
        fig.savefig(save_path); plt.close(fig)
    return rows
