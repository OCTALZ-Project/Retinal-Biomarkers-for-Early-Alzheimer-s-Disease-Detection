"""XGBoost feature importance bar plots and SHAP beeswarm plots (top 15 features).

Feature importance: gain of the extended-feature model, averaged over the five folds and then over the ten datasets.
The number in parentheses is the difference in rank relative to the other design. SHAP: one point per unique
participant; the SHAP values and feature values of a participant are averaged across the datasets in which the
participant was included.

Inputs: feature_importance_shap.csv and shap_<imp>_<design>_<task>.npz (run_classification.py).
Outputs (OCT_RESULTS_DIR): importance_<imp>_<design>_<task>.pdf, shap_beeswarm_<imp>_<design>_<task>.pdf
Run from this folder:  python fig_importance_shap.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from matplotlib import font_manager

import common as C

plt.rcParams.update({**C.PLOT_STYLE, "axes.labelsize": 19, "axes.labelweight": "normal", "xtick.labelsize": 18, "ytick.labelsize": 18})


def rank_label(other, feature, i, up):
    r = int(np.where(other["Feature"].values == feature)[0][0]); d = (r - i) if up else (i - r)
    return f"+{d}" if d > 0 else f"{d}"


def bar(top, other, up, xlim, fs, out):
    col = "Mean Importance"; fig, ax = plt.subplots(figsize=(20, 10))
    sns.barplot(x=col, y="Feature", data=top, ax=ax, palette="viridis", hue="Feature", legend=False)
    for i, row in top.iterrows():
        ax.text(row[col] + 0.002, i, f"{row[col]:.3f} ({rank_label(other, row['Feature'], i, up)})", va="center", fontsize=fs, color="black", fontweight="bold")
    ax.set_xlabel("Mean Importance", fontsize=25, fontweight="normal"); ax.set_ylabel("Feature", fontsize=25, fontweight="normal")
    ax.set_yticks(ticks=np.arange(len(top))); ax.set_yticklabels(top["Feature"], fontsize=27, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); plt.xlim(0, xlim); plt.tight_layout()
    plt.savefig(out); plt.close(fig)


def beeswarm(sv, dat, feats, out):
    top = np.argsort(np.abs(sv).mean(axis=0))[::-1][:15]
    ex = shap.Explanation(values=sv[:, top], base_values=np.zeros(len(sv)), data=dat[:, top], feature_names=np.array(feats)[top])
    plt.figure(figsize=(25, 30)); shap.plots.beeswarm(ex, show=False, max_display=15); plt.gcf().set_size_inches(40, 20); ax = plt.gca()
    tick_font = font_manager.FontProperties(weight="normal", size=35)
    ax.set_xlabel("Mean SHAP Value", fontsize=40, fontweight="normal"); ax.set_ylabel("Feature", fontsize=40, fontweight="normal")
    ax.tick_params(axis="both", which="major", labelsize=35); ax.set_xticks(np.arange(-1, 1.1, 0.5)); ax.set_xlim(-1, 1)
    plt.setp(ax.get_xticklabels(), fontproperties=tick_font); plt.setp(ax.get_yticklabels(), fontproperties=tick_font)
    for c in plt.gcf().axes:
        if c is not ax:
            c.yaxis.label.set_size(40); c.tick_params(labelsize=35)
    plt.savefig(out, bbox_inches="tight", dpi=300, facecolor="white", transparent=False); plt.close()


if __name__ == "__main__":
    E = pd.read_csv(C.out_path("feature_importance_shap.csv"))
    for imp in ["knn", "rcs"]:
        for task in C.TASKS:
            t = {}
            for design in C.DESIGNS:
                e = E[(E.imp == imp) & (E.design == design) & (E.task == task)].sort_values("gain_rank")
                t[design] = pd.DataFrame({"Feature": e.feature.values, "Mean Importance": e.gain.values})
                z = np.load(C.out_path(f"shap_{imp}_{design}_{task}.npz"), allow_pickle=False)
                beeswarm(z["shap"], z["data"], list(z["features"]), C.out_path(f"shap_beeswarm_{imp}_{design}_{task}.pdf"))
            u, a = t["unmatched"], t["age_matched"]; xmax = max(u["Mean Importance"].iloc[0], a["Mean Importance"].iloc[0])
            bar(u.head(15), a, False, xmax + 0.03, 21, C.out_path(f"importance_{imp}_unmatched_{task}.pdf"))
            bar(a.head(15), u, True, xmax + 0.04, 22, C.out_path(f"importance_{imp}_age_matched_{task}.pdf"))
            print("plotted", imp, task, flush=True)
