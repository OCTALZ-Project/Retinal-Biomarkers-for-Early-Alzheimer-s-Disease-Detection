"""Mean ROC curves across the ten datasets (KNN and RCS imputation, both designs, both tasks).

For every dataset the pooled test-fold predictions give one ROC curve. The figure shows the mean and SD of the ten
curves on a common false-positive-rate grid (vertical averaging). The legend gives the mean and SD of the ten
per-dataset AUCs and of the TPRs at a fixed FPR of 0.15.

Input: predictions_<imp>_<design>_<task>.csv (run_classification.py).
Output (OCT_RESULTS_DIR): roc_<imp>_<design>_<task>.pdf
Run from this folder:  python fig_roc.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import common as C

plt.rcParams.update({**C.PLOT_STYLE, "axes.titlesize": 18, "legend.fontsize": 12, "axes.labelsize": 19, "axes.labelweight": "normal",
                     "xtick.labelsize": 18, "ytick.labelsize": 18})
GRID = np.linspace(0, 1, 100)


def plot(pred, out):
    fig = plt.figure(figsize=(8, 6)); st = {}
    for k, lab in [("ext", "Extended"), ("core", "Core")]:
        curves, aucs, tprs = [], [], []
        for _, d in pred.groupby("ds"):
            fpr, tpr, _ = roc_curve(d.y, d[f"p_{k}"]); ti = np.interp(GRID, fpr, tpr); ti[0] = 0.0
            curves.append(ti); aucs.append(roc_auc_score(d.y, d[f"p_{k}"])); tprs.append(C.tpr_at(d.y, d[f"p_{k}"]))
        c = np.vstack(curves); m, s = c.mean(0), c.std(0); st[k] = (np.mean(aucs), np.std(aucs), np.mean(tprs), np.std(tprs))
        plt.plot(GRID, m, label=r"{} Feats (mAUC={:.3f} $\pm$ {:.3f})".format(lab, st[k][0], st[k][1]), linewidth=3, alpha=0.7)
        plt.fill_between(GRID, m - s, m + s, alpha=0.2)
    plt.xlabel("False Positive Rate"); plt.ylabel("Mean True Positive Rate"); plt.plot([0, 1], [0, 1], "k--", label="Random Guess", linewidth=2)
    plt.axvline(x=0.15, color="gray", linestyle="--", linewidth=2, alpha=0.8, label="FPR=0.15")
    plt.scatter(0.15, st["ext"][2], color="blue", s=300, marker="*", zorder=10, label=r"Extended mTPR={:.3f} $\pm$ {:.3f}".format(st["ext"][2], st["ext"][3]))
    plt.scatter(0.15, st["core"][2], color="tomato", s=300, marker="*", zorder=10, label=r"Core mTPR={:.3f} $\pm$ {:.3f}".format(st["core"][2], st["core"][3]))
    plt.legend(loc="lower right"); plt.grid(True); plt.savefig(out); plt.close(fig)


if __name__ == "__main__":
    for imp in ["knn", "rcs"]:
        for design in C.DESIGNS:
            for task in C.TASKS:
                name = f"{imp}_{design}_{task}"
                plot(pd.read_csv(C.out_path(f"predictions_{name}.csv")), C.out_path(f"roc_{name}.pdf"))
    print("done")
