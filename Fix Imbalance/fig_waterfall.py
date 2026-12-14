"""SHAP waterfall plots for four participants of one test fold (AD vs CN, age-matched, KNN imputation).

Dataset 1, fifth cross-validation split, extended-feature model. The four participants (one correctly classified AD,
one correctly classified CN, one AD misclassified as CN, one CN misclassified as AD) are given by their position in
the test fold. Predictions are classified at the threshold that corresponds to an FPR of 0.15 in that test fold.
Feature values on the axis are masked to protect participant privacy (first significant digit only).

Output (OCT_RESULTS_DIR): waterfall_<a|b|c|d>.pdf
Run from this folder:  python fig_waterfall.py [positions, comma separated]
"""
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import roc_curve

import common as C
from imputation import impute_split

warnings.filterwarnings("ignore")
plt.rcParams.update(C.PLOT_STYLE)
C.patch_shap_base_score()
DATASET, SPLIT = 1, 5
POSITIONS = [169, 92, 479, 371]
PANELS = [("a", "AD correctly classified as AD", 1, 1), ("b", "CN correctly classified as CN", 0, 0),
          ("c", "AD misclassified as CN", 1, 0), ("d", "CN misclassified as AD", 0, 1)]


def mask_feature_value(label_text):
    """'12.345 = feature' -> '12.3** = feature'; '57 = feature' -> '5* = feature'."""
    parts = label_text.split(" = ", 1)
    if len(parts) != 2:
        return label_text
    value_str, feature_name = parts[0].strip(), parts[1].strip()
    try:
        float(value_str)
    except ValueError:
        return label_text
    if "." in value_str:
        integer_part, decimal_part = value_str.split(".")
        masked = f"{integer_part}.{decimal_part[0]}" + "*" * (len(decimal_part) - 1) if decimal_part else f"{integer_part}."
    else:
        masked = "*" if len(value_str) == 1 else value_str[0] + "*" * (len(value_str) - 1)
    return f"{masked} = {feature_name}"


if __name__ == "__main__":
    pos = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else POSITIONS
    raw = C.load_matched("age_matched", DATASET); EXT = C.features_of(raw)
    t = C.task_df(raw, "AD"); y = t["Status"].values; ids = t.index; extra = raw.loc[raw.index.difference(ids)]
    _, tr, te = list(C.cv_splits(len(t), y, DATASET))[SPLIT - 1]
    tr_i, te_i = impute_split(raw, ids[tr], ids[te], extra, "knn", DATASET)
    Xtr, Xte = C.scale_features(tr_i, te_i, EXT)
    m = C.make_model(C.model_seed(DATASET, SPLIT)); m.fit(Xtr, y[tr]); p = m.predict_proba(Xte)[:, 1]; ex = shap.TreeExplainer(m)(Xte)
    yt = y[te]; fpr, _, thr = roc_curve(yt, p); thr15 = np.interp(np.linspace(0, 1, 101), fpr, thr)[15]; pred = (p >= thr15).astype(int)
    print("test participants", len(te), "AD", int(yt.sum()), "| threshold at FPR 0.15:", round(float(thr15), 4))
    for (tag, label, true, predicted), ps in zip(PANELS, pos):
        e = ex[ps]; o = np.argsort(-np.abs(e.values))
        print(tag, label, "| category holds:", bool(yt[ps] == true and pred[ps] == predicted), "| largest contributions:",
              [(EXT[j], round(float(e.values[j]), 2)) for j in o[:6]])
        shap.plots.waterfall(e, max_display=16, show=False); plt.gcf().set_size_inches(15, 10); ax = plt.gca()
        ax.set_yticklabels([mask_feature_value(x.get_text()) for x in ax.get_yticklabels()]); plt.tight_layout()
        plt.savefig(C.out_path(f"waterfall_{tag}.pdf")); plt.close()
