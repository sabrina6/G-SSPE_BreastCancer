"""
Metric tables computed from a predictions.csv file (common format of the G-SSPE, BoVW, classifier, RNN and CNN runs):
metrics_per_fold, metrics_mean_sd (+ _table), metrics_pooled_oof, calibration, bootstrap_ci, ci95_accuracy_auc.
Threshold 0.5; positive class = malignant; patient score = mean probability of its images;
ECE with 10 equal-width bins; patient-level bootstrap stratified by class.
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, brier_score_loss)
from sklearn.linear_model import LogisticRegression

METRIC_ORDER = ["img_accuracy", "img_balanced_accuracy", "img_precision", "img_recall", "img_f1",
    "img_specificity", "img_npv", "img_f1_benign", "img_macro_precision", "img_macro_recall", "img_macro_f1",
    "img_weighted_precision", "img_weighted_recall", "img_weighted_f1", "img_auc", "img_brier",
    "patient_recognition_rate", "pat_accuracy", "pat_balanced_accuracy", "pat_precision", "pat_recall",
    "pat_f1", "pat_specificity", "pat_npv", "pat_f1_benign", "pat_macro_precision", "pat_macro_recall",
    "pat_macro_f1", "pat_weighted_precision", "pat_weighted_recall", "pat_weighted_f1", "pat_auc", "pat_brier"]
BOOT_METRICS = ["img_accuracy", "img_balanced_accuracy", "img_recall", "img_specificity", "img_f1", "img_auc",
                "patient_recognition_rate", "pat_accuracy", "pat_balanced_accuracy", "pat_specificity",
                "pat_auc", "img_brier", "img_ece"]
CI_METRICS = ["img_accuracy", "img_auc", "pat_accuracy", "pat_auc"]
ECE_BINS = 10

def ece(y, p, bins=ECE_BINS):
    """Expected Calibration Error, equal-width bins on the probability of malignancy."""
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())

def calib_slope_intercept(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    return m.coef_[0, 0], m.intercept_[0]

def block(y, p, prefix):
    yh = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    two = len(np.unique(y)) == 2
    r = {"accuracy": accuracy_score(y, yh), "balanced_accuracy": balanced_accuracy_score(y, yh),
         "precision": precision_score(y, yh, zero_division=0), "recall": recall_score(y, yh, zero_division=0),
         "f1": f1_score(y, yh, zero_division=0),
         "specificity": tn / (tn + fp) if tn + fp else np.nan, "npv": tn / (tn + fn) if tn + fn else np.nan,
         "f1_benign": f1_score(y, yh, pos_label=0, zero_division=0),
         "macro_precision": precision_score(y, yh, average="macro", zero_division=0),
         "macro_recall": recall_score(y, yh, average="macro", zero_division=0),
         "macro_f1": f1_score(y, yh, average="macro", zero_division=0),
         "weighted_precision": precision_score(y, yh, average="weighted", zero_division=0),
         "weighted_recall": recall_score(y, yh, average="weighted", zero_division=0),
         "weighted_f1": f1_score(y, yh, average="weighted", zero_division=0),
         "auc": roc_auc_score(y, p) if two else np.nan, "brier": brier_score_loss(y, p),
         "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    return {prefix + k: v for k, v in r.items()}

def all_metrics(df):
    y = df.label_bin.values.astype(int); p = df.prob.values.astype(float)
    m = block(y, p, "img_")
    m["patient_recognition_rate"] = df.assign(c=((p >= 0.5).astype(int) == y)).groupby("patient_id").c.mean().mean()
    pt = df.groupby("patient_id").agg(y=("label_bin", "first"), p=("prob", "mean"))
    m.update(block(pt.y.values.astype(int), pt.p.values, "pat_"))
    m["img_ece"] = ece(y, p)
    return m

def _fast_boot(df, B, seed):
    """Patient-level bootstrap, stratified by class; returns a DataFrame of BOOT_METRICS (one row per resample)."""
    rng = np.random.default_rng(seed)
    pid = df.patient_id.values; up, inv = np.unique(pid, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(up))]
    y = df.label_bin.values.astype(int); p = df.prob.values.astype(float)
    ylab = np.array([y[g[0]] for g in groups]); pm = np.array([p[g].mean() for g in groups])
    acc_p = np.array([((p[g] >= .5).astype(int) == y[g]).mean() for g in groups])
    P0, P1 = np.where(ylab == 0)[0], np.where(ylab == 1)[0]
    out = []
    for _ in range(B):
        s = np.concatenate([rng.choice(P0, len(P0)), rng.choice(P1, len(P1))])
        ii = np.concatenate([groups[k] for k in s]); yi, pi = y[ii], p[ii]; yh = pi >= .5
        ys, ps = ylab[s], pm[s]; yhs = ps >= .5
        out.append({"img_accuracy": (yh == yi).mean(), "img_balanced_accuracy": balanced_accuracy_score(yi, yh),
                    "img_recall": yh[yi == 1].mean(), "img_specificity": (~yh[yi == 0]).mean(),
                    "img_f1": f1_score(yi, yh), "img_auc": roc_auc_score(yi, pi),
                    "patient_recognition_rate": acc_p[s].mean(), "pat_accuracy": (yhs == ys).mean(),
                    "pat_balanced_accuracy": balanced_accuracy_score(ys, yhs),
                    "pat_specificity": (~yhs[ys == 0]).mean(), "pat_auc": roc_auc_score(ys, ps),
                    "img_brier": ((pi - yi) ** 2).mean(), "img_ece": ece(yi, pi)})
    return pd.DataFrame(out)

def compute_tables(pred, model_col, out_dir, models=None, n_boot=2000, seed=12345, alpha=0.05):
    """pred: DataFrame of predictions; model_col: column identifying the method. Writes the tables in out_dir."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    if "selected" in pred.columns:
        pred = pred[pred.selected.astype(str).str.lower() == "true"]
    models = models or list(dict.fromkeys(pred[model_col]))
    per_fold, pooled, calib, boot, longf = [], [], [], [], []
    for m in models:
        d = pred[pred[model_col] == m]
        for o, g in d.groupby("outer_fold"):
            per_fold.append({"outer_fold": o, "model": m, "n_test_images": len(g),
                             "n_test_patients": g.patient_id.nunique(), **all_metrics(g)})
        pm = all_metrics(d)
        pooled.append({"model": m, "n_images": len(d), "n_patients": d.patient_id.nunique(), **pm})
        y = d.label_bin.values.astype(int); p = d.prob.values.astype(float)
        pt = d.groupby("patient_id").agg(y=("label_bin", "first"), p=("prob", "mean"))
        s_i, i_i = calib_slope_intercept(y, p); s_p, i_p = calib_slope_intercept(pt.y.values, pt.p.values)
        calib.append({"model": m, "img_brier": pm["img_brier"], "img_ece": pm["img_ece"],
                      "img_calib_slope": s_i, "img_calib_intercept": i_i, "pat_brier": pm["pat_brier"],
                      "pat_ece": ece(pt.y.values, pt.p.values), "pat_calib_slope": s_p, "pat_calib_intercept": i_p})
        bs = _fast_boot(d, n_boot, seed)
        for met in BOOT_METRICS:
            lo, hi = np.nanpercentile(bs[met], [100 * alpha / 2, 100 * (1 - alpha / 2)])
            boot.append({"method": m, "metric": met, "point": pm[met] * 100, "ci_low": lo * 100, "ci_high": hi * 100})
    pf = pd.DataFrame(per_fold); pf.to_csv(out / "metrics_per_fold.csv", index=False)
    pd.DataFrame(pooled).to_csv(out / "metrics_pooled_oof.csv", index=False)
    pd.DataFrame(calib).to_csv(out / "calibration.csv", index=False)
    bt = pd.DataFrame(boot); bt.to_csv(out / "bootstrap_ci.csv", index=False)
    for m in models:
        f = pf[pf.model == m]
        for met in METRIC_ORDER + ["img_ece"]:
            mu, sd = f[met].mean(), f[met].std(ddof=1)
            longf.append({"model": m, "metric": met, "mean": mu, "sd": sd, "formatted": f"{mu*100:.2f} ± {sd*100:.2f}"})
    lf = pd.DataFrame(longf); lf.to_csv(out / "metrics_mean_sd.csv", index=False)
    wide = lf.pivot(index="metric", columns="model", values="formatted").reindex(METRIC_ORDER + ["img_ece"])[models]
    wide.to_csv(out / "metrics_mean_sd_table.csv")
    ci = bt[bt.metric.isin(CI_METRICS)].assign(
        txt=lambda t: t.point.map("{:.2f}".format) + " [" + t.ci_low.map("{:.2f}".format) + " – " + t.ci_high.map("{:.2f}".format) + "]")
    ci.pivot(index="metric", columns="method", values="txt").reindex(CI_METRICS)[models].to_csv(out / "ci95_accuracy_auc.csv")
    return wide
