# -*- coding: utf-8 -*-
"""
G-SSPE: Semantically Similar Patch Representation (ResNet-50 patch features + visual GloVe).
Patient-level nested cross-validation on BreakHis.

Methods evaluated on exactly the same folds (the two methods reported in the paper with an SVM):
  - "glove" : G-SSPE. Soft visual words -> 2D co-occurrences -> GloVe -> image vector = mean over patches of the
              weighted sum of the word embeddings of each patch -> RBF SVM.
  - "bovw"  : Bag of Visual Words baseline on the same vocabulary and soft assignment (weighted word histogram)
              -> RBF SVM.

Protocol
  Outer loop : N_OUTER folds of patients (StratifiedKFold on the patient diagnosis, seed SEED).
  Inner loop : for outer fold o, the training patients are split again (seed SEED + 100 + o); the first inner
               fold is the validation set (MAX_INNER_FOLDS = 1). The vocabulary and GloVe are fitted on the inner
               training patients only; the GloVe configuration (d, r, x_max, alpha) and k are selected on the inner
               validation patients (image-level balanced accuracy).
  Outer test : vocabulary and GloVe are re-fitted on all outer training patients with the selected configuration,
               the SVM is trained, and the outer test patients are predicted once.

Usage (command line):
    python src/gsspe_cv.py --protocol 40 --features /path/to/X40/p48_sgrid.h5 --out results/x40_gsspe
    python src/gsspe_cv.py --protocol MI --features f40.h5 f100.h5 f200.h5 f400.h5 --out results/mi_gsspe

Usage (notebook):
    import gsspe_cv as G
    G.apply_protocol(40, "configs/protocols.json")
    G.FEATURES_DIR, G.OUT_DIR = "/path/to/X40/p48_sgrid.h5", "results/x40_gsspe"
    G.FOLDS_CSV = "folds/patient_folds.csv"
    G.run()

Outputs in OUT_DIR: predictions.csv (probability of every outer-test image), outer_results.csv (metrics and selected
configuration per outer fold), inner_log.csv (all inner-validation scores), summary.txt, bootstrap_ci.csv,
bootstrap_diff.csv, experiment_config.json, run_log.txt. The run is check-pointed: re-run with the same OUT_DIR to
resume after an interruption.

Requires glove-python (scripts/install_glove_python.py).
"""
try:
    from glove import Glove  # noqa: F401
except ImportError as e:
    raise ImportError("glove-python is not installed: run  python scripts/install_glove_python.py") from e

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import binomtest
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# =====================================================================
# Settings (overwritten by apply_protocol() from configs/protocols.json)
# =====================================================================
FEATURES_DIR = None          # p48_sgrid.h5 file, or list of 4 files for MI
OUT_DIR = None               # output directory (use a new one per experiment)
PROTOCOL = 40                # 40, 100, 200, 400 or "MI"
METADATA_CSV = None          # None = .csv with the same name as the .h5 (or metadata.csv, or the only .csv)
FOLDS_CSV = None             # folds/patient_folds.csv: checks that the recomputed folds are the published ones

METHODS = ["bovw", "glove"]  # BoVW baseline and G-SSPE
GLOVE_KEYS = ["k", "dim", "radius", "x_max", "alpha", "C", "gamma"]   # settings selected for G-SSPE

N_OUTER, N_INNER = 5, 5
SEED = 0
MAX_OUTER_FOLDS, MAX_INNER_FOLDS = N_OUTER, 1   # 1 inner fold = hold-out validation inside each outer fold

# Leakage-control experiment only (NOT the protocol of the paper):
#   SPLIT_LEVEL = "image"  : outer and inner folds drawn on images (a patient can be in training and test);
#   FIT_REPR_ON_ALL = True : vocabulary and GloVe fitted once on ALL images (training + test, without labels).
SPLIT_LEVEL = "patient"
FIT_REPR_ON_ALL = False

# Visual vocabulary and soft assignment
K_GRID = [700]               # vocabulary sizes compared in the inner loop
KMEANS_EPOCHS = 3            # passes of mini-batch k-means over the training patches
SOFT_M = 3                   # number of visual words per patch
SOFT_BETA = 1.0              # sharpness of the soft-assignment weights
SOFT_SIGMA_SAMPLE = 20000    # training patches used to estimate the distance scale
SOFT_MIN_WEIGHT = 0.01       # weights below this value are set to 0 (then renormalised)

# GloVe: list of configurations compared in the inner loop (see configs/protocols.json)
GLOVE_GRID = [{"dim": 250, "radius": 3, "x_max": "100", "alpha": 0.5}]
GLOVE_EPOCHS, GLOVE_LR = 50, 0.05

# RBF SVM
SVM_GRID = [{"C": 100, "gamma": 1e-4}]
CLASS_WEIGHT = "balanced"
TIE_TOLERANCE = 0.005        # configurations within this margin of the best score are tied -> simplest one kept

N_JOBS = None                # parallel processes (None = all cores; use 2 if memory is short)
TIME_LIMIT_HOURS = None      # clean stop after this time (e.g. 11 on Kaggle); re-run to resume

# Patient-level bootstrap (confidence intervals on the pooled out-of-fold predictions)
N_BOOT = 2000
BOOT_ALPHA = 0.05            # 95 % intervals
BOOT_SEED = 12345
BOOT_STRATIFIED = True       # benign and malignant patients resampled separately
BOOT_METRICS = ["img_accuracy", "img_balanced_accuracy", "img_recall", "img_specificity", "img_f1", "img_auc",
                "patient_recognition_rate", "pat_accuracy", "pat_balanced_accuracy", "pat_specificity", "pat_auc"]
BOOT_DIFF_METRICS = ["img_balanced_accuracy", "img_auc", "pat_balanced_accuracy", "pat_auc"]
PAIRS = [("glove", "bovw")]  # paired comparisons (McNemar, bootstrap of the difference)


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg, flush=True)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    with open(Path(OUT_DIR) / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + msg + "\n")


def fmt_duration(s):
    s = int(s)
    return "{} h {:02d} min".format(s // 3600, (s % 3600) // 60) if s >= 3600 else "{} min {:02d} s".format(s // 60, s % 60)


class TimeBudgetExceeded(Exception):
    pass


_RUN_START = [None]


def check_time_budget():
    if TIME_LIMIT_HOURS and _RUN_START[0] and time.time() - _RUN_START[0] > TIME_LIMIT_HOURS * 3600:
        raise TimeBudgetExceeded()


# =====================================================================
# 1. Data and folds
# =====================================================================
def normalize_meta(meta):
    """Adds label_bin (1 = malignant) and an integer magnification column."""
    meta = meta.copy()
    if "label_bin" not in meta.columns:
        lab = meta["label"].astype(str).str.lower().str.strip()
        malignant = lab.isin(["malin", "malignant", "m", "1"])
        benign = lab.isin(["benin", "bénin", "benign", "b", "0"])
        if not (malignant | benign).all():
            raise ValueError("Unknown labels: {}".format(sorted(set(lab[~(malignant | benign)]))))
        meta["label_bin"] = malignant.astype(int)
    meta["magnification"] = (meta["magnification"].astype(str).str.upper()
                             .str.replace("X", "", regex=False).astype(int))
    return meta


def find_metadata_csv(h5_path):
    if METADATA_CSV:
        return Path(METADATA_CSV)
    h5_path = Path(h5_path)
    for cand in (h5_path.with_suffix(".csv"), h5_path.parent / "metadata.csv"):
        if cand.exists():
            return cand
    csvs = sorted(h5_path.parent.glob("*.csv"))
    if len(csvs) == 1:
        return csvs[0]
    raise FileNotFoundError("No metadata CSV for {}; folder content: {}".format(
        h5_path, sorted(x.name for x in h5_path.parent.iterdir())))


def load_dataset(features_dir, protocol):
    """Reads the metadata and the (10, 15, 2048) feature grid of every image. MI = the 4 magnifications merged."""
    import h5py
    paths = [Path(p) for p in (features_dir if isinstance(features_dir, (list, tuple)) else [features_dir])]
    metas, grids = [], []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError("Feature file not found: {}".format(path))
        meta = normalize_meta(pd.read_csv(find_metadata_csv(path)))
        if str(protocol).upper() != "MI":
            meta = meta[meta["magnification"] == int(str(protocol).upper().replace("X", ""))]
        meta = meta.reset_index(drop=True)
        with h5py.File(path, "r") as f:
            missing = [i for i in meta["image_id"] if i not in f]
            if missing:
                raise KeyError("{}: {} images of the CSV missing from the H5, e.g. {}".format(path, len(missing), missing[:3]))
            grids += [f[i][()] for i in meta["image_id"]]
        metas.append(meta)
    meta = pd.concat(metas, ignore_index=True)
    if not meta["image_id"].is_unique:
        raise ValueError("Duplicated image_id across files")
    n_mag = meta.groupby("patient_id")["magnification"].nunique()
    log("{} images, {} patients ({} benign / {} malignant), magnifications {}, grids {}, feature dimension {}".format(
        len(meta), meta["patient_id"].nunique(),
        meta.groupby("patient_id")["label_bin"].first().eq(0).sum(),
        meta.groupby("patient_id")["label_bin"].first().eq(1).sum(),
        sorted(int(m) for m in meta["magnification"].unique()), sorted({g.shape[:2] for g in grids}), grids[0].shape[-1]))
    if str(protocol).upper() == "MI" and (n_mag < n_mag.max()).any():
        log("WARNING: patients without all magnifications: {}".format(list(n_mag[n_mag < n_mag.max()].index)[:10]))
    mixed = meta.groupby("patient_id")["label_bin"].nunique()
    if (mixed > 1).any():
        raise ValueError("Patients with both labels: {}".format(list(mixed[mixed > 1].index)))
    return meta, grids


def patient_folds(meta, n_splits, seed):
    """{patient_id: fold}, stratified on the patient diagnosis."""
    pat = meta.groupby("patient_id")["label_bin"].first()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = {}
    for f, (_, idx) in enumerate(skf.split(pat.index, pat.values)):
        for p in pat.index[idx]:
            folds[p] = f
    return folds


def image_folds(labels, n_splits, seed):
    """Leakage control only: folds drawn on images, stratified on the label."""
    out = np.empty(len(labels), dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for f, (_, idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        out[idx] = f
    return out


def make_outer_folds(meta):
    if SPLIT_LEVEL == "image":
        return image_folds(meta["label_bin"].values, N_OUTER, SEED)
    folds = meta["patient_id"].map(patient_folds(meta, N_OUTER, SEED)).values
    check_folds_file(meta, folds)
    return folds


def make_inner_folds(meta, tr_o, o):
    if SPLIT_LEVEL == "image":
        return image_folds(meta.iloc[tr_o]["label_bin"].values, N_INNER, SEED + 100 + o)
    return meta.iloc[tr_o]["patient_id"].map(patient_folds(meta.iloc[tr_o], N_INNER, SEED + 100 + o)).values


def check_folds_file(meta, outer_of):
    """Stops if the recomputed outer folds or inner validation sets differ from FOLDS_CSV."""
    if not FOLDS_CSV:
        return
    ref = pd.read_csv(FOLDS_CSV)
    ref_outer = ref.set_index("patient_id")["outer_fold"]
    mine = pd.Series(outer_of, index=meta["patient_id"].values).groupby(level=0).first()
    common = mine.index.intersection(ref_outer.index)
    bad = int((mine[common] != ref_outer[common]).sum())
    if bad or len(common) != len(mine):
        raise RuntimeError("Folds differ from {}: {} patients do not match".format(FOLDS_CSV, bad))
    for o in range(N_OUTER):
        tr = np.where(outer_of != o)[0]
        inner = meta.iloc[tr]["patient_id"].map(patient_folds(meta.iloc[tr], N_INNER, SEED + 100 + o)).values
        val = set(meta.iloc[tr]["patient_id"].values[inner == 0])
        col = "role_outer{}".format(o)
        ref_val = set(ref.loc[ref[col] == "inner_val", "patient_id"]) if col in ref else val
        if ref_val & set(mine.index) != val:
            raise RuntimeError("Inner validation set of outer fold {} differs from {}".format(o, FOLDS_CSV))
    log("Folds checked: identical to {} ({} patients)".format(FOLDS_CSV, len(common)))


# =====================================================================
# 2. Visual vocabulary and soft assignment
# =====================================================================
def fit_kmeans(grids, idx, k, seed):
    """Mini-batch k-means on all patches of the images idx (KMEANS_EPOCHS shuffled passes)."""
    dim = grids[0].shape[-1]
    batch_size = max(3 * k, 10000)
    km = MiniBatchKMeans(n_clusters=k, batch_size=batch_size, init="k-means++", random_state=seed, n_init=1)
    rng = np.random.default_rng(seed)
    for _ in range(KMEANS_EPOCHS):
        buffer, n_buf = [], 0
        for i in rng.permutation(idx):
            buffer.append(grids[i].reshape(-1, dim))
            n_buf += buffer[-1].shape[0]
            if n_buf >= batch_size:
                km.partial_fit(np.concatenate(buffer).astype(np.float32))
                buffer, n_buf = [], 0
        if n_buf >= k or (n_buf > 0 and hasattr(km, "cluster_centers_")):
            km.partial_fit(np.concatenate(buffer).astype(np.float32))
    return km


try:  # optional GPU acceleration of the nearest-word search
    import torch
    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    torch, _DEVICE = None, None


def _sq_dists(X, C, C_sq):
    if torch is not None:
        Xt = torch.as_tensor(X, dtype=torch.float32, device=_DEVICE)
        return ((Xt * Xt).sum(1, keepdim=True) - 2.0 * Xt @ C.T + C_sq[None, :]).clamp_min_(0)
    return np.maximum((X * X).sum(1, keepdims=True) - 2.0 * X @ C.T + C_sq[None, :], 0)


def _centers(km):
    if not hasattr(km, "_soft_C"):
        C = km.cluster_centers_.astype(np.float32)
        if torch is not None:
            C = torch.as_tensor(C, device=_DEVICE)
        km._soft_C, km._soft_Csq = C, (C * C).sum(1)
    return km._soft_C, km._soft_Csq


def _topm(X, km, m):
    """Indices and squared distances of the m nearest visual words of each row of X, sorted by distance."""
    C, C_sq = _centers(km)
    D = _sq_dists(X, C, C_sq)
    if torch is not None:
        d, i = torch.topk(D, m, dim=1, largest=False, sorted=True)
        return i.cpu().numpy().astype(np.int32), d.cpu().numpy().astype(np.float32)
    i = np.argpartition(D, m - 1, axis=1)[:, :m] if m < D.shape[1] else np.argsort(D, 1)[:, :m]
    d = np.take_along_axis(D, i, 1)
    o = np.argsort(d, 1, kind="stable")
    return np.take_along_axis(i, o, 1).astype(np.int32), np.take_along_axis(d, o, 1).astype(np.float32)


def fit_vocabulary(grids, idx, k, seed):
    """k-means vocabulary + distance scale s of the soft assignment (median gap between the M-th and the nearest
    word distance, estimated on SOFT_SIGMA_SAMPLE training patches)."""
    km = fit_kmeans(grids, idx, k, seed)
    if SOFT_M > 1:
        dim, idx = grids[0].shape[-1], np.asarray(idx)
        sizes = np.array([grids[i].shape[0] * grids[i].shape[1] for i in idx])
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(sizes.sum(), size=min(SOFT_SIGMA_SAMPLE, sizes.sum()), replace=False))
        img = np.searchsorted(np.cumsum(sizes), pick, side="right")
        loc = pick - np.concatenate([[0], np.cumsum(sizes)[:-1]])[img]
        P = np.stack([grids[idx[a]].reshape(-1, dim)[b] for a, b in zip(img, loc)]).astype(np.float32)
        _, d = _topm(P, km, SOFT_M)
        km.soft_scale_ = float(np.median(d[:, -1] - d[:, 0])) + 1e-12
    else:
        km.soft_scale_ = 1.0
    return km


def encode(grids, idx, km):
    """Soft assignment: {image i: (word indices (h, w, M) int32, weights (h, w, M) float32)}.
    Weights ∝ exp(-beta (d - d_min) / s), normalised to 1; weights < SOFT_MIN_WEIGHT are set to 0."""
    dim, out = grids[0].shape[-1], {}
    idx = list(idx)
    for start in range(0, len(idx), 100):
        chunk = idx[start:start + 100]
        X = np.concatenate([grids[i].reshape(-1, dim) for i in chunk]).astype(np.float32)
        ind, d = _topm(X, km, SOFT_M)
        wts = np.exp(-SOFT_BETA * (d - d[:, :1]) / km.soft_scale_)
        wts /= wts.sum(1, keepdims=True)
        wts[wts < SOFT_MIN_WEIGHT] = 0
        wts /= wts.sum(1, keepdims=True)
        pos = 0
        for i in chunk:
            h, w = grids[i].shape[:2]
            n = h * w
            out[i] = (ind[pos:pos + n].reshape(h, w, SOFT_M), wts[pos:pos + n].astype(np.float32).reshape(h, w, SOFT_M))
            pos += n
    return out


# =====================================================================
# 3. 2D soft co-occurrences and GloVe
# =====================================================================
def _offsets(h, w, radius):
    """Neighbour offsets (dr, dc) within the square window of Chebyshev radius `radius` (each pair counted once)."""
    return [(dr, dc) for dr in range(0, radius + 1) for dc in range(-radius, radius + 1)
            if (dr > 0 or dc > 0) and dr < h and abs(dc) < w]


def _pair_slices(h, w, dr, dc):
    if dc >= 0:
        return (slice(0, h - dr), slice(0, w - dc)), (slice(dr, h), slice(dc, w))
    return (slice(0, h - dr), slice(-dc, w)), (slice(dr, h), slice(0, w + dc))


def spatial_cooccurrence_soft(ind, wts, n_words, radius=2, batch_size=500):
    """Symmetric co-occurrence matrix of the visual words on the 2D patch grid.
    Two patches at offset (dr, dc) add w_a * w_b / Euclidean_distance for every pair of their words.
    No row/column flattening: only true spatial neighbours (no artificial neighbours across row boundaries)."""
    n, h, w, m = ind.shape
    dense = n_words <= 8000
    X = np.zeros(n_words * n_words) if dense else sp.csr_matrix((n_words, n_words), dtype=np.float64)
    for start in range(0, n, batch_size):
        gi, gw = ind[start:start + batch_size], wts[start:start + batch_size]
        for dr, dc in _offsets(h, w, radius):
            sa, sb = _pair_slices(h, w, dr, dc)
            sa, sb = (slice(None),) + sa, (slice(None),) + sb
            ia, ib = gi[sa][..., :, None].astype(np.int64), gi[sb][..., None, :].astype(np.int64)
            wab = (gw[sa][..., :, None] * gw[sb][..., None, :]).astype(np.float64).ravel() / np.hypot(dr, dc)
            lo, hi = np.minimum(ia, ib).ravel(), np.maximum(ia, ib).ravel()
            keep = wab > 0
            if dense:
                X += np.bincount(lo[keep] * n_words + hi[keep], weights=wab[keep], minlength=n_words * n_words)
            else:
                X = X + sp.csr_matrix((wab[keep], (lo[keep], hi[keep])), shape=(n_words, n_words))
    X = sp.coo_matrix(X.reshape(n_words, n_words)) if dense else X.tocoo()
    X.eliminate_zeros()
    return X


def _train_glove(codes, train_idx, k, cfg, seed):
    """GloVe on the soft co-occurrences of the images train_idx. Returns (E, biases); words never seen: 0.
    x_max: a number, or 'pXX' = XX-th percentile of the training co-occurrence values."""
    from glove import Glove
    by_shape = {}
    for i in train_idx:
        by_shape.setdefault(codes[i][0].shape, []).append(i)
    X = None
    for ids in by_shape.values():
        Xg = spatial_cooccurrence_soft(np.stack([codes[i][0] for i in ids]), np.stack([codes[i][1] for i in ids]),
                                       k, radius=int(cfg["radius"]))
        X = Xg if X is None else (X + Xg)
    X = X.tocoo()
    x_max = str(cfg["x_max"])
    x_max = float(np.percentile(X.data, float(x_max[1:]))) if x_max.startswith("p") else float(x_max)
    model = Glove(no_components=int(cfg["dim"]), learning_rate=GLOVE_LR, alpha=float(cfg["alpha"]),
                  max_count=x_max, random_state=seed)                 # AdaGrad, weighting f(x) = (x / x_max)^alpha
    model.fit(X, epochs=GLOVE_EPOCHS, no_threads=1, verbose=False)
    E = model.word_vectors.astype(np.float32).copy()
    seen = np.zeros(k, dtype=bool)
    for i in train_idx:
        seen[codes[i][0][codes[i][1] > 0]] = True
    E[~seen] = 0
    b = np.asarray(getattr(model, "word_biases", np.zeros(k)), dtype=np.float64).copy()
    b[~seen] = 0
    return E, b


# Cache used only by the leakage control (FIT_REPR_ON_ALL): {"idx": all images, ("codes", k), ("E", k, cfg)}
_ALL = {}


def train_glove_full(codes, train_idx, k, cfg, seed):
    """GloVe on the training images of the fold (paper protocol), or once on all images (leakage control)."""
    if not FIT_REPR_ON_ALL:
        return _train_glove(codes, train_idx, k, cfg, seed)
    key = ("E", k, tuple(sorted((a, str(b)) for a, b in cfg.items())))
    if key not in _ALL:
        t = time.time()
        _ALL[key] = _train_glove(_ALL[("codes", k)], _ALL["idx"], k, cfg, seed)
        log("    GloVe fitted on all images ({}): {}".format(dict(cfg), fmt_duration(time.time() - t)))
    return _ALL[key]


def vocab_codes(grids, fit_idx, enc_idx, k):
    """Vocabulary fitted on fit_idx (paper protocol) or once on all images (leakage control), and soft codes."""
    if not FIT_REPR_ON_ALL:
        km = fit_vocabulary(grids, fit_idx, k, SEED)
        return km, encode(grids, enc_idx, km)
    if ("codes", k) not in _ALL:
        t = time.time()
        km = fit_vocabulary(grids, _ALL["idx"], k, SEED)
        _ALL[("codes", k)] = encode(grids, _ALL["idx"], km)
        log("  Vocabulary k = {} fitted on all images ({}): {}".format(k, len(_ALL["idx"]), fmt_duration(time.time() - t)))
    return None, _ALL[("codes", k)]


def rep_glove(codes, idx, E):
    """G-SSPE image vector: mean over the patches of the weighted sum of the embeddings of the patch's words."""
    return np.array([(codes[i][1][..., None] * E[codes[i][0]]).sum(-2).reshape(-1, E.shape[1]).mean(0) for i in idx])


def rep_bovw(codes, idx, k):
    """BoVW image vector: soft histogram (weighted number of occurrences of each visual word)."""
    return np.array([np.bincount(codes[i][0].ravel(), weights=codes[i][1].ravel(), minlength=k) for i in idx])


# =====================================================================
# 4. Classifier, metrics, model selection
# =====================================================================
def svm_inner_score(Xtr, ytr, Xva, yva, s):
    """Inner-validation score: image-level balanced accuracy of an RBF SVM (features standardised on training)."""
    sc = StandardScaler().fit(Xtr)
    clf = SVC(kernel="rbf", C=s["C"], gamma=s["gamma"], class_weight=CLASS_WEIGHT).fit(sc.transform(Xtr), ytr)
    return balanced_accuracy_score(yva, clf.predict(sc.transform(Xva)))


def svm_fit_predict_proba(Xtr, ytr, Xte, s, seed):
    """Probability of malignancy (Platt scaling) of an RBF SVM trained on standardised features."""
    sc = StandardScaler().fit(Xtr)
    clf = SVC(kernel="rbf", C=s["C"], gamma=s["gamma"], class_weight=CLASS_WEIGHT, probability=True,
              random_state=seed).fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def binary_metrics(y, prob, prefix=""):
    """Metrics at threshold 0.5, positive class = malignant."""
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
         "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
         "specificity": tn / (tn + fp) if (tn + fp) else np.nan, "f1": f1_score(y, pred, zero_division=0),
         "auc": roc_auc_score(y, prob) if len(set(y)) == 2 else np.nan, "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    return {prefix + key: val for key, val in m.items()}


def all_metrics(meta_test, prob):
    """Image-level metrics (img_*), patient recognition rate, and patient-level metrics (pat_*): the patient score
    is the mean probability of its images."""
    y = meta_test["label_bin"].values
    m = binary_metrics(y, prob, "img_")
    df = meta_test[["patient_id", "label_bin"]].copy()
    df["prob"], df["correct"] = prob, ((prob >= 0.5).astype(int) == y)
    m["patient_recognition_rate"] = df.groupby("patient_id")["correct"].mean().mean()
    pat = df.groupby("patient_id").agg(y=("label_bin", "first"), prob=("prob", "mean"))
    m.update(binary_metrics(pat["y"].values, pat["prob"].values, "pat_"))
    return m


def method_keys(m):
    return ["k", "C", "gamma"] if m == "bovw" else GLOVE_KEYS


def best_config(inner, keys):
    """Best inner-validation configuration; among those within TIE_TOLERANCE of the best score, the simplest
    (smallest k, then dim, then radius) is kept."""
    mean = inner.groupby(keys, dropna=False)["score"].mean().reset_index()
    cand = mean[mean["score"] >= mean["score"].max() - TIE_TOLERANCE]
    simplicity = [c for c in ("k", "dim", "radius") if c in keys]
    cand = cand.sort_values(simplicity + ["score"], ascending=[True] * len(simplicity) + [False]) \
        if simplicity else cand.sort_values("score", ascending=False)
    return cand.iloc[0].to_dict()


def svm_params(row):
    g = row["gamma"]
    try:
        g = float(g)
    except (TypeError, ValueError):
        pass
    return {"C": float(row["C"]), "gamma": g}


def glove_cfg(cfg):
    return {"dim": int(cfg["dim"]), "radius": int(cfg["radius"]), "x_max": str(cfg["x_max"]), "alpha": float(cfg["alpha"])}


# =====================================================================
# 5. Parallel computation (one job = one GloVe configuration in the inner loop)
# =====================================================================
SETTING_NAMES = ["GLOVE_EPOCHS", "GLOVE_LR", "CLASS_WEIGHT", "SOFT_M", "SVM_GRID"]


def current_settings():
    return {n: globals()[n] for n in SETTING_NAMES}


def n_jobs():
    if FIT_REPR_ON_ALL:              # the all-image cache must stay in this process
        return 1
    return (os.cpu_count() or 1) if N_JOBS is None else max(1, int(N_JOBS))


def parallel_map(func, jobs):
    if n_jobs() == 1 or len(jobs) <= 1:
        return [func(**job) for job in jobs]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=min(n_jobs(), len(jobs)))(delayed(func)(**job) for job in jobs)


def _glove_job(codes, tr, va, k, g, ytr, yva, seed, o, j, settings):
    """One GloVe configuration: GloVe on the inner training images, SVM score on the inner validation images."""
    globals().update(settings)       # settings are passed explicitly to the worker processes
    E, _ = train_glove_full(codes, tr, k, g, seed)
    Gtr, Gva = rep_glove(codes, tr, E), rep_glove(codes, va, E)
    return [dict(outer_fold=o, inner_fold=j, method="glove", k=k, **g,
                 score=svm_inner_score(Gtr, ytr, Gva, yva, s), **s) for s in SVM_GRID]


# =====================================================================
# 6. Main loop
# =====================================================================
def config_signature():
    keys = ["SPLIT_LEVEL", "FIT_REPR_ON_ALL", "FEATURES_DIR", "PROTOCOL", "METHODS", "N_OUTER", "N_INNER", "SEED",
            "K_GRID", "KMEANS_EPOCHS", "SOFT_M", "SOFT_BETA", "SOFT_SIGMA_SAMPLE", "SOFT_MIN_WEIGHT", "GLOVE_GRID",
            "GLOVE_EPOCHS", "GLOVE_LR", "SVM_GRID", "CLASS_WEIGHT", "TIE_TOLERANCE"]
    return {k: str(globals()[k]) for k in keys}


def check_checkpoints(out):
    """Refuses to resume a run whose settings have changed."""
    path = out / "checkpoints" / "config_signature.json"
    sig = config_signature()
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = [k for k in sig if old.get(k) != sig[k]]
        if diff:
            raise RuntimeError("Settings changed since the run started in {}: {}. Use another OUT_DIR or restore "
                               "the previous settings.".format(out, ", ".join(diff)))
    else:
        path.write_text(json.dumps(sig, indent=2), encoding="utf-8")


def save_config(out):
    cfg = {k: v for k, v in globals().items()
           if k.isupper() and isinstance(v, (int, float, str, list, tuple, dict, bool, type(None)))}
    (out / "experiment_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")


def load_checkpoint(path):
    return pd.read_csv(path).to_dict("records") if path.exists() else None


def save_checkpoint(path, rows):
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def append_fold(path, df, o):
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[old["outer_fold"] != o], df], ignore_index=True)
    save_checkpoint(path, df.to_dict("records"))


def run(summary=True):
    _RUN_START[0] = time.time()
    try:
        _run(summary)
    except TimeBudgetExceeded:
        log("\n*** Time budget of {} h reached: clean stop. Re-run with the same settings and OUT_DIR to "
            "continue. ***".format(TIME_LIMIT_HOURS))


def _run(summary=True):
    t_start = time.time()
    out = Path(OUT_DIR)
    ck = out / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    check_checkpoints(out)
    save_config(out)
    if SOFT_M > min(K_GRID):
        raise ValueError("SOFT_M = {} words per patch but k = {} only".format(SOFT_M, min(K_GRID)))
    meta, grids = load_dataset(FEATURES_DIR, PROTOCOL)
    y_all, pat_all = meta["label_bin"].values, meta["patient_id"].values
    outer_of = make_outer_folds(meta)
    _ALL.clear()
    _ALL["idx"] = np.arange(len(meta))
    log("Split: {}; vocabulary and GloVe fitted on {}".format(
        SPLIT_LEVEL, "ALL images (leakage control)" if FIT_REPR_ON_ALL else "the training patients of each fold"))
    log("Methods: {} | k: {} | {} GloVe configurations".format(", ".join(METHODS), K_GRID, len(GLOVE_GRID)))
    done = set(pd.read_csv(out / "outer_results.csv")["outer_fold"]) if (out / "outer_results.csv").exists() else set()
    n_inner = min(N_INNER, MAX_INNER_FOLDS)
    st = current_settings()

    for o in range(min(N_OUTER, MAX_OUTER_FOLDS)):
        if o in done:
            log("Outer fold {} already done, skipped".format(o + 1))
            continue
        check_time_budget()
        t_fold = time.time()
        tr_o, te_o = np.where(outer_of != o)[0], np.where(outer_of == o)[0]
        if SPLIT_LEVEL == "patient":
            assert not set(pat_all[tr_o]) & set(pat_all[te_o]), "patients shared between training and test"
        else:
            log("  Patients present in both training and test: {}".format(len(set(pat_all[tr_o]) & set(pat_all[te_o]))))
        log("\n===== Outer fold {}/{}: {} training images, {} test images =====".format(o + 1, N_OUTER, len(tr_o), len(te_o)))
        inner_of = make_inner_folds(meta, tr_o, o)

        # ---------- Inner loop: model selection on the training patients only ----------
        rows = []
        for j in range(n_inner):
            tr, va = tr_o[inner_of != j], tr_o[inner_of == j]
            if SPLIT_LEVEL == "patient":
                assert not set(pat_all[tr]) & set(pat_all[va]), "patients shared between inner training and validation"
            ytr, yva = y_all[tr], y_all[va]
            for k in K_GRID:
                path = ck / "inner_o{}_j{}_k{}.csv".format(o, j, k)
                part = load_checkpoint(path)
                if part is not None:
                    rows += part
                    continue
                check_time_budget()
                t = time.time()
                km, codes = vocab_codes(grids, tr, np.concatenate([tr, va]), k)   # vocabulary fitted on tr only
                part = []
                if "bovw" in METHODS:
                    Btr, Bva = rep_bovw(codes, tr, k), rep_bovw(codes, va, k)
                    part += [dict(outer_fold=o, inner_fold=j, method="bovw", k=k,
                                  score=svm_inner_score(Btr, ytr, Bva, yva, s), **s) for s in SVM_GRID]
                if "glove" in METHODS:
                    jobs = [dict(codes=codes, tr=tr, va=va, k=k, g=g, ytr=ytr, yva=yva, seed=SEED, o=o, j=j, settings=st)
                            for g in GLOVE_GRID if g["dim"] < k]
                    for r in parallel_map(_glove_job, jobs):
                        part += r
                save_checkpoint(path, part)
                rows += part
                log("  Inner fold {}, k = {}: {}".format(j, k, fmt_duration(time.time() - t)))
                km = codes = None
                gc.collect()
        inner = pd.DataFrame(rows)
        inner["gamma"] = inner["gamma"].astype(str)
        if "x_max" in inner:
            inner["x_max"] = inner["x_max"].astype(str)

        # ---------- Outer test: refit on all training patients with the selected configuration ----------
        check_time_budget()
        t_outer = time.time()
        ytr_o, meta_te = y_all[tr_o], meta.iloc[te_o]
        results, preds = [], []

        def record(method, k, cfg, selected, prob):
            res = dict(outer_fold=o, method=method, k=k, selected=selected, dim=cfg.get("dim"),
                       radius=cfg.get("radius"), x_max=cfg.get("x_max"), alpha=cfg.get("alpha"),
                       C=cfg["C"], gamma=cfg["gamma"], inner_score=cfg["score"])
            res.update(all_metrics(meta_te, prob))
            pr = pd.DataFrame(dict(outer_fold=o, method=method, k=k, selected=selected,
                                   image_id=meta_te["image_id"].values, patient_id=meta_te["patient_id"].values,
                                   magnification=meta_te["magnification"].values,
                                   label_bin=meta_te["label_bin"].values, prob=prob))
            results.append(res)
            preds.append(pr)

        sel = {m: best_config(inner[inner.method == m], method_keys(m)) for m in METHODS if (inner.method == m).any()}
        for k in K_GRID:
            if not sel:
                break
            t = time.time()
            km, codes = vocab_codes(grids, tr_o, np.concatenate([tr_o, te_o]), k)   # vocabulary fitted on tr_o only
            if "bovw" in sel:
                cfg = best_config(inner[(inner.method == "bovw") & (inner.k == k)], method_keys("bovw"))
                record("bovw", k, cfg, k == sel["bovw"]["k"],
                       svm_fit_predict_proba(rep_bovw(codes, tr_o, k), ytr_o, rep_bovw(codes, te_o, k),
                                             svm_params(cfg), SEED))
            sub = inner[(inner.method == "glove") & (inner.k == k)]
            if "glove" in sel and len(sub):
                cfg = best_config(sub, method_keys("glove"))
                E, _ = train_glove_full(codes, tr_o, k, glove_cfg(cfg), SEED)       # GloVe fitted on tr_o only
                record("glove", k, cfg, k == sel["glove"]["k"],
                       svm_fit_predict_proba(rep_glove(codes, tr_o, E), ytr_o, rep_glove(codes, te_o, E),
                                             svm_params(cfg), SEED))
            log("  Outer refit, k = {}: {}".format(k, fmt_duration(time.time() - t)))
            del km, codes
            gc.collect()

        append_fold(out / "inner_log.csv", inner, o)
        append_fold(out / "predictions.csv", pd.concat(preds), o)
        append_fold(out / "outer_results.csv", pd.DataFrame(results), o)      # written last: marks the fold as done
        r = pd.DataFrame(results)
        r = r[r.selected.astype(bool)]
        log("  Balanced accuracy: " + " | ".join("{} {:.2f}".format(m, 100 * v) for m, v in zip(r.method, r.img_balanced_accuracy)))
        log("Outer fold {} done in {} (outer refit: {})".format(o + 1, fmt_duration(time.time() - t_fold),
                                                                fmt_duration(time.time() - t_outer)))
    log("Run finished in {}".format(fmt_duration(time.time() - t_start)))
    if summary:
        summarize(out)


def estimate_runtime():
    """Runs 1 outer fold x 1 inner fold in OUT_DIR + '_estimate', then extrapolates the full run time."""
    import shutil
    global OUT_DIR, MAX_OUTER_FOLDS, MAX_INNER_FOLDS
    saved = (OUT_DIR, MAX_OUTER_FOLDS, MAX_INNER_FOLDS)
    est = Path(str(OUT_DIR) + "_estimate")
    shutil.rmtree(est, ignore_errors=True)
    OUT_DIR, MAX_OUTER_FOLDS, MAX_INNER_FOLDS = str(est), 1, 1
    t0 = time.time()
    try:
        run(summary=False)
    finally:
        OUT_DIR, MAX_OUTER_FOLDS, MAX_INNER_FOLDS = saved
    one = time.time() - t0
    n_inner = min(N_INNER, MAX_INNER_FOLDS)
    print("\nOne outer fold with 1 inner fold: {}; estimated full run ({} outer x {} inner): about {}".format(
        fmt_duration(one), N_OUTER, n_inner, fmt_duration(one * N_OUTER * (n_inner + 1) / 2)))


# =====================================================================
# 7. Summary: mean ± SD over folds, pooled out-of-fold metrics, McNemar, patient-level bootstrap
# =====================================================================
def mcnemar_exact(ca, cb):
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0)


def holm(p):
    order, adj, run_max = np.argsort(p), [None] * len(p), 0.0
    for r, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run_max
    return adj


def _fast_binary(y, prob):
    """Same definitions as binary_metrics (threshold 0.5), fast version for the bootstrap."""
    pred, pos = prob >= 0.5, y == 1
    tp, fn = np.sum(pred & pos), np.sum(~pred & pos)
    tn, fp = np.sum(~pred & ~pos), np.sum(pred & ~pos)
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    auc = roc_auc_score(y, prob) if 0 < pos.sum() < len(y) else np.nan
    return dict(accuracy=(tp + tn) / len(y), balanced_accuracy=(rec + spec) / 2, recall=rec,
                specificity=spec, f1=f1, auc=auc)


def _boot_data(oof, methods):
    """Aligns the predictions of all methods on the same images and prepares the per-patient aggregates."""
    ref = oof[oof.method == methods[0]].sort_values("image_id")
    image_ids = ref["image_id"].values
    y = ref["label_bin"].values.astype(int)
    pat_codes, _ = pd.factorize(ref["patient_id"].values)
    n_pat = pat_codes.max() + 1
    counts = np.bincount(pat_codes, minlength=n_pat)
    pat_y = np.zeros(n_pat, dtype=int)
    pat_y[pat_codes] = y
    members = [np.where(pat_codes == q)[0] for q in range(n_pat)]
    probs, pat_prob, pat_rr = {}, {}, {}
    for m in methods:
        d = oof[oof.method == m].set_index("image_id")
        if not d.index.is_unique or len(d) != len(image_ids):
            raise ValueError("Predictions of {} not aligned with those of {}".format(m, methods[0]))
        p = d.loc[image_ids, "prob"].values.astype(float)
        probs[m] = p
        pat_prob[m] = np.bincount(pat_codes, weights=p, minlength=n_pat) / counts
        pat_rr[m] = np.bincount(pat_codes, weights=((p >= 0.5).astype(int) == y), minlength=n_pat) / counts
    return dict(y=y, pat_y=pat_y, members=members, probs=probs, pat_prob=pat_prob, pat_rr=pat_rr)


def _boot_metrics(A, m, img_idx, pat_idx):
    r = {"img_" + k: v for k, v in _fast_binary(A["y"][img_idx], A["probs"][m][img_idx]).items()}
    r["patient_recognition_rate"] = A["pat_rr"][m][pat_idx].mean()
    r.update({"pat_" + k: v for k, v in _fast_binary(A["pat_y"][pat_idx], A["pat_prob"][m][pat_idx]).items()})
    return r


def bootstrap_patients(oof, methods):
    """Paired patient-level bootstrap: the same resampled patients for all methods."""
    A = _boot_data(oof, methods)
    n_pat = len(A["pat_y"])
    groups = [np.where(A["pat_y"] == c)[0] for c in (0, 1)] if BOOT_STRATIFIED else [np.arange(n_pat)]
    point = {m: _boot_metrics(A, m, np.arange(len(A["y"])), np.arange(n_pat)) for m in methods}
    boot = {m: {k: np.full(N_BOOT, np.nan) for k in BOOT_METRICS} for m in methods}
    rng = np.random.default_rng(BOOT_SEED)
    for b in range(N_BOOT):
        pat_idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        img_idx = np.concatenate([A["members"][q] for q in pat_idx])
        for m in methods:
            r = _boot_metrics(A, m, img_idx, pat_idx)
            for k in BOOT_METRICS:
                boot[m][k][b] = r[k]
    return point, boot


def bootstrap_section(oof, methods, out):
    """CIs per method and CIs of the differences between methods; writes bootstrap_ci.csv and bootstrap_diff.csv."""
    t = time.time()
    point, boot = bootstrap_patients(oof, methods)
    q = [100 * BOOT_ALPHA / 2, 100 * (1 - BOOT_ALPHA / 2)]
    rows = []
    for m in methods:
        for k in BOOT_METRICS:
            lo, hi = np.nanpercentile(boot[m][k], q)
            rows.append(dict(method=m, metric=k, point=100 * point[m][k], ci_low=100 * lo, ci_high=100 * hi))
    ci = pd.DataFrame(rows)
    ci.to_csv(out / "bootstrap_ci.csv", index=False)
    wide = ci.assign(txt=ci.apply(lambda r: "{:.2f} [{:.2f} – {:.2f}]".format(r.point, r.ci_low, r.ci_high), axis=1)) \
             .pivot(index="metric", columns="method", values="txt").loc[BOOT_METRICS, methods]
    diffs = []
    for a, b in PAIRS:
        if a in methods and b in methods:
            for k in BOOT_DIFF_METRICS:
                d = boot[a][k] - boot[b][k]
                d = d[np.isfinite(d)]
                lo, hi = np.percentile(d, q)
                p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
                diffs.append(dict(comparison="{} - {}".format(a, b), metric=k,
                                  diff=100 * (point[a][k] - point[b][k]), ci_low=100 * lo, ci_high=100 * hi, p_boot=p))
    diffs = pd.DataFrame(diffs)
    if len(diffs):
        diffs.to_csv(out / "bootstrap_diff.csv", index=False)
    log("Bootstrap ({} resamples): {}".format(N_BOOT, fmt_duration(time.time() - t)))
    L = ["\n=== Pooled out-of-fold predictions: {:.0f} % CIs, patient-level bootstrap ({} resamples, {}) ===".format(
            100 * (1 - BOOT_ALPHA), N_BOOT, "stratified by diagnosis" if BOOT_STRATIFIED else "not stratified"),
         wide.to_string()]
    if len(diffs):
        L += ["\n=== Differences between methods (percentage points), paired patient-level bootstrap ===",
              diffs.round({"diff": 2, "ci_low": 2, "ci_high": 2, "p_boot": 4}).to_string(index=False)]
    return L


def summarize(out):
    """Writes summary.txt: mean ± SD over outer folds, selected configurations, pooled metrics, McNemar, bootstrap."""
    out = Path(out)
    res = pd.read_csv(out / "outer_results.csv")
    preds = pd.read_csv(out / "predictions.csv")
    sel, oof = res[res.selected.astype(bool)], preds[preds.selected.astype(bool)]
    methods = [m for m in METHODS if m in set(sel.method)]
    metrics = ["img_accuracy", "img_balanced_accuracy", "img_recall", "img_specificity", "img_f1", "img_auc",
               "patient_recognition_rate", "pat_accuracy", "pat_balanced_accuracy", "pat_specificity", "pat_auc"]
    wide = pd.DataFrame({m: ["{:.2f} ± {:.2f}".format(100 * sel[sel.method == m][c].mean(),
                                                     100 * sel[sel.method == m][c].std(ddof=1)) for c in metrics]
                         for m in methods}, index=metrics)
    L = ["Soft assignment M = {}; k: {}; GloVe configurations: {}".format(SOFT_M, K_GRID, GLOVE_GRID), "",
         "=== Results (configuration selected in each fold), %, mean ± SD over outer folds ===", wide.to_string()]
    hp_cols = [c for c in ["outer_fold", "method", "k", "dim", "radius", "x_max", "alpha", "C", "gamma", "inner_score"]
               if c in sel.columns]
    L += ["\n=== Configuration selected in each outer fold ===",
          sel[hp_cols].sort_values(["method", "outer_fold"]).to_string(index=False)]
    per_fold = (100 * sel.pivot(index="method", columns="outer_fold", values="img_balanced_accuracy")).round(2)
    L += ["\n=== Image-level balanced accuracy per outer fold ===", per_fold.loc[methods].to_string()]
    pooled = []
    for m in methods:
        d = oof[oof.method == m]
        r = dict(method=m)
        r.update({k: round(100 * v, 2) for k, v in all_metrics(d, d.prob.values).items()
                  if k in ("img_balanced_accuracy", "img_auc", "img_specificity", "pat_accuracy", "pat_balanced_accuracy")})
        pooled.append(r)
    L += ["\n=== Pooled out-of-fold predictions ===", pd.DataFrame(pooled).to_string(index=False)]
    comps = []
    for a, b in PAIRS:
        if a in methods and b in methods:
            A = oof[oof.method == a].set_index("image_id")
            B = oof[oof.method == b].set_index("image_id").loc[A.index]
            n1, n2, p = mcnemar_exact(((A.prob >= 0.5).astype(int) == A.label_bin).values,
                                      ((B.prob >= 0.5).astype(int) == B.label_bin).values)
            comps.append(dict(comparison="{} vs {}".format(a, b), first_only_correct=n1, second_only_correct=n2,
                              p_value=p))
    if comps:
        comps = pd.DataFrame(comps)
        comps["p_holm"] = holm(comps.p_value.values)
        L += ["\n=== Exact McNemar test (images, out-of-fold, threshold 0.5), Holm correction ===",
              comps.to_string(index=False)]
    L += bootstrap_section(oof, methods, out)
    text = "\n".join(L)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


# =====================================================================
# 8. Command-line interface
# =====================================================================
def apply_protocol(protocol, config_path):
    """Applies the settings of configs/protocols.json for one protocol (40, 100, 200, 400 or MI)."""
    global PROTOCOL, K_GRID, SOFT_M, GLOVE_GRID, SVM_GRID, SEED, N_OUTER, N_INNER, MAX_OUTER_FOLDS, MAX_INNER_FOLDS
    global KMEANS_EPOCHS, SOFT_BETA, SOFT_SIGMA_SAMPLE, SOFT_MIN_WEIGHT, GLOVE_EPOCHS, GLOVE_LR, CLASS_WEIGHT, TIE_TOLERANCE
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    is_mi = str(protocol).upper() == "MI"
    common, p = cfg["common"], cfg["protocols"]["MI" if is_mi else str(int(protocol))]
    PROTOCOL = "MI" if is_mi else int(protocol)
    SEED, N_OUTER, N_INNER = common["seed"], common["n_outer"], common["n_inner"]
    MAX_OUTER_FOLDS, MAX_INNER_FOLDS = N_OUTER, common["max_inner_folds"]
    KMEANS_EPOCHS, SOFT_BETA = common["kmeans_epochs"], common["soft_beta"]
    SOFT_SIGMA_SAMPLE, SOFT_MIN_WEIGHT = common["soft_sigma_sample"], common["soft_min_weight"]
    GLOVE_EPOCHS, GLOVE_LR = common["glove_epochs"], common["glove_lr"]
    SVM_GRID, CLASS_WEIGHT, TIE_TOLERANCE = common["svm_grid"], common["class_weight"], common["tie_tolerance"]
    K_GRID, SOFT_M, GLOVE_GRID = p["k_grid"], p["soft_m"], p["glove_grid"]


def main(argv=None):
    import argparse
    global FEATURES_DIR, OUT_DIR, SPLIT_LEVEL, FIT_REPR_ON_ALL, METHODS, N_JOBS, FOLDS_CSV, TIME_LIMIT_HOURS
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="G-SSPE patient-level nested cross-validation (BreakHis)")
    ap.add_argument("--protocol", required=True, help="40, 100, 200, 400 or MI")
    ap.add_argument("--features", required=True, nargs="+", help="p48_sgrid.h5 file(s); the 4 files for MI")
    ap.add_argument("--out", required=True, help="output directory (a new one per experiment)")
    ap.add_argument("--config", default=str(root / "configs" / "protocols.json"))
    ap.add_argument("--folds", default=str(root / "folds" / "patient_folds.csv"),
                    help="published fold assignment, used as a check ('' to skip)")
    ap.add_argument("--methods", nargs="+", default=["bovw", "glove"], choices=["bovw", "glove"])
    ap.add_argument("--split", choices=["patient", "image"], default="patient",
                    help="'image' = leakage control only (not the protocol of the paper)")
    ap.add_argument("--fit-repr-on-all", action="store_true",
                    help="leakage control only: vocabulary and GloVe fitted on all images")
    ap.add_argument("--jobs", type=int, default=None, help="parallel processes (default: all cores)")
    ap.add_argument("--time-limit-hours", type=float, default=None)
    ap.add_argument("--estimate", action="store_true", help="time estimate on 1 outer x 1 inner fold")
    a = ap.parse_args(argv)
    apply_protocol(a.protocol, a.config)
    FEATURES_DIR = a.features if len(a.features) > 1 else a.features[0]
    OUT_DIR, METHODS, N_JOBS, TIME_LIMIT_HOURS = a.out, a.methods, a.jobs, a.time_limit_hours
    SPLIT_LEVEL, FIT_REPR_ON_ALL = a.split, a.fit_repr_on_all
    FOLDS_CSV = a.folds if (a.folds and SPLIT_LEVEL == "patient" and os.path.exists(a.folds)) else None
    estimate_runtime() if a.estimate else run()


if __name__ == "__main__":
    main()
