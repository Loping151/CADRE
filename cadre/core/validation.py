"""CADRE validation pipeline with patient-grouped resampling to avoid statistical pitfalls.

A "feature" is a function mapping a BL record to a scalar (seed- or LLM-generated).
Validation measures how well that scalar univariately predicts the 4-class fate,
compared against a baseline, with strict significance testing.

Core invariants:
- All CV / permutation / bootstrap are grouped by patient (the ~6809 lesions are not
  independent; there are only ~300 patients).
- Single-feature evaluation uses 1-D logistic regression (scalar -> 4 classes) with
  GroupKFold(patient) macro-F1.
- Significance: a grouped permutation test (shuffling y within patient blocks) gives an
  empirical p-value; BH-FDR controls multiple comparisons.
- Bootstrap CI: resample by patient.
- Held-out: select on train+val, confirm once on test (guards against post-selection
  optimism).
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score


def featurize(records, feat_fn):
    """Apply the feature function to each record -> scalar array. Failure / non-finite -> feature invalid."""
    out = np.empty(len(records), np.float64)
    for i, r in enumerate(records):
        try:
            v = float(feat_fn(r))
        except Exception:
            return None, "raised"
        if not np.isfinite(v):
            return None, "nonfinite"
        out[i] = v
    if np.std(out) < 1e-12:
        return None, "constant"
    return out, "ok"


def _fit_eval(xtr, ytr, xte, yte):
    """Single-feature 1-D logistic regression with in-fold standardization (scaler fit on the train fold only); returns test macro-F1."""
    mu, sd = xtr.mean(), xtr.std() + 1e-9
    m = LogisticRegression(max_iter=500, class_weight="balanced", C=1.0)
    m.fit(((xtr - mu) / sd).reshape(-1, 1), ytr)
    yp = m.predict(((xte - mu) / sd).reshape(-1, 1))
    return f1_score(yte, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0)


def grouped_cv_macrof1(x, y, groups, n_splits=5, seed=0):
    """Single-feature (scalar) 1-D logistic regression, GroupKFold(patient) macro-F1
    (mean over folds). Standardization is done in-fold to avoid test-fold distribution leakage."""
    x = np.asarray(x, float)
    ng = len(np.unique(groups))
    k = min(n_splits, ng)
    if k < 2:
        return float("nan")
    gkf = GroupKFold(n_splits=k)
    f1s = [_fit_eval(x[tr], y[tr], x[te], y[te]) for tr, te in gkf.split(x, y, groups)]
    return float(np.mean(f1s))


def fit_dev_eval_test(xd, yd, xt, yt):
    """Held-out evaluation: train on the whole dev set, evaluate on test once."""
    return _fit_eval(np.asarray(xd, float), yd, np.asarray(xt, float), yt)


def grouped_permutation_p(x, y, groups, observed, n_perm=500, seed=0):
    """Within-patient permutation test (a strict cluster null distribution).
    Null hypothesis: within each patient, feature x is unrelated to fate y.
    A permutation shuffles each patient's own y (reordering only among that patient's
    lesions), preserving per-patient lesion count and label multiset while breaking the
    within-patient x<->y correspondence. groups are untouched, so CV stays patient-grouped.
    This is the simplest valid exchangeable null under unequal cluster sizes (no modulo
    tiling, no cross-patient fabricated values)."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    by_pid = {p: np.where(groups == p)[0] for p in uniq}
    ge = 0
    for _ in range(n_perm):
        yp = y.copy()
        for p in uniq:
            idx = by_pid[p]
            yp[idx] = y[idx][rng.permutation(len(idx))]
        f1 = grouped_cv_macrof1(x, yp, groups, seed=0)
        if f1 >= observed:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def bootstrap_ci_patient(x, y, groups, n_boot=300, seed=0, alpha=0.05):
    """Bootstrap macro-F1 CI, resampling by patient."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    by_pid = {p: np.where(groups == p)[0] for p in uniq}
    stats = []
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_pid[p] for p in pick])
        gg = np.concatenate([np.full(len(by_pid[p]), p) for p in pick])
        try:
            stats.append(grouped_cv_macrof1(x[idx], y[idx], gg, seed=b))
        except Exception:
            continue
    if not stats:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ============ Increment evaluation: score a feature by its gain over a baseline ============
# Per-feature 1-D evaluation underestimates metadata (organ alone reaches only macro-F1
# 0.179). Scoring the increment over a size or size+organ baseline instead surfaces organ
# and patient-level systemic signal.
_ORGAN_VOCAB = ["Lung", "Lymph node", "Soft tissue / Skin", "Liver", "Others",
                "Skeleton", "unclear", "Spleen", "Adrenals", "CNS", "__other__"]


def _organ_onehot(records):
    idx = {o: i for i, o in enumerate(_ORGAN_VOCAB)}
    M = np.zeros((len(records), len(_ORGAN_VOCAB)), np.float64)
    for i, r in enumerate(records):
        M[i, idx.get(r["organ"], idx["__other__"])] = 1.0
    return M


def baseline_matrix(records, kind="size"):
    """Baseline matrix for increment evaluation. kind: 'size'=[log-vol, log-diam] or 'size_organ'=+organ one-hot."""
    sz = np.array([[np.log1p(r["vol_ml"]), np.log1p(r["diam_mm"])] for r in records], np.float64)
    if kind == "size_organ":
        return np.hstack([sz, _organ_onehot(records)])
    return sz


def _fit_eval_multi(Xtr, ytr, Xte, yte):
    """Multi-feature LR with in-fold standardization; returns test macro-F1."""
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-9
    m = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
    m.fit((Xtr - mu) / sd, ytr)
    yp = m.predict((Xte - mu) / sd)
    return f1_score(yte, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0)


def grouped_cv_macrof1_multi(X, y, groups, n_splits=5):
    X = np.asarray(X, float)
    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        return float("nan")
    gkf = GroupKFold(n_splits=k)
    return float(np.mean([_fit_eval_multi(X[tr], y[tr], X[te], y[te]) for tr, te in gkf.split(X, y, groups)]))


def grouped_cv_increment(xfeat, Xbase, y, groups):
    """Increment = macroF1(baseline+feat) - macroF1(baseline). Returns (delta, base, aug)."""
    base = grouped_cv_macrof1_multi(Xbase, y, groups)
    aug = grouped_cv_macrof1_multi(np.hstack([Xbase, np.asarray(xfeat, float).reshape(-1, 1)]), y, groups)
    return aug - base, base, aug


def increment_permutation_p(xfeat, Xbase, y, groups, observed, n_perm=500, seed=0):
    """Shuffle the feature rows within patient (baseline+y fixed) and recompute the
    increment -> cluster-valid null distribution.
    Null hypothesis: within each patient, the per-lesion assignment of this feature
    carries no fate signal beyond the baseline."""
    rng = np.random.RandomState(seed)
    x = np.asarray(xfeat, float)
    uniq = np.unique(groups)
    by = {p: np.where(groups == p)[0] for p in uniq}
    base = grouped_cv_macrof1_multi(Xbase, y, groups)
    ge = 0
    for _ in range(n_perm):
        xp = x.copy()
        for p in uniq:
            idx = by[p]
            xp[idx] = x[idx][rng.permutation(len(idx))]
        aug = grouped_cv_macrof1_multi(np.hstack([Xbase, xp.reshape(-1, 1)]), y, groups)
        if (aug - base) >= observed:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def is_patient_constant(xfeat, groups, tol=1e-9):
    """Whether the feature is constant within each patient (a patient-level systemic
    feature). The within-patient null is blind to such structure (always returns p=1),
    so a between-patient permutation must be used instead."""
    x = np.asarray(xfeat, float)
    for p in np.unique(groups):
        xi = x[groups == p]
        if len(xi) > 1 and xi.std() > tol:
            return False
    return True


def increment_permutation_p_between(xfeat, Xbase, y, groups, observed, n_perm=500, seed=0):
    """Between-patient permutation (for patient-level features): shuffle each patient's
    feature value across patients, keeping baseline+y fixed.
    Null hypothesis: this patient-level feature is unrelated to the patient's fate
    distribution. This is the cluster-valid null for patient-level (systemic) discovery;
    the within-patient null is blind to patient-constant features (p == 1), so they use
    this test instead."""
    rng = np.random.RandomState(seed)
    x = np.asarray(xfeat, float)
    uniq = np.unique(groups)
    by = {p: np.where(groups == p)[0] for p in uniq}
    pat_val = np.array([x[by[p][0]] for p in uniq])  # one value per patient (patient-constant)
    base = grouped_cv_macrof1_multi(Xbase, y, groups)
    ge = 0
    for _ in range(n_perm):
        permval = pat_val[rng.permutation(len(uniq))]
        xp = x.copy()
        for p, v in zip(uniq, permval):
            xp[by[p]] = v
        aug = grouped_cv_macrof1_multi(np.hstack([Xbase, xp.reshape(-1, 1)]), y, groups)
        if (aug - base) >= observed:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def increment_bootstrap_ci(xfeat, Xbase, y, groups, n_boot=300, seed=0, alpha=0.05):
    """Patient cluster-bootstrap CI for the increment."""
    rng = np.random.RandomState(seed)
    x = np.asarray(xfeat, float); Xb = np.asarray(Xbase, float)
    uniq = np.unique(groups)
    by = {p: np.where(groups == p)[0] for p in uniq}
    stats = []
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[p] for p in pick])
        gg = np.concatenate([np.full(len(by[p]), p) for p in pick])
        try:
            d, _, _ = grouped_cv_increment(x[idx], Xb[idx], y[idx], gg)
            stats.append(d)
        except Exception:
            continue
    if not stats:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR; returns corrected q-values (same order)."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        val = p[i] * n / (rank + 1)
        prev = min(prev, val)
        q[i] = prev
    return q
