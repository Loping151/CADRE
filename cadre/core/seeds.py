"""CADRE seed hypotheses: hard-coded feature functions used to exercise the validation
pipeline before wiring in the LLM.

Each feature = (name, tier, fn). fn takes a whitelist BL record and returns a scalar.
The tier drives a tiered report that guards against circular reasoning:
  "baseline"  : vol/diam themselves (the BL size baseline; since fate is defined from
                vol_ratio these are circularity-prone and serve as a control anchor).
  "no_volume" : features that never touch vol/diam (emb/organ/centroid) -- the genuine
                "beyond size" discovery candidates.
  "mixed"     : exploratory features that use emb but also carry size information (not a
                statistical volume adjustment).

Note: fate is defined by the FU/BL volume ratio, so a high baseline-tier score is partly
tautological (BL size correlates with disappear/persist: small lesions disappear more
easily). The question of interest is whether the no_volume tier can beat chance, or even
approach the baseline.
"""
from __future__ import annotations
import numpy as np

# organ -> stable integer encoding (organs seen in the BL data; the LLM version handles this dynamically)
_ORGANS = ["Others", "Lung", "Liver", "Lymph node", "Skeleton", "Soft tissue / Skin",
           "Adrenals", "Spleen", "Kidney", "CNS", "Heart", "unclear"]
_ORGAN_IDX = {o: i for i, o in enumerate(_ORGANS)}


def _organ_id(r):
    return _ORGAN_IDX.get(r["organ"], len(_ORGANS))


# ---- baseline tier: BL size itself (circularity-prone; used as an anchor) ----
def f_log_vol(r):
    return np.log1p(r["vol_ml"])

def f_log_diam(r):
    return np.log1p(r["diam_mm"])


# ---- no_volume tier: never touches vol/diam (the real candidates) ----
def f_emb_norm(r):
    """L2 norm of the BL embedding -- no explicit size."""
    return float(np.linalg.norm(r["emb"]))

def f_emb_mean(r):
    return float(r["emb"].mean())

def f_emb_pc0(r):
    """Embedding dimension 0 (placeholder; the LLM/PCA version uses a real principal component)."""
    return float(r["emb"][0])

def f_organ(r):
    """Organ category (a size-agnostic categorical signal: fate priors differ by organ)."""
    return float(_organ_id(r))

def f_centroid_z(r):
    """Lesion z position (anatomical location, no size)."""
    return float(r["centroid"][2])

def f_emb_absmean(r):
    return float(np.abs(r["emb"]).mean())


# ---- mixed tier: emb mixed with size (not a formal adjustment, exploratory only) ----
# Note: this is not a statistical volume adjustment (residualization / nested CV).
def f_emb_norm_over_vol(r):
    """Embedding norm / log-volume -- a mixed feature probing whether the ratio carries signal."""
    return float(np.linalg.norm(r["emb"]) / (np.log1p(r["vol_ml"]) + 1.0))


# ---- patient_meta tier: patient-level systemic context (fate clusters strongly by patient) ----
# Patient-constant features (burden / count / diversity / heterogeneity) do not vary within a
# patient, so the within-patient null cannot detect them (as expected); their value shows up as
# the increment over size / size+organ in patient-grouped CV (see run.py --baseline).
def f_pat_log_burden(r):
    """Patient total tumor burden (log) -- systemic load."""
    return float(r["patient"]["log_total_burden"])

def f_pat_nlesions(r):
    """Patient lesion count -- load / spread proxy."""
    return float(r["patient"]["n_lesions"])

def f_pat_organ_diversity(r):
    """Number of organs involved in the patient -- breadth of spread."""
    return float(r["patient"]["organ_diversity"])

def f_pat_size_hetero(r):
    """Within-patient size heterogeneity (std of log-volume)."""
    return float(r["patient"]["std_log_vol"])

def f_vol_frac(r):
    """This lesion's fraction of the patient's total burden (lesion-level; varies within patient)."""
    return float(r["vol_ml"] / (r["patient"]["total_burden_ml"] + 1e-6))


SEEDS = [
    ("log_vol",          "baseline",   f_log_vol),
    ("log_diam",         "baseline",   f_log_diam),
    ("emb_norm",         "no_volume",  f_emb_norm),
    ("emb_mean",         "no_volume",  f_emb_mean),
    ("emb_pc0",          "no_volume",  f_emb_pc0),
    ("emb_absmean",      "no_volume",  f_emb_absmean),
    ("organ",            "no_volume",  f_organ),
    ("centroid_z",       "no_volume",  f_centroid_z),
    ("emb_norm_over_vol", "mixed",      f_emb_norm_over_vol),
    ("pat_log_burden",      "patient_meta", f_pat_log_burden),
    ("pat_nlesions",        "patient_meta", f_pat_nlesions),
    ("pat_organ_diversity", "patient_meta", f_pat_organ_diversity),
    ("pat_size_hetero",     "patient_meta", f_pat_size_hetero),
    ("vol_frac",            "patient_meta", f_vol_frac),
]
