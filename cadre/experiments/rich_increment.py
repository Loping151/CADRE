"""Experiment N: richer-representation increment -- tests whether a weak
representation is the reason little signal is recovered.

Motivation: CADRE uses a single 512-dim global average pool + a few scalars +
1D logistic, a lossy representation chain (pooling erases spatial/texture
detail) with a feature space small enough that automated discovery loses
meaning. This experiment swaps in a richer representation -- concatenating
multiple encoder views (avg-pool ctfm 512 + multi-scale ctfm_ms 992 = 1504-dim,
extensible to max-pool/radiomics) -- and re-measures the increment over size,
testing whether a richer representation recovers more valid size-independent
signal.

Protocol matches residual.py exactly (same baseline=size, same patient-grouped
CV, same within-patient permutation null); the only difference is the embedding,
now the multi-view concatenated rich representation. This makes it directly
comparable to the 512-dim +0.0228.

Usage: python -m cadre.experiments.rich_increment "ctfm,ctfm_ms" 16
"""
from __future__ import annotations
import os, sys, json
import numpy as np

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import (
    _size_matrix, _cv_macrof1, _cv_macrof1_with_pca, within_patient_shuffle_rows,
)


def load_rich(encoders):
    """Concatenate each encoder's BL-only emb into a rich representation in the
    same deterministic order. load_bl_only iterates each encoder over the same
    manifest, the same (patient, v["bl"]) order, and the same "emb is not None"
    filter, so the orderings are element-wise identical. Before concatenating, an
    alignment check requires pid+y+split to be element-wise equal across encoders
    (any mismatch is rejected to prevent silent misalignment).
    Note: a single-encoder rich representation (e.g. ctfm_spatial's native
    2048-dim) needs no join and does not pass through this path."""
    recs, y, pid, split = load_bl_only(encoders[0])
    embs = [np.stack([recs[i]["emb"].astype(np.float64) for i in range(len(recs))])]
    for enc in encoders[1:]:
        r2, y2, p2, s2 = load_bl_only(enc)
        assert (np.array_equal(pid, p2) and np.array_equal(y, y2)
                and np.array_equal(split, s2)), f"{enc} not aligned with {encoders[0]} (pid/y/split)"
        embs.append(np.stack([r2[i]["emb"].astype(np.float64) for i in range(len(r2))]))
    rich = np.concatenate(embs, axis=1)
    return recs, y, pid, split, rich


def main():
    enc_arg = sys.argv[1] if len(sys.argv) > 1 else "ctfm,ctfm_ms"
    pca_k = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    n_perm = int(os.environ.get("NPERM", "999"))
    encoders = [e.strip() for e in enc_arg.split(",")]

    recs, y, pid, split, rich = load_rich(encoders)
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xsize = _size_matrix(rd)
    Xemb = rich[dev]
    print(f"rich representation = {'+'.join(encoders)} = {Xemb.shape[1]}-dim  dev={len(rd)} lesions/{len(set(pdv))} patients  pca_k={pca_k} NPERM={n_perm}")

    base = _cv_macrof1(Xsize, yd, pdv)
    aug = _cv_macrof1_with_pca(Xsize, Xemb, yd, pdv, pca_k)
    emb_only = _cv_macrof1_with_pca(np.zeros((len(rd), 0)), Xemb, yd, pdv, pca_k)
    delta = aug - base
    print(f"  size-only          macroF1 = {base:.4f}")
    print(f"  size + PCA{pca_k}(rich)  macroF1 = {aug:.4f}")
    print(f"  rich-PCA only       macroF1 = {emb_only:.4f}")
    print(f"  INCREMENT (aug-base) = {delta:+.4f}   (ref: single 512-dim = +0.0228)")

    rng = np.random.RandomState(0); ge = 0; nd = []
    for _ in range(n_perm):
        Xp = within_patient_shuffle_rows(Xemb, pdv, rng)
        d = _cv_macrof1_with_pca(Xsize, Xp, yd, pdv, pca_k) - base
        nd.append(d)
        if d >= delta:
            ge += 1
    p = (ge + 1) / (n_perm + 1)
    nd = np.array(nd)
    print(f"  null dist: mean={nd.mean():+.4f} sd={nd.std():.4f} 95%up={np.percentile(nd,95):+.4f}")
    print(f"  increment permutation p = {p:.4f}  → rich representation {'has **significant**' if p<0.05 else 'has no significant'} increment over size")
    print(f"  interpretation: {'richer-representation increment > single pooling, supports the representation-bottleneck hypothesis' if delta>0.0228 and p<0.05 else 'richer-representation increment does not clearly exceed single pooling'}")

    tag = "_".join(encoders)
    out = dict(encoders=encoders, dim=int(Xemb.shape[1]), pca_k=pca_k, n_perm=n_perm,
               size_only=round(base, 4), size_plus_rich=round(aug, 4), rich_only=round(emb_only, 4),
               increment=round(delta, 4), perm_p=round(p, 4), null_mean=round(float(nd.mean()), 4),
               baseline_512_increment=0.0228)
    json.dump(out, open(os.path.join(RESULTS_DIR, f"rich_increment_{tag}_k{pca_k}.json"), "w"), indent=2)
    print(f"saved: results/rich_increment_{tag}_k{pca_k}.json")


if __name__ == "__main__":
    main()
