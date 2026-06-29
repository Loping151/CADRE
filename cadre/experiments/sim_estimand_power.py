"""Estimand-matched null: Type-I control AND within-patient power.

Addresses the core statistical concern: the existing dose-response only shows
the within-patient null controls Type-I under between-patient structure, but does
not show it has power for genuine within-patient lesion effects (otherwise "it
just rejects everything"). This simulation uses the real cohort's lesion cluster
structure (N patients, lesions per patient, median 8) to synthesize 4 scenarios
x 3 nulls:

  S1 pure between-patient null structure: y clusters by patient but is unrelated
     to f's P_i                            -> free inflates, within controls Type-I
  S2 between-patient structure + lesion-level nuisance (size/organ affect y)
                                           -> after controlling size/organ, within controls Type-I
  S3 genuine within-patient effect (beta_W>0)
                                           -> within has power (key)
  S4 mixed between- and within-patient     -> within catches lesion-level, between catches patient-level

For each scenario and null, report: rejection rate at p<0.05 (= Type-I or power)
+ mean delta macro-F1 + binomial 95% CI.
Decision: within-null Type-I point estimate ~[0.03, 0.07] covering 0.05; S3
within power clearly above chance.
Protocol matches the main-text increment analysis (grouped_cv_increment +
increment_permutation_p[_between]).
Usage: python -m cadre.experiments.sim_estimand_power
Env: SEEDS (default 120), NPERM (default 199), SCEN (default all)
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.core import validation as V

VLOAD = np.array([-1.2, -0.4, 0.4, 1.2])   # 4-class fate loadings
N_ORGAN = 5
ORGAN_SCORE = np.array([0.0, 0.4, 0.8, -0.3, 0.1])  # controlled organ nuisance


def _real_cluster_sizes():
    """Lesions per patient in the real dev cohort (keeps the cluster structure defensible)."""
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    pd_ = pid[dev]
    _, sizes = np.unique(pd_, return_counts=True)
    return sizes


def simulate(seed, scenario, sizes, sigma_U=1.9, sigma_A=0.8):
    """Generate one dataset. Returns (f, Xbase, y, groups)."""
    rng = np.random.RandomState(seed)
    N = len(sizes); L = int(sizes.sum())
    groups = np.repeat(np.arange(N), sizes)
    # --- baseline covariates ---
    A = rng.normal(0, sigma_A, N)                      # patient burden
    logvol = 1.5 + A[groups] + rng.normal(0, 0.6, L)
    logdiam = 0.3 + logvol / 3 + rng.normal(0, 0.1, L)
    # patient-specific organ preference
    organ = np.empty(L, int)
    for i in range(N):
        pref = rng.dirichlet(np.ones(N_ORGAN) * 0.6)
        idx = np.where(groups == i)[0]
        organ[idx] = rng.choice(N_ORGAN, len(idx), p=pref)
    # --- latent components ---
    P = rng.normal(0, 1, N)                             # patient-constant component
    W = rng.normal(0, 1, L)                             # within-patient component (centered)
    for i in range(N):
        idx = np.where(groups == i)[0]
        W[idx] -= W[idx].mean()
    zlv = (logvol - logvol.mean()) / (logvol.std() + 1e-9)
    H = zlv + ORGAN_SCORE[organ]                        # controlled nuisance
    # --- scenario parameters ---
    theta_B, beta_P, beta_W = {
        "S1": (0.0, 0.0, 0.0),
        "S2": (1.0, 0.0, 0.0),
        "S3": (0.0, 0.0, 1.1),
        "S4": (0.0, 0.9, 1.1),
    }[scenario]
    s = theta_B * H + beta_P * P[groups] + beta_W * W + rng.normal(0, 0.3, L)
    # --- 4-class outcome: patient random intercept U_ic induces fate clustering ---
    U = rng.normal(0, sigma_U, (N, 4))
    alpha = np.array([0.5, 0.0, 0.0, 0.2])             # slightly more "disappear"
    eta = alpha[None, :] + U[groups] + VLOAD[None, :] * s[:, None]
    eta -= eta.max(1, keepdims=True)
    pmat = np.exp(eta); pmat /= pmat.sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=pmat[k]) for k in range(L)])
    # --- candidate feature f and baseline B (per scenario) ---
    if scenario == "S1":
        f = P[groups] + rng.normal(0, 0.4, L)          # patient structure, unrelated to y
        Xbase = np.ones((L, 1))                         # intercept only
    elif scenario == "S2":
        f = P[groups] + 0.8 * H + rng.normal(0, 0.4, L)
        Xbase = np.column_stack([logvol, logdiam] + [(organ == k).astype(float) for k in range(N_ORGAN)])
    elif scenario == "S3":
        f = 0.5 * P[groups] + W + 0.5 * H + rng.normal(0, 0.4, L)
        Xbase = np.column_stack([logvol, logdiam] + [(organ == k).astype(float) for k in range(N_ORGAN)])
    else:  # S4
        f = P[groups] + W + rng.normal(0, 0.4, L)
        Xbase = np.column_stack([logvol, logdiam] + [(organ == k).astype(float) for k in range(N_ORGAN)])
    return f, Xbase, y, groups


def free_perm_p(f, Xbase, y, groups, observed, n_perm, seed):
    """Free (lesion-exchangeable) null: globally shuffle f rows."""
    rng = np.random.RandomState(seed)
    base = V.grouped_cv_macrof1_multi(Xbase, y, groups)
    f = np.asarray(f, float); ge = 0
    for _ in range(n_perm):
        fp = f[rng.permutation(len(f))]
        aug = V.grouped_cv_macrof1_multi(np.hstack([Xbase, fp.reshape(-1, 1)]), y, groups)
        if (aug - base) >= observed:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def run_scenario(scenario, sizes, n_seeds, n_perm):
    rej = {"free": 0, "within": 0, "between": 0}
    deltas = []
    pconst = 0
    for s in range(n_seeds):
        f, Xbase, y, groups = simulate(s, scenario, sizes)
        delta, _, _ = V.grouped_cv_increment(f, Xbase, y, groups)
        deltas.append(delta)
        pc = V.is_patient_constant(f, groups)
        pconst += int(pc)
        pf = free_perm_p(f, Xbase, y, groups, delta, n_perm, seed=1000 + s)
        if pc:
            pw = 1.0
            pb = V.increment_permutation_p_between(f, Xbase, y, groups, delta, n_perm=n_perm, seed=2000 + s)
        else:
            pw = V.increment_permutation_p(f, Xbase, y, groups, delta, n_perm=n_perm, seed=2000 + s)
            pb = V.increment_permutation_p_between(f, Xbase, y, groups, delta, n_perm=n_perm, seed=3000 + s)
        rej["free"] += int(pf < 0.05)
        rej["within"] += int(pw < 0.05)
        rej["between"] += int(pb < 0.05)
    out = {}
    for k, v in rej.items():
        r = v / n_seeds
        se = (r * (1 - r) / n_seeds) ** 0.5
        out[k] = dict(reject_rate=round(r, 3), ci=[round(max(0, r - 1.96 * se), 3), round(min(1, r + 1.96 * se), 3)])
    out["mean_delta"] = round(float(np.mean(deltas)), 4)
    out["frac_patient_constant_feature"] = round(pconst / n_seeds, 2)
    return out


def main():
    n_seeds = int(os.environ.get("SEEDS", "120"))
    n_perm = int(os.environ.get("NPERM", "199"))
    which = os.environ.get("SCEN", "all")
    scens = ["S1", "S2", "S3", "S4"] if which == "all" else which.split(",")
    sizes = _real_cluster_sizes()
    print(f"simulation: N={len(sizes)} patients L={int(sizes.sum())} lesions median={int(np.median(sizes))}/patient  "
          f"SEEDS={n_seeds} NPERM={n_perm}", flush=True)
    labels = {"S1": "pure between-patient null structure", "S2": "between-patient + lesion nuisance (control size/organ)",
              "S3": "genuine within-patient effect (should have power)", "S4": "between- and within-patient mixed"}
    results = {}
    t0 = time.time()
    for sc in scens:
        ts = time.time()
        r = run_scenario(sc, sizes, n_seeds, n_perm)
        results[sc] = dict(label=labels.get(sc, sc), **r)
        print(f"  [{sc}] {labels.get(sc,sc):<28} free={r['free']['reject_rate']:.3f} "
              f"within={r['within']['reject_rate']:.3f} between={r['between']['reject_rate']:.3f} "
              f"Δ={r['mean_delta']:+.4f} pconst={r['frac_patient_constant_feature']:.2f} "
              f"({time.time()-ts:.0f}s)", flush=True)
    meta = dict(N=len(sizes), L=int(sizes.sum()), n_seeds=n_seeds, n_perm=n_perm,
                vload=VLOAD.tolist(), results=results, runtime_s=round(time.time() - t0, 1))
    tag = "" if which == "all" else "_" + which.replace(",", "")
    fp = os.path.join(RESULTS_DIR, f"sim_estimand_power{tag}.json")
    json.dump(meta, open(fp, "w"), indent=2, ensure_ascii=False)
    print(f"\nsaved: {fp}  total time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
