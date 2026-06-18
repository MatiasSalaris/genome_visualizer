#!/usr/bin/env python3
"""
make_sample_data.py  --  Generate realistic PLACEHOLDER data/runs.json.

This is NOT the real exporter (that is tools/export_runs.py, which reads the
pipeline's per-run logs). This script fabricates believable data that matches
the runs.json schema so the front end can be built and demoed before the real
logs are wired in. All values are synthetic but shaped to mirror the paper's
narrative (Figs. 2-5):

  * MGP / WGAN-GP is the fully-animated showcase: 30 runs with rollbacks at
    11-12 (privacy dip) and 16+ (LD/PCC collapse), best_run = 16.
  * HapMap3 and 1kG Chr22 get scalar trajectories + final-only matrix arrays.

Run:  python tools/make_sample_data.py
Out:  data/runs.json
"""
import json
import math
import os
import random

import numpy as np

RNG = np.random.default_rng(42)
random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "runs.json")

N_IND = 80          # MGP individuals
N_RUNS = 30         # meta-algorithm iterations
W = 60              # LD window size (variants x variants)
SPOT_W = 40         # weakest-link spotlight genotype window
BEST_RUN = 16

THRESH = {"privacy": 0.80, "mad_maf": 0.15, "pcc_ld": 0.35}


def r3(x):
    return round(float(x), 3)


def round_nested(a):
    return [[r3(v) for v in row] for row in a]


# --------------------------------------------------------------------------
# Shared structures for MGP
# --------------------------------------------------------------------------
def make_ld_real(w):
    """Block-diagonal LD matrix: a few high-correlation blocks on the diagonal,
    low correlation elsewhere. Symmetric, unit diagonal."""
    blocks = [(0, 14), (14, 26), (26, 45), (45, w)]
    M = np.zeros((w, w))
    for i in range(w):
        for j in range(w):
            if i == j:
                M[i, j] = 1.0
                continue
            same = any(a <= i < b and a <= j < b for (a, b) in blocks)
            if same:
                M[i, j] = max(0.0, 0.92 * math.exp(-abs(i - j) / 6.0))
            else:
                M[i, j] = 0.03 * math.exp(-abs(i - j) / 25.0)
    # mild symmetric noise
    noise = RNG.normal(0, 0.015, (w, w))
    noise = (noise + noise.T) / 2
    M = np.clip(M + noise, 0, 1)
    np.fill_diagonal(M, 1.0)
    return M


def make_real_pca(n):
    """Real population structure in PC space: two sub-populations."""
    a = RNG.normal([-1.1, 0.3], [0.55, 0.7], (n // 2, 2))
    b = RNG.normal([1.2, -0.2], [0.6, 0.65], (n - n // 2, 2))
    return np.vstack([a, b])


LD_REAL = make_ld_real(W)
PCA_REAL = make_real_pca(N_IND)
REAL_GENO = RNG.integers(0, 3, (N_IND, SPOT_W))  # reference genotype windows


def syn_ld_for(pcc):
    """Synthetic LD matrix whose fidelity to LD_REAL scales with pcc_ld.
    Low pcc -> near-blank (structure destroyed); high pcc -> matches real."""
    fidelity = np.clip(pcc, 0, 1)
    base = LD_REAL * fidelity
    noise = RNG.normal(0, 0.04 * (1 - fidelity) + 0.01, (W, W))
    noise = (noise + noise.T) / 2
    M = np.clip(base + noise, 0, 1)
    np.fill_diagonal(M, 1.0)
    return M


def syn_pca_for(pcc, privacy):
    """Synthetic cloud: shape fidelity ~ pcc (covers real spread),
    near-duplication ~ (1 - privacy) (points snapping onto real points)."""
    n = N_IND
    shape = np.clip(pcc, 0, 1)
    # base cloud sampled from the real distribution, blurred when pcc is low
    centroid = PCA_REAL.mean(axis=0)
    pts = centroid + (PCA_REAL - centroid) * (0.35 + 0.65 * shape)
    pts = pts + RNG.normal(0, 0.25 + 0.5 * (1 - shape), (n, 2))
    # memorized fraction: snap some syn points onto real points
    n_mem = int(round((1 - privacy) * n * 0.6))
    mem_idx = RNG.choice(n, size=min(n_mem, n), replace=False)
    for k in mem_idx:
        pts[k] = PCA_REAL[k] + RNG.normal(0, 0.03, 2)
    return pts, mem_idx


def privacy_vector(pg):
    """80 per-individual privacy scores (1 - p(t)) with min == pg."""
    vals = pg + (1 - pg) * RNG.beta(2.0, 2.0, N_IND)
    # a few vulnerable individuals cluster near the floor
    n_low = max(1, int((1 - pg) * 10))
    low_idx = RNG.choice(N_IND, size=min(n_low, N_IND), replace=False)
    vals[low_idx] = pg + (1 - pg) * RNG.uniform(0, 0.12, len(low_idx))
    vals[int(np.argmin(vals))] = pg  # enforce invariant: min == PG
    return np.clip(vals, 0, 1)


def weakest_link_for(pg):
    """Worst individual: mismatch count vs nearest real record scales with pg.
    Low pg -> near copy (few mismatches); high pg -> different enough."""
    idx = int(RNG.integers(0, N_IND))
    real = REAL_GENO[idx].copy()
    syn = real.copy()
    n_mismatch = int(round(pg * SPOT_W * 0.8))
    mm = RNG.choice(SPOT_W, size=min(n_mismatch, SPOT_W), replace=False)
    for k in mm:
        syn[k] = (real[k] + RNG.integers(1, 3)) % 3
    return {
        "syn_genotypes": [int(v) for v in syn],
        "real_genotypes": [int(v) for v in real],
        "privacy_score": r3(pg),
    }


# --------------------------------------------------------------------------
# MGP / WGAN-GP trajectory (the showcase)
# --------------------------------------------------------------------------
def mgp_wgan_trajectory():
    # Hand-shaped run script: (pcc_ld, privacy_gain, status, rollback_to, reason)
    # statuses: accepted | rejected | stagnant
    script = [
        (0.38, 0.88, "accepted", None, None),
        (0.41, 0.87, "accepted", None, None),
        (0.44, 0.89, "accepted", None, None),
        (0.46, 0.86, "accepted", None, None),
        (0.48, 0.88, "accepted", None, None),
        (0.50, 0.90, "accepted", None, None),
        (0.51, 0.87, "accepted", None, None),
        (0.53, 0.89, "accepted", None, None),
        (0.54, 0.88, "stagnant", None, "no_improvement"),
        (0.55, 0.90, "accepted", None, None),
        (0.56, 0.74, "rejected", 10, "privacy_below"),
        (0.55, 0.71, "rejected", 10, "privacy_below"),
        (0.57, 0.83, "accepted", None, None),
        (0.52, 0.85, "rejected", 13, "utility_below"),
        (0.58, 0.88, "accepted", None, None),
        (0.61, 0.90, "accepted", None, None),   # run 16 = best
        (0.49, 0.91, "rejected", 16, "utility_below"),
        (0.47, 0.89, "rejected", 16, "utility_below"),
        (0.60, 0.90, "stagnant", None, "no_improvement"),
        (0.59, 0.91, "stagnant", None, "no_improvement"),
        (0.61, 0.89, "stagnant", None, "no_improvement"),
        (0.60, 0.90, "stagnant", None, "no_improvement"),
        (0.61, 0.91, "stagnant", None, "no_improvement"),
        (0.60, 0.90, "stagnant", None, "no_improvement"),
        (0.61, 0.90, "stagnant", None, "no_improvement"),
        (0.60, 0.91, "stagnant", None, "no_improvement"),
        (0.61, 0.90, "stagnant", None, "no_improvement"),
        (0.60, 0.90, "stagnant", None, "no_improvement"),
        (0.61, 0.91, "stagnant", None, "no_improvement"),
        (0.61, 0.90, "stagnant", None, "no_improvement"),
    ]
    runs = []
    best_pcc = 0.0
    for i, (pcc, pg, status, rb, reason) in enumerate(script, start=1):
        # derive correlated utility metrics
        mad = max(0.004, 0.21 * math.exp(-0.16 * i) + RNG.normal(0, 0.004))
        mse = max(0.002, 0.03 * (1 - pcc) + RNG.normal(0, 0.002))
        ks = max(0.02, 0.20 * math.exp(-0.15 * i) + RNG.normal(0, 0.005))
        is_best = (i == BEST_RUN)
        if status == "accepted" and pcc > best_pcc:
            best_pcc = pcc
        pvec = privacy_vector(pg)
        pca_syn, _ = syn_pca_for(pcc, pg)
        runs.append({
            "i": i,
            "metrics": {"mad_maf": r3(mad), "pcc_ld": r3(pcc),
                         "mse_ld": r3(mse), "ks": r3(ks)},
            "privacy_gain": r3(pg),
            "status": status,
            "is_best_so_far": is_best,
            "rollback_to": rb,
            "reject_reason": reason,
            "privacy_per_individual": [r3(v) for v in pvec],
            "pca_syn": round_nested(pca_syn),
            "weakest_link": weakest_link_for(pg),
            "ld_syn": round_nested(syn_ld_for(pcc)),
        })

    final_pg = 0.90
    final = {
        "metrics": {"mad_maf": 0.008, "pcc_ld": 0.61, "mse_ld": 0.01, "ks": 0.04},
        "privacy_gain": final_pg,
        "privacy_per_individual": [r3(v) for v in privacy_vector(final_pg)],
        "pca": {"real": round_nested(PCA_REAL),
                 "syn": round_nested(syn_pca_for(0.61, final_pg)[0])},
        "ld_syn": round_nested(syn_ld_for(0.61)),
    }
    return {
        "dataset": "MGP",
        "generator": "wgan_gp",
        "metric_focus": "pcc_ld",
        "best_run": BEST_RUN,
        "individual_ids": [f"s{k}" for k in range(N_IND)],
        "ld_window": {
            "variants": [f"rs{1000 + k}" for k in range(W)],
            "ld_real": round_nested(LD_REAL),
        },
        "final": final,
        "runs": runs,
    }


# --------------------------------------------------------------------------
# Static (final-only) trajectories for the large datasets
# --------------------------------------------------------------------------
def static_trajectory(dataset, n_ind, final_pcc, final_pg):
    ld_real = make_ld_real(W)
    pca_real = make_real_pca(n_ind)

    def pvec(pg, n):
        v = pg + (1 - pg) * RNG.beta(2, 2, n)
        v[int(np.argmin(v))] = pg
        return np.clip(v, 0, 1)

    # scalar-only trajectory so the timeline still animates
    runs = []
    pcc = final_pcc * 0.6
    pg = final_pg
    for i in range(1, N_RUNS + 1):
        pcc = min(final_pcc, pcc + (final_pcc - pcc) * 0.25 + RNG.normal(0, 0.01))
        status = "accepted" if i <= BEST_RUN else "stagnant"
        runs.append({
            "i": i,
            "metrics": {"mad_maf": r3(max(0.004, 0.18 * math.exp(-0.15 * i))),
                         "pcc_ld": r3(pcc),
                         "mse_ld": r3(max(0.002, 0.03 * (1 - pcc))),
                         "ks": r3(max(0.02, 0.18 * math.exp(-0.14 * i)))},
            "privacy_gain": r3(min(0.97, pg + RNG.normal(0, 0.01))),
            "status": status,
            "is_best_so_far": (i == BEST_RUN),
            "rollback_to": None,
            "reject_reason": None if status == "accepted" else "no_improvement",
        })

    # synthetic cloud / LD for the final only
    centroid = pca_real.mean(axis=0)
    syn = centroid + (pca_real - centroid) * 0.9 + RNG.normal(0, 0.3, (n_ind, 2))
    return {
        "dataset": dataset,
        "generator": "wgan_gp",
        "metric_focus": "pcc_ld",
        "best_run": BEST_RUN,
        "individual_ids": [f"s{k}" for k in range(n_ind)],
        "ld_window": {
            "variants": [f"rs{2000 + k}" for k in range(W)],
            "ld_real": round_nested(ld_real),
        },
        "final": {
            "metrics": {"mad_maf": 0.01, "pcc_ld": final_pcc,
                         "mse_ld": 0.01, "ks": 0.05},
            "privacy_gain": final_pg,
            "privacy_per_individual": [r3(v) for v in pvec(final_pg, n_ind)],
            "pca": {"real": round_nested(pca_real), "syn": round_nested(syn)},
            "ld_syn": round_nested(ld_real * final_pcc
                                    + RNG.normal(0, 0.02, (W, W))),
        },
        "runs": runs,
    }


# --------------------------------------------------------------------------
# Figs 3-5 supporting data
# --------------------------------------------------------------------------
def comparison_points():
    # (dataset, generator, pcc_ld, privacy_gain) -- shaped after Fig 3 / text
    rows = [
        ("MGP", "frequency", 0.04, 0.45), ("MGP", "shuffling", 0.06, 0.40),
        ("MGP", "rbm", 0.42, 0.58), ("MGP", "reshape", 0.30, 0.18),
        ("MGP", "wgan_gp", 0.57, 0.72),
        ("HapMap3", "frequency", 0.05, 0.92), ("HapMap3", "shuffling", 0.08, 0.50),
        ("HapMap3", "rbm", 0.60, 0.66), ("HapMap3", "reshape", 0.72, 0.60),
        ("HapMap3", "wgan_gp", 0.86, 0.94),
        ("1kG_Chr22", "frequency", 0.07, 0.80), ("1kG_Chr22", "shuffling", 0.10, 0.98),
        ("1kG_Chr22", "rbm", 0.55, 0.60), ("1kG_Chr22", "reshape", 0.65, 0.55),
        ("1kG_Chr22", "wgan_gp", 0.71, 0.82),
    ]
    return [{"dataset": d, "generator": g, "pcc_ld": p, "privacy_gain": pr}
            for (d, g, p, pr) in rows]


def maf_fidelity():
    out = []
    specs = [("real", 0.0, False), ("frequency", 0.004, False),
             ("shuffling", 0.0, False), ("wgan_gp", 0.008, False),
             ("rbm", 0.036, False), ("reshape", 0.026, True)]
    for gen, mad, stairs in specs:
        gt = RNG.uniform(0, 0.5, 350)
        if stairs:  # discretization artifact
            gen_v = np.round(gt / 0.05) * 0.05 + RNG.normal(0, mad, gt.size)
        else:
            gen_v = gt + RNG.normal(0, mad if mad > 0 else 1e-4, gt.size)
        gen_v = np.clip(gen_v, 0, 0.5)
        pts = [[r3(a), r3(b)] for a, b in zip(gt, gen_v)]
        out.append({"dataset": "MGP", "generator": gen, "mad": mad, "points": pts})
    return out


def consistency():
    samples = [{"name": f"Syn{k}",
                "pcc_ld": r3(RNG.uniform(0.60, 0.63)),
                "privacy_gain": r3(RNG.uniform(0.89, 0.91))} for k in range(1, 6)]
    return [{"dataset": "MGP", "generator": "wgan_gp", "samples": samples}]


def main():
    data = {
        "meta": {
            "thresholds": THRESH,
            "datasets": ["MGP", "HapMap3", "1kG_Chr22"],
            "generators": ["frequency", "shuffling", "rbm", "reshape", "wgan_gp"],
            "note": "PLACEHOLDER data generated by tools/make_sample_data.py",
        },
        "trajectories": [
            mgp_wgan_trajectory(),
            static_trajectory("HapMap3", 120, 0.86, 0.94),
            static_trajectory("1kG_Chr22", 120, 0.71, 0.82),
        ],
        "comparison": comparison_points(),
        "maf_fidelity": maf_fidelity(),
        "consistency": consistency(),
    }

    # sanity: per-run min(privacy_per_individual) == privacy_gain (MGP showcase)
    for run in data["trajectories"][0]["runs"]:
        assert abs(min(run["privacy_per_individual"]) - run["privacy_gain"]) < 1e-6, \
            f"invariant broken at run {run['i']}"

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    size_kb = os.path.getsize(OUT) / 1024
    print(f"wrote {OUT}  ({size_kb:.0f} KB)")
    print(f"  MGP runs: {len(data['trajectories'][0]['runs'])}, best_run={BEST_RUN}")
    print(f"  invariant min(privacy_per_individual)==privacy_gain: OK")


if __name__ == "__main__":
    main()
