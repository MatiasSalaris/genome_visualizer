#!/usr/bin/env python3
"""
export_runs.py  --  Convert the pipeline's per-run logs into data/runs.json
for the web visualizer.

This is the REAL exporter (tools/make_sample_data.py only fabricates placeholder
data). It is intentionally written as a template: wire the `load_*` functions to
wherever your meta-algorithm writes its logs and saved genotype matrices, then
run it. The site never touches raw genotype data — this script is the only place
that does.

Expected inputs (adapt paths/format to your pipeline):
  * a per-(dataset, generator) run log with, for each iteration i:
      - utility metrics: mad_maf, pcc_ld, mse_ld, ks
      - privacy: either per-individual p(t)  (preferred), or aggregate PG
      - the accept/reject/rollback decision and reason
  * the real genotype matrix D and each candidate synthetic matrix D_i
    (samples x variants), to compute PCA, LD windows, and weakest-link records.

Output: data/runs.json  (schema documented in the plan / README).

Usage:
  python tools/export_runs.py --logs <dir> --out data/runs.json
"""
import argparse
import json
import os

import numpy as np

# Optional heavy deps are imported lazily inside functions so the script can be
# read/linted without them installed.

W = 100          # LD window size (variants) -- keep modest for payload size
SPOT_W = 40      # weakest-link spotlight window
NEAR_DUP_EPS = None  # set in PC-space units, or None to auto (5th percentile of real NN dist)


# ==========================================================================
# 1. Wire these to your pipeline
# ==========================================================================
def load_run_log(logs_dir, dataset, generator):
    """Return a list of per-run dicts. Each dict must contain at least:
        i (int), metrics{mad_maf,pcc_ld,mse_ld,ks}, status, rollback_to,
        reject_reason, is_best_so_far,
      and ONE of:
        privacy_per_individual : list[float]  (= 1 - p(t))   [preferred]
        privacy_gain           : float                        [fallback]
    TODO: implement for your log format (CSV / JSON / pickle).
    """
    raise NotImplementedError("Wire load_run_log() to your pipeline's logs")


def load_real_matrix(logs_dir, dataset):
    """Return the real genotype matrix as np.ndarray [n_samples, n_variants]."""
    raise NotImplementedError("Wire load_real_matrix() to your dataset")


def load_candidate_matrix(logs_dir, dataset, generator, i):
    """Return the synthetic matrix for run i, or None if not saved.
    If candidates aren't persisted per run, return only the final one and the
    exporter will emit a final-only (static) trajectory."""
    return None


# ==========================================================================
# 2. Derived quantities (generic; usually no need to change)
# ==========================================================================
def fit_pca(real):
    from sklearn.decomposition import PCA
    p = PCA(n_components=2, random_state=0).fit(real.astype(float))
    return p


def hamming_nn_privacy(real, syn):
    """Fallback per-individual privacy proxy when p(t) is unavailable:
    1 - (max similarity to any real record) = normalized Hamming distance to the
    nearest real record. Higher = more different = safer."""
    real = real.astype(np.int16)
    syn = syn.astype(np.int16)
    out = np.empty(syn.shape[0])
    for k in range(syn.shape[0]):
        # fraction of loci that differ from the closest real record
        diff = (real != syn[k]).mean(axis=1)
        out[k] = diff.min()  # nearest neighbour -> smallest difference
    return out  # in [0,1]; this IS 1 - similarity, i.e. a privacy-style score


def weakest_link(real, syn, priv_per_ind):
    """Most vulnerable synthetic individual + its nearest real record (windowed)."""
    t = int(np.argmin(priv_per_ind))
    diff = (real.astype(np.int16) != syn[t].astype(np.int16)).mean(axis=1)
    j = int(np.argmin(diff))
    return {
        "syn_genotypes": [int(v) for v in syn[t, :SPOT_W]],
        "real_genotypes": [int(v) for v in real[j, :SPOT_W]],
        "privacy_score": round(float(priv_per_ind[t]), 3),
    }


def ld_matrix(mat, idx):
    """r^2 LD matrix over a fixed variant window (Pearson^2)."""
    sub = mat[:, idx].astype(float)
    # guard zero-variance columns
    std = sub.std(axis=0)
    std[std == 0] = 1.0
    z = (sub - sub.mean(axis=0)) / std
    r = (z.T @ z) / sub.shape[0]
    return np.clip(r ** 2, 0, 1)


def r3(x):
    return round(float(x), 3)


def round_nested(a):
    return [[r3(v) for v in row] for row in np.asarray(a)]


# ==========================================================================
# 3. Build a trajectory
# ==========================================================================
def build_trajectory(logs_dir, dataset, generator, animate, ld_idx_cache):
    runs_in = load_run_log(logs_dir, dataset, generator)
    real = load_real_matrix(logs_dir, dataset)
    n_var = real.shape[1]
    ld_idx = ld_idx_cache.setdefault(
        dataset, np.linspace(0, n_var - 1, min(W, n_var)).astype(int))
    pca = fit_pca(real)
    ld_real = ld_matrix(real, ld_idx)

    have_ptr = "privacy_per_individual" in runs_in[0]
    print(f"[{dataset}/{generator}] per-individual p(t): "
          f"{'present' if have_ptr else 'absent -> Hamming-NN proxy'}; "
          f"animate={animate}")

    out_runs = []
    best_run = None
    final_syn = None
    for r in runs_in:
        i = r["i"]
        if r.get("is_best_so_far"):
            best_run = i
        rec = {
            "i": i,
            "metrics": {k: r3(r["metrics"][k]) for k in ("mad_maf", "pcc_ld", "mse_ld", "ks")},
            "status": r["status"],
            "is_best_so_far": bool(r.get("is_best_so_far")),
            "rollback_to": r.get("rollback_to"),
            "reject_reason": r.get("reject_reason"),
        }
        syn = load_candidate_matrix(logs_dir, dataset, generator, i)
        if have_ptr:
            ppi = np.asarray(r["privacy_per_individual"], float)
        elif syn is not None:
            ppi = hamming_nn_privacy(real, syn)
        else:
            ppi = None
        rec["privacy_gain"] = r3(ppi.min()) if ppi is not None else r3(r["privacy_gain"])

        if animate and syn is not None:
            rec["privacy_per_individual"] = [r3(v) for v in ppi]
            rec["pca_syn"] = round_nested(pca.transform(syn.astype(float)))
            rec["weakest_link"] = weakest_link(real, syn, ppi)
            rec["ld_syn"] = round_nested(ld_matrix(syn, ld_idx))
        if r.get("is_best_so_far") and syn is not None:
            final_syn = syn
        out_runs.append(rec)

    if final_syn is None:
        final_syn = load_candidate_matrix(logs_dir, dataset, generator, best_run)
    fin_ppi = (hamming_nn_privacy(real, final_syn) if final_syn is not None else None)
    final = {
        "metrics": out_runs[best_run - 1]["metrics"] if best_run else out_runs[-1]["metrics"],
        "privacy_gain": r3(fin_ppi.min()) if fin_ppi is not None else out_runs[-1]["privacy_gain"],
        "privacy_per_individual": [r3(v) for v in fin_ppi] if fin_ppi is not None else [],
        "pca": {
            "real": round_nested(pca.transform(real.astype(float))),
            "syn": round_nested(pca.transform(final_syn.astype(float))) if final_syn is not None else [],
        },
        "ld_syn": round_nested(ld_matrix(final_syn, ld_idx)) if final_syn is not None
                   else round_nested(ld_real),
    }

    return {
        "dataset": dataset,
        "generator": generator,
        "metric_focus": "pcc_ld",
        "best_run": best_run or out_runs[-1]["i"],
        "individual_ids": [f"s{k}" for k in range(real.shape[0])],
        "ld_window": {"variants": [f"v{int(j)}" for j in ld_idx],
                       "ld_real": round_nested(ld_real)},
        "final": final,
        "runs": out_runs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="directory with pipeline logs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "runs.json"))
    ap.add_argument("--animate", nargs="*", default=["MGP:wgan_gp"],
                    help="dataset:generator pairs to export with full per-run arrays")
    args = ap.parse_args()

    animate_set = set(args.animate)
    thresholds = {"privacy": 0.80, "mad_maf": 0.15, "pcc_ld": 0.35}

    # TODO: enumerate the (dataset, generator) pairs your logs contain.
    pairs = [("MGP", "wgan_gp"), ("HapMap3", "wgan_gp"), ("1kG_Chr22", "wgan_gp")]

    ld_idx_cache = {}
    trajectories = []
    for d, g in pairs:
        animate = f"{d}:{g}" in animate_set
        trajectories.append(build_trajectory(args.logs, d, g, animate, ld_idx_cache))

    data = {
        "meta": {"thresholds": thresholds,
                  "datasets": ["MGP", "HapMap3", "1kG_Chr22"],
                  "generators": ["frequency", "shuffling", "rbm", "reshape", "wgan_gp"]},
        "trajectories": trajectories,
        # TODO: fill these from your comparison/MAF/consistency experiments
        "comparison": [],
        "maf_fidelity": [],
        "consistency": [],
    }

    # sanity check: min(privacy_per_individual) == privacy_gain for animated runs
    for tr in trajectories:
        for run in tr["runs"]:
            if "privacy_per_individual" in run:
                assert abs(min(run["privacy_per_individual"]) - run["privacy_gain"]) < 1e-3, \
                    f"{tr['dataset']}/{tr['generator']} run {run['i']}: PG != column min"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
