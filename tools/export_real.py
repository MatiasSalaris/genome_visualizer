#!/usr/bin/env python3
"""
export_real.py  --  Build data/runs.json from the REAL pipeline outputs.

What is real right now (no genotype matrices needed):
  * The MGP / WGAN timeline -- per-run metrics and the rollback-tree decisions --
    come straight from  resources/data/Visualize/wgan_raw_2.csv  using the exact
    rollback logic in  rollback_tree.ipynb  (best-so-far anchored on LD_PCC; a run
    that does not beat the anchor's LD_PCC branches off / is rolled back to it).

What is still illustrative until the .npy matrices arrive:
  * The matrix centerpiece arrays (privacy_per_individual, pca_syn, weakest_link,
    ld_syn) are synthesized FROM THE REAL per-run metrics so the animation is
    truthful in shape, but they are not computed from genotypes yet. They are
    replaced with real values when you pass --matrices <dir> (see load_matrices).
  * HapMap3 / 1kG_Chr22 trajectories and the Figs 3-5 panels remain illustrative
    (the CSV only covers MGP / WGAN).

meta.note and meta.matrices record which path produced the file.

Usage:
  python tools/export_real.py
  python tools/export_real.py --matrices <dir-with-npy>   # once matrices exist
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so `import make_sample_data` works from any cwd

# Reuse the (real-metric-driven) matrix synthesizers and the illustrative
# static/Figs helpers from the placeholder generator.
import make_sample_data as ph

CSV = os.path.join(HERE, "..", "resources", "data", "Visualize", "wgan_raw_2.csv")
OUT = os.path.join(HERE, "..", "data", "runs.json")

THRESH = {"privacy": 0.80, "mad_maf": 0.15, "pcc_ld": 0.35}

# CSV column -> schema metric.  MAF_AAD is a PERCENT in the log; the schema/
# threshold use a fraction, so divide by 100.
def read_csv_runs(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Approach"].strip().lower() != "wgan":
                continue
            rows.append({
                "i": int(r["run"]),
                "ks": float(r["KS Score (D-stat)"]),
                "mad_maf": float(r["MAF_AAD (%)"]) / 100.0,
                "pcc_ld": float(r["LD_PCC"]),
                "mse_ld": float(r["LD_MSE"]),
                "privacy_gain": float(r["Min Privacy Gain"]),
                "gen_time": float(r["Generation Time (s)"]),
            })
    rows.sort(key=lambda d: d["i"])
    return rows


def rollback_tree(rows, value="pcc_ld"):
    """rollback_tree.ipynb logic: a run becomes the new best-so-far anchor when
    its LD_PCC >= the current anchor's; otherwise it branches off (is rolled back
    to) the anchor. Returns per-run (status, is_best_so_far, rollback_to)."""
    anchor = 0  # index into rows
    out = []
    for k, r in enumerate(rows):
        if k == 0:
            out.append(("accepted", True, None))
            anchor = 0
            continue
        if r[value] >= rows[anchor][value]:
            out.append(("accepted", True, None))
            anchor = k
        else:
            out.append(("rejected", False, rows[anchor]["i"]))
    return out


# ==========================================================================
# Real genotype matrices (.npy) -- wired but optional. Expected layout:
#   <dir>/real.npy                 [n_ind, n_var]   the real cohort D
#   <dir>/syn_run<i>.npy           [n_ind, n_var]   candidate for run i (optional)
#   <dir>/syn_final.npy            [n_ind, n_var]   D_bsf (falls back to best run)
# Only aggregate Min Privacy Gain exists in the logs, so per-individual privacy
# is a Hamming nearest-neighbour proxy; privacy_gain on the timeline stays the
# logged value and the proxy is rescaled so its minimum matches it (keeps the
# View-1 column-min == timeline-PG invariant).
# ==========================================================================
def load_matrices(mdir):
    if not mdir:
        return None
    real_p = os.path.join(mdir, "real.npy")
    if not os.path.exists(real_p):
        raise FileNotFoundError(f"{real_p} not found")
    real = np.load(real_p)
    return {"dir": mdir, "real": real}


def hamming_nn(real, syn):
    real = real.astype(np.int16); syn = syn.astype(np.int16)
    out = np.empty(syn.shape[0])
    for k in range(syn.shape[0]):
        out[k] = (real != syn[k]).mean(axis=1).min()
    return out


def rescaled_proxy(real, syn, pg):
    """Per-individual privacy proxy in [0,1] whose MINIMUM equals the logged pg."""
    raw = hamming_nn(real, syn)            # bigger = safer
    lo = raw.min()
    if raw.max() - lo < 1e-9:
        v = np.full_like(raw, pg)
    else:
        # map [lo, max] -> [pg, 1] so min == pg
        v = pg + (raw - lo) * (1.0 - pg) / (raw.max() - lo)
    return np.clip(v, 0, 1)


def ld_window_idx(n_var):
    return np.linspace(0, n_var - 1, min(ph.W, n_var)).astype(int)


def real_matrix_run(mats, run_i, pcc, pg, ld_idx):
    """Compute real matrix arrays for one run; None if its candidate isn't saved."""
    p = os.path.join(mats["dir"], f"syn_run{run_i}.npy")
    if not os.path.exists(p):
        return None
    syn = np.load(p)
    real = mats["real"]
    ppi = rescaled_proxy(real, syn, pg)
    from sklearn.decomposition import PCA
    pca = mats.setdefault("_pca", PCA(n_components=2, random_state=0).fit(real.astype(float)))
    t = int(np.argmin(ppi))
    j = int((real.astype(np.int16) != syn[t].astype(np.int16)).mean(axis=1).argmin())
    return {
        "privacy_gain": ph.r3(ppi.min()),
        "privacy_per_individual": [ph.r3(v) for v in ppi],
        "pca_syn": ph.round_nested(pca.transform(syn.astype(float))),
        "weakest_link": {
            "syn_genotypes": [int(v) for v in syn[t, ld_idx[:ph.SPOT_W]]],
            "real_genotypes": [int(v) for v in real[j, ld_idx[:ph.SPOT_W]]],
            "privacy_score": ph.r3(ppi[t]),
        },
        "ld_syn": ph.round_nested(_ld(syn, ld_idx)),
    }


def _ld(mat, idx):
    sub = mat[:, idx].astype(float)
    std = sub.std(axis=0); std[std == 0] = 1.0
    z = (sub - sub.mean(axis=0)) / std
    return np.clip((z.T @ z) / sub.shape[0], 0, 1) ** 2


# ==========================================================================
def build_mgp(rows, mats):
    decisions = rollback_tree(rows, "pcc_ld")
    best_run = next(r["i"] for r, (_, b, _) in zip(rows, decisions)
                    if b and r["pcc_ld"] == max(x["pcc_ld"] for x in rows))

    runs = []
    used_real = False
    for r, (status, is_best, rb) in zip(rows, decisions):
        pcc, pg = r["pcc_ld"], r["privacy_gain"]
        rec = {
            "i": r["i"],
            "metrics": {"mad_maf": ph.r3(r["mad_maf"]), "pcc_ld": ph.r3(pcc),
                        "mse_ld": ph.r3(r["mse_ld"]), "ks": ph.r3(r["ks"])},
            "privacy_gain": ph.r3(pg),
            "status": status,
            # only the finally-returned checkpoint is flagged BEST; the earlier
            # anchors are plain "accepted / new best-so-far at the time".
            "is_best_so_far": (r["i"] == best_run),
            "rollback_to": rb,
            "reject_reason": None if status == "accepted" else "utility_below",
        }
        real_arrays = None
        if mats is not None:
            ld_idx = ld_window_idx(mats["real"].shape[1])
            real_arrays = real_matrix_run(mats, r["i"], pcc, pg, ld_idx)
        if real_arrays is not None:
            used_real = True
            rec["privacy_gain"] = real_arrays["privacy_gain"]
            rec["privacy_per_individual"] = real_arrays["privacy_per_individual"]
            rec["pca_syn"] = real_arrays["pca_syn"]
            rec["weakest_link"] = real_arrays["weakest_link"]
            rec["ld_syn"] = real_arrays["ld_syn"]
        else:
            # illustrative arrays, driven by the REAL per-run metrics
            rec["privacy_per_individual"] = [ph.r3(v) for v in ph.privacy_vector(pg)]
            rec["pca_syn"] = ph.round_nested(ph.syn_pca_for(pcc, pg)[0])
            rec["weakest_link"] = ph.weakest_link_for(pg)
            rec["ld_syn"] = ph.round_nested(ph.syn_ld_for(pcc))
        runs.append(rec)

    best = next(r for r in rows if r["i"] == best_run)
    final = {
        "metrics": {"mad_maf": ph.r3(best["mad_maf"]), "pcc_ld": ph.r3(best["pcc_ld"]),
                    "mse_ld": ph.r3(best["mse_ld"]), "ks": ph.r3(best["ks"])},
        "privacy_gain": ph.r3(best["privacy_gain"]),
        "privacy_per_individual": next(rr["privacy_per_individual"]
                                       for rr in runs if rr["i"] == best_run),
        "pca": {"real": ph.round_nested(ph.PCA_REAL),
                "syn": next(rr["pca_syn"] for rr in runs if rr["i"] == best_run)},
        "ld_syn": next(rr["ld_syn"] for rr in runs if rr["i"] == best_run),
    }
    if mats is not None and "_pca" in mats:
        final["pca"]["real"] = ph.round_nested(mats["_pca"].transform(mats["real"].astype(float)))

    n_ind = mats["real"].shape[0] if mats is not None else ph.N_IND
    traj = {
        "dataset": "MGP", "generator": "wgan_gp", "metric_focus": "pcc_ld",
        "best_run": best_run,
        "individual_ids": [f"s{k}" for k in range(n_ind)],
        "ld_window": {"variants": [f"rs{1000 + k}" for k in range(ph.W)],
                      "ld_real": ph.round_nested(ph.LD_REAL)},
        "final": final, "runs": runs,
    }
    return traj, best_run, used_real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrices", default=None,
                    help="dir with real.npy / syn_run<i>.npy / syn_final.npy")
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    rows = read_csv_runs(args.csv)
    mats = load_matrices(args.matrices)
    mgp, best_run, used_real = build_mgp(rows, mats)

    matrices_state = "real" if used_real else "illustrative"
    note = ("MGP/WGAN timeline is REAL (from wgan_raw_2.csv, LD_PCC rollback tree). "
            f"Matrix views: {matrices_state}. "
            "Figs 3-5 are illustrative pending real data.")

    # Only MGP is real; the fabricated HapMap3 / 1kG_Chr22 datasets are dropped,
    # including their rows in the Fig-3 comparison.
    comparison = [c for c in ph.comparison_points() if c["dataset"] == "MGP"]

    data = {
        "meta": {
            "thresholds": THRESH,
            "datasets": ["MGP"],
            "generators": ["frequency", "shuffling", "rbm", "reshape", "wgan_gp"],
            "matrices": matrices_state,
            "note": note,
        },
        "trajectories": [
            mgp,
        ],
        "comparison": comparison,
        "maf_fidelity": ph.maf_fidelity(),
        "consistency": ph.consistency(),
    }

    # invariant: per-run min(privacy_per_individual) == privacy_gain
    for run in mgp["runs"]:
        assert abs(min(run["privacy_per_individual"]) - run["privacy_gain"]) < 1e-3, \
            f"invariant broken at run {run['i']}"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    kb = os.path.getsize(args.out) / 1024
    print(f"wrote {args.out} ({kb:.0f} KB)")
    print(f"  MGP runs: {len(mgp['runs'])} (real CSV), best_run={best_run}")
    print(f"  rollback anchors (accepted): "
          f"{[r['i'] for r in mgp['runs'] if r['status'] == 'accepted']}")
    print(f"  matrix views: {matrices_state}")


if __name__ == "__main__":
    main()
