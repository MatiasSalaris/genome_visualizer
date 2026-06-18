# Interactive Representation of the Adaptive Optimization
### Companion artifact for *Balancing Privacy and Utility in Synthetic Genotype Data Generation by Adaptive Optimization*

## The idea in one sentence
A small, static **website** that replays the meta-algorithm run-by-run — press
**Play** and watch each candidate synthetic dataset be **accepted, rejected, or
rolled back** — and makes visible the paper's central claim: the **final**
synthetic dataset is *different enough* from the real input (privacy preserved)
**while many intermediate candidates were not**, yet structure (LD) is retained.

It is a *paper artifact*: reproducible, no backend, deployable to a permanent
GitHub Pages URL that can be cited from the paper — but dynamic on the front end.

## What the viewer sees
The screen is split: an **optimization timeline** on top, and a **tabbed matrix
view** below, both driven by one shared Play/Pause/scrub clock.

1. **Optimization timeline** — Privacy Gain and a utility metric (LD_PCC / MAF)
   versus run number, with the accept/reject decisions and **rollback arrows**
   drawn exactly from the run log. A side card compares the current candidate to
   the finally-returned model.

2. **The two-matrix centerpiece** — the heart of the "matrix with colors" idea:
   - **Privacy matrix** (*"different enough from the input?"*) — an
     Individual × Run heatmap of each synthetic record's privacy score `1 − p(t)`
     (red = a near-copy of a real individual, green = safe). **The minimum of each
     column is exactly that run's Privacy Gain on the timeline.** A weakest-link
     *spotlight* shows the single most vulnerable synthetic record beside its
     nearest real record, mismatching loci highlighted.
   - **LD matrix** (*"structure preserved?"*) — the variant × variant Linkage
     Disequilibrium heatmap (Real | Candidate | Final + difference). The
     difference panel darkens as the candidate's LD structure converges to real.
   - **PCA overlay** — real cohort (grey) and the current synthetic cohort in the
     same plane; red halos flag near-duplicates.

   The point of using **two** matrices: the LD matrix alone *cannot* show privacy
   — a dataset that simply copied real records would reproduce LD perfectly. The
   privacy matrix supplies the half that LD cannot. Together they make the full
   privacy-vs-utility argument visible.

## What is real today vs. pending
- **Real now:** the entire **MGP / WGAN-GP timeline** — every run's metrics
  (KS, MAF_AAD, LD_PCC, LD_MSE, Min Privacy Gain) and the **rollback-tree logic**
  (best-so-far anchored on LD_PCC; a run that doesn't beat the anchor branches off
  it) come directly from the experiment log `wgan_raw_2.csv`. The optimization
  recovers `best_run = 16` (LD_PCC 0.62, Privacy Gain 0.90).
- **Pending:** the matrix views currently animate on *illustrative* arrays shaped
  by the real per-run metrics, clearly labelled as such in the UI. They become
  fully real the moment the saved genotype matrices (`.npy`: real cohort + per-run
  candidates) are dropped in — a single export command computes the real
  per-individual privacy, PCA, LD windows and weakest-link records offline. The
  website itself never touches raw genotypes.

## Why this is the right form for the paper
- **Reproducible & permanent:** one static folder, one JSON data file, citable URL.
- **Faithful:** the timeline is generated from the actual run log; an explicit
  invariant ties the privacy matrix to the Privacy Gain curve.
- **Pedagogical:** it turns four abstract metrics and a rollback rule into a
  story a reader can *watch*, which is exactly what a representation section adds
  over the static figures already in the paper.

## Status
The site is built and runs end-to-end (timeline, privacy matrix + spotlight, LD
matrix, PCA overlay, and interactive versions of Figs 3–5). Remaining work: wire
the real `.npy` genotype matrices, draft the paper's "Interactive Representation"
subsection, and deploy to GitHub Pages.
