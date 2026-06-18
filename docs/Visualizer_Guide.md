# Visualizer Guide — what every section shows, in depth

Companion to the paper *Balancing Privacy and Utility in Synthetic Genotype Data
Generation by Adaptive Optimization*. This document walks through **every panel,
control, and tab** of the interactive site: what it plots, how to read it, and
how it maps back to the meta-algorithm (Algorithm 1) and the paper's metrics.

> **One mental model.** The meta-algorithm produces a *sequence of candidate
> synthetic datasets*. Each is scored on **privacy** (weakest-link Privacy Gain,
> `PG = min_t (1 − p(t))`) and **utility** (`MAD_MAF`, `PCC_LD`, `MSE_LD`, `KS`),
> then **accepted / rejected / rolled back**. The whole site is one **clock**
> sweeping over that sequence — every panel shows the *same run* at the *same
> moment in time*.

---

## 0. Global layout & the shared clock

The page has three persistent regions plus a tab strip:

```
┌───────────────────────────── Header: selectors + metric toggle ─────────────┐
├──────────────── Optimization timeline ───────────────┬── Candidate vs Final ┤
│  (PG + utility vs run, thresholds, rollback arrows)   │  (delta card)        │
├──────────────────────── Tab strip ──────────────────────────────────────────┤
│  Active tab body (Privacy matrix / LD matrix / PCA / Figs 3–5)               │
└──────────────────────────────────────────────────────────────────────────────┘
```

Every animated panel is subscribed to **one animation clock** (`js/animation.js`).
When the clock is at run index *t*, the timeline, the privacy matrix column, the
LD candidate panel, the PCA synthetic cloud, and the spotlight **all show run *t*
simultaneously**. Play, Pause, Reset, step, scrub, and dataset/metric switches all
go through this single state object, so the views can never drift out of sync.

A small note line under the header records the **data provenance** (which views
are real vs. illustrative — see §8).

---

## 1. Header — selectors and the utility-metric toggle

- **Dataset** (`MGP`, `HapMap3`, `1kG_Chr22`) — picks which experiment to replay.
  **MGP / WGAN-GP is the fully-animated showcase** (80 individuals, small enough to
  animate every run). The two larger datasets are shown as *final-vs-real* static
  panels with a scalar timeline (their matrices are too large to ship per-run).
- **Generator** (`frequency`, `shuffling`, `rbm`, `reshape`, `wgan_gp`) — selects
  the generative model whose run history is replayed. WGAN-GP is the default.
- **Utility metric toggle** (`MAD_MAF` ↔ `PCC_LD`) — switches which utility metric
  is drawn on the timeline and used in the candidate-vs-final comparison. `PCC_LD`
  (LD correlation, *higher is better*) is the headline utility metric; `MAD_MAF`
  (mean absolute difference of minor-allele frequencies, *lower is better*) is the
  alternative.

Switching any selector reloads the clock at run 1 and resizes the active panel.

---

## 2. Optimization timeline (top-left)

**What it plots.** Two series versus **run number**:
- **Privacy Gain** (orange line) — the run's `PG = min_t (1 − p(t))`.
- the selected **utility metric** (blue line) — `PCC_LD` or `MAD_MAF`.

Two dashed **threshold lines** are drawn: the privacy threshold (default `0.80`)
and the utility threshold (`PCC_LD ≥ 0.35`, or the `MAD_MAF` bound). They are the
acceptance criteria the algorithm checks each run.

**How to read the markers.** Each run is a marker, coloured and shaped by its
Algorithm-1 status:

| Status | Marker | Colour | Meaning |
|---|---|---|---|
| **accepted** | filled circle | green | passed thresholds and **improved** the best-so-far → new checkpoint |
| **rejected** | open circle | red | violated a criterion → **rolled back** to the previous best |
| **stagnant** | filled circle | yellow | valid but **no improvement** → held, not adopted |

The **current run** is drawn larger so you can see where the clock is.

**Rollback arrows.** For every rejected run, a red arrow is drawn from that run
back to the run it was **rolled back to** (`rollback_to`). This is the visual
signature of the adaptive loop: the trajectory repeatedly probes forward, fails,
and snaps back to the last good checkpoint. For the MGP/WGAN run this reproduces
the real **rollback tree**: best-so-far is anchored on `PCC_LD`, and any run that
fails to beat the anchor's `PCC_LD` branches off it. (Real anchors:
runs 1, 2, 3, 5, 6, 10, 13, 16; **run 16** is the finally-returned model.)

**Build-up animation.** On Play the curve *grows* one run at a time rather than
showing the whole series at once, so the optimization reads as a process.

**Playback controls.** ▶ Play / ⏸ Pause / ↺ Reset, single-step back/forward, a
**speed** slider, and a **scrub** slider to jump to any run (scrubbing pauses
playback). All drive the shared clock, so every other panel follows.

---

## 3. Candidate vs. Final card (top-right)

A compact table comparing the **current candidate** to the **finally-returned
model** (`M{best_run}`, i.e. M16 for MGP/WGAN) on four quantities: `PCC_LD`,
`Privacy`, `MAD_MAF`, `KS`. Each row shows the candidate value, the final value,
and an arrow (▲/▼/=) coloured green/red by whether the candidate is *better or
worse than the final* (direction-aware: higher is better for `PCC_LD`/privacy,
lower for `MAD_MAF`/`KS`).

Below the table, a **status line** spells out the decision for the current run:
- `★ BEST checkpoint — returned as M16` (only on the finally-returned run),
- `✓ ACCEPTED — new best-so-far`,
- `✗ REJECTED — utility < last accepted → rolled back to run N`, or
- `… valid but no improvement (held)`.

This is where the per-run *story* is narrated in words alongside the curve.

---

## 4. Tab — **Privacy matrix** (the "different enough from the input?" half)

This is the centerpiece for the **privacy** argument. It has two stacked parts.

### 4a. Individual × Run privacy heatmap
- **Rows** = synthetic individuals, **sorted by vulnerability** (most-at-risk at
  top, safest at bottom — using the final model's per-individual scores).
- **Columns** = run index, **revealed left-to-right as the clock advances**.
- **Cell colour** = that individual's privacy score `1 − p(t)` at that run, on a
  red→yellow→green scale (`zmin 0.4`, `zmax 1.0`):
  - **red** = the synthetic record is *close to a real individual* (memorized /
    leaking — "not different enough"),
  - **green** = far from every real record (safe — "different enough").

**The key invariant.** The **minimum of each column is exactly that run's Privacy
Gain** plotted on the timeline above. So the orange PG curve *is* the column-wise
floor of this heatmap — they are two views of the same number. A red **✕ marker**
sits on any column whose weakest individual falls **below the privacy threshold**;
those are precisely the columns the algorithm rolls back.

**The story it tells on Play.** Early/failed candidates show dark cells (some
individuals sit too close to a real record); the **final column is uniformly
bright** — every synthetic individual, including the worst case, is far enough
from the real cohort.

### 4b. Weakest-link spotlight (beneath the heatmap)
Zooms from the aggregate field to a **single concrete record**: the *most
vulnerable* synthetic individual of the current run (the `argmin` that sets `PG`)
shown as a row of coloured genotype cells, **directly above its nearest real
record**. Cells that **differ are outlined**; a caption reports the privacy score
and the mismatch count/percentage, labelled:
- `near-copy → leak` (red) when **< 25%** of loci differ — a memorizing candidate,
- `different enough` (green) otherwise.

This is the literal, cell-level payoff of the abstract `PG` metric — the single
most convincing image that the final model does **not** memorize individuals.

---

## 5. Tab — **LD matrix** (the "structure preserved?" half)

The **utility** matrix: pairwise **Linkage Disequilibrium** (`r²`) over a fixed
window of variants, as a variant × variant heatmap. Real human populations show a
characteristic **block-diagonal** pattern (haplotype blocks); a good synthetic
dataset must reproduce it. The tab is a **2 × 2 grid**:

```
   Real            Candidate (current run)
   Final           |Real − Synthetic|  (difference)
```

- **Real / Candidate / Final** use a dark→orange→gold scale (`r²` from 0 to 1).
  The **Candidate** panel *morphs as the clock advances*; **Final** is fixed.
- The **Difference** panel `|LD_real − LD_syn|` uses a dark→red scale (`zmax 0.5`)
  and reports its **mean** in the title. It **darkens as the candidate's LD
  structure converges** to real; a structure-destroying candidate (e.g. a naive
  frequency/shuffling model) lights it up red.

**Why two matrices and not just this one.** The LD matrix *cannot* show privacy:
a dataset that simply **copied** real records would reproduce LD perfectly and
look ideal here. That is exactly why the privacy matrix (§4) is required — the LD
matrix is the utility half, the privacy matrix is the privacy half, and the
final model has to win **both** (LD difference dark **and** privacy matrix green).

---

## 6. Tab — **PCA overlay** (the intuition picture)

A 2-component PCA fit on the **real** genotype matrix; individuals are points in
that plane. Two clouds in the same axes:
- **Real cohort** — grey, fixed.
- **Synthetic cohort of the current run** — blue, animated.

It reads **utility and privacy at once**:
- **Utility cue** — the synthetic cloud should *cover the same region/shape* as
  the grey cloud (population structure preserved).
- **Privacy cue** — synthetic points should **not land on top of** real points.
  Any synthetic point within a small radius (`ε = 0.12` in PC space) of a real
  point gets a **red halo** = a near-duplicate (the thing `PG` penalizes).

Across runs you see the failure modes directly: candidates that **sit on the real
points** (memorize → privacy fail, red halos) or **fly off the cloud** (diverge →
utility fail), versus the **final** which settles into *same shape, different
points* — well-covered, no halos.

---

## 7. Tabs — **Figs 3–5** (the paper's summary figures, interactive)

These do not animate with the clock; they render the cross-condition summaries.

- **Privacy–Utility (Fig 3)** — three side-by-side scatter facets (one per
  dataset). Each point is a **generator**: x = utility (`PCC_LD`), y = `Privacy
  Gain`. Reads the privacy-utility trade-off at a glance — the **top-right** is the
  desirable corner (high utility *and* high privacy); WGAN-GP sits closest to it,
  while frequency/shuffling collapse on utility and reshape on privacy.
- **MAF fidelity (Fig 4)** — small-multiples, one panel per generator: real MAF
  (x) vs. synthetic MAF (y) with the `y = x` diagonal. Points hugging the diagonal
  = faithful allele frequencies; the panel title reports the **MAD**. The reshape
  generator's discretization artifact shows as a staircase off the diagonal.
- **Consistency (Fig 5)** — grouped bars over several independent synthetic draws
  from the same final model: `PCC_LD` (blue) and `Privacy Gain` (orange) per draw.
  Tight, similar bars = the result is **stable across samples**, not a lucky run.

---

## 8. What is real vs. illustrative (data provenance)

The site reads a single file, `data/runs.json`, produced by `tools/export_real.py`.

- **Real now** — the entire **MGP / WGAN-GP timeline**: every run's metrics (KS,
  MAF_AAD, LD_PCC, LD_MSE, Min Privacy Gain) and the **rollback-tree decisions**
  come straight from the experiment log `wgan_raw_2.csv` (29 runs; the
  best-so-far / rollback logic is the one in `rollback_tree.ipynb`). The
  optimization recovers **best_run = 16** (LD_PCC 0.62, Privacy Gain 0.90).
- **Illustrative (pending real genotype data)** — the **matrix-centerpiece arrays**
  (privacy matrix, PCA, LD heatmaps, weakest-link spotlight) are currently
  *synthesized from the real per-run metrics*, so the animation is truthful in
  shape but is **not yet computed from genotypes**. The header note and
  `meta.matrices` field flag this. They become fully real the moment the saved
  genotype matrices are provided as NumPy `.npy` (real cohort + per-run
  candidates): running `python tools/export_real.py --matrices <dir>` computes the
  real per-individual privacy (Hamming-NN proxy, since the logs expose only the
  aggregate PG), PCA projections, LD windows, and weakest-link records **offline**.
  The website itself never touches raw genotypes.
- **Also illustrative** — HapMap3 / 1kG trajectories and the Figs 3–5 panels (the
  CSV only covers MGP / WGAN).

---

## 9. Colour & symbol legend (quick reference)

| Element | Encoding |
|---|---|
| Timeline accepted / rejected / stagnant | green filled / red open / yellow filled |
| Rollback | red arrow run → `rollback_to` |
| Privacy matrix cell | red = leak (`1−p(t)` low) → green = safe (high) |
| Privacy matrix ✕ | column's weakest individual is below the privacy threshold |
| Spotlight cell outline | genotype differs from the paired record |
| LD Real/Candidate/Final | dark → orange → gold (`r²` 0→1) |
| LD difference | dark → red (`|LD_real − LD_syn|`, dark = faithful) |
| PCA grey / blue / red ring | real cohort / current synthetic / near-duplicate leak |
