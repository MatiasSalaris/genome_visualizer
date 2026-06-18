# Synthetic Genotype Generation — Interactive Visualizer

A static, reproducible companion artifact for the paper *Balancing Privacy and
Utility in Synthetic Genotype Data Generation by Adaptive Optimization*. It
replays the adaptive meta-algorithm run-by-run: press **Play** and watch each
candidate dataset be accepted, rejected, or rolled back, and see — through two
linked matrices — why the **final** synthetic dataset is *different enough* from
the real input while many intermediate candidates were not.

No backend, no build step. Open `index.html` over HTTP and it runs.

## What it shows

- **Optimization timeline** — Privacy Gain and a utility metric vs. run number,
  with thresholds, accepted/rejected markers, and rollback arrows. Builds up as
  the clock advances; a candidate-vs-final delta card tracks the current run.
- **Privacy matrix** (View 1) — Individual × Run heatmap of `1 − p(t)`. The
  minimum of each column **is** that run's Privacy Gain on the timeline. Below a
  weakest-link **spotlight**: the most vulnerable synthetic record beside its
  nearest real record, with mismatching loci highlighted.
- **LD matrix** (View 4) — the variant × variant LD heatmap (utility): Real |
  Candidate | Final + a difference panel that darkens as structure converges.
- **PCA overlay** (View 2) — real cohort (grey, fixed) + the current run's
  synthetic cohort; red halos flag near-duplicates (privacy leaks).
- **Figs 3–5** — privacy–utility comparison, MAF fidelity, and consistency.

The privacy matrix/PCA/spotlight answer *"different enough from the input?"*; the
LD matrix answers *"structure preserved?"*. Together they make the full
privacy-vs-utility argument — the LD matrix alone cannot show privacy, since a
copied dataset would reproduce LD perfectly.

## Run locally

```bash
python -m http.server 8000
# open http://localhost:8000/index.html
```

(Must be served over HTTP — `fetch('data/runs.json')` will not work from a
`file://` URL.)

## Data

```
data/runs.json     # the only data the site reads (schema below)
```

### Regenerate placeholder data (for development / demo)

```bash
python tools/make_sample_data.py      # writes data/runs.json (fabricated)
```

### Export real data from the pipeline

`tools/export_runs.py` is a template that turns the meta-algorithm's per-run logs
and saved genotype matrices into `data/runs.json`. Wire its three `load_*`
functions to your pipeline, then:

```bash
python tools/export_runs.py --logs <logdir> --animate MGP:wgan_gp
```

It computes everything offline (PCA, LD windows, per-individual privacy,
weakest-link records) so the site never touches raw genotypes. If per-individual
`p(t)` is present in the logs it is used directly; otherwise it falls back to a
Hamming nearest-neighbour proxy — the script prints which path it took. MGP is
exported with full per-run arrays (animated); the larger datasets are exported
final-only (static panels).

### Schema (abridged)

```jsonc
{
  "meta": { "thresholds": {...}, "datasets": [...], "generators": [...] },
  "trajectories": [{
    "dataset", "generator", "best_run", "individual_ids",
    "ld_window": { "variants": [...], "ld_real": [[...]] },
    "final": { "metrics", "privacy_gain", "privacy_per_individual",
               "pca": {"real": [[x,y]], "syn": [[x,y]]}, "ld_syn": [[...]] },
    "runs": [{
      "i", "metrics": {"mad_maf","pcc_ld","mse_ld","ks"}, "privacy_gain",
      "status": "accepted|rejected|stagnant", "is_best_so_far",
      "rollback_to", "reject_reason",
      // animated datasets only:
      "privacy_per_individual": [...], "pca_syn": [[x,y]],
      "weakest_link": {"syn_genotypes","real_genotypes","privacy_score"},
      "ld_syn": [[...]]
    }]
  }],
  "comparison": [...], "maf_fidelity": [...], "consistency": [...]
}
```

**Invariant:** for every animated run, `min(privacy_per_individual) ==
privacy_gain` (the timeline's PG curve is the privacy matrix's column-minimum).
Both generators assert this.

## Deploy to GitHub Pages

Commit the repo and enable Pages (Settings → Pages → deploy from branch, root).
The site is fully static; the permanent URL can be cited from the paper.

## Files

```
index.html              # layout, tabs, controls
css/style.css
js/data.js              # fetch + index runs.json
js/animation.js         # shared Play/Pause/Reset/scrub clock + app state
js/timeline.js          # timeline + candidate-vs-final delta card
js/privacyMatrix.js     # View 1 privacy heatmap
js/spotlight.js         # View 3 weakest-link record diff
js/ldMatrix.js          # View 4 LD utility matrix
js/pcaOverlay.js        # View 2 PCA overlay
js/figs.js              # Figs 3-5
js/main.js              # wiring
tools/make_sample_data.py  # placeholder data generator
tools/export_runs.py       # real exporter (template)
```
