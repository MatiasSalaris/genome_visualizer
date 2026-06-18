/* pcaOverlay.js -- View 2: PCA population overlay.
   Real cohort (grey, fixed) + current run's synthetic cohort (coloured).
   Synthetic points within epsilon of a real point get a red halo = near
   duplicate (privacy leak). Tells utility (cloud shape) and privacy (point
   coincidence) at once. */
(function () {
  const T = window.THEME;
  const EL = () => document.getElementById('pca-overlay');
  const EPS = 0.12; // near-duplicate radius in PC space

  function nearestDist(p, reals) {
    let best = Infinity;
    for (const q of reals) {
      const d = Math.hypot(p[0] - q[0], p[1] - q[1]);
      if (d < best) best = d;
    }
    return best;
  }

  function render(traj, t, _metric, activeTab) {
    if (!traj || activeTab !== 'pca') return;
    const real = traj.final.pca.real;
    const run = traj.runs[t];
    const syn = (run && run.pca_syn) ? run.pca_syn : traj.final.pca.syn;
    const synLabel = (run && run.pca_syn) ? ('synthetic (run ' + run.i + ')') : 'synthetic (final)';

    const dupX = [], dupY = [];
    const synX = [], synY = [];
    syn.forEach(p => {
      synX.push(p[0]); synY.push(p[1]);
      if (nearestDist(p, real) < EPS) { dupX.push(p[0]); dupY.push(p[1]); }
    });

    const traces = [
      { type: 'scatter', mode: 'markers', name: 'real cohort',
        x: real.map(p => p[0]), y: real.map(p => p[1]),
        marker: { color: T.refGrey, size: 7, symbol: 'circle' } },
      { type: 'scatter', mode: 'markers', name: synLabel,
        x: synX, y: synY,
        marker: { color: T.cohort, size: 7, symbol: 'circle', opacity: 0.85 } },
      { type: 'scatter', mode: 'markers', name: 'near-duplicate (leak)',
        x: dupX, y: dupY,
        marker: { color: 'rgba(0,0,0,0)', size: 16, symbol: 'circle',
                  line: { color: T.reject, width: 2 } } },
    ];

    const layout = {
      margin: { l: 44, r: 10, t: 10, b: 40 },
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: T.axis, size: 11 },
      legend: { orientation: 'h', y: 1.1, x: 0 },
      xaxis: { title: 'PC1', gridcolor: T.grid, zeroline: false },
      yaxis: { title: 'PC2', gridcolor: T.grid, zeroline: false, scaleanchor: 'x' },
    };

    Plotly.react(EL(), traces, layout, { displayModeBar: false, responsive: true });
  }

  window.PcaOverlay = { render };
})();
