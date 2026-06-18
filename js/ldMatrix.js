/* ldMatrix.js -- View 4: LD variant x variant heatmaps (the utility matrix).
   2x2 grid: Real | Candidate (current run) / Final | Difference.
   The candidate panel morphs as the clock advances; the difference panel goes
   dark as the synthetic LD structure converges to the real block pattern. */
(function () {
  const T = window.THEME;
  const EL = () => document.getElementById('ld-matrix');
  const LD_SCALE = T.LD_SCALE;
  const DIFF_SCALE = T.DIFF_SCALE;

  function absDiff(a, b) {
    return a.map((row, i) => row.map((v, j) => Math.abs(v - b[i][j])));
  }
  function meanAbs(m) {
    let s = 0, n = 0;
    for (const row of m) for (const v of row) { s += v; n++; }
    return n ? s / n : 0;
  }

  function heat(z, scale, ax, ay, zmax, name) {
    return {
      type: 'heatmap', z, xaxis: ax, yaxis: ay, colorscale: scale,
      zmin: 0, zmax: zmax, showscale: false, name,
      hovertemplate: name + '<br>r²=%{z:.2f}<extra></extra>',
    };
  }

  function render(traj, t, _metric, activeTab) {
    if (!traj || activeTab !== 'ld') return;
    const real = traj.ld_window.ld_real;
    const run = traj.runs[t];
    const cand = (run && run.ld_syn) ? run.ld_syn : traj.final.ld_syn;
    const fin = traj.final.ld_syn;
    const diff = absDiff(real, cand);
    const candLabel = (run && run.ld_syn) ? ('candidate (run ' + run.i + ')') : 'candidate (final)';

    const traces = [
      heat(real, LD_SCALE, 'x', 'y', 1, 'real'),
      heat(cand, LD_SCALE, 'x2', 'y2', 1, candLabel),
      heat(fin, LD_SCALE, 'x3', 'y3', 1, 'final'),
      heat(diff, DIFF_SCALE, 'x4', 'y4', 0.5, '|real − syn|'),
    ];

    const L = 0.46, R0 = 0.54, TOP = [0.58, 1], BOT = [0, 0.42];
    const layout = {
      margin: { l: 8, r: 8, t: 22, b: 8 },
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: T.axis, size: 11 },
      xaxis:  { domain: [0, L],   anchor: 'y',  showticklabels: false },
      yaxis:  { domain: TOP, anchor: 'x',  autorange: 'reversed', showticklabels: false },
      xaxis2: { domain: [R0, 1],  anchor: 'y2', showticklabels: false },
      yaxis2: { domain: TOP, anchor: 'x2', autorange: 'reversed', showticklabels: false },
      xaxis3: { domain: [0, L],   anchor: 'y3', showticklabels: false },
      yaxis3: { domain: BOT, anchor: 'x3', autorange: 'reversed', showticklabels: false },
      xaxis4: { domain: [R0, 1],  anchor: 'y4', showticklabels: false },
      yaxis4: { domain: BOT, anchor: 'x4', autorange: 'reversed', showticklabels: false },
      annotations: [
        anno('Real', 0.0, 1.0), anno(candLabel, R0, 1.0),
        anno('Final', 0.0, 0.44), anno('|real − syn|  mean=' + meanAbs(diff).toFixed(3), R0, 0.44),
      ],
    };

    Plotly.react(EL(), traces, layout, { displayModeBar: false, responsive: true });
  }

  function anno(text, x, y) {
    return { text, x, y, xref: 'paper', yref: 'paper', xanchor: 'left',
             showarrow: false, font: { size: 12, color: T.ink } };
  }

  window.LdMatrix = { render };
})();
