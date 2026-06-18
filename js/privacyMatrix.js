/* privacyMatrix.js -- View 1: Individual x Run privacy heatmap.
   Rows = synthetic individuals (sorted by vulnerability), columns = runs
   revealed up to t. Cell = privacy score 1-p(t) (red = leak, green = safe).
   The minimum of each column equals that run's Privacy Gain. An x-marker flags
   columns whose weakest individual falls below the privacy threshold (the runs
   that get rolled back). */
(function () {
  const T = window.THEME;
  const EL = () => document.getElementById('privacy-matrix');

  function sortOrder(traj) {
    const fin = traj.final.privacy_per_individual;
    return fin.map((v, i) => i).sort((a, b) => fin[a] - fin[b]); // vulnerable first
  }

  function hasPerRun(traj) {
    return Array.isArray(traj.runs[0] && traj.runs[0].privacy_per_individual);
  }

  function render(traj, t, _metric, activeTab) {
    if (!traj || activeTab !== 'privacy') return;
    const th = window.Data.thresholds().privacy;
    const order = sortOrder(traj);

    let cols, xLabels, colMins;
    if (hasPerRun(traj)) {
      const runs = traj.runs.slice(0, t + 1);
      cols = runs.map(r => order.map(i => r.privacy_per_individual[i]));
      xLabels = runs.map(r => r.i);
      colMins = runs.map(r => r.privacy_gain);
    } else {
      cols = [order.map(i => traj.final.privacy_per_individual[i])];
      xLabels = ['final'];
      colMins = [traj.final.privacy_gain];
    }

    // Plotly heatmap z is row-major: z[row][col]
    const nRows = order.length;
    const z = [];
    for (let r = 0; r < nRows; r++) {
      z.push(cols.map(c => c[r]));
    }
    const yLabels = order.map((_, rank) => rank); // rank index

    const PRIV_SCALE = T.PRIV_SCALE;
    const heat = {
      type: 'heatmap', z, x: xLabels, y: yLabels,
      zmin: 0.4, zmax: 1.0, colorscale: PRIV_SCALE,
      colorbar: { title: { text: '1−p(t)', side: 'right' }, thickness: 12, len: 0.8 },
      hovertemplate: 'run %{x}<br>indiv #%{y}<br>privacy %{z:.3f}<extra></extra>',
    };

    // mark rejected columns (weakest individual below threshold)
    const rejX = [], rejY = [];
    xLabels.forEach((x, c) => {
      if (colMins[c] < th) { rejX.push(x); rejY.push(0); }
    });
    const rejMark = {
      type: 'scatter', mode: 'markers', x: rejX, y: rejY,
      marker: { symbol: 'x', size: 10, color: T.reject, line: { width: 2 } },
      name: 'below threshold', hovertemplate: 'run %{x}: PG below %{text}<extra></extra>',
      text: rejX.map(() => th),
    };

    const layout = {
      margin: { l: 50, r: 10, t: 10, b: 40 },
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: T.axis, size: 11 },
      showlegend: false,
      xaxis: { title: 'run', gridcolor: T.grid },
      yaxis: { title: 'individuals (vulnerable → safe)', autorange: 'reversed',
               showticklabels: false },
    };
    if (hasPerRun(traj)) {
      layout.xaxis.range = [0.5, traj.runs[traj.runs.length - 1].i + 0.5];
    }

    Plotly.react(EL(), [heat, rejMark], layout, { displayModeBar: false, responsive: true });
  }

  window.PrivacyMatrix = { render };
})();
