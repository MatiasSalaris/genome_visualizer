/* timeline.js -- View B: the optimization timeline + candidate-vs-final card.
   Reveals runs up to the current index t (build-up animation), colours points
   by Algorithm-1 status, draws rollback arrows, and updates the delta card. */
(function () {
  const EL = () => document.getElementById('timeline');
  const METRIC_LABEL = { mad_maf: 'MAD_MAF', pcc_ld: 'PCC_LD', mse_ld: 'MSE_LD', ks: 'KS' };
  const HIGHER_BETTER = new Set(['pcc_ld', 'privacy']);

  const T = window.THEME;
  const COLOR = { accept: T.accept, reject: T.reject, stagnant: T.stagnant, priv: T.priv, util: T.cohort };

  function statusSymbol(s) {
    return s === 'rejected' ? 'circle-open' : 'circle';
  }
  function statusColor(s) {
    return s === 'accepted' ? COLOR.accept : s === 'rejected' ? COLOR.reject : COLOR.stagnant;
  }

  function baseLayout(traj, metric, th) {
    const utilTh = metric === 'mad_maf' ? th.mad_maf : th.pcc_ld;
    return {
      margin: { l: 44, r: 16, t: 10, b: 36 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: T.axis, size: 11 },
      showlegend: true,
      legend: { orientation: 'h', y: 1.12, x: 0, font: { size: 11 } },
      xaxis: { title: 'run', gridcolor: T.grid, zeroline: false,
               range: [0.5, traj.runs[traj.runs.length - 1].i + 0.5] },
      yaxis: { range: [0, 1.02], gridcolor: T.grid, zeroline: false },
      shapes: [
        hline(th.privacy, COLOR.priv, 'privacy ' + th.privacy),
        hline(utilTh, COLOR.util, METRIC_LABEL[metric] + ' ' + utilTh),
      ],
      annotations: [],
    };
  }
  function hline(y, color, _name) {
    return { type: 'line', x0: 0, x1: 1, xref: 'paper', y0: y, y1: y,
             line: { color, width: 1, dash: 'dash' }, opacity: 0.6 };
  }

  // Reconstruct the rollback-tree edges (anchor -> child) for the revealed runs,
  // mirroring tools/export_real.py:rollback_tree. The anchor is the current
  // best-so-far run; an accepted run advances the anchor (trunk), a rejected run
  // branches off it and is left hanging. Keyed on run number `i`, never array
  // position (runs are non-contiguous -- e.g. run 26 is missing).
  function treeEdges(runs) {
    const edges = [];          // {parentI, childI, childAccepted}
    let anchorI = runs.length ? runs[0].i : null;
    for (let k = 1; k < runs.length; k++) {
      const r = runs[k];
      const accepted = r.status === 'accepted';
      edges.push({ parentI: anchorI, childI: r.i, childAccepted: accepted });
      if (accepted) anchorI = r.i;
    }
    return edges;
  }

  // Build a single null-separated line trace from the chosen edges. `valOf`
  // maps a run number to its y-value for the series being drawn.
  function edgeTrace(edges, valOf, color, opts) {
    const x = [], y = [];
    edges.forEach(e => {
      x.push(e.parentI, e.childI, null);
      y.push(valOf(e.parentI), valOf(e.childI), null);
    });
    return Object.assign({
      x, y, mode: 'lines', line: { color }, showlegend: false, hoverinfo: 'skip',
    }, opts);
  }

  function render(traj, t, metric) {
    if (!traj) return;
    const th = window.Data.thresholds();
    const runs = traj.runs.slice(0, t + 1);
    const xs = runs.map(r => r.i);
    const symbols = runs.map(r => statusSymbol(r.status));
    const colors = runs.map(r => statusColor(r.status));
    const sizes = runs.map((r, k) => (k === runs.length - 1 ? 13 : 7));

    // value lookups keyed on run number
    const privOf = {}, utilOf = {};
    runs.forEach(r => { privOf[r.i] = r.privacy_gain; utilOf[r.i] = r.metrics[metric]; });

    const layout = baseLayout(traj, metric, th);

    const edges = treeEdges(runs);
    const trunk = edges.filter(e => e.childAccepted);
    const branch = edges.filter(e => !e.childAccepted);

    const trunkLine = { width: 2 };
    const branchLine = { width: 1, dash: 'dot' };

    const traces = [
      // edges first so nodes sit on top
      edgeTrace(branch, i => privOf[i], COLOR.priv, { line: { color: COLOR.priv, ...branchLine }, opacity: 0.3 }),
      edgeTrace(branch, i => utilOf[i], COLOR.util, { line: { color: COLOR.util, ...branchLine }, opacity: 0.3 }),
      edgeTrace(trunk, i => privOf[i], COLOR.priv, { line: { color: COLOR.priv, ...trunkLine } }),
      edgeTrace(trunk, i => utilOf[i], COLOR.util, { line: { color: COLOR.util, ...trunkLine } }),
      // nodes (carry the legend)
      { x: xs, y: xs.map(i => privOf[i]), name: 'Privacy Gain', mode: 'markers',
        marker: { color: colors, symbol: symbols, size: sizes,
                  line: { color: COLOR.priv, width: 1 } },
        hovertemplate: 'run %{x}<br>Privacy Gain %{y:.3f}<extra></extra>' },
      { x: xs, y: xs.map(i => utilOf[i]), name: METRIC_LABEL[metric], mode: 'markers',
        marker: { color: colors, symbol: symbols, size: sizes,
                  line: { color: COLOR.util, width: 1 } },
        hovertemplate: 'run %{x}<br>' + METRIC_LABEL[metric] + ' %{y:.3f}<extra></extra>' },
    ];

    Plotly.react(EL(), traces, layout, { displayModeBar: false, responsive: true });

    updateRunLabel(traj, t);
    updateDeltaCard(traj, t, metric);
  }

  function updateRunLabel(traj, t) {
    const r = traj.runs[t];
    const lastI = traj.runs[traj.runs.length - 1].i;
    document.getElementById('run-label').innerHTML =
      `run ${r.i} / ${lastI}`;
  }

  function deltaRow(key, label, cand, fin) {
    const higher = HIGHER_BETTER.has(key);
    const good = higher ? cand >= fin : cand <= fin;
    const arrow = (cand > fin) ? '▲' : (cand < fin ? '▼' : '=');
    const cls = good ? 'up' : 'down';
    return `<div class="delta-row">
        <span class="k">${label}</span>
        <span class="cand">${cand.toFixed(3)}</span>
        <span class="fin">${fin.toFixed(3)}</span>
        <span class="arrow ${cls}">${arrow}</span>
      </div>`;
  }

  function updateDeltaCard(traj, t, _metric) {
    const r = traj.runs[t];
    const f = traj.final;
    let html = `<div class="delta-row" style="color:var(--muted);font-size:11px">
        <span class="k"></span><span>candidate</span><span>final (M${traj.best_run})</span><span></span>
      </div>`;
    html += deltaRow('pcc_ld', 'PCC_LD', r.metrics.pcc_ld, f.metrics.pcc_ld);
    html += deltaRow('privacy', 'Privacy', r.privacy_gain, f.privacy_gain);
    html += deltaRow('mad_maf', 'MAD_MAF', r.metrics.mad_maf, f.metrics.mad_maf);
    html += deltaRow('ks', 'KS', r.metrics.ks, f.metrics.ks);

    let cls = 'status-' + r.status, msg = '';
    if (r.is_best_so_far) { cls = 'status-best'; msg = `★ BEST checkpoint — returned as M${traj.best_run}`; }
    else if (r.status === 'accepted') msg = '✓ ACCEPTED — new best-so-far';
    else if (r.status === 'rejected') {
      const reason = r.reject_reason === 'privacy_below' ? 'privacy < threshold'
        : r.reject_reason === 'utility_below' ? 'utility < last accepted' : 'no improvement';
      msg = `✗ REJECTED — ${reason} → rolled back to run ${r.rollback_to}`;
    } else msg = '… valid but no improvement (held)';
    html += `<div class="status-line ${cls}">${msg}</div>`;

    document.getElementById('delta-card').innerHTML = html;
  }

  window.Timeline = { render };
})();
