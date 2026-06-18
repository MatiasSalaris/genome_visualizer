/* figs.js -- static-interactive reproductions of the paper's Figs 3-5.
   These do not depend on the animation clock; each renders when its tab is
   shown (Plotly needs a visible, sized container). */
(function () {
  const T = window.THEME;
  const GEN_COLOR = T.GEN;
  const GEN_LABEL = {
    frequency: 'Frequency', shuffling: 'Shuffling', rbm: 'RBM',
    reshape: 'Reshape', wgan_gp: 'WGAN-GP',
  };
  const baseFont = { color: T.axis, size: 11 };
  const bg = { paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)' };

  // ---- Fig 3: privacy-utility, faceted by dataset --------------------------
  function fig3() {
    const rows = window.Data.comparison();
    // facet only over datasets that actually have comparison data (ignores
    // uploaded VCF datasets, which have none), preserving first-seen order.
    const datasets = [...new Set(rows.map(r => r.dataset))];
    const gens = window.Data.raw.meta.generators;
    const traces = [];
    const doms = [[0, 0.30], [0.36, 0.64], [0.70, 1.0]];

    datasets.forEach((d, di) => {
      const ax = di === 0 ? 'x' : 'x' + (di + 1);
      const ay = di === 0 ? 'y' : 'y' + (di + 1);
      gens.forEach(g => {
        const pt = rows.find(r => r.dataset === d && r.generator === g);
        if (!pt) return;
        traces.push({
          type: 'scatter', mode: 'markers', xaxis: ax, yaxis: ay,
          x: [pt.pcc_ld], y: [pt.privacy_gain],
          name: GEN_LABEL[g], legendgroup: g, showlegend: di === 0,
          marker: { color: GEN_COLOR[g], size: 12,
                    line: { color: T.cardLine, width: 1 } },
          hovertemplate: `${GEN_LABEL[g]} (${d})<br>util %{x:.2f}<br>priv %{y:.2f}<extra></extra>`,
        });
      });
    });

    const layout = Object.assign({
      margin: { l: 46, r: 10, t: 28, b: 40 }, font: baseFont,
      legend: { orientation: 'h', y: 1.16, x: 0 },
      annotations: datasets.map((d, di) => ({
        text: d, x: (doms[di][0] + doms[di][1]) / 2, y: 1.0, xref: 'paper', yref: 'paper',
        showarrow: false, font: { color: T.ink, size: 12 },
      })),
    }, bg);
    datasets.forEach((d, di) => {
      const xs = di === 0 ? 'xaxis' : 'xaxis' + (di + 1);
      const ys = di === 0 ? 'yaxis' : 'yaxis' + (di + 1);
      layout[xs] = { domain: doms[di], range: [0, 1], gridcolor: T.grid,
                     title: di === 1 ? 'Utility (PCC_LD)' : '', anchor: ys.replace('axis', '') };
      layout[ys] = { domain: [0, 0.9], range: [0, 1], gridcolor: T.grid,
                     title: di === 0 ? 'Privacy Gain' : '', showticklabels: di === 0,
                     anchor: xs.replace('axis', '') };
    });
    Plotly.react('fig3', traces, layout, { displayModeBar: false, responsive: true });
  }

  // ---- Fig 4: MAF fidelity small-multiples ---------------------------------
  function fig4() {
    const data = window.Data.mafFidelity();
    const cols = 3, rows = Math.ceil(data.length / cols);
    const traces = [], annos = [];
    const gapX = 0.06, gapY = 0.12;
    const w = (1 - gapX * (cols - 1)) / cols;
    const h = (1 - gapY * (rows - 1)) / rows;

    data.forEach((d, idx) => {
      const c = idx % cols, r = Math.floor(idx / cols);
      const x0 = c * (w + gapX), x1 = x0 + w;
      const y1 = 1 - r * (h + gapY), y0 = y1 - h;
      const sfx = idx === 0 ? '' : (idx + 1);
      const ax = 'x' + sfx, ay = 'y' + sfx;
      traces.push({
        type: 'scatter', mode: 'markers', xaxis: ax, yaxis: ay,
        x: d.points.map(p => p[0]), y: d.points.map(p => p[1]),
        marker: { color: GEN_COLOR[d.generator] || T.refGrey, size: 3, opacity: 0.6 },
        showlegend: false, hoverinfo: 'skip',
      });
      traces.push({
        type: 'scatter', mode: 'lines', xaxis: ax, yaxis: ay,
        x: [0, 0.5], y: [0, 0.5], line: { color: T.refGrey, width: 1, dash: 'dot' },
        showlegend: false, hoverinfo: 'skip',
      });
      annos.push({ text: `${GEN_LABEL[d.generator] || d.generator} (MAD=${d.mad})`,
        x: (x0 + x1) / 2, y: y1 + 0.02, xref: 'paper', yref: 'paper',
        showarrow: false, font: { color: T.ink, size: 11 } });

      const xs = 'xaxis' + sfx, ys = 'yaxis' + sfx;
      window._fig4axes = window._fig4axes || {};
      window._fig4axes[xs] = { domain: [x0, x1], range: [0, 0.5], gridcolor: T.grid,
                               anchor: ay, showticklabels: r === rows - 1 };
      window._fig4axes[ys] = { domain: [y0, y1], range: [0, 0.5], gridcolor: T.grid,
                               anchor: ax, showticklabels: c === 0 };
    });

    const layout = Object.assign({ margin: { l: 40, r: 10, t: 24, b: 30 }, font: baseFont,
      annotations: annos }, bg, window._fig4axes);
    Plotly.react('fig4', traces, layout, { displayModeBar: false, responsive: true });
  }

  // ---- Fig 5: consistency bars ---------------------------------------------
  function fig5() {
    const c = window.Data.consistency()[0];
    if (!c) return;
    const names = c.samples.map(s => s.name);
    const traces = [
      { type: 'bar', name: 'PCC_LD', x: names, y: c.samples.map(s => s.pcc_ld),
        marker: { color: T.cohort } },
      { type: 'bar', name: 'Privacy', x: names, y: c.samples.map(s => s.privacy_gain),
        marker: { color: T.priv } },
    ];
    const layout = Object.assign({ margin: { l: 46, r: 10, t: 10, b: 36 }, font: baseFont,
      barmode: 'group', legend: { orientation: 'h', y: 1.1, x: 0 },
      xaxis: { gridcolor: T.grid }, yaxis: { range: [0, 1], gridcolor: T.grid } }, bg);
    Plotly.react('fig5', traces, layout, { displayModeBar: false, responsive: true });
  }

  function render(_traj, _t, _metric, activeTab) {
    if (activeTab === 'fig3') fig3();
    else if (activeTab === 'fig4') { window._fig4axes = {}; fig4(); }
    else if (activeTab === 'fig5') fig5();
  }

  window.Figs = { render };
})();
