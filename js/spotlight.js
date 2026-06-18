/* spotlight.js -- View 3: weakest-link record vs. its nearest real record.
   Two rows of coloured genotype cells; mismatching cells are outlined. Few
   mismatches = near-copy (privacy leak); many = different enough. */
(function () {
  const EL = () => document.getElementById('spotlight');

  function cells(arr, other) {
    return arr.map((g, k) => {
      const mm = other && other[k] !== g ? ' mismatch' : '';
      return `<span class="cell g${g}${mm}">${g}</span>`;
    }).join('');
  }

  function render(traj, t, _metric, activeTab) {
    if (!traj || activeTab !== 'privacy') return;
    const run = traj.runs[t];
    const wl = run && run.weakest_link;
    if (!wl) {
      EL().innerHTML = `<p class="spot-meta">No per-run weakest-link data for this
        dataset (static view). Showing the final model only on other tabs.</p>`;
      return;
    }
    const syn = wl.syn_genotypes, real = wl.real_genotypes;
    const mismatches = syn.reduce((n, g, k) => n + (g !== real[k] ? 1 : 0), 0);
    const pct = Math.round(100 * mismatches / syn.length);

    EL().innerHTML = `
      <div class="geno-row">
        <span class="lab">most vulnerable syn</span>
        <span class="geno-cells">${cells(syn, real)}</span>
      </div>
      <div class="geno-row">
        <span class="lab">nearest real record</span>
        <span class="geno-cells">${cells(real, syn)}</span>
      </div>
      <div class="spot-meta">
        privacy score <b>${wl.privacy_score.toFixed(3)}</b> &middot;
        <b>${mismatches}</b> / ${syn.length} loci differ (<b>${pct}%</b>) &middot;
        ${pct < 25 ? '<span style="color:var(--reject)">near-copy → leak</span>'
                   : '<span style="color:var(--accept)">different enough</span>'}
      </div>`;
  }

  window.Spotlight = { render };
})();
