/* datasetUpload.js -- "Add dataset": pick a VCF, preview it (genotype-occurrence
   pie, pairwise genetic-distance heatmap, genetic-diversity summary), then confirm
   to register it in the Dataset dropdown. Pure client-side: the three analyses are
   JS ports of resources/laoding/chris_sdg.py (calculate_vcf_stats,
   calculate_vcf_genetic_distance, summarize_distance_matrix). No backend. */
(function () {
  const T = window.THEME;
  const SAMPLE_CAP = 400;            // soft cap: subsample rows above this for responsiveness

  // ---- VCF parsing (read_vcf / extract_genotype_matrix) -------------------
  // Returns { sampleIds, geno } where geno is samples x variants of GT strings.
  function parseVCF(text) {
    const lines = text.split(/\r?\n/);
    let sampleIds = null;
    const rows = [];                 // one entry per variant: array of GT strings (per sample)
    for (const line of lines) {
      if (!line) continue;
      if (line.startsWith('#')) {
        if (line.startsWith('#CHROM')) sampleIds = line.trim().split('\t').slice(9);
        continue;
      }
      const fields = line.split('\t');
      if (fields.length <= 9) continue;
      rows.push(fields.slice(9).map(s => s.split(':')[0]));
    }
    if (!rows.length) throw new Error('No variant data lines found in the VCF.');
    if (!sampleIds) {                // infer generic ids if header line is missing
      const n = rows[0].length;
      sampleIds = Array.from({ length: n }, (_, i) => `Sample_${i + 1}`);
    }
    // transpose to samples x variants
    const nVar = rows.length, nSamp = sampleIds.length;
    const geno = Array.from({ length: nSamp }, () => new Array(nVar));
    for (let v = 0; v < nVar; v++) {
      const row = rows[v];
      for (let s = 0; s < nSamp; s++) geno[s][v] = row[s];
    }
    return { sampleIds, geno };
  }

  // ---- genotype occurrence counts (calculate_vcf_stats) -------------------
  function genotypeCounts(geno) {
    const counts = {};
    for (const sample of geno)
      for (const gt of sample) counts[gt] = (counts[gt] || 0) + 1;
    return counts;
  }

  // ---- encode a single GT (encode_genotypes): missing/invalid -> -1 -------
  function encodeGT(gt) {
    if (gt === './.' || gt === '.|.') return -1;
    const sep = gt.indexOf('/') >= 0 ? '/' : (gt.indexOf('|') >= 0 ? '|' : null);
    if (!sep) return -1;
    const parts = gt.split(sep);
    if (parts.length !== 2) return -1;
    const a = parseInt(parts[0], 10), b = parseInt(parts[1], 10);
    if (Number.isNaN(a) || Number.isNaN(b)) return -1;
    if (sep === '/') {               // unphased: order-independent
      const lo = Math.min(a, b), hi = Math.max(a, b);
      return lo * 10 + hi;
    }
    return a * 10 + b + 100;         // phased: 100+ flag, order preserved
  }

  function encodeMatrix(geno) {
    return geno.map(sample => sample.map(encodeGT));
  }

  // ---- pairwise genetic distance (calculate_vcf_genetic_distance) ---------
  // D[i][j] = # positions called (!= -1) in BOTH and differing.
  function pairwiseDistance(enc) {
    const n = enc.length, nVar = n ? enc[0].length : 0;
    const D = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      const gi = enc[i];
      for (let j = i + 1; j < n; j++) {
        const gj = enc[j];
        let diff = 0;
        for (let v = 0; v < nVar; v++) {
          const a = gi[v], b = gj[v];
          if (a !== -1 && b !== -1 && a !== b) diff++;
        }
        D[i][j] = D[j][i] = diff;
      }
    }
    return D;
  }

  // ---- diversity summary (summarize_distance_matrix) ----------------------
  function summarize(D) {
    const n = D.length;
    let max = 0, minNonZero = Infinity, sum = 0, count = 0;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const v = D[i][j];
        sum += v; count++;
        if (v > max) max = v;
        if (v > 0 && v < minNonZero) minNonZero = v;
      }
    return {
      max,
      minNonZero: minNonZero === Infinity ? 0 : minNonZero,
      avg: count ? sum / count : 0,
    };
  }

  // ---- build the full preview payload from raw VCF text -------------------
  function computePreview(text) {
    const { sampleIds, geno } = parseVCF(text);
    const nSamples = geno.length;
    const nVariants = nSamples ? geno[0].length : 0;
    const counts = genotypeCounts(geno);

    // soft cap: subsample sample rows for the (O(n^2)) distance work
    let ids = sampleIds, sub = geno, capped = 0;
    if (nSamples > SAMPLE_CAP) {
      const step = nSamples / SAMPLE_CAP;
      const idx = [];
      for (let k = 0; k < SAMPLE_CAP; k++) idx.push(Math.floor(k * step));
      ids = idx.map(i => sampleIds[i]);
      sub = idx.map(i => geno[i]);
      capped = SAMPLE_CAP;
    }
    const D = pairwiseDistance(encodeMatrix(sub));
    return {
      counts, distance: D, sampleIds: ids,
      summary: summarize(D), nSamples, nVariants, shownSamples: capped || nSamples,
    };
  }

  // ---- renderers (shared by modal + inline preview) ----------------------
  function renderPie(elId, counts) {
    const labels = Object.keys(counts), values = labels.map(k => counts[k]);
    Plotly.react(document.getElementById(elId), [{
      type: 'pie', labels, values, textinfo: 'label+percent', hole: 0,
      marker: { line: { color: '#fff', width: 1 } },
    }], {
      margin: { l: 8, r: 8, t: 28, b: 8 },
      paper_bgcolor: 'rgba(0,0,0,0)', font: { color: T.axis, size: 11 },
      legend: { orientation: 'h', y: 1.08, x: 0.5, xanchor: 'center' },
      title: { text: 'Genotype occurrences', font: { size: 12, color: T.ink2 } },
    }, { displayModeBar: false, responsive: true });
  }

  function renderHeatmap(elId, matrix, sampleIds) {
    Plotly.react(document.getElementById(elId), [{
      type: 'heatmap', z: matrix, x: sampleIds, y: sampleIds,
      colorscale: 'Plasma', reversescale: true,
      colorbar: { title: { text: 'Differences', side: 'right' }, thickness: 12 },
      hovertemplate: '%{y} vs %{x}<br>distance %{z}<extra></extra>',
    }], {
      margin: { l: 60, r: 8, t: 28, b: 60 },
      paper_bgcolor: 'rgba(0,0,0,0)', font: { color: T.axis, size: 10 },
      title: { text: 'Pairwise genetic distance', font: { size: 12, color: T.ink2 } },
      xaxis: { title: 'Sample IDs', showticklabels: false, ticks: '' },
      yaxis: { title: 'Sample IDs', showticklabels: false, ticks: '', autorange: 'reversed' },
    }, { displayModeBar: false, responsive: true });
  }

  function renderSummary(elId, p) {
    const s = p.summary;
    const note = p.shownSamples < p.nSamples
      ? `<div class="ds-note">distance previewed on ${p.shownSamples} of ${p.nSamples} samples</div>` : '';
    document.getElementById(elId).innerHTML = `
      <div class="ds-summary-grid">
        <div class="ds-stat"><span class="v">${p.nSamples}</span><span class="k">samples</span></div>
        <div class="ds-stat"><span class="v">${p.nVariants}</span><span class="k">variants</span></div>
        <div class="ds-stat"><span class="v">${s.max}</span><span class="k">max distance</span></div>
        <div class="ds-stat"><span class="v">${s.minNonZero}</span><span class="k">min distance (non-zero)</span></div>
        <div class="ds-stat"><span class="v">${(Math.round(s.avg * 100) / 100)}</span><span class="k">avg distance</span></div>
      </div>${note}`;
  }

  function renderInto(ids, p) {
    renderPie(ids.pie, p.counts);
    renderHeatmap(ids.heatmap, p.distance, p.sampleIds);
    renderSummary(ids.summary, p);
  }

  // ---- modal control ------------------------------------------------------
  let pending = null;     // computed preview awaiting confirm
  let onConfirmed = null; // callback(name) into main.js

  const $ = id => document.getElementById(id);
  function setStatus(msg, isError) {
    const el = $('ds-status');
    el.textContent = msg || '';
    el.classList.toggle('error', !!isError);
  }

  function openModal() {
    pending = null;
    $('ds-file').value = '';
    $('ds-name').value = '';
    $('ds-confirm').disabled = true;
    setStatus('');
    ['ds-modal-pie', 'ds-modal-heatmap'].forEach(id => Plotly.purge(document.getElementById(id)));
    $('ds-modal-summary').innerHTML = '';
    $('ds-modal').classList.add('open');
  }
  function closeModal() { $('ds-modal').classList.remove('open'); pending = null; }

  function defaultName(filename) {
    return filename.replace(/\.vcf$/i, '').replace(/\.[^.]*$/, '') || 'dataset';
  }

  function handleFile(file) {
    if (!file) return;
    setStatus('Parsing ' + file.name + ' …');
    $('ds-confirm').disabled = true;
    const reader = new FileReader();
    reader.onerror = () => setStatus('Could not read the file.', true);
    reader.onload = () => {
      try {
        pending = computePreview(reader.result);
        renderInto({ pie: 'ds-modal-pie', heatmap: 'ds-modal-heatmap', summary: 'ds-modal-summary' }, pending);
        if (!$('ds-name').value) $('ds-name').value = defaultName(file.name);
        setStatus(`Parsed ${pending.nSamples} samples × ${pending.nVariants} variants.`);
        $('ds-confirm').disabled = false;
      } catch (e) {
        pending = null;
        setStatus('Failed to parse VCF: ' + e.message, true);
        console.error(e);
      }
    };
    reader.readAsText(file);
  }

  function confirm() {
    if (!pending) return;
    let name = ($('ds-name').value || 'dataset').trim();
    const existing = new Set(window.Data.datasets());
    if (existing.has(name)) {                 // de-dupe
      let k = 2; while (existing.has(`${name} (${k})`)) k++;
      name = `${name} (${k})`;
    }
    window.Data.addUploaded({ name, preview: pending });
    closeModal();
    if (onConfirmed) onConfirmed(name);
  }

  function init(opts) {
    onConfirmed = opts && opts.onConfirmed;
    $('ds-file').addEventListener('change', e => handleFile(e.target.files[0]));
    $('ds-confirm').addEventListener('click', confirm);
    $('ds-cancel').addEventListener('click', closeModal);
    $('ds-cancel-2').addEventListener('click', closeModal);
    $('ds-modal').addEventListener('click', e => { if (e.target === $('ds-modal')) closeModal(); });
  }

  window.DatasetUpload = { init, openModal, renderInto };
})();
