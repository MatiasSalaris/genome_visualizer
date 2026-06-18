/* data.js -- load and index runs.json */
(function () {
  const Data = {
    raw: null,
    uploaded: [],          // in-memory, session-only: {name, preview} from datasetUpload.js
    async load() {
      const res = await fetch('data/runs.json', { cache: 'no-store' });
      if (!res.ok) throw new Error('failed to load data/runs.json: ' + res.status);
      this.raw = await res.json();
      return this.raw;
    },
    thresholds() { return this.raw.meta.thresholds; },
    datasets() { return this.raw.meta.datasets.concat(this.uploaded.map(u => u.name)); },
    note() { return this.raw.meta.note || ''; },

    // uploaded (user-supplied VCF) datasets -- preview only, no trajectory
    addUploaded(u) { this.uploaded.push(u); },
    isUploaded(name) { return this.uploaded.some(u => u.name === name); },
    getUploaded(name) { return this.uploaded.find(u => u.name === name) || null; },

    // generators that actually have a trajectory for this dataset
    generatorsFor(dataset) {
      if (this.isUploaded(dataset)) return [];
      return this.raw.trajectories
        .filter(t => t.dataset === dataset)
        .map(t => t.generator);
    },
    trajectory(dataset, generator) {
      return this.raw.trajectories.find(
        t => t.dataset === dataset && t.generator === generator) || null;
    },
    comparison() { return this.raw.comparison || []; },
    mafFidelity() { return this.raw.maf_fidelity || []; },
    consistency() { return this.raw.consistency || []; },
  };
  window.Data = Data;
})();
