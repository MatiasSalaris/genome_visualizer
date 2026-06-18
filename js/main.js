/* main.js -- wire up selectors, tabs, controls; subscribe views to the clock. */
(function () {
  const $ = sel => document.querySelector(sel);
  const App = window.App;

  function populateDatasets() {
    const sel = $('#sel-dataset');
    sel.innerHTML = window.Data.datasets()
      .map(d => `<option value="${d}">${d}</option>`).join('');
  }
  function populateGenerators(dataset) {
    const gens = window.Data.generatorsFor(dataset);
    const sel = $('#sel-generator');
    sel.innerHTML = gens.map(g => `<option value="${g}">${g}</option>`).join('');
    sel.value = gens.includes('wgan_gp') ? 'wgan_gp' : gens[0];
    sel.disabled = gens.length === 0;
  }

  // Uploaded VCF datasets have no trajectory: show the inline preview and hide
  // the animated panels (via body.preview-mode); generated datasets behave as before.
  function loadCurrent() {
    const d = $('#sel-dataset').value;
    if (window.Data.isUploaded(d)) {
      App.pause();
      document.body.classList.add('preview-mode');
      const u = window.Data.getUploaded(d);
      $('#preview-meta').textContent =
        `${u.preview.nSamples} samples × ${u.preview.nVariants} variants`;
      window.DatasetUpload.renderInto(
        { pie: 'preview-pie', heatmap: 'preview-heatmap', summary: 'preview-summary' }, u.preview);
      resizeActive();
      return;
    }
    document.body.classList.remove('preview-mode');
    const g = $('#sel-generator').value;
    const traj = window.Data.trajectory(d, g);
    const scrub = $('#scrub');
    scrub.max = Math.max(0, (traj ? traj.runs.length : 1) - 1);
    scrub.value = 0;
    App.setTrajectory(traj);
    resizeActive();
  }

  // called by datasetUpload.js after Confirm: refresh dropdown, select the new one
  function onDatasetAdded(name) {
    populateDatasets();
    $('#sel-dataset').value = name;
    populateGenerators(name);
    loadCurrent();
  }

  function activeTabPlotId() {
    const map = { privacy: 'privacy-matrix', ld: 'ld-matrix', pca: 'pca-overlay',
                  fig3: 'fig3', fig4: 'fig4', fig5: 'fig5' };
    return map[App.activeTab];
  }
  function resizeActive() {
    setTimeout(() => {
      const id = activeTabPlotId();
      [id, 'timeline', 'preview-pie', 'preview-heatmap'].forEach(pid => {
        const el = document.getElementById(pid);
        if (el && el.data) try { Plotly.Plots.resize(el); } catch (e) {}
      });
    }, 30);
  }

  function wireTabs() {
    document.querySelectorAll('#tabs button').forEach(btn => {
      btn.addEventListener('click', () => {
        const tab = btn.dataset.tab;
        document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('active', b === btn));
        document.querySelectorAll('.tabpanel').forEach(p =>
          p.classList.toggle('active', p.dataset.tab === tab));
        App.setTab(tab);
        resizeActive();
      });
    });
  }

  function wireMetricToggle() {
    document.querySelectorAll('#metric-toggle button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#metric-toggle button')
          .forEach(b => b.classList.toggle('active', b === btn));
        App.setMetric(btn.dataset.metric);
      });
    });
  }

  function wireControls() {
    $('#btn-play').addEventListener('click', () => App.play());
    $('#btn-pause').addEventListener('click', () => App.pause());
    $('#btn-reset').addEventListener('click', () => App.reset());
    $('#btn-step-back').addEventListener('click', () => App.step(-1));
    $('#btn-step-fwd').addEventListener('click', () => App.step(1));
    $('#speed').addEventListener('input', e => { App.speed = +e.target.value; });
    $('#scrub').addEventListener('input', e => { App.pause(); App.setT(+e.target.value); });
  }

  function wireSelectors() {
    $('#sel-dataset').addEventListener('change', () => {
      populateGenerators($('#sel-dataset').value);
      loadCurrent();
    });
    $('#sel-generator').addEventListener('change', loadCurrent);
  }

  // keep the scrub slider in sync as the clock advances
  function syncScrub(traj, t) {
    const scrub = $('#scrub');
    if (scrub && +scrub.value !== t) scrub.value = t;
  }

  async function init() {
    try {
      await window.Data.load();
    } catch (e) {
      document.querySelector('main').innerHTML =
        `<p style="color:var(--reject)">Could not load data/runs.json. Serve this folder
         over HTTP (e.g. <code>python -m http.server</code>) and reload.</p>`;
      console.error(e);
      return;
    }
    $('#data-note').textContent = window.Data.note();

    App.onRender(window.Timeline.render);
    App.onRender(window.PrivacyMatrix.render);
    App.onRender(window.Spotlight.render);
    App.onRender(window.LdMatrix.render);
    App.onRender(window.PcaOverlay.render);
    App.onRender(window.Figs.render);
    App.onRender(syncScrub);

    populateDatasets();
    populateGenerators($('#sel-dataset').value);
    wireTabs(); wireMetricToggle(); wireControls(); wireSelectors();
    window.DatasetUpload.init({ onConfirmed: onDatasetAdded });
    $('#btn-add-dataset').addEventListener('click', () => window.DatasetUpload.openModal());
    loadCurrent();

    window.addEventListener('resize', resizeActive);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
