/* animation.js -- shared clock + global app state.
   Views subscribe via App.onRender(fn). The clock advances the current run
   index t; every change re-renders the timeline + active tab in lockstep. */
(function () {
  const App = {
    traj: null,          // current trajectory object
    metric: 'pcc_ld',    // selected utility metric
    t: 0,                // current run index (0-based into traj.runs)
    playing: false,
    speed: 4,            // steps per second
    activeTab: 'privacy',
    _listeners: [],
    _raf: null,
    _last: 0,
    _acc: 0,

    nRuns() { return this.traj ? this.traj.runs.length : 0; },
    currentRun() { return this.traj ? this.traj.runs[this.t] : null; },

    onRender(fn) { this._listeners.push(fn); },

    setTrajectory(traj) {
      this.pause();
      this.traj = traj;
      this.t = 0;
      this.render();
    },
    setMetric(m) { this.metric = m; this.render(); },
    setTab(tab) { this.activeTab = tab; this.render(); },

    setT(t) {
      const n = this.nRuns();
      this.t = Math.max(0, Math.min(n - 1, t));
      this.render();
    },
    step(d) { this.pause(); this.setT(this.t + d); },

    render() {
      for (const fn of this._listeners) {
        try { fn(this.traj, this.t, this.metric, this.activeTab); }
        catch (e) { console.error('render listener failed', e); }
      }
    },

    play() {
      if (this.playing || !this.traj) return;
      if (this.t >= this.nRuns() - 1) this.t = 0; // restart from beginning
      this.playing = true;
      this._last = performance.now();
      this._acc = 0;
      const loop = (now) => {
        if (!this.playing) return;
        const dt = (now - this._last) / 1000;
        this._last = now;
        this._acc += dt * this.speed;
        while (this._acc >= 1) {
          this._acc -= 1;
          if (this.t >= this.nRuns() - 1) { this.pause(); break; }
          this.t += 1;
          this.render();
        }
        if (this.playing) this._raf = requestAnimationFrame(loop);
      };
      this._raf = requestAnimationFrame(loop);
    },
    pause() {
      this.playing = false;
      if (this._raf) cancelAnimationFrame(this._raf);
      this._raf = null;
    },
    reset() { this.pause(); this.setT(0); },
  };

  window.App = App;
})();
