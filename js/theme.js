/* theme.js -- single source of truth for plot colours.
   Publication-light ("Haploview / figure") world. The CSS in css/style.css
   mirrors these same values as :root custom properties; keep them in sync.
   Plotly reads JS literals (not CSS vars), so every colour a chart uses comes
   from here -- that is what keeps the chrome and the figures one instrument. */
(function () {
  window.THEME = {
    // --- ink hierarchy (warm near-black -> metadata) ---
    ink:   '#1a1714',
    ink2:  '#3f3933',
    muted: '#6b6258',
    faint: '#9c948a',

    // --- figure furniture ---
    axis:  '#6b6258',                 // axis tick / title text
    grid:  'rgba(26,23,20,0.10)',     // hairline gridlines on paper
    paper: 'rgba(0,0,0,0)',           // transparent -> shows the white panel
    cardLine: '#ffffff',              // marker outlines that punch back to paper

    // --- motivated hues (each one means something) ---
    cohort: '#2f6fb0',  // synthetic cohort / heterozygote / interactive accent
    refGrey:'#9a958c',  // the real reference cohort (warm grey, never competes)
    ld:     '#b3261e',  // Haploview red -- LD strength, the signature
    priv:   '#c2570f',  // privacy-gain curve (burnt orange: not the red, not the blue)
    accept: '#2e7d46',  // accepted / improving
    reject: '#b3261e',  // rejected / privacy leak
    best:   '#b5840f',  // best-so-far checkpoint (ochre)
    stagnant:'#b5840f', // valid-but-no-improvement (ochre)

    // --- categorical: the five generators (deep, print-safe) ---
    GEN: {
      frequency: '#b5840f',  // ochre
      shuffling: '#2e7d46',  // green
      rbm:       '#6a4c93',  // muted indigo
      reshape:   '#b3261e',  // haploview red
      wgan_gp:   '#2f6fb0',  // cohort blue
    },

    // --- sequential / diverging scales ---
    // LD r^2: white (no LD) -> Haploview red (strong LD). The classic figure.
    LD_SCALE:   [[0, '#ffffff'], [0.25, '#f3c9c2'], [0.55, '#d05a4d'], [1, '#a01b14']],
    // |real - syn| LD deviation: parchment -> ink. Grey, so it never reads as
    // "LD strength" on the same panel as the red maps.
    DIFF_SCALE: [[0, '#faf8f4'], [0.5, '#b3a99b'], [1, '#3f3933']],
    // privacy score 1-p(t): leak (red) -> at-risk (amber) -> safe (green).
    PRIV_SCALE: [[0, '#b3261e'], [0.5, '#d9a441'], [1, '#2e7d46']],
  };
})();
