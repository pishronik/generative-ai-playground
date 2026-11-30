/**
 * Generative AI Playground
 * Module: js/viz/palette.js
 *
 * Scientific color palettes for K in {2, 4, 8} mixture components and
 * theme-aware canvas tokens optimized for both Dark Lab and Classroom Light projection.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.viz = GAI.viz || {};

  /**
   * 8-color perceptually distinct scientific palette (Okabe-Ito / Paul Tol inspired,
   * tuned for high legibility on both dark and light backgrounds).
   */
  const COMPONENT_COLORS_8 = [
    { fill: '#38bdf8', stroke: '#0284c7', lightFill: '#0284c7', name: 'Mode 1 (0°)' },
    { fill: '#a78bfa', stroke: '#7c3aed', lightFill: '#7c3aed', name: 'Mode 2 (45°)' },
    { fill: '#f472b6', stroke: '#db2777', lightFill: '#db2777', name: 'Mode 3 (90°)' },
    { fill: '#fb7185', stroke: '#e11d48', lightFill: '#e11d48', name: 'Mode 4 (135°)' },
    { fill: '#fb923c', stroke: '#ea580c', lightFill: '#d97706', name: 'Mode 5 (180°)' },
    { fill: '#facc15', stroke: '#ca8a04', lightFill: '#b45309', name: 'Mode 6 (225°)' },
    { fill: '#34d399', stroke: '#059669', lightFill: '#059669', name: 'Mode 7 (270°)' },
    { fill: '#2dd4bf', stroke: '#0d9488', lightFill: '#0d9488', name: 'Mode 8 (315°)' }
  ];

  /**
   * Select maximally separated colors from the 8-color ring for K = 2, 4, or 8.
   *
   * @param {number} K - Number of components (2, 4, or 8)
   * @param {number} index - Component index in 0..K-1
   * @param {string} [theme='dark'] - 'dark' or 'light'
   * @returns {{fill: string, stroke: string, name: string}}
   */
  function getComponentColor(K, index, theme = 'dark') {
    const step = K === 2 ? 4 : K === 4 ? 2 : 1;
    const entry = COMPONENT_COLORS_8[(index * step) % 8];
    return {
      fill: theme === 'light' ? entry.lightFill : entry.fill,
      stroke: entry.stroke,
      name: entry.name
    };
  }

  /**
   * Get theme-aware canvas styling tokens.
   *
   * @param {string} [theme='dark']
   */
  function getCanvasTheme(theme = 'dark') {
    if (theme === 'light') {
      return {
        background: '#ffffff',
        panelBg: 'rgba(248, 250, 252, 0.92)',
        gridMinor: 'rgba(15, 23, 42, 0.055)',
        gridMajor: 'rgba(15, 23, 42, 0.13)',
        axisLine: 'rgba(15, 23, 42, 0.34)',
        axisText: '#334155',
        titleText: '#0f172a',
        mutedText: '#64748b',
        stdNormalCircle: 'rgba(15, 23, 42, 0.38)',
        stdNormalFill: 'rgba(15, 23, 42, 0.025)',
        ghostParticle: 'rgba(100, 116, 139, 0.25)',
        trailLine: 'rgba(71, 85, 105, 0.26)',
        highlightPrimary: '#0f172a',
        highlightAccent: '#2563eb',
        uniformParticle: '#2563eb',
        curveAlphaBar: '#7c3aed',
        curveSignal: '#0284c7',
        curveNoise: '#e11d48',
        cursorLine: '#0f172a'
      };
    }

    return {
      background: '#0b1120',
      panelBg: 'rgba(15, 23, 42, 0.88)',
      gridMinor: 'rgba(148, 163, 184, 0.07)',
      gridMajor: 'rgba(148, 163, 184, 0.16)',
      axisLine: 'rgba(148, 163, 184, 0.36)',
      axisText: '#94a3b8',
      titleText: '#f8fafc',
      mutedText: '#64748b',
      stdNormalCircle: 'rgba(226, 232, 240, 0.38)',
      stdNormalFill: 'rgba(56, 189, 248, 0.03)',
      ghostParticle: 'rgba(148, 163, 184, 0.22)',
      trailLine: 'rgba(148, 163, 184, 0.26)',
      highlightPrimary: '#ffffff',
      highlightAccent: '#38bdf8',
      uniformParticle: '#38bdf8',
      curveAlphaBar: '#a78bfa',
      curveSignal: '#38bdf8',
      curveNoise: '#fb7185',
      cursorLine: '#f8fafc'
    };
  }

  GAI.viz.palette = {
    COMPONENT_COLORS_8,
    getComponentColor,
    getCanvasTheme
  };
})(window);
