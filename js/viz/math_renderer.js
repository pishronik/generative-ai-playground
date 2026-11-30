/**
 * Generative AI Playground
 * Module: js/viz/math_renderer.js
 *
 * Reusable KaTeX mathematical typesetting utility for static and dynamic equations.
 * Designed as the standard mathematical rendering layer for Module 01 (Forward Diffusion)
 * and all future modules (DDPM, DDIM, Reverse-Time SDE, Probability Flow ODE, Flow Matching).
 *
 * Performance characteristics:
 * - Static equations are rendered once on initialization and marked to prevent redundant work.
 * - Dynamic equations (updated during 60fps requestAnimationFrame playback or slider scrubbing)
 *   use dirty-checking (`_lastLatex`) plus an in-memory bounded LRU/Map cache over
 *   `katex.renderToString`, eliminating layout thrashing and redundant parsing.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.viz = GAI.viz || {};

  /**
   * Shared mathematical macros across all course modules for consistent notation.
   */
  const SHARED_MACROS = {
    '\\alphabar': '\\bar{\\alpha}',
    '\\R': '\\mathbb{R}',
    '\\N': '\\mathcal{N}',
    '\\E': '\\mathbb{E}',
    '\\Var': '\\operatorname{Var}',
    '\\Cov': '\\operatorname{Cov}',
    '\\SNR': '\\operatorname{SNR}',
    '\\dd': '\\mathrm{d}'
  };

  const MAX_CACHE_ENTRIES = 2500;
  const htmlCache = new Map();

  /**
   * Convert a LaTeX string into a KaTeX HTML string using an in-memory cache.
   * Falls back gracefully to text if KaTeX is unavailable.
   *
   * @param {string} latex
   * @param {boolean} [displayMode=false]
   * @returns {string}
   */
  function latexToHTML(latex, displayMode = false) {
    const clean = String(latex ?? '').trim();
    if (!clean) return '';

    const cacheKey = (displayMode ? 'D|' : 'I|') + clean;
    if (htmlCache.has(cacheKey)) {
      return htmlCache.get(cacheKey);
    }

    let rendered = clean;
    if (typeof global.katex !== 'undefined' && global.katex.renderToString) {
      try {
        rendered = global.katex.renderToString(clean, {
          displayMode: Boolean(displayMode),
          throwOnError: false,
          strict: false,
          macros: SHARED_MACROS
        });
      } catch (err) {
        console.warn('KaTeX render error for expression:', clean, err);
      }
    }

    if (htmlCache.size >= MAX_CACHE_ENTRIES) {
      // Evict oldest entry
      const oldestKey = htmlCache.keys().next().value;
      htmlCache.delete(oldestKey);
    }
    htmlCache.set(cacheKey, rendered);
    return rendered;
  }

  /**
   * Render a dynamic LaTeX expression into a target DOM element only when the
   * LaTeX string or display mode has changed since the last frame.
   *
   * @param {HTMLElement|null} element
   * @param {string} latex
   * @param {boolean} [displayMode=false]
   */
  function renderDynamicLatex(element, latex, displayMode = false) {
    if (!element) return;
    const modeFlag = Boolean(displayMode);
    if (element._lastLatex === latex && element._lastDisplayMode === modeFlag) {
      return;
    }
    element._lastLatex = latex;
    element._lastDisplayMode = modeFlag;
    element.innerHTML = latexToHTML(latex, modeFlag);
  }

  /**
   * Render all static mathematical expressions within a root container once:
   * 1. Elements with `data-latex="..."` (inline) or `data-latex-display="..."` (display block).
   * 2. Text nodes containing `\(...\)` or `\[...\]` via KaTeX's auto-render extension.
   *
   * Already-rendered static elements are tagged with `data-math-rendered="true"`
   * so calling this function on newly mounted module views will never re-render
   * previously typeset static equations.
   *
   * @param {HTMLElement} [rootElement=document.body]
   */
  function renderStaticMath(rootElement = document.body) {
    if (!rootElement) return;

    // 1. Explicit data-latex (inline) and data-latex-display (display block) elements
    const inlineNodes = rootElement.querySelectorAll('[data-latex]:not([data-math-rendered])');
    inlineNodes.forEach((node) => {
      const expr = node.getAttribute('data-latex');
      node.innerHTML = latexToHTML(expr, false);
      node.setAttribute('data-math-rendered', 'true');
    });

    const displayNodes = rootElement.querySelectorAll(
      '[data-latex-display]:not([data-math-rendered])'
    );
    displayNodes.forEach((node) => {
      const expr = node.getAttribute('data-latex-display');
      node.innerHTML = latexToHTML(expr, true);
      node.setAttribute('data-math-rendered', 'true');
    });

    // 2. Delimiter-based auto-render for prose containing \( ... \) and \[ ... \]
    if (typeof global.renderMathInElement === 'function') {
      try {
        global.renderMathInElement(rootElement, {
          delimiters: [
            { left: '\\[', right: '\\]', display: true },
            { left: '\\(', right: '\\)', display: false }
          ],
          throwOnError: false,
          strict: false,
          macros: SHARED_MACROS,
          ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'canvas'],
          ignoredClasses: ['katex', 'no-math-autorender']
        });
      } catch (err) {
        console.warn('KaTeX auto-render warning:', err);
      }
    }
  }

  GAI.viz.math = {
    SHARED_MACROS,
    latexToHTML,
    renderDynamicLatex,
    renderStaticMath
  };
})(window);
