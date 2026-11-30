/**
 * Generative AI Playground
 * Module: js/viz/variance_canvas.js
 *
 * Interactive time-evolving marginal variance diagnostic plot comparing:
 *   - Analytical VP Diffusion average coordinate variance:
 *       V_VP(t) = e^{-10t}(sigma_0^2 + R^2/2) + 1 - e^{-10t}   (t = 1 - tau)
 *   - Analytical Flow Matching average coordinate variance:
 *       V_FM(tau) = (1 - tau)^2 + tau^2(sigma_0^2 + R^2/2)
 *   - Empirical primary/left and secondary/right trajectory average coordinate variance vs. time.
 * Supports direct click-and-drag scrubbing across discrete steps i in N..0.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.viz = GAI.viz || {};

  class VarianceCanvas {
    /**
     * @param {HTMLCanvasElement} canvas
     * @param {object} [options]
     */
    constructor(canvas, options = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.theme = options.theme || 'dark';
      this.onStepScrub = options.onStepScrub || null;
      this.lastState = null;
      this.dpr = window.devicePixelRatio || 1;
      this.width = 330;
      this.height = 140;
      this.isDragging = false;

      this.padding = { top: 18, right: 16, bottom: 26, left: 40 };
      this._bindEvents();
      this.resize();
    }

    _bindEvents() {
      window.addEventListener('resize', () => {
        this.resize();
        if (this.lastState) this.render(this.lastState);
      });

      if (typeof ResizeObserver !== 'undefined' && this.canvas.parentElement) {
        this._ro = new ResizeObserver(() => {
          this.resize();
          if (this.lastState) this.render(this.lastState);
        });
        this._ro.observe(this.canvas.parentElement);
      }

      const scrubFromEvent = (e) => {
        if (!this.onStepScrub || !this.lastState || !this.lastState.primaryTrajectory) return;
        const N = this.lastState.primaryTrajectory.numSteps;
        const rect = this.canvas.getBoundingClientRect();
        const px = e.clientX - rect.left;
        const plotW = Math.max(1, this.width - this.padding.left - this.padding.right);
        const progress = Math.max(0.0, Math.min(1.0, (px - this.padding.left) / plotW));
        const stepIdx = Math.round(N * (1.0 - progress));
        this.onStepScrub(stepIdx);
      };

      this.canvas.addEventListener('mousedown', (e) => {
        this.isDragging = true;
        scrubFromEvent(e);
      });
      window.addEventListener('mousemove', (e) => {
        if (this.isDragging) {
          scrubFromEvent(e);
        }
      });
      window.addEventListener('mouseup', () => {
        this.isDragging = false;
      });
    }

    resize() {
      const rect = this.canvas.getBoundingClientRect();
      const w = Math.max(220, Math.floor(rect.width || 330));
      const h = Math.max(115, Math.floor(rect.height || 135));
      this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      this.width = w;
      this.height = h;
      this.canvas.width = Math.floor(w * this.dpr);
      this.canvas.height = Math.floor(h * this.dpr);
    }

    setTheme(theme) {
      this.theme = theme;
      if (this.lastState) this.render(this.lastState);
    }

    /**
     * Render the analytical and empirical variance curves over generation progress tau in [0, 1].
     *
     * @param {object} state
     * @param {object} state.primaryTrajectory - Left / Primary sampler trajectory
     * @param {object} [state.secondaryTrajectory] - Right / Secondary sampler trajectory
     * @param {number} state.currentStepIndex - Discrete index i in 0..N (where tau = (N - i)/N)
     */
    render(state) {
      if (!state || !state.primaryTrajectory) return;
      this.lastState = state;

      const { primaryTrajectory, secondaryTrajectory, currentStepIndex } = state;
      const N = primaryTrajectory.numSteps;
      const telem1 = primaryTrajectory.stepTelemetry;
      const telem2 = secondaryTrajectory ? secondaryTrajectory.stepTelemetry : null;

      const priIsFM = Boolean(primaryTrajectory.isFlowMatching);
      const secIsFM = secondaryTrajectory ? Boolean(secondaryTrajectory.isFlowMatching) : priIsFM;
      const showFMTheory = priIsFM || secIsFM;
      const showVPTheory = !priIsFM || !secIsFM;

      const ctx = this.ctx;
      const palette = GAI.viz.palette.getCanvasTheme(this.theme);
      const { top, right, bottom, left } = this.padding;
      const plotW = Math.max(10, this.width - left - right);
      const plotH = Math.max(10, this.height - top - bottom);

      let yMin = 0.45;
      let yMax = 3.35;
      for (let i = 0; i <= N; i++) {
        const v1 = telem1[i].empiricalVariance;
        if (Number.isFinite(v1) && v1 < 12.0) {
          if (v1 > yMax) yMax = Math.min(8.0, v1 * 1.08);
          if (v1 < yMin) yMin = Math.max(0.0, v1 * 0.9);
        }
        if (telem2 && telem2[i]) {
          const v2 = telem2[i].empiricalVariance;
          if (Number.isFinite(v2) && v2 < 12.0) {
            if (v2 > yMax) yMax = Math.min(8.0, v2 * 1.08);
            if (v2 < yMin) yMin = Math.max(0.0, v2 * 0.9);
          }
        }
      }

      const stepToX = (i) => left + ((N - i) / Math.max(1, N)) * plotW;
      const valToY = (v) => {
        const clamped = Math.max(yMin, Math.min(yMax, v));
        return top + (1.0 - (clamped - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;
      };

      ctx.save();
      ctx.scale(this.dpr, this.dpr);

      ctx.fillStyle = palette.background;
      ctx.fillRect(0, 0, this.width, this.height);

      // Grid lines
      ctx.strokeStyle = palette.gridMajor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      const yTicks = [1.0, 2.0, 2.9425];
      for (const yt of yTicks) {
        if (yt >= yMin && yt <= yMax) {
          const py = valToY(yt);
          ctx.moveTo(left, py);
          ctx.lineTo(left + plotW, py);
        }
      }
      for (const prog of [0.0, 0.5, 1.0]) {
        const px = left + prog * plotW;
        ctx.moveTo(px, top);
        ctx.lineTo(px, top + plotH);
      }
      ctx.stroke();

      // Axis labels
      ctx.font = '500 10px "JetBrains Mono", "Consolas", monospace';
      ctx.fillStyle = palette.axisText;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('2.94', left - 5, valToY(2.9425));
      ctx.fillText('2.00', left - 5, valToY(2.0));
      ctx.fillText('1.00', left - 5, valToY(1.0));

      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      if (showFMTheory && showVPTheory) {
        ctx.fillText('τ=0 (t=1)', left + 22, top + plotH + 6);
        ctx.fillText('τ=0.5', left + 0.5 * plotW, top + plotH + 6);
        ctx.fillText('τ=1 (t=0)', left + plotW - 22, top + plotH + 6);
      } else if (priIsFM) {
        ctx.fillText('τ=0 (Z)', left + 18, top + plotH + 6);
        ctx.fillText('τ=0.5', left + 0.5 * plotW, top + plotH + 6);
        ctx.fillText('τ=1 (X)', left + plotW - 18, top + plotH + 6);
      } else {
        ctx.fillText('t=1 (i=N)', left + 18, top + plotH + 6);
        ctx.fillText('t=0.5', left + 0.5 * plotW, top + plotH + 6);
        ctx.fillText('t=0 (i=0)', left + plotW - 18, top + plotH + 6);
      }

      const denseSamples = 100;
      const sigma0 = primaryTrajectory.componentStd;
      const radius = primaryTrajectory.radius;

      // 1A. Theoretical VP Diffusion variance curve V_VP(1 - tau)
      if (showVPTheory) {
        ctx.save();
        ctx.strokeStyle = showFMTheory ? palette.curveNoise : palette.curveAlphaBar;
        ctx.lineWidth = 1.75;
        ctx.setLineDash(showFMTheory ? [2, 3] : [4, 3]);
        ctx.beginPath();
        for (let s = 0; s <= denseSamples; s++) {
          const tau = s / denseSamples;
          const t = 1.0 - tau;
          const ab = GAI.math.schedules.alphaBar(t);
          const vt = GAI.math.distributions.computeTheoreticalMarginalVariance(ab, sigma0, radius);
          const px = left + tau * plotW;
          const py = valToY(vt);
          if (s === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      // 1B. Theoretical Flow Matching variance curve V_FM(tau) = (1 - tau)^2 + tau^2(sigma_0^2 + R^2/2)
      if (showFMTheory && GAI.math.flowMatching) {
        ctx.save();
        ctx.strokeStyle = palette.curveAlphaBar;
        ctx.lineWidth = 1.85;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let s = 0; s <= denseSamples; s++) {
          const tau = s / denseSamples;
          const vFm = GAI.math.flowMatching.computeTheoreticalVarianceFM(tau, sigma0, radius);
          const px = left + tau * plotW;
          const py = valToY(vFm);
          if (s === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      // 2. Secondary / Right empirical variance curve (emerald)
      const secColor = this.theme === 'light' ? '#059669' : '#34d399';
      if (telem2 && telem2.length === N + 1) {
        ctx.save();
        ctx.strokeStyle = secColor;
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        let started = false;
        for (let i = N; i >= 0; i--) {
          const v = telem2[i].empiricalVariance;
          if (!Number.isFinite(v)) continue;
          const px = stepToX(i);
          const py = valToY(v);
          if (!started) {
            ctx.moveTo(px, py);
            started = true;
          } else {
            ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
        ctx.restore();
      }

      // 3. Primary / Left empirical variance curve (cyan-blue)
      const priColor = palette.curveSignal;
      ctx.save();
      ctx.strokeStyle = priColor;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      let startedPri = false;
      for (let i = N; i >= 0; i--) {
        const v = telem1[i].empiricalVariance;
        if (!Number.isFinite(v)) continue;
        const px = stepToX(i);
        const py = valToY(v);
        if (!startedPri) {
          ctx.moveTo(px, py);
          startedPri = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      ctx.restore();

      // Current step cursor
      const clampedStep = Math.max(0, Math.min(N, currentStepIndex));
      const curX = stepToX(clampedStep);
      ctx.strokeStyle = palette.cursorLine;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(curX, top);
      ctx.lineTo(curX, top + plotH);
      ctx.stroke();

      const drawDot = (val, color) => {
        if (!Number.isFinite(val)) return;
        ctx.fillStyle = color;
        ctx.strokeStyle = palette.background;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(curX, valToY(val), 3.8, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      };

      drawDot(telem1[clampedStep].theoreticalVariance, palette.curveAlphaBar);
      if (telem2 && telem2[clampedStep]) {
        if (showFMTheory && showVPTheory) {
          drawDot(telem2[clampedStep].theoreticalVariance, palette.curveNoise);
        }
        drawDot(telem2[clampedStep].empiricalVariance, secColor);
      }
      drawDot(telem1[clampedStep].empiricalVariance, priColor);

      ctx.restore();
    }
  }

  GAI.viz.VarianceCanvas = VarianceCanvas;
})(window);
