/**
 * Generative AI Playground
 * Module: js/viz/schedule_canvas.js
 *
 * Interactive schedule curve plot displaying alpha_bar(t) = exp(-10t),
 * signal coefficient sqrt(alpha_bar(t)), and noise coefficient sqrt(1 - alpha_bar(t))
 * for t in [0, 1]. Supports direct click-and-drag scrubbing of t.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.viz = GAI.viz || {};

  class ScheduleCanvas {
    /**
     * @param {HTMLCanvasElement} canvas
     * @param {object} [options]
     */
    constructor(canvas, options = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.theme = options.theme || 'dark';
      this.onTimeScrub = options.onTimeScrub || null;
      this.currentSchedule = GAI.math.schedules.evaluateSchedule(0);
      this.dpr = window.devicePixelRatio || 1;
      this.width = 320;
      this.height = 150;
      this.isDragging = false;

      this.padding = { top: 18, right: 16, bottom: 26, left: 36 };
      this._bindEvents();
      this.resize();
    }

    _bindEvents() {
      window.addEventListener('resize', () => {
        this.resize();
        this.render(this.currentSchedule);
      });

      if (typeof ResizeObserver !== 'undefined' && this.canvas.parentElement) {
        this._ro = new ResizeObserver(() => {
          this.resize();
          this.render(this.currentSchedule);
        });
        this._ro.observe(this.canvas.parentElement);
      }

      const scrubFromEvent = (e) => {
        if (!this.onTimeScrub) return;
        const rect = this.canvas.getBoundingClientRect();
        const px = e.clientX - rect.left;
        const plotW = Math.max(1, this.width - this.padding.left - this.padding.right);
        const t = GAI.math.schedules.clampTime((px - this.padding.left) / plotW);
        this.onTimeScrub(t);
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
      const w = Math.max(220, Math.floor(rect.width || 320));
      const h = Math.max(120, Math.floor(rect.height || 145));
      this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      this.width = w;
      this.height = h;
      this.canvas.width = Math.floor(w * this.dpr);
      this.canvas.height = Math.floor(h * this.dpr);
    }

    setTheme(theme) {
      this.theme = theme;
      this.render(this.currentSchedule);
    }

    render(schedule) {
      if (schedule) {
        this.currentSchedule = schedule;
      }
      const sched = this.currentSchedule;
      const ctx = this.ctx;
      const palette = GAI.viz.palette.getCanvasTheme(this.theme);
      const { top, right, bottom, left } = this.padding;
      const plotW = Math.max(10, this.width - left - right);
      const plotH = Math.max(10, this.height - top - bottom);

      const toX = (t) => left + t * plotW;
      const toY = (v) => top + (1.0 - v) * plotH;

      ctx.save();
      ctx.scale(this.dpr, this.dpr);

      // Clear background
      ctx.fillStyle = palette.background;
      ctx.fillRect(0, 0, this.width, this.height);

      // Grid lines
      ctx.strokeStyle = palette.gridMajor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const yTick of [0, 0.5, 1.0]) {
        const py = toY(yTick);
        ctx.moveTo(left, py);
        ctx.lineTo(left + plotW, py);
      }
      for (const xTick of [0, 0.25, 0.5, 0.75, 1.0]) {
        const px = toX(xTick);
        ctx.moveTo(px, top);
        ctx.lineTo(px, top + plotH);
      }
      ctx.stroke();

      // Axis labels
      ctx.font = '500 10px "JetBrains Mono", "Consolas", monospace';
      ctx.fillStyle = palette.axisText;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('1.0', left - 6, toY(1.0));
      ctx.fillText('0.5', left - 6, toY(0.5));
      ctx.fillText('0.0', left - 6, toY(0.0));

      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('t=0', toX(0), top + plotH + 6);
      ctx.fillText('0.5', toX(0.5), top + plotH + 6);
      ctx.fillText('t=1', toX(1.0), top + plotH + 6);

      // Crossover marker t* = ln(2)/10 ≈ 0.0693 where SNR = 1
      const tCross = Math.LN2 / 10.0;
      const xCross = toX(tCross);
      ctx.save();
      ctx.strokeStyle = palette.mutedText;
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(xCross, top);
      ctx.lineTo(xCross, top + plotH);
      ctx.stroke();
      ctx.restore();

      const samples = 120;
      const drawCurve = (fn, color, lineWidth = 2.0, dashed = false) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        if (dashed) ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let i = 0; i <= samples; i++) {
          const tau = i / samples;
          const val = fn(tau);
          const px = toX(tau);
          const py = toY(val);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      };

      // 1. alpha_bar(t) = exp(-10t)
      drawCurve((tau) => GAI.math.schedules.alphaBar(tau), palette.curveAlphaBar, 1.8, true);
      // 2. sqrt(alpha_bar(t)) = exp(-5t)
      drawCurve((tau) => GAI.math.schedules.signalCoeff(tau), palette.curveSignal, 2.2, false);
      // 3. sqrt(1 - alpha_bar(t))
      drawCurve((tau) => GAI.math.schedules.noiseCoeff(tau), palette.curveNoise, 2.2, false);

      // Current time vertical scrub cursor
      const curX = toX(sched.t);
      ctx.strokeStyle = palette.cursorLine;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(curX, top);
      ctx.lineTo(curX, top + plotH);
      ctx.stroke();

      // Active dots on each curve
      const drawDot = (val, color) => {
        ctx.fillStyle = color;
        ctx.strokeStyle = palette.background;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(curX, toY(val), 4, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      };

      drawDot(sched.alphaBar, palette.curveAlphaBar);
      drawDot(sched.signalCoeff, palette.curveSignal);
      drawDot(sched.noiseCoeff, palette.curveNoise);

      ctx.restore();
    }
  }

  GAI.viz.ScheduleCanvas = ScheduleCanvas;
})(window);
