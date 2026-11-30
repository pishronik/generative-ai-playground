/**
 * Generative AI Playground
 * Module: js/viz/scatter_canvas.js
 *
 * High-DPI 2D scientific scatter plot, analytical component contour,
 * selectable vector field (Stein Score s_t, Reverse-Time SDE Drift b_SDE,
 * PF-ODE Velocity v_ODE, and Flow Matching Marginal Velocity v_tau),
 * exact analytical marginal reference sample overlay, and trajectory renderer.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.viz = GAI.viz || {};

  class ScatterCanvas2D {
    /**
     * @param {HTMLCanvasElement} canvas
     * @param {object} [options]
     */
    constructor(canvas, options = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.worldRange = options.worldRange || 4.25; // Visible coordinate extent [-4.25, 4.25]
      this.theme = options.theme || 'dark';
      this.presentationMode = false;
      this.mode = options.mode || 'forward'; // 'forward' or 'reverse'
      this.particleAccent = options.particleAccent || null;

      // Display options (shared & mode-specific)
      this.options = {
        colorByComponent: true,
        showContours: true,
        showGhostX0: false,
        showSampleTrails: false,
        // Reverse sampling & Flow Matching options
        showTargetContours: true,
        showSubsetTrajectories: true,
        showAnalyticalReference: false,
        showFmEndpoints: false,
        vectorFieldMode: 'none' // 'none' | 'score' | 'sde_drift' | 'ode_velocity' | 'fm_velocity'
      };

      // Interactive state
      this.hoveredParticle = null;
      this.hoveredParticleId = null;
      this.pinnedParticleId = null;
      this.onParticleInspect = options.onParticleInspect || null;

      // Latest render state reference for hit testing
      this.lastState = null;
      this.lastReverseState = null;
      this.dpr = window.devicePixelRatio || 1;
      this.width = 800;
      this.height = 600;

      this._bindEvents();
      this.resize();
    }

    _bindEvents() {
      this._onResize = () => {
        this.resize();
        this.redraw();
      };
      window.addEventListener('resize', this._onResize);

      if (typeof ResizeObserver !== 'undefined') {
        this._ro = new ResizeObserver(() => {
          this.resize();
          this.redraw();
        });
        if (this.canvas.parentElement) {
          this._ro.observe(this.canvas.parentElement);
        }
      }

      this.canvas.addEventListener('mousemove', (e) => this._handleMouseMove(e));
      this.canvas.addEventListener('mouseleave', () => {
        this.hoveredParticle = null;
        this.hoveredParticleId = null;
        this._notifyInspection();
        this.redraw();
      });
      this.canvas.addEventListener('click', (e) => this._handleClick(e));
    }

    redraw() {
      if (this.mode === 'reverse' && this.lastReverseState) {
        this.renderReverse(this.lastReverseState);
      } else if (this.lastState) {
        this.render(this.lastState);
      }
    }

    resize() {
      const rect = this.canvas.getBoundingClientRect();
      const w = Math.max(260, Math.floor(rect.width || 800));
      const h = Math.max(260, Math.floor(rect.height || 600));
      this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      this.width = w;
      this.height = h;

      const targetW = Math.floor(w * this.dpr);
      const targetH = Math.floor(h * this.dpr);
      if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
        this.canvas.width = targetW;
        this.canvas.height = targetH;
      }
    }

    worldToScreen(wx, wy) {
      const minDim = Math.min(this.width, this.height);
      const scale = (minDim * 0.45) / this.worldRange;
      const cx = this.width * 0.5;
      const cy = this.height * 0.5;
      return {
        x: cx + wx * scale,
        y: cy - wy * scale,
        scale
      };
    }

    screenToWorld(px, py) {
      const minDim = Math.min(this.width, this.height);
      const scale = (minDim * 0.45) / this.worldRange;
      const cx = this.width * 0.5;
      const cy = this.height * 0.5;
      return {
        x: (px - cx) / scale,
        y: (cy - py) / scale
      };
    }

    _findNearestParticle(px, py) {
      const maxDistSq = 18 * 18;
      let best = null;
      let bestDistSq = maxDistSq;

      if (this.mode === 'reverse' && this.lastReverseState) {
        const { trajectory, currentStepIndex } = this.lastReverseState;
        if (!trajectory || !trajectory.frames) return null;
        const coords = trajectory.frames[currentStepIndex];
        if (!coords) return null;
        const M = trajectory.numParticles;

        for (let m = 0; m < M; m++) {
          const wx = coords[2 * m];
          const wy = coords[2 * m + 1];
          if (!Number.isFinite(wx) || !Number.isFinite(wy)) continue;
          const s = this.worldToScreen(wx, wy);
          const dx = s.x - px;
          const dy = s.y - py;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestDistSq) {
            bestDistSq = d2;
            best = { id: m };
          }
        }
        return best;
      }

      if (!this.lastState || !this.lastState.particles) return null;
      const particles = this.lastState.particles;
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const s = this.worldToScreen(p.xt.x, p.xt.y);
        const dx = s.x - px;
        const dy = s.y - py;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          best = p;
        }
      }
      return best;
    }

    _handleMouseMove(e) {
      const rect = this.canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const nearest = this._findNearestParticle(px, py);
      const prevId = this.hoveredParticleId;
      const nextId = nearest ? nearest.id : null;

      this.canvas.style.cursor = nearest ? 'pointer' : 'crosshair';
      if (prevId !== nextId) {
        this.hoveredParticle = nearest;
        this.hoveredParticleId = nextId;
        this._notifyInspection();
        this.redraw();
      }
    }

    _handleClick(e) {
      const rect = this.canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const nearest = this._findNearestParticle(px, py);

      if (nearest) {
        if (this.pinnedParticleId === nearest.id) {
          this.pinnedParticleId = null;
        } else {
          this.pinnedParticleId = nearest.id;
        }
      } else {
        this.pinnedParticleId = null;
      }
      this._notifyInspection();
      this.redraw();
    }

    _getActiveInspectedParticle(particles) {
      if (!particles || particles.length === 0) return null;
      if (this.pinnedParticleId !== null && this.pinnedParticleId < particles.length) {
        return {
          particle: particles[this.pinnedParticleId],
          pinned: true
        };
      }
      if (this.hoveredParticle && this.hoveredParticle.id < particles.length) {
        return {
          particle: particles[this.hoveredParticle.id],
          pinned: false
        };
      }
      return null;
    }

    _getActiveReverseParticleId(numParticles) {
      if (this.pinnedParticleId !== null && this.pinnedParticleId < numParticles) {
        return { id: this.pinnedParticleId, pinned: true };
      }
      if (this.hoveredParticleId !== null && this.hoveredParticleId < numParticles) {
        return { id: this.hoveredParticleId, pinned: false };
      }
      return null;
    }

    _notifyInspection() {
      if (!this.onParticleInspect) return;
      if (this.mode === 'reverse') {
        if (!this.lastReverseState || !this.lastReverseState.trajectory) return;
        const active = this._getActiveReverseParticleId(this.lastReverseState.trajectory.numParticles);
        this.onParticleInspect(active ? active.id : null, active ? active.pinned : false);
        return;
      }
      if (!this.lastState) return;
      const active = this._getActiveInspectedParticle(this.lastState.particles);
      this.onParticleInspect(active ? active.particle : null, active ? active.pinned : false);
    }

    setTheme(theme) {
      this.theme = theme;
      this.redraw();
    }

    setPresentationMode(enabled) {
      this.presentationMode = Boolean(enabled);
      this.resize();
      this.redraw();
    }

    setOptions(partialOptions) {
      if ('showScoreField' in partialOptions && !('vectorFieldMode' in partialOptions)) {
        partialOptions.vectorFieldMode = partialOptions.showScoreField ? 'score' : 'none';
      }
      Object.assign(this.options, partialOptions);
      this.redraw();
    }

    /**
     * Forward Diffusion render entry point (Module 01).
     */
    render(state) {
      this.mode = 'forward';
      this.lastState = state;
      const ctx = this.ctx;
      const palette = GAI.viz.palette.getCanvasTheme(this.theme);
      const K = state.numComponents;
      const sched = state.schedule;

      ctx.save();
      ctx.scale(this.dpr, this.dpr);

      ctx.fillStyle = palette.background;
      ctx.fillRect(0, 0, this.width, this.height);

      this._drawGridAndAxes(ctx, palette);
      this._drawStandardNormalReference(ctx, palette, state.radius);

      if (this.options.showContours) {
        this._drawAnalyticalMarginalContours(ctx, palette, state);
      }

      if (this.options.showGhostX0) {
        this._drawGhostInitialPositions(ctx, palette, state.particles, K);
      }

      if (this.options.showSampleTrails) {
        this._drawSampleInterpolationTrails(ctx, palette, state.particles, K, sched);
      }

      this._drawParticles(ctx, palette, state.particles, K);

      const inspected = this._getActiveInspectedParticle(state.particles);
      if (inspected) {
        this._drawInspectedParticleTrajectory(
          ctx,
          palette,
          inspected.particle,
          K,
          sched,
          inspected.pinned
        );
      }

      ctx.restore();
    }

    /**
     * Reverse Sampling & Flow Matching render entry point (Modules 02–06 & Synchronized Comparisons).
     *
     * @param {object} revState
     * @param {object} revState.trajectory
     * @param {number} revState.currentStepIndex - Discrete index i in 0..N
     * @param {Float64Array} [revState.referenceMarginalCoords]
     */
    renderReverse(revState) {
      this.mode = 'reverse';
      this.lastReverseState = revState;
      const { trajectory, currentStepIndex, referenceMarginalCoords } = revState;
      if (!trajectory || !trajectory.frames) return;

      const ctx = this.ctx;
      const palette = GAI.viz.palette.getCanvasTheme(this.theme);
      const stepIdx = Math.max(0, Math.min(trajectory.numSteps, currentStepIndex));
      const stepTelem = trajectory.stepTelemetry[stepIdx];
      const coords = trajectory.frames[stepIdx];
      const isFM = Boolean(trajectory.isFlowMatching);
      const tau = isFM
        ? stepTelem.tau
        : 1.0 - (trajectory.discreteSchedule ? trajectory.discreteSchedule[stepIdx].t : stepTelem.t);
      const alphaBar = isFM
        ? stepTelem.qTau
        : trajectory.discreteSchedule
        ? trajectory.discreteSchedule[stepIdx].alphaBar
        : stepTelem.alphaBar;

      ctx.save();
      ctx.scale(this.dpr, this.dpr);

      // 1. Background
      ctx.fillStyle = palette.background;
      ctx.fillRect(0, 0, this.width, this.height);

      // 2. Coordinate grid and axes
      this._drawGridAndAxes(ctx, palette);

      // 3. Prior reference circles N(0, I_2) and target ring R
      this._drawStandardNormalReference(ctx, palette, trajectory.radius);

      // 4. Optional vector field overlay
      let vfMode = this.options.vectorFieldMode || 'none';
      // In side-by-side comparison between Flow Matching and VP PF-ODE, if ODE/FM velocity
      // is toggled, automatically render v_tau(y) on the Flow Matching pane and v_ODE on the VP pane!
      if (isFM && (vfMode === 'ode_velocity' || vfMode === 'fm_velocity')) {
        vfMode = 'fm_velocity';
      } else if (!isFM && vfMode === 'fm_velocity') {
        vfMode = 'ode_velocity';
      }

      if (vfMode !== 'none') {
        this._drawVectorFieldOverlay(
          ctx,
          palette,
          vfMode,
          trajectory.centers0,
          trajectory.componentStd,
          1.0 - tau,
          alphaBar,
          tau
        );
      }

      // 5. Optional target Gaussian component covariance contours (using FM or VP marginal!)
      if (this.options.showTargetContours) {
        this._drawTargetMixtureContours(
          ctx,
          palette,
          trajectory.centers0,
          trajectory.componentStd,
          trajectory.numComponents,
          alphaBar,
          isFM,
          tau
        );
      }

      // 6. Optional exact analytical marginal reference sample overlay
      if (this.options.showAnalyticalReference && referenceMarginalCoords) {
        this._drawAnalyticalReferenceCloud(ctx, palette, referenceMarginalCoords);
      }

      // 7. Optional initial Z and final X endpoints for Conditional Flow Matching
      if (this.options.showFmEndpoints && trajectory.samplerType === 'fm_conditional') {
        this._drawFmConditionalEndpoints(ctx, palette, trajectory);
      }

      // 8. Optional multi-step trajectories for a representative subset of particles
      if (this.options.showSubsetTrajectories) {
        this._drawReverseSubsetTrajectories(ctx, palette, trajectory, stepIdx);
      }

      // 9. Particle cloud at current step (uncolored by target component)
      this._drawReverseParticleCloud(ctx, palette, coords, trajectory.samplerType);

      // 10. Inspected / Pinned particle full trajectory & velocity / denoising predictors
      const activeIdObj = this._getActiveReverseParticleId(trajectory.numParticles);
      if (activeIdObj) {
        this._drawInspectedReverseParticle(
          ctx,
          palette,
          trajectory,
          stepIdx,
          activeIdObj.id,
          activeIdObj.pinned
        );
      }

      // 11. Transparent banner if particles lie outside viewport or overflow numerically
      if (stepTelem && (stepTelem.outOfViewportCount > 0 || stepTelem.nonFiniteCount > 0)) {
        this._drawOutOfBoundsBanner(ctx, palette, stepTelem, trajectory.numParticles);
      }

      ctx.restore();
    }

    _drawGridAndAxes(ctx, palette) {
      const origin = this.worldToScreen(0, 0);
      const scale = origin.scale;
      const maxCoord = Math.ceil(Math.max(this.width, this.height) / (2 * scale));

      ctx.lineWidth = 1;
      ctx.strokeStyle = palette.gridMinor;
      ctx.beginPath();
      for (let g = -maxCoord; g <= maxCoord; g += 0.5) {
        if (Math.abs(g % 1) < 1e-6) continue;
        const sx = origin.x + g * scale;
        const sy = origin.y - g * scale;
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, this.height);
        ctx.moveTo(0, sy);
        ctx.lineTo(this.width, sy);
      }
      ctx.stroke();

      ctx.strokeStyle = palette.gridMajor;
      ctx.beginPath();
      for (let g = -maxCoord; g <= maxCoord; g += 1) {
        if (g === 0) continue;
        const sx = origin.x + g * scale;
        const sy = origin.y - g * scale;
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, this.height);
        ctx.moveTo(0, sy);
        ctx.lineTo(this.width, sy);
      }
      ctx.stroke();

      ctx.lineWidth = 1.25;
      ctx.strokeStyle = palette.axisLine;
      ctx.beginPath();
      ctx.moveTo(origin.x, 0);
      ctx.lineTo(origin.x, this.height);
      ctx.moveTo(0, origin.y);
      ctx.lineTo(this.width, origin.y);
      ctx.stroke();

      const fontSize = this.presentationMode ? 13 : 11;
      ctx.font = `500 ${fontSize}px "JetBrains Mono", "Consolas", monospace`;
      ctx.fillStyle = palette.axisText;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';

      for (let g = -4; g <= 4; g += 1) {
        if (g === 0) continue;
        const sx = origin.x + g * scale;
        if (sx > 24 && sx < this.width - 24) {
          ctx.fillText(g.toString(), sx, origin.y + 6);
        }
      }

      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let g = -4; g <= 4; g += 1) {
        if (g === 0) continue;
        const sy = origin.y - g * scale;
        if (sy > 20 && sy < this.height - 20) {
          ctx.fillText(g.toString(), origin.x - 8, sy);
        }
      }

      ctx.font = `600 ${fontSize + 1}px "Inter", system-ui, sans-serif`;
      ctx.fillStyle = palette.axisText;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';
      ctx.fillText('x₁', this.width - 14, origin.y - 8);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText('x₂', origin.x + 10, 12);
    }

    _drawStandardNormalReference(ctx, palette, ringRadius) {
      const origin = this.worldToScreen(0, 0);
      const scale = origin.scale;

      ctx.save();
      ctx.fillStyle = palette.stdNormalFill;
      ctx.beginPath();
      ctx.arc(origin.x, origin.y, 1.0 * scale, 0, 2 * Math.PI);
      ctx.fill();

      ctx.strokeStyle = palette.stdNormalCircle;
      ctx.lineWidth = this.presentationMode ? 1.6 : 1.2;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.arc(origin.x, origin.y, 1.0 * scale, 0, 2 * Math.PI);
      ctx.stroke();

      ctx.setLineDash([3, 6]);
      ctx.beginPath();
      ctx.arc(origin.x, origin.y, 2.0 * scale, 0, 2 * Math.PI);
      ctx.stroke();

      ctx.strokeStyle = palette.gridMajor;
      ctx.setLineDash([2, 4]);
      ctx.beginPath();
      ctx.arc(origin.x, origin.y, ringRadius * scale, 0, 2 * Math.PI);
      ctx.stroke();

      const labelFont = this.presentationMode ? 12 : 10.5;
      ctx.font = `500 ${labelFont}px "Inter", system-ui, sans-serif`;
      ctx.fillStyle = palette.mutedText;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      const angle = -Math.PI / 4;
      ctx.fillText(
        '𝒩(0, I₂) 1σ',
        origin.x + Math.cos(angle) * 1.0 * scale + 5,
        origin.y - Math.sin(angle) * 1.0 * scale - 3
      );
      ctx.fillText(
        '2σ',
        origin.x + Math.cos(angle) * 2.0 * scale + 5,
        origin.y - Math.sin(angle) * 2.0 * scale - 3
      );
      ctx.restore();
    }

    _drawAnalyticalMarginalContours(ctx, palette, state) {
      const { centers, componentStd, numComponents, schedule } = state;
      const marginal = GAI.math.distributions.getAnalyticalMarginal(
        centers,
        componentStd,
        schedule.alphaBar
      );
      const origin = this.worldToScreen(0, 0);
      const scale = origin.scale;
      const stdT = marginal.componentStdT;

      ctx.save();
      for (let k = 0; k < marginal.centersT.length; k++) {
        const c0 = centers[k];
        const ct = marginal.centersT[k];
        const s0 = this.worldToScreen(c0.x, c0.y);
        const st = this.worldToScreen(ct.x, ct.y);
        const color = GAI.viz.palette.getComponentColor(numComponents, k, this.theme);

        ctx.strokeStyle = color.fill;
        ctx.globalAlpha = 0.22;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(s0.x, s0.y);
        ctx.lineTo(origin.x, origin.y);
        ctx.stroke();

        ctx.setLineDash([]);
        ctx.globalAlpha = 0.48;
        ctx.lineWidth = this.presentationMode ? 2.0 : 1.4;
        ctx.beginPath();
        ctx.arc(st.x, st.y, stdT * scale, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.globalAlpha = 0.18;
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        ctx.arc(st.x, st.y, 2.0 * stdT * scale, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.globalAlpha = 0.9;
        ctx.fillStyle = color.fill;
        ctx.strokeStyle = palette.background;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(st.x, st.y, this.presentationMode ? 5 : 4, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }

    /**
     * Draw target Gaussian mixture component covariance contours N(mu_k, sigma_0^2 I_2)
     * plus faint current time-marginal component contours (using the Flow Matching marginal
     * N(tau * mu_k, q_tau I_2) when isFM is true, or VP marginal N(sqrt(alpha_bar) mu_k, sigma_t^2 I_2)
     * when isFM is false).
     */
    _drawTargetMixtureContours(ctx, palette, centers0, sigma0, K, alphaBar, isFM = false, tau = 1.0) {
      const origin = this.worldToScreen(0, 0);
      const scale = origin.scale;
      const marginal = isFM
        ? GAI.math.flowMatching.getAnalyticalMarginalFM(centers0, sigma0, tau)
        : GAI.math.distributions.getAnalyticalMarginal(centers0, sigma0, alphaBar);
      const centersT = isFM ? marginal.centersTau : marginal.centersT;

      ctx.save();
      for (let k = 0; k < K; k++) {
        const c0 = centers0[k];
        const ct = centersT[k];
        const s0 = this.worldToScreen(c0.x, c0.y);
        const st = this.worldToScreen(ct.x, ct.y);
        const color = GAI.viz.palette.getComponentColor(K, k, this.theme);

        // Target data component 1-sigma and 2-sigma circles
        ctx.strokeStyle = color.fill;
        ctx.setLineDash([]);
        ctx.globalAlpha = 0.58;
        ctx.lineWidth = this.presentationMode ? 2.0 : 1.5;
        ctx.beginPath();
        ctx.arc(s0.x, s0.y, sigma0 * scale, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.globalAlpha = 0.25;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(s0.x, s0.y, 2.0 * sigma0 * scale, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.globalAlpha = 0.85;
        ctx.fillStyle = color.fill;
        ctx.beginPath();
        ctx.arc(s0.x, s0.y, 3.2, 0, 2 * Math.PI);
        ctx.fill();

        // Faint evolving marginal contour at current time
        const showEvolving = isFM ? tau < 0.999 : alphaBar < 0.999;
        if (showEvolving) {
          ctx.strokeStyle = color.fill;
          ctx.setLineDash([3, 4]);
          ctx.globalAlpha = 0.22;
          ctx.lineWidth = 1.05;
          ctx.beginPath();
          ctx.arc(st.x, st.y, marginal.componentStdTau ? marginal.componentStdTau * scale : marginal.componentStdT * scale, 0, 2 * Math.PI);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    /**
     * Draw faint reference dots for initial noise Z^{(m)} and target data X^{(m)}
     * in Conditional Flow Matching mode.
     */
    _drawFmConditionalEndpoints(ctx, palette, trajectory) {
      if (!trajectory.zCoords || !trajectory.xCoords) return;
      ctx.save();
      const M = trajectory.numParticles;
      const r = this.presentationMode ? 2.3 : 1.7;

      // Initial Z endpoints (faint slate)
      ctx.fillStyle = palette.ghostParticle;
      ctx.globalAlpha = 0.35;
      ctx.beginPath();
      for (let m = 0; m < M; m++) {
        const sZ = this.worldToScreen(trajectory.zCoords[2 * m], trajectory.zCoords[2 * m + 1]);
        ctx.moveTo(sZ.x + r, sZ.y);
        ctx.arc(sZ.x, sZ.y, r, 0, 2 * Math.PI);
      }
      ctx.fill();

      // Target X endpoints (faint rose/coral)
      ctx.fillStyle = this.theme === 'light' ? 'rgba(225, 29, 72, 0.32)' : 'rgba(251, 113, 133, 0.32)';
      ctx.beginPath();
      for (let m = 0; m < M; m++) {
        const sX = this.worldToScreen(trajectory.xCoords[2 * m], trajectory.xCoords[2 * m + 1]);
        ctx.moveTo(sX.x + r, sX.y);
        ctx.arc(sX.x, sX.y, r, 0, 2 * Math.PI);
      }
      ctx.fill();
      ctx.restore();
    }

    /**
     * Draw an independent reference sample from the exact analytical marginal
     * as hollow amber rings.
     */
    _drawAnalyticalReferenceCloud(ctx, palette, refCoords) {
      ctx.save();
      const M = refCoords.length >> 1;
      const r = this.presentationMode ? 3.2 : 2.5;
      ctx.strokeStyle = this.theme === 'light' ? 'rgba(217, 119, 6, 0.55)' : 'rgba(251, 191, 36, 0.48)';
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      for (let m = 0; m < M; m++) {
        const s = this.worldToScreen(refCoords[2 * m], refCoords[2 * m + 1]);
        ctx.moveTo(s.x + r, s.y);
        ctx.arc(s.x, s.y, r, 0, 2 * Math.PI);
      }
      ctx.stroke();
      ctx.restore();
    }

    /**
     * Draw the selected vector field overlay across a uniform 2D grid:
     *   - 'score'        : s_t(x) = grad_x log p_t(x)
     *   - 'sde_drift'    : b_SDE(x, t) = 5 x + 10 s_t(x)
     *   - 'ode_velocity' : v_ODE(x, t) = 5 x + 5 s_t(x)
     *   - 'fm_velocity'  : v_tau(y) = E[X - Z | Y_tau = y]
     *
     * Uses consistent arrow scaling L(||F||) = L_max * tanh(||F|| / 8.0) across all fields.
     */
    _drawVectorFieldOverlay(ctx, palette, fieldMode, centers0, sigma0, t, alphaBar, tau = 0.5) {
      ctx.save();
      const gridLim = 3.6;
      const step = 0.6;
      const origin = this.worldToScreen(0, 0);
      const maxArrowPx = Math.min(23, origin.scale * step * 0.44);
      const referenceScale = 8.0;
      const pt = { x: 0, y: 0 };

      let arrowColor;
      let fieldBadgeText;
      if (fieldMode === 'fm_velocity') {
        arrowColor = this.theme === 'light' ? 'rgba(5, 150, 105, 0.62)' : 'rgba(52, 211, 153, 0.58)';
        fieldBadgeText = `Vector Field: FM Marginal Velocity  v_τ(y) = E[X−Z | Y_τ=y] (τ=${tau.toFixed(2)})  [len ∝ tanh(‖F‖/8)]`;
      } else if (fieldMode === 'sde_drift') {
        arrowColor = this.theme === 'light' ? 'rgba(124, 58, 237, 0.58)' : 'rgba(167, 139, 250, 0.55)';
        fieldBadgeText = 'Vector Field: Reverse SDE Drift  b_SDE(x,t) = 5x + 10 s_t(x)   [len ∝ tanh(‖F‖/8)]';
      } else if (fieldMode === 'ode_velocity') {
        arrowColor = this.theme === 'light' ? 'rgba(5, 150, 105, 0.58)' : 'rgba(52, 211, 153, 0.55)';
        fieldBadgeText = 'Vector Field: VP PF-ODE Velocity  v_ODE(x,t) = 5x + 5 s_t(x)   [len ∝ tanh(‖F‖/8)]';
      } else {
        arrowColor = this.theme === 'light' ? 'rgba(2, 132, 199, 0.54)' : 'rgba(56, 189, 248, 0.5)';
        fieldBadgeText = 'Vector Field: Stein Score  s_t(x) = ∇_x log p_t(x)   [len ∝ tanh(‖F‖/8)]';
      }

      ctx.strokeStyle = arrowColor;
      ctx.fillStyle = arrowColor;
      ctx.lineWidth = this.presentationMode ? 1.55 : 1.2;

      for (let gx = -gridLim; gx <= gridLim + 1e-5; gx += step) {
        for (let gy = -gridLim; gy <= gridLim + 1e-5; gy += step) {
          pt.x = gx;
          pt.y = gy;

          let fx;
          let fy;
          if (fieldMode === 'fm_velocity') {
            const vFm = GAI.math.flowMatching.exactMarginalVelocityFM(pt, tau, centers0, sigma0);
            fx = vFm.x;
            fy = vFm.y;
          } else {
            const score = GAI.math.distributions.exactMarginalScore(pt, centers0, sigma0, alphaBar);
            if (fieldMode === 'sde_drift') {
              fx = 5.0 * gx + 10.0 * score.x;
              fy = 5.0 * gy + 10.0 * score.y;
            } else if (fieldMode === 'ode_velocity') {
              fx = 5.0 * gx + 5.0 * score.x;
              fy = 5.0 * gy + 5.0 * score.y;
            } else {
              fx = score.x;
              fy = score.y;
            }
          }

          const mag = Math.hypot(fx, fy);
          if (mag < 1e-4) continue;

          const lenPx = maxArrowPx * Math.tanh(mag / referenceScale);
          if (lenPx < 1.8) continue;

          const sPos = this.worldToScreen(gx, gy);
          const ux = fx / mag;
          const uy = -fy / mag;

          const endX = sPos.x + ux * lenPx;
          const endY = sPos.y + uy * lenPx;

          ctx.beginPath();
          ctx.moveTo(sPos.x, sPos.y);
          ctx.lineTo(endX, endY);
          ctx.stroke();

          const headLen = Math.min(5.5, lenPx * 0.42);
          const angle = Math.atan2(uy, ux);
          ctx.beginPath();
          ctx.moveTo(endX, endY);
          ctx.lineTo(
            endX - headLen * Math.cos(angle - Math.PI / 6),
            endY - headLen * Math.sin(angle - Math.PI / 6)
          );
          ctx.lineTo(
            endX - headLen * Math.cos(angle + Math.PI / 6),
            endY - headLen * Math.sin(angle + Math.PI / 6)
          );
          ctx.closePath();
          ctx.fill();
        }
      }

      const fontSize = this.presentationMode ? 12 : 10.5;
      ctx.font = `600 ${fontSize}px "JetBrains Mono", "Consolas", monospace`;
      this._drawPillLabel(ctx, palette, fieldBadgeText, 12, this.height - 16, palette.titleText);

      ctx.restore();
    }

    /**
     * Draw multi-step trajectory polylines for a small deterministic subset of 14 particles.
     */
    _drawReverseSubsetTrajectories(ctx, palette, trajectory, currentStepIndex) {
      const { frames, numSteps, numParticles } = trajectory;
      if (currentStepIndex >= numSteps) return;

      ctx.save();
      const subsetCount = Math.min(14, numParticles);
      const stride = Math.max(1, Math.floor(numParticles / subsetCount));

      const lineColor =
        this.theme === 'light' ? 'rgba(124, 58, 237, 0.45)' : 'rgba(167, 139, 250, 0.48)';
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = this.presentationMode ? 1.6 : 1.25;

      for (let idx = 0; idx < subsetCount; idx++) {
        const m = (idx * stride) % numParticles;

        ctx.beginPath();
        let penDown = false;
        for (let s = numSteps; s >= currentStepIndex; s--) {
          const f = frames[s];
          const wx = f[2 * m];
          const wy = f[2 * m + 1];
          if (!Number.isFinite(wx) || !Number.isFinite(wy)) {
            penDown = false;
            continue;
          }
          const pt = this.worldToScreen(wx, wy);
          if (!penDown) {
            ctx.moveTo(pt.x, pt.y);
            penDown = true;
          } else {
            ctx.lineTo(pt.x, pt.y);
          }
        }
        ctx.stroke();

        const fN = frames[numSteps];
        const pStart = this.worldToScreen(fN[2 * m], fN[2 * m + 1]);
        ctx.fillStyle = palette.background;
        ctx.beginPath();
        ctx.arc(pStart.x, pStart.y, 2.5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      }

      ctx.restore();
    }

    /**
     * Draw all M particles in the cloud at the current step.
     * Particles are NOT colored by a preassigned target mixture component.
     */
    _drawReverseParticleCloud(ctx, palette, coords, samplerType) {
      if (!coords) return;
      ctx.save();
      const M = coords.length >> 1;
      const baseRadius = this.presentationMode
        ? M > 1800
          ? 3.6
          : 4.4
        : M > 1800
        ? 2.5
        : 3.3;

      ctx.globalAlpha = M > 1500 ? 0.78 : 0.86;
      let defaultColor = palette.uniformParticle;
      if (
        samplerType === 'ddim' ||
        samplerType === 'ode_euler' ||
        samplerType === 'ode_heun' ||
        samplerType === 'fm_euler' ||
        samplerType === 'fm_heun'
      ) {
        defaultColor = this.theme === 'light' ? '#0d9488' : '#2dd4bf';
      } else if (samplerType === 'fm_conditional') {
        defaultColor = this.theme === 'light' ? '#7c3aed' : '#a78bfa';
      } else if (samplerType === 'reverse_sde') {
        defaultColor = this.theme === 'light' ? '#2563eb' : '#38bdf8';
      }

      ctx.fillStyle = this.particleAccent || defaultColor;
      ctx.beginPath();
      for (let m = 0; m < M; m++) {
        const wx = coords[2 * m];
        const wy = coords[2 * m + 1];
        if (!Number.isFinite(wx) || !Number.isFinite(wy)) continue;
        const s = this.worldToScreen(wx, wy);
        ctx.moveTo(s.x + baseRadius, s.y);
        ctx.arc(s.x, s.y, baseRadius, 0, 2 * Math.PI);
      }
      ctx.fill();
      ctx.restore();
    }

    /**
     * Helper to draw a vector arrow from screen point (x0, y0) with world displacement (vx, vy).
     */
    _drawVectorArrowOnParticle(ctx, sPos, vx, vy, color, scaleFactor = 0.25) {
      const origin = this.worldToScreen(0, 0);
      const endX = sPos.x + vx * origin.scale * scaleFactor;
      const endY = sPos.y - vy * origin.scale * scaleFactor;
      const lenPx = Math.hypot(endX - sPos.x, endY - sPos.y);
      if (lenPx < 2.0) return { endX, endY };

      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = this.presentationMode ? 2.4 : 1.9;
      ctx.beginPath();
      ctx.moveTo(sPos.x, sPos.y);
      ctx.lineTo(endX, endY);
      ctx.stroke();

      const headLen = Math.min(7.0, lenPx * 0.35);
      const angle = Math.atan2(endY - sPos.y, endX - sPos.x);
      ctx.beginPath();
      ctx.moveTo(endX, endY);
      ctx.lineTo(
        endX - headLen * Math.cos(angle - Math.PI / 6),
        endY - headLen * Math.sin(angle - Math.PI / 6)
      );
      ctx.lineTo(
        endX - headLen * Math.cos(angle + Math.PI / 6),
        endY - headLen * Math.sin(angle + Math.PI / 6)
      );
      ctx.closePath();
      ctx.fill();
      ctx.restore();

      return { endX, endY };
    }

    /**
     * Highlight a hovered or pinned particle #m during reverse sampling or Flow Matching.
     * In Flow Matching modes, renders:
     *   - For Conditional Interpolation ('fm_conditional'):
     *       * Straight line from Z^{(m)} -> Y_tau^{(m)} -> X^{(m)}
     *       * Conditional velocity arrow U^{(m)} = X^{(m)} - Z^{(m)} (amber)
     *       * Marginal velocity arrow v_tau(Y_tau^{(m)}) (emerald)
     *       * Dashed residual connector between U^{(m)} and v_tau(Y_tau^{(m)})
     *   - For Flow Matching Marginal ODE ('fm_heun' / 'fm_euler'):
     *       * Curved ODE trajectory from Y_0^{(m)} = Z^{(m)} -> Y_tau^{(m)} -> Y_1^{(m)}
     *       * Instantaneous marginal velocity arrow v_tau(Y_tau^{(m)}) (emerald)
     */
    _drawInspectedReverseParticle(ctx, palette, trajectory, currentStepIndex, particleId, isPinned) {
      const { frames, numSteps, centers0, componentStd, discreteSchedule } = trajectory;
      if (particleId < 0 || particleId >= trajectory.numParticles) return;

      const fi = frames[currentStepIndex];
      const curX = fi[2 * particleId];
      const curY = fi[2 * particleId + 1];
      if (!Number.isFinite(curX) || !Number.isFinite(curY)) return;

      ctx.save();
      const accentColor = this.theme === 'light' ? '#d97706' : '#fbbf24';
      const velGreenColor = this.theme === 'light' ? '#059669' : '#34d399';
      const condPinkColor = this.theme === 'light' ? '#e11d48' : '#fb7185';
      const isFM = Boolean(trajectory.isFlowMatching);
      const stepTelem = trajectory.stepTelemetry[currentStepIndex];

      // 1. Remaining path i -> 0 (dashed)
      if (currentStepIndex > 0) {
        ctx.strokeStyle = palette.highlightPrimary;
        ctx.lineWidth = this.presentationMode ? 2.0 : 1.5;
        ctx.setLineDash([4, 4]);
        ctx.globalAlpha = 0.55;
        ctx.beginPath();
        let penDown = false;
        for (let s = currentStepIndex; s >= 0; s--) {
          const f = frames[s];
          const wx = f[2 * particleId];
          const wy = f[2 * particleId + 1];
          if (!Number.isFinite(wx) || !Number.isFinite(wy)) continue;
          const pt = this.worldToScreen(wx, wy);
          if (!penDown) {
            ctx.moveTo(pt.x, pt.y);
            penDown = true;
          } else {
            ctx.lineTo(pt.x, pt.y);
          }
        }
        ctx.stroke();
      }

      // 2. Elapsed path N -> i (solid)
      ctx.setLineDash([]);
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = this.presentationMode ? 3.0 : 2.3;
      ctx.globalAlpha = 0.96;
      ctx.beginPath();
      let penDownElapsed = false;
      for (let s = numSteps; s >= currentStepIndex; s--) {
        const f = frames[s];
        const wx = f[2 * particleId];
        const wy = f[2 * particleId + 1];
        if (!Number.isFinite(wx) || !Number.isFinite(wy)) continue;
        const pt = this.worldToScreen(wx, wy);
        if (!penDownElapsed) {
          ctx.moveTo(pt.x, pt.y);
          penDownElapsed = true;
        } else {
          ctx.lineTo(pt.x, pt.y);
        }
      }
      ctx.stroke();

      const fN = frames[numSteps];
      const f0 = frames[0];
      const sN = this.worldToScreen(fN[2 * particleId], fN[2 * particleId + 1]);
      const si = this.worldToScreen(curX, curY);

      const fontSize = this.presentationMode ? 12.5 : 11;
      ctx.font = `700 ${fontSize}px "JetBrains Mono", "Consolas", monospace`;

      if (isFM) {
        const tau = stepTelem.tau;
        const vMarg = GAI.math.flowMatching.exactMarginalVelocityFM(
          { x: curX, y: curY },
          tau,
          centers0,
          componentStd
        );
        const tipMarg = this._drawVectorArrowOnParticle(ctx, si, vMarg.x, vMarg.y, velGreenColor, 0.28);
        this._drawPillLabel(ctx, palette, `v_τ`, tipMarg.endX + 6, tipMarg.endY - 8, velGreenColor);

        if (trajectory.samplerType === 'fm_conditional' && trajectory.uCoords) {
          const ux = trajectory.uCoords[2 * particleId];
          const uy = trajectory.uCoords[2 * particleId + 1];
          const tipCond = this._drawVectorArrowOnParticle(ctx, si, ux, uy, condPinkColor, 0.28);
          this._drawPillLabel(ctx, palette, `U=X−Z`, tipCond.endX + 6, tipCond.endY + 10, condPinkColor);

          // Dashed residual line between U and v_tau tips
          ctx.save();
          ctx.strokeStyle = palette.highlightPrimary;
          ctx.lineWidth = 1.2;
          ctx.setLineDash([2, 2]);
          ctx.globalAlpha = 0.65;
          ctx.beginPath();
          ctx.moveTo(tipCond.endX, tipCond.endY);
          ctx.lineTo(tipMarg.endX, tipMarg.endY);
          ctx.stroke();
          ctx.restore();
        }
      } else if (currentStepIndex > 0 && discreteSchedule) {
        // Tweedie clean estimate hat{x}_0(X_i, t_i) reference ray for VP reverse samplers
        const stepSched = discreteSchedule[currentStepIndex];
        const denoise = GAI.math.samplers.predictDenoisingState(
          { x: curX, y: curY },
          stepSched.alphaBar,
          centers0,
          componentStd
        );
        const sHat0 = this.worldToScreen(denoise.x0Hat.x, denoise.x0Hat.y);

        ctx.strokeStyle = velGreenColor;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(si.x, si.y);
        ctx.lineTo(sHat0.x, sHat0.y);
        ctx.stroke();

        ctx.setLineDash([]);
        ctx.fillStyle = velGreenColor;
        ctx.strokeStyle = palette.background;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(sHat0.x, sHat0.y, 4.5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();

        this._drawPillLabel(ctx, palette, `x̂₀`, sHat0.x + 8, sHat0.y - 10, velGreenColor);
      }

      // Marker at initial noise Z / X_N
      ctx.setLineDash([]);
      ctx.fillStyle = palette.background;
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(sN.x, sN.y, 5.0, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();

      // Marker at final endpoint X / Y_1 / X_0
      if (Number.isFinite(f0[2 * particleId]) && Number.isFinite(f0[2 * particleId + 1])) {
        const s0 = this.worldToScreen(f0[2 * particleId], f0[2 * particleId + 1]);
        ctx.fillStyle = palette.background;
        ctx.strokeStyle = palette.highlightPrimary;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(s0.x, s0.y, 4.5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();

        if (currentStepIndex > 0) {
          const endLabel =
            trajectory.samplerType === 'fm_conditional'
              ? 'X'
              : isFM
              ? 'Y₁'
              : 'x₀';
          this._drawPillLabel(ctx, palette, endLabel, s0.x + 8, s0.y + 10, palette.axisText);
        }
      }

      // Glowing marker at current state
      ctx.fillStyle = accentColor;
      ctx.strokeStyle = palette.highlightPrimary;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(si.x, si.y, this.presentationMode ? 7.5 : 6.2, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();

      const startLabel = isFM ? 'Z' : 'x_N';
      const currSym = isFM ? 'Y_τ' : 'xᵢ';
      this._drawPillLabel(ctx, palette, startLabel, sN.x + 8, sN.y - 10, accentColor);
      this._drawPillLabel(
        ctx,
        palette,
        isPinned ? `${currSym} (#${particleId} pinned)` : `${currSym} (#${particleId})`,
        si.x + 11,
        si.y - 11,
        palette.highlightPrimary
      );

      ctx.restore();
    }

    /**
     * Draw a transparent banner when particles lie outside the fixed plotting viewport
     * [-4.25, 4.25]^2 or when non-finite coordinates occur (never clipped silently).
     */
    _drawOutOfBoundsBanner(ctx, palette, stepTelem, totalParticles) {
      ctx.save();
      const fontSize = this.presentationMode ? 12 : 10.5;
      ctx.font = `600 ${fontSize}px "JetBrains Mono", "Consolas", monospace`;
      if (stepTelem.nonFiniteCount > 0) {
        const warnColor = this.theme === 'light' ? '#dc2626' : '#fb7185';
        const msg = `⚠ ${stepTelem.nonFiniteCount}/${totalParticles} non-finite particles (numerical overflow)`;
        const metrics = ctx.measureText(msg);
        const x = Math.max(10, this.width - metrics.width - 26);
        this._drawPillLabel(ctx, palette, msg, x, 20, warnColor);
      } else if (stepTelem.outOfViewportCount > 0) {
        const infoColor = palette.axisText;
        const msg = `Viewport Note: ${stepTelem.outOfViewportCount}/${totalParticles} particles outside [-4.25, 4.25]² (unclipped, max |x| = ${stepTelem.maxAbsCoord.toFixed(2)})`;
        const metrics = ctx.measureText(msg);
        const x = Math.max(10, this.width - metrics.width - 26);
        this._drawPillLabel(ctx, palette, msg, x, 20, infoColor);
      }
      ctx.restore();
    }

    _drawGhostInitialPositions(ctx, palette, particles, K) {
      ctx.save();
      const radius = this.presentationMode ? 2.5 : 1.8;
      ctx.globalAlpha = 0.24;
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const s0 = this.worldToScreen(p.x0.x, p.x0.y);
        const color = this.options.colorByComponent
          ? GAI.viz.palette.getComponentColor(K, p.component, this.theme).fill
          : palette.ghostParticle;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(s0.x, s0.y, radius, 0, 2 * Math.PI);
        ctx.fill();
      }
      ctx.restore();
    }

    _drawSampleInterpolationTrails(ctx, palette, particles, K, schedule) {
      ctx.save();
      const stride = Math.max(1, Math.floor(particles.length / 48));
      const steps = 18;
      const currentT = schedule.t;
      if (currentT <= 0.001) {
        ctx.restore();
        return;
      }

      ctx.lineWidth = this.presentationMode ? 1.5 : 1.1;
      ctx.globalAlpha = 0.35;

      for (let i = 0; i < particles.length; i += stride) {
        const p = particles[i];
        const color = this.options.colorByComponent
          ? GAI.viz.palette.getComponentColor(K, p.component, this.theme).fill
          : palette.trailLine;
        ctx.strokeStyle = color;
        ctx.beginPath();

        for (let sIdx = 0; sIdx <= steps; sIdx++) {
          const tau = (currentT * sIdx) / steps;
          const ab = Math.exp(-10.0 * tau);
          const sig = Math.sqrt(ab);
          const noi = Math.sqrt(Math.max(0, 1.0 - ab));
          const wx = sig * p.x0.x + noi * p.epsilon.x;
          const wy = sig * p.x0.y + noi * p.epsilon.y;
          const pt = this.worldToScreen(wx, wy);
          if (sIdx === 0) {
            ctx.moveTo(pt.x, pt.y);
          } else {
            ctx.lineTo(pt.x, pt.y);
          }
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    _drawParticles(ctx, palette, particles, K) {
      ctx.save();
      const n = particles.length;
      const baseRadius = this.presentationMode
        ? n > 1800
          ? 3.6
          : 4.5
        : n > 1800
        ? 2.5
        : 3.3;

      ctx.globalAlpha = n > 1500 ? 0.78 : 0.86;

      if (this.options.colorByComponent) {
        for (let k = 0; k < K; k++) {
          const color = GAI.viz.palette.getComponentColor(K, k, this.theme);
          ctx.fillStyle = color.fill;
          ctx.beginPath();
          for (let i = 0; i < n; i++) {
            const p = particles[i];
            if (p.component !== k) continue;
            const s = this.worldToScreen(p.xt.x, p.xt.y);
            ctx.moveTo(s.x + baseRadius, s.y);
            ctx.arc(s.x, s.y, baseRadius, 0, 2 * Math.PI);
          }
          ctx.fill();
        }
      } else {
        ctx.fillStyle = palette.uniformParticle;
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const p = particles[i];
          const s = this.worldToScreen(p.xt.x, p.xt.y);
          ctx.moveTo(s.x + baseRadius, s.y);
          ctx.arc(s.x, s.y, baseRadius, 0, 2 * Math.PI);
        }
        ctx.fill();
      }

      ctx.restore();
    }

    _drawInspectedParticleTrajectory(ctx, palette, particle, K, schedule, isPinned) {
      ctx.save();
      const color = GAI.viz.palette.getComponentColor(K, particle.component, this.theme);
      const s0 = this.worldToScreen(particle.x0.x, particle.x0.y);
      const st = this.worldToScreen(particle.xt.x, particle.xt.y);
      const sEps = this.worldToScreen(particle.epsilon.x, particle.epsilon.y);

      const totalSteps = 48;
      ctx.strokeStyle = palette.highlightPrimary;
      ctx.lineWidth = this.presentationMode ? 2.2 : 1.75;
      ctx.setLineDash([4, 4]);
      ctx.globalAlpha = 0.55;
      ctx.beginPath();
      for (let i = 0; i <= totalSteps; i++) {
        const tau = schedule.t + ((1.0 - schedule.t) * i) / totalSteps;
        const ab = Math.exp(-10.0 * tau);
        const wx = Math.sqrt(ab) * particle.x0.x + Math.sqrt(Math.max(0, 1 - ab)) * particle.epsilon.x;
        const wy = Math.sqrt(ab) * particle.x0.y + Math.sqrt(Math.max(0, 1 - ab)) * particle.epsilon.y;
        const pt = this.worldToScreen(wx, wy);
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      }
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.strokeStyle = color.fill;
      ctx.lineWidth = this.presentationMode ? 3.2 : 2.5;
      ctx.globalAlpha = 0.98;
      ctx.beginPath();
      for (let i = 0; i <= totalSteps; i++) {
        const tau = (schedule.t * i) / totalSteps;
        const ab = Math.exp(-10.0 * tau);
        const wx = Math.sqrt(ab) * particle.x0.x + Math.sqrt(Math.max(0, 1 - ab)) * particle.epsilon.x;
        const wy = Math.sqrt(ab) * particle.x0.y + Math.sqrt(Math.max(0, 1 - ab)) * particle.epsilon.y;
        const pt = this.worldToScreen(wx, wy);
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      }
      ctx.stroke();

      ctx.fillStyle = palette.background;
      ctx.strokeStyle = color.fill;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(s0.x, s0.y, 5.5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = palette.background;
      ctx.strokeStyle = palette.highlightPrimary;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(sEps.x, sEps.y, 4.5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = color.fill;
      ctx.strokeStyle = palette.highlightPrimary;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(st.x, st.y, this.presentationMode ? 8 : 6.5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();

      const fontSize = this.presentationMode ? 13 : 11.5;
      ctx.font = `700 ${fontSize}px "JetBrains Mono", "Consolas", monospace`;
      this._drawPillLabel(ctx, palette, `x₀`, s0.x + 10, s0.y - 10, color.fill);
      this._drawPillLabel(ctx, palette, `ε`, sEps.x + 10, sEps.y + 10, palette.axisText);
      this._drawPillLabel(
        ctx,
        palette,
        isPinned ? `xₜ (#${particle.id} pinned)` : `xₜ (#${particle.id})`,
        st.x + 12,
        st.y - 12,
        palette.highlightPrimary
      );

      ctx.restore();
    }

    _drawPillLabel(ctx, palette, text, x, y, textColor) {
      const paddingX = 6;
      const metrics = ctx.measureText(text);
      const w = metrics.width + paddingX * 2;
      const h = 18;
      const rx = Math.min(Math.max(4, x), this.width - w - 4);
      const ry = Math.min(Math.max(4, y - h / 2), this.height - h - 4);

      ctx.fillStyle = palette.panelBg;
      ctx.strokeStyle = palette.axisLine;
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(rx, ry, w, h, 4);
      } else {
        ctx.rect(rx, ry, w, h);
      }
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = textColor;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, rx + paddingX, ry + h / 2);
    }
  }

  GAI.viz.ScatterCanvas2D = ScatterCanvas2D;
})(window);
