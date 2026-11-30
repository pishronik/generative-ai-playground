/**
 * Generative AI Playground
 * Module: js/modules/forward_diffusion.js
 *
 * Controller for Module 01: Forward Diffusion.
 * Coordinates the coupled particle ensemble, continuous-time schedule alpha_bar(t) = exp(-10t),
 * requestAnimationFrame playback loop, UI controls, live numerical readouts,
 * cached KaTeX dynamic formula typesetting, and interactive canvas renderers.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.modules = GAI.modules || {};

  class ForwardDiffusionModule {
    constructor() {
      // Core mathematical state
      this.state = {
        t: 0.0,
        numComponents: 8, // 2, 4, or 8
        numParticles: 1000,
        seed: 42,
        speed: 1.0, // Multiplier relative to base duration (8 seconds for t: 0 -> 1 at 1x)
        isPlaying: false,
        radius: GAI.math.distributions.DEFAULT_RING_RADIUS,
        componentStd: GAI.math.distributions.DEFAULT_COMPONENT_STD,
        particles: [],
        centers: [],
        schedule: GAI.math.schedules.evaluateSchedule(0.0)
      };

      this.baseDurationSeconds = 8.0; // At 1.0x speed, full traversal 0 -> 1 takes 8s
      this.lastFrameTimestamp = null;
      this.rafId = null;

      this.scatterViz = null;
      this.scheduleViz = null;
      this.dom = {};
    }

    init() {
      this._cacheDOM();
      this._initVisualizers();
      this._bindControls();
      this.regenerateEnsemble();
      this.setTime(0.0);
    }

    _cacheDOM() {
      this.dom = {
        scatterCanvas: document.getElementById('scatter-canvas'),
        scheduleCanvas: document.getElementById('schedule-canvas'),

        // Playback controls
        btnPlayPause: document.getElementById('btn-play-pause'),
        iconPlay: document.getElementById('icon-play'),
        iconPause: document.getElementById('icon-pause'),
        labelPlayPause: document.getElementById('label-play-pause'),
        btnReset: document.getElementById('btn-reset'),
        timeSlider: document.getElementById('time-slider'),
        timeInputReadout: document.getElementById('time-slider-value'),
        presetTimeButtons: document.querySelectorAll('[data-preset-t]'),
        speedButtons: document.querySelectorAll('[data-speed]'),

        // Distribution & Ensemble parameters
        componentButtons: document.querySelectorAll('[data-components]'),
        particleSlider: document.getElementById('particle-slider'),
        particleCountLabel: document.getElementById('particle-count-label'),
        seedInput: document.getElementById('seed-input'),
        btnNextSeed: document.getElementById('btn-next-seed'),

        // Visual overlay toggles
        chkColorModes: document.getElementById('chk-color-modes'),
        chkContours: document.getElementById('chk-contours'),
        chkGhostX0: document.getElementById('chk-ghost-x0'),
        chkSampleTrails: document.getElementById('chk-sample-trails'),

        // Live numerical telemetry cards
        metricTime: document.getElementById('metric-t'),
        metricAlphaBar: document.getElementById('metric-alphabar'),
        metricSignal: document.getElementById('metric-signal'),
        metricNoise: document.getElementById('metric-noise'),
        metricSnr: document.getElementById('metric-snr'),
        metricSnrSub: document.getElementById('metric-snr-sub'),

        // Live formula substitution & regime badge
        liveEquationDisplay: document.getElementById('live-equation-substitution'),
        regimeBadge: document.getElementById('diffusion-regime-badge'),
        marginalStdReadout: document.getElementById('marginal-std-readout'),
        empiricalVarReadout: document.getElementById('empirical-var-readout'),

        // Interactive Particle Inspector bar
        inspectorBar: document.getElementById('particle-inspector-bar')
      };
    }

    _initVisualizers() {
      const currentTheme = document.documentElement.getAttribute('data-theme') || 'dark';

      this.scatterViz = new GAI.viz.ScatterCanvas2D(this.dom.scatterCanvas, {
        theme: currentTheme,
        onParticleInspect: (particle, pinned) => this._updateInspectorBar(particle, pinned)
      });

      this.scheduleViz = new GAI.viz.ScheduleCanvas(this.dom.scheduleCanvas, {
        theme: currentTheme,
        onTimeScrub: (newT) => {
          this.pause();
          this.setTime(newT);
        }
      });
    }

    _bindControls() {
      // Play / Pause button
      this.dom.btnPlayPause.addEventListener('click', () => {
        this.togglePlay();
      });

      // Reset button
      this.dom.btnReset.addEventListener('click', () => {
        this.reset();
      });

      // Time slider (0 to 1)
      this.dom.timeSlider.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value);
        this.pause();
        this.setTime(val);
      });

      // Quick time presets (t = 0, t = 0.0693 [SNR=1], t = 0.20, t = 0.50, t = 1.00)
      this.dom.presetTimeButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          const targetT = parseFloat(btn.getAttribute('data-preset-t'));
          this.pause();
          this.setTime(targetT);
        });
      });

      // Animation speed buttons
      this.dom.speedButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          const spd = parseFloat(btn.getAttribute('data-speed'));
          this.setSpeed(spd);
        });
      });

      // Target distribution K in {2, 4, 8}
      this.dom.componentButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          const k = parseInt(btn.getAttribute('data-components'), 10);
          this.setNumComponents(k);
        });
      });

      // Particle count slider
      this.dom.particleSlider.addEventListener('input', (e) => {
        const count = parseInt(e.target.value, 10);
        this.setNumParticles(count);
      });

      // Reproducible random seed
      this.dom.seedInput.addEventListener('change', (e) => {
        const val = e.target.value.trim() || '42';
        this.setSeed(val);
      });
      this.dom.seedInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          const val = e.target.value.trim() || '42';
          this.setSeed(val);
          this.dom.seedInput.blur();
        }
      });

      // Next seed button
      this.dom.btnNextSeed.addEventListener('click', () => {
        const currentNum = parseInt(this.state.seed, 10);
        const nextSeed = Number.isFinite(currentNum) ? currentNum + 1 : 42;
        this.dom.seedInput.value = String(nextSeed);
        this.setSeed(nextSeed);
      });

      // Visual overlay checkboxes
      this.dom.chkColorModes.addEventListener('change', (e) => {
        this.scatterViz.setOptions({ colorByComponent: e.target.checked });
      });
      this.dom.chkContours.addEventListener('change', (e) => {
        this.scatterViz.setOptions({ showContours: e.target.checked });
      });
      this.dom.chkGhostX0.addEventListener('change', (e) => {
        this.scatterViz.setOptions({ showGhostX0: e.target.checked });
      });
      this.dom.chkSampleTrails.addEventListener('change', (e) => {
        this.scatterViz.setOptions({ showSampleTrails: e.target.checked });
      });
    }

    /**
     * Generate or regenerate the coupled particle ensemble (x_0^{(i)}, epsilon^{(i)})
     * using the current seed, K, and N, then project to current time t.
     */
    regenerateEnsemble() {
      const ensemble = GAI.math.distributions.generateCoupledEnsemble({
        numParticles: this.state.numParticles,
        numComponents: this.state.numComponents,
        seed: this.state.seed,
        radius: this.state.radius,
        componentStd: this.state.componentStd
      });

      this.state.particles = ensemble.particles;
      this.state.centers = ensemble.centers;
      this._updatePositionsAndRender();
    }

    setNumComponents(K) {
      if (![2, 4, 8].includes(K)) return;
      this.state.numComponents = K;
      this.dom.componentButtons.forEach((btn) => {
        const btnK = parseInt(btn.getAttribute('data-components'), 10);
        const active = btnK === K;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });
      this.regenerateEnsemble();
    }

    setNumParticles(N) {
      const clamped = Math.max(100, Math.min(3000, N));
      this.state.numParticles = clamped;
      this.dom.particleCountLabel.textContent = clamped.toLocaleString();
      this.regenerateEnsemble();
    }

    setSeed(seedVal) {
      this.state.seed = seedVal;
      this.regenerateEnsemble();
    }

    setSpeed(speedMultiplier) {
      this.state.speed = speedMultiplier;
      this.dom.speedButtons.forEach((btn) => {
        const s = parseFloat(btn.getAttribute('data-speed'));
        const active = Math.abs(s - speedMultiplier) < 1e-4;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });
    }

    /**
     * Set the diffusion time t in [0, 1] and synchronously update particle coordinates,
     * numerical telemetry displays, and both canvases.
     *
     * @param {number} t
     */
    setTime(t) {
      const clamped = GAI.math.schedules.clampTime(t);
      this.state.t = clamped;
      this.state.schedule = GAI.math.schedules.evaluateSchedule(clamped);

      // Update slider UI
      this.dom.timeSlider.value = clamped.toFixed(4);
      this.dom.timeInputReadout.textContent = clamped.toFixed(3);

      // Highlight matching preset button if close
      this.dom.presetTimeButtons.forEach((btn) => {
        const pt = parseFloat(btn.getAttribute('data-preset-t'));
        btn.classList.toggle('active', Math.abs(pt - clamped) < 0.0025);
      });

      this._updatePositionsAndRender();
    }

    _updatePositionsAndRender() {
      const sched = this.state.schedule;
      GAI.math.distributions.updateEnsembleAtTime(
        this.state.particles,
        sched.signalCoeff,
        sched.noiseCoeff
      );

      this._updateNumericalReadouts(sched);
      this.scatterViz.render(this.state);
      this.scheduleViz.render(sched);

      // Refresh inspector bar whether a particle is pinned/hovered or cleared
      const activeInspected = this.scatterViz._getActiveInspectedParticle(this.state.particles);
      this._updateInspectorBar(
        activeInspected ? activeInspected.particle : null,
        activeInspected ? activeInspected.pinned : false
      );
    }

    _updateNumericalReadouts(sched) {
      // 1. Time t
      this.dom.metricTime.textContent = sched.t.toFixed(3);

      // 2. alpha_bar(t) = exp(-10t)
      if (sched.alphaBar >= 0.001 || sched.alphaBar === 0) {
        this.dom.metricAlphaBar.textContent = sched.alphaBar.toFixed(4);
      } else {
        this.dom.metricAlphaBar.textContent = sched.alphaBar.toExponential(2);
      }

      // 3. Signal coefficient sqrt(alpha_bar(t))
      this.dom.metricSignal.textContent = sched.signalCoeff.toFixed(4);

      // 4. Noise coefficient sqrt(1 - alpha_bar(t))
      this.dom.metricNoise.textContent = sched.noiseCoeff.toFixed(4);

      // 5. Signal-to-Noise Ratio SNR(t) = alpha_bar(t) / (1 - alpha_bar(t))
      if (!Number.isFinite(sched.snr)) {
        this.dom.metricSnr.textContent = '∞';
        this.dom.metricSnrSub.textContent = '+∞ dB (noiseless data)';
      } else if (sched.snr >= 100) {
        this.dom.metricSnr.textContent = sched.snr.toFixed(1);
        this.dom.metricSnrSub.textContent = `${sched.snrDb >= 0 ? '+' : ''}${sched.snrDb.toFixed(1)} dB`;
      } else if (sched.snr >= 0.01) {
        this.dom.metricSnr.textContent = sched.snr.toFixed(3);
        this.dom.metricSnrSub.textContent = `${sched.snrDb >= 0 ? '+' : ''}${sched.snrDb.toFixed(1)} dB`;
      } else {
        this.dom.metricSnr.textContent = sched.snr.toExponential(2);
        this.dom.metricSnrSub.textContent = `${sched.snrDb.toFixed(1)} dB`;
      }

      // 6. Live KaTeX formula substitution: x_t = s(t) x_0 + sigma(t) epsilon
      const isLight = (document.documentElement.getAttribute('data-theme') || 'dark') === 'light';
      const sigColor = isLight ? '#0284c7' : '#38bdf8';
      const noiColor = isLight ? '#e11d48' : '#fb7185';
      const liveEqLatex =
        `x_{${sched.t.toFixed(2)}} = ` +
        `\\textcolor{${sigColor}}{${sched.signalCoeff.toFixed(3)}}\\,x_0 + ` +
        `\\textcolor{${noiColor}}{${sched.noiseCoeff.toFixed(3)}}\\,\\varepsilon`;
      GAI.viz.math.renderDynamicLatex(this.dom.liveEquationDisplay, liveEqLatex, false);

      // 7. Regime classification badge (with cached KaTeX rendering)
      let regimeKey = '';
      let regimeClass = '';
      let regimeHTML = '';
      if (sched.t <= 0.001) {
        regimeKey = 'clean';
        regimeClass = 'regime-clean';
        regimeHTML = `${GAI.viz.math.latexToHTML('t = 0')} &bull; Clean Data Distribution ${GAI.viz.math.latexToHTML('p_0(x_0)')}`;
      } else if (sched.snr > 1.5) {
        regimeKey = 'signal';
        regimeClass = 'regime-signal';
        regimeHTML = `Signal-Dominant Regime (${GAI.viz.math.latexToHTML('\\operatorname{SNR}(t) > 1')})`;
      } else if (sched.snr >= 0.35) {
        regimeKey = 'transition';
        regimeClass = 'regime-transition';
        regimeHTML = `Mode-Mixing Transition (${GAI.viz.math.latexToHTML('\\operatorname{SNR}(t) \\approx 1')})`;
      } else if (sched.t < 0.99) {
        regimeKey = 'noise';
        regimeClass = 'regime-noise';
        regimeHTML = `Noise-Dominant Regime (${GAI.viz.math.latexToHTML('\\operatorname{SNR}(t) \\ll 1')})`;
      } else {
        regimeKey = 'prior';
        regimeClass = 'regime-prior';
        regimeHTML = `${GAI.viz.math.latexToHTML('t \\approx 1')} &bull; Terminal Marginal ${GAI.viz.math.latexToHTML('p_1(x_1) \\approx \\mathcal{N}(0, I_2)')}`;
      }

      if (this.dom.regimeBadge._lastRegimeKey !== regimeKey) {
        this.dom.regimeBadge._lastRegimeKey = regimeKey;
        this.dom.regimeBadge.className = `regime-badge ${regimeClass}`;
        this.dom.regimeBadge.innerHTML = regimeHTML;
      }

      // 8. Analytical component std vs Empirical cloud variance per axis (KaTeX)
      const marginal = GAI.math.distributions.getAnalyticalMarginal(
        this.state.centers,
        this.state.componentStd,
        sched.alphaBar
      );
      const emp = GAI.math.distributions.computeEmpiricalStats(this.state.particles);
      if (this.dom.marginalStdReadout) {
        GAI.viz.math.renderDynamicLatex(
          this.dom.marginalStdReadout,
          `\\sigma_t = ${marginal.componentStdT.toFixed(3)}`,
          false
        );
      }
      if (this.dom.empiricalVarReadout) {
        GAI.viz.math.renderDynamicLatex(
          this.dom.empiricalVarReadout,
          `\\widehat{\\operatorname{Var}}(x_t) \\approx ${emp.avgVar.toFixed(3)}`,
          false
        );
      }
    }

    _updateInspectorBar(particle, pinned) {
      const bar = this.dom.inspectorBar;
      if (!bar) return;

      if (!particle) {
        if (bar._inspectorStateKey === 'default') return;
        bar._inspectorStateKey = 'default';
        const pathMath = GAI.viz.math.latexToHTML(
          't \\longmapsto \\sqrt{\\bar{\\alpha}(t)}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}(t)}\\,\\varepsilon'
        );
        const x0Math = GAI.viz.math.latexToHTML('x_0');
        const epsMath = GAI.viz.math.latexToHTML('\\varepsilon');
        bar.innerHTML =
          `<span class="inspector-hint"><strong>Interactive Particle Inspector:</strong> ` +
          `Hover or click any particle on the canvas to trace its deterministic coupled path ` +
          `${pathMath} from initial sample ${x0Math} to terminal noise ${epsMath}.</span>`;
        return;
      }

      const fmt = (v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2));
      const stateKey = `${pinned ? 'P' : 'H'}|${particle.id}|${fmt(particle.xt.x)}|${fmt(particle.xt.y)}`;
      if (bar._inspectorStateKey === stateKey) return;
      bar._inspectorStateKey = stateKey;

      const pinBadge = pinned
        ? `<span class="inspector-pin-badge">PINNED (click canvas to unpin)</span>`
        : `<span class="inspector-hover-badge">HOVER (click to pin)</span>`;

      const x0Latex = GAI.viz.math.latexToHTML(
        `x_0^{(${particle.id})} = (${fmt(particle.x0.x)},\\, ${fmt(particle.x0.y)})`
      );
      const epsLatex = GAI.viz.math.latexToHTML(
        `\\varepsilon^{(${particle.id})} = (${fmt(particle.epsilon.x)},\\, ${fmt(particle.epsilon.y)})`
      );
      const xtLatex = GAI.viz.math.latexToHTML(
        `x_t^{(${particle.id})} = (${fmt(particle.xt.x)},\\, ${fmt(particle.xt.y)})`
      );
      const noteMath = GAI.viz.math.latexToHTML('(x_0, \\varepsilon)');

      bar.innerHTML =
        `${pinBadge}` +
        `<span class="inspector-item">Particle <strong>#${particle.id}</strong> (Mode ${particle.component + 1})</span>` +
        `<span class="inspector-item">${x0Latex}</span>` +
        `<span class="inspector-item">${epsLatex}</span>` +
        `<span class="inspector-item">${xtLatex}</span>` +
        `<span class="inspector-note">Coupled marginal path — fixed ${noteMath}, not an SDE trajectory</span>`;
    }

    togglePlay() {
      if (this.state.isPlaying) {
        this.pause();
      } else {
        this.play();
      }
    }

    play() {
      if (this.state.isPlaying) return;
      // If already at t = 1, restart from t = 0 when Play is pressed
      if (this.state.t >= 0.9995) {
        this.setTime(0.0);
      }
      this.state.isPlaying = true;
      this._syncPlayPauseUI();
      this.lastFrameTimestamp = null;

      const stepFrame = (timestamp) => {
        if (!this.state.isPlaying) return;
        if (this.lastFrameTimestamp === null) {
          this.lastFrameTimestamp = timestamp;
        }
        const dtSeconds = (timestamp - this.lastFrameTimestamp) / 1000.0;
        this.lastFrameTimestamp = timestamp;

        const deltaT = (dtSeconds * this.state.speed) / this.baseDurationSeconds;
        const nextT = this.state.t + deltaT;

        if (nextT >= 1.0) {
          this.setTime(1.0);
          this.pause();
          return;
        }

        this.setTime(nextT);
        this.rafId = window.requestAnimationFrame(stepFrame);
      };

      this.rafId = window.requestAnimationFrame(stepFrame);
    }

    pause() {
      this.state.isPlaying = false;
      if (this.rafId !== null) {
        window.cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
      this.lastFrameTimestamp = null;
      this._syncPlayPauseUI();
    }

    reset() {
      this.pause();
      this.setTime(0.0);
    }

    _syncPlayPauseUI() {
      const playing = this.state.isPlaying;
      this.dom.btnPlayPause.classList.toggle('playing', playing);
      this.dom.iconPlay.style.display = playing ? 'none' : 'inline-block';
      this.dom.iconPause.style.display = playing ? 'inline-block' : 'none';
      this.dom.labelPlayPause.textContent = playing ? 'Pause' : 'Play';
    }

    setTheme(theme) {
      if (this.scatterViz) this.scatterViz.setTheme(theme);
      if (this.scheduleViz) this.scheduleViz.setTheme(theme);
      this._updateNumericalReadouts(this.state.schedule);
    }

    setPresentationMode(enabled) {
      if (this.scatterViz) this.scatterViz.setPresentationMode(enabled);
      if (this.scheduleViz) {
        this.scheduleViz.resize();
        this.scheduleViz.render(this.state.schedule);
      }
    }
  }

  GAI.modules.ForwardDiffusionModule = ForwardDiffusionModule;
})(window);
