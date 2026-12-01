/**
 * Generative AI Playground
 * Module: js/modules/reverse_samplers.js
 *
 * Unified controller for:
 *   - Module 02: DDPM (Stochastic Ancestral Reverse Markov Chain)
 *   - Module 03: DDIM (Non-Markovian Reverse Process with eta in [0, 1])
 *   - Module 04: Reverse-Time VP-SDE (Euler-Maruyama Integration)
 *   - Module 05: Probability Flow VP-ODE (Explicit Euler & Heun RK2 Integration)
 *   - Module 06: Flow Matching (Conditional Linear Interpolation & Marginal Velocity ODE)
 *   - Synchronized Side-by-Side Comparisons across all discrete, SDE, PF-ODE, and Flow Matching views.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.modules = GAI.modules || {};

  const SAMPLER_META = {
    ddpm: {
      tag: 'MODULE 02 • DDPM',
      tagClass: 'module-tag',
      shortName: 'DDPM',
      subtitle: 'Stochastic Ancestral Chain',
      legendLabel: 'DDPM particle',
      swatchClass: 'swatch-particle'
    },
    ddim: {
      tag: 'MODULE 03 • DDIM',
      tagClass: 'module-tag tag-ddim',
      shortName: 'DDIM',
      subtitle: 'Non-Markovian Process',
      legendLabel: 'DDIM particle',
      swatchClass: 'swatch-particle swatch-ddim'
    },
    ddim_det: {
      tag: 'MODULE 03 • DDIM (η = 0)',
      tagClass: 'module-tag tag-ddim',
      shortName: 'DDIM (η=0)',
      subtitle: 'Deterministic Non-Markovian',
      legendLabel: 'DDIM (η=0) particle',
      swatchClass: 'swatch-particle swatch-ddim'
    },
    reverse_sde: {
      tag: 'MODULE 04 • REVERSE SDE',
      tagClass: 'module-tag tag-sde',
      shortName: 'Reverse SDE',
      subtitle: 'Euler-Maruyama',
      legendLabel: 'Reverse SDE particle',
      swatchClass: 'swatch-particle'
    },
    ode_euler: {
      tag: 'MODULE 05 • PF-ODE',
      tagClass: 'module-tag tag-ode',
      shortName: 'PF-ODE (Euler)',
      subtitle: 'Explicit Euler',
      legendLabel: 'PF-ODE (Euler) particle',
      swatchClass: 'swatch-particle swatch-ddim'
    },
    ode_heun: {
      tag: 'MODULE 05 • PF-ODE',
      tagClass: 'module-tag tag-ode',
      shortName: 'PF-ODE (Heun)',
      subtitle: 'Heun (RK2)',
      legendLabel: 'PF-ODE (Heun) particle',
      swatchClass: 'swatch-particle swatch-ddim'
    },
    fm_conditional: {
      tag: 'MODULE 06A • CONDITIONAL FM',
      tagClass: 'module-tag tag-sde',
      shortName: 'FM Conditional',
      subtitle: 'Linear Interpolation',
      legendLabel: 'Conditional particle',
      swatchClass: 'swatch-particle swatch-fm-cond'
    },
    fm_heun: {
      tag: 'MODULE 06B • FLOW MATCHING ODE',
      tagClass: 'module-tag tag-ode',
      shortName: 'FM-ODE (Heun)',
      subtitle: 'Heun (RK2)',
      legendLabel: 'FM-ODE (Heun) particle',
      swatchClass: 'swatch-particle swatch-ddim'
    },
    fm_euler: {
      tag: 'MODULE 06B • FLOW MATCHING ODE',
      tagClass: 'module-tag tag-ode',
      shortName: 'FM-ODE (Euler)',
      subtitle: 'Explicit Euler',
      legendLabel: 'FM-ODE (Euler) particle',
      swatchClass: 'swatch-particle swatch-ddim'
    }
  };

  class ReverseSamplersModule {
    constructor() {
      this.state = {
        // Active view mode:
        // Single views: 'ddpm' | 'ddim' | 'reverse-sde' | 'pf-ode' | 'fm-conditional' | 'flow-matching' ('fm-ode')
        // Comparison views:
        //   'compare_fm_cond_vs_ode' | 'compare_fm_vs_vp_ode' | 'compare_fm_euler_vs_heun' |
        //   'compare_sde_ode' | 'compare_ddpm_sde' | 'compare_ddim_ode' | 'compare_ode_euler_heun' | 'compare_ddpm_ddim'
        viewMode: 'ddpm',
        lastSingleView: 'ddpm',
        odeSolver: 'ode_heun', // 'ode_heun' | 'ode_euler' (also governs 'fm_heun' vs 'fm_euler')

        numComponents: 8, // 2, 4, or 8
        numParticles: 1000,
        numSteps: 100, // N in {10, 20, 50, 100, 250, 500, 1000}
        hasUserChangedSteps: false,
        eta: 0.0, // DDIM stochasticity parameter in [0, 1]
        initSeed: 101,
        reverseSeed: 2026, // Seed for reverse diffusion step innovations Z_i ~ N(0, I_2)
        fmDataSeed: 3030, // Seed for paired Conditional Flow Matching target endpoints X^{(m)} ~ p_data
        initMode: 'prior', // 'prior' (N(0, I_2)) | 'exact_p1' (analytical p_1 in diffusion-only views)
        vectorFieldMode: 'none', // 'none' | 'score' | 'sde_drift' | 'ode_velocity' | 'fm_velocity'
        showAnalyticalReference: false,
        showFmEndpoints: false,

        radius: GAI.math.distributions.DEFAULT_RING_RADIUS,
        componentStd: GAI.math.distributions.DEFAULT_COMPONENT_STD,

        currentStepIndex: 100,
        floatStepIndex: 100.0,
        speed: 1.0,
        isPlaying: false,

        initialCoords: null, // Active initial coordinates for the current view mode
        priorInitialCoords: null, // Standard Gaussian N(0, I_2) initial particles
        exactP1InitialCoords: null, // Exact analytical VP terminal marginal p_1(x_1) initial particles
        trajectoryCache: {},
        referenceMarginalCache: {},
        referenceFmMarginalCache: {}
      };

      this.baseDurationSeconds = 6.5;
      this.lastFrameTimestamp = null;
      this.rafId = null;

      this.leftCanvasViz = null;
      this.rightCanvasViz = null;
      this.varianceViz = null;
      this.dom = {};
      this.initialized = false;
    }

    init() {
      if (this.initialized) return;
      this.initialized = true;
      this._cacheDOM();
      this._initCanvases();
      this._bindControls();
      this.invalidateAndRecompute(true);
      this.setViewMode('ddpm');
    }

    _cacheDOM() {
      this.dom = {
        viewModeButtons: document.querySelectorAll('[data-rev-view]'),
        activeContextBadge: document.getElementById('rev-active-context-badge'),
        contextModeTag: document.getElementById('rev-context-mode-tag'),
        contextTitle: document.getElementById('rev-context-title'),
        fmSubmodeSwitcher: document.getElementById('fm-submode-switcher'),
        comparisonSelect: document.getElementById('rev-comparison-select'),
        btnQuickCompare: document.getElementById('btn-rev-quick-compare'),
        stageContainer: document.getElementById('rev-dual-stage'),

        leftPane: document.getElementById('rev-pane-ddpm'),
        rightPane: document.getElementById('rev-pane-ddim'),
        leftCanvas: document.getElementById('rev-ddpm-canvas'),
        rightCanvas: document.getElementById('rev-ddim-canvas'),

        leftPaneTag: document.getElementById('rev-left-pane-tag'),
        leftPaneSubtitle: document.getElementById('rev-left-pane-subtitle'),
        leftPaneNfe: document.getElementById('rev-left-pane-nfe'),
        leftHeaderFormula: document.getElementById('rev-ddpm-header-formula'),
        leftPaneDiag: document.getElementById('rev-ddpm-pane-diag'),
        leftLegendLabel: document.getElementById('rev-left-legend-label'),
        leftLegendSwatch: document.getElementById('rev-left-legend-swatch'),

        rightPaneTag: document.getElementById('rev-right-pane-tag'),
        rightPaneSubtitle: document.getElementById('rev-right-pane-subtitle'),
        rightPaneNfe: document.getElementById('rev-right-pane-nfe'),
        rightHeaderFormula: document.getElementById('rev-ddim-header-formula'),
        rightPaneDiag: document.getElementById('rev-ddim-pane-diag'),
        rightLegendLabel: document.getElementById('rev-right-legend-label'),
        rightLegendSwatch: document.getElementById('rev-right-legend-swatch'),

        btnPlayPause: document.getElementById('rev-btn-play-pause'),
        iconPlay: document.getElementById('rev-icon-play'),
        iconPause: document.getElementById('rev-icon-pause'),
        labelPlayPause: document.getElementById('rev-label-play-pause'),
        btnStepBack: document.getElementById('rev-btn-step-back'),
        btnStepForward: document.getElementById('rev-btn-step-forward'),
        btnStepForwardLabel: document.getElementById('rev-btn-step-forward-label'),
        btnReset: document.getElementById('rev-btn-reset'),
        btnResetLabel: document.getElementById('rev-btn-reset-label'),
        progressLabel: document.getElementById('rev-progress-label'),
        sliderStartLabel: document.getElementById('rev-slider-start-label'),
        sliderEndLabel: document.getElementById('rev-slider-end-label'),
        progressSlider: document.getElementById('rev-progress-slider'),
        stepReadoutMono: document.getElementById('rev-step-readout-mono'),
        speedButtons: document.querySelectorAll('[data-rev-speed]'),

        stepCountButtons: document.querySelectorAll('[data-rev-steps]'),
        odeSolverGroup: document.getElementById('rev-ode-solver-group'),
        odeSolverLabel: document.getElementById('rev-ode-solver-label'),
        odeSolverButtons: document.querySelectorAll('[data-ode-solver]'),

        etaGroup: document.getElementById('rev-eta-group'),
        etaSlider: document.getElementById('rev-eta-slider'),
        etaValueLabel: document.getElementById('rev-eta-value-label'),
        etaPresetButtons: document.querySelectorAll('[data-rev-eta]'),

        initModeButtons: document.querySelectorAll('[data-rev-init-mode]'),
        initModeRadios: document.querySelectorAll('input[name="rev-init-mode"]'),
        initModeLabel: document.getElementById('rev-init-mode-label'),
        initModeHint: document.getElementById('rev-init-mode-hint'),
        btnInitExactP1: document.getElementById('btn-rev-init-exact-p1'),

        teachingBoxReverseNoise: document.getElementById('teaching-box-reverse-noise'),
        teachingBoxFmEndpoints: document.getElementById('teaching-box-fm-endpoints'),
        btnResampleReverseNoise: document.getElementById('btn-resample-reverse-noise'),
        dualSeedGrid: document.getElementById('rev-dual-seed-grid'),
        reverseSeedGroup: document.getElementById('rev-reverse-seed-group'),
        reverseSeedInput: document.getElementById('rev-seed-input'),
        btnResampleFmEndpoints: document.getElementById('btn-resample-fm-endpoints'),
        fmDataSeedGroup: document.getElementById('rev-fm-data-seed-group'),
        fmDataSeedInput: document.getElementById('rev-fm-data-seed-input'),
        initSeedLabel: document.getElementById('rev-init-seed-label'),
        btnResampleInitNoise: document.getElementById('btn-resample-init-noise'),
        initSeedInput: document.getElementById('rev-init-seed-input'),

        componentButtons: document.querySelectorAll('[data-rev-components]'),
        particleSlider: document.getElementById('rev-particle-slider'),
        particleCountLabel: document.getElementById('rev-particle-count-label'),

        chkTrajectories: document.getElementById('rev-chk-trajectories'),
        chkTargetContours: document.getElementById('rev-chk-contours'),
        chkAnalyticalRef: document.getElementById('rev-chk-analytical-ref'),
        chkFmEndpoints: document.getElementById('rev-chk-fm-endpoints'),
        chkFmEndpointsLabel: document.getElementById('rev-chk-fm-endpoints-label'),
        chkScoreField: document.getElementById('rev-chk-score-field'),
        vectorFieldButtons: document.querySelectorAll('[data-rev-vecfield]'),

        varianceCanvas: document.getElementById('rev-variance-canvas'),
        varLegendLeft: document.getElementById('var-legend-left'),
        varLegendRight: document.getElementById('var-legend-right'),

        telemetryGrid: document.getElementById('rev-telemetry-grid'),
        telemetryCardRight: document.getElementById('rev-telemetry-card-right'),
        metricStepSymbol: document.getElementById('rev-metric-step-symbol'),
        metricStep: document.getElementById('rev-metric-step'),
        metricStepSub: document.getElementById('rev-metric-step-sub'),
        metricTimeLabel: document.getElementById('rev-metric-time-label'),
        metricTimeSymbol: document.getElementById('rev-metric-time-symbol'),
        metricTime: document.getElementById('rev-metric-time'),
        metricAlphaBarSub: document.getElementById('rev-metric-alphabar-sub'),
        metricNoiseLabel: document.getElementById('rev-metric-noise-label'),
        metricNoiseSymbol: document.getElementById('rev-metric-noise-symbol'),
        metricNoiseLevel: document.getElementById('rev-metric-noise-level'),
        metricNoiseLevelSub: document.getElementById('rev-metric-noise-level-sub'),
        metricLeftLabel: document.getElementById('rev-metric-left-label'),
        metricLeftSymbol: document.getElementById('rev-metric-left-symbol'),
        metricDdpmStd: document.getElementById('rev-metric-ddpm-std'),
        metricLeftSub: document.getElementById('rev-metric-left-sub'),
        metricRightLabel: document.getElementById('rev-metric-right-label'),
        metricRightSymbol: document.getElementById('rev-metric-right-symbol'),
        metricDdimStd: document.getElementById('rev-metric-ddim-std'),
        metricDdimStdSub: document.getElementById('rev-metric-ddim-std-sub'),

        diagColLeftHeader: document.getElementById('diag-col-left-header'),
        diagColRightHeader: document.getElementById('diag-col-right-header'),
        diagTargetSpread: document.getElementById('diag-target-spread'),
        diagDdpmSpread: document.getElementById('diag-ddpm-spread'),
        diagDdimSpread: document.getElementById('diag-ddim-spread'),
        diagTargetVar: document.getElementById('diag-target-var'),
        diagDdpmVar: document.getElementById('diag-ddpm-var'),
        diagDdimVar: document.getElementById('diag-ddim-var'),
        diagDdpmMean: document.getElementById('diag-ddpm-mean'),
        diagDdimMean: document.getElementById('diag-ddim-mean'),
        diagDdpmOcc: document.getElementById('diag-ddpm-occ'),
        diagDdimOcc: document.getElementById('diag-ddim-occ'),
        diagDdpmNfe: document.getElementById('diag-ddpm-nfe'),
        diagDdimNfe: document.getElementById('diag-ddim-nfe'),
        diagL2Diff: document.getElementById('diag-ddpm-ddim-l2'),

        inspectorBar: document.getElementById('rev-particle-inspector-bar'),
        mathFoundationsReverse: document.getElementById('math-foundations-reverse'),
        mathFoundationsFM: document.getElementById('math-foundations-fm')
      };
    }

    _initCanvases() {
      const currentTheme = document.documentElement.getAttribute('data-theme') || 'dark';

      const syncInspection = (particleId, pinned, sourceViz, otherViz) => {
        if (otherViz) {
          otherViz.hoveredParticleId = sourceViz.hoveredParticleId;
          otherViz.pinnedParticleId = sourceViz.pinnedParticleId;
          otherViz.redraw();
        }
        this._updateInspectorBar(particleId, pinned);
      };

      this.leftCanvasViz = new GAI.viz.ScatterCanvas2D(this.dom.leftCanvas, {
        theme: currentTheme,
        mode: 'reverse',
        onParticleInspect: (id, pinned) =>
          syncInspection(id, pinned, this.leftCanvasViz, this.rightCanvasViz)
      });

      this.rightCanvasViz = new GAI.viz.ScatterCanvas2D(this.dom.rightCanvas, {
        theme: currentTheme,
        mode: 'reverse',
        onParticleInspect: (id, pinned) =>
          syncInspection(id, pinned, this.rightCanvasViz, this.leftCanvasViz)
      });

      this.ddpmCanvasViz = this.leftCanvasViz;
      this.ddimCanvasViz = this.rightCanvasViz;

      if (this.dom.varianceCanvas && GAI.viz.VarianceCanvas) {
        this.varianceViz = new GAI.viz.VarianceCanvas(this.dom.varianceCanvas, {
          theme: currentTheme,
          onStepScrub: (stepIdx) => {
            this.pause();
            this.setStepIndex(stepIdx);
          }
        });
      }
    }

    _bindControls() {
      this.dom.viewModeButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          const mode = btn.getAttribute('data-rev-view');
          this.setViewMode(mode, true);
        });
      });

      if (this.dom.comparisonSelect) {
        this.dom.comparisonSelect.addEventListener('change', (e) => {
          this.setViewMode(e.target.value, true);
        });
      }

      if (this.dom.btnQuickCompare) {
        this.dom.btnQuickCompare.addEventListener('click', () => {
          if (this._isComparisonView(this.state.viewMode)) {
            this.setViewMode(this.state.lastSingleView || 'ddpm', true);
          } else {
            const targetComp =
              (this.dom.comparisonSelect && this.dom.comparisonSelect.value) ||
              this._getDefaultComparisonForView(this.state.viewMode);
            this.setViewMode(targetComp, true);
          }
        });
      }

      this.dom.btnPlayPause.addEventListener('click', () => this.togglePlay());
      this.dom.btnReset.addEventListener('click', () => this.reset());

      this.dom.btnStepForward.addEventListener('click', () => {
        this.pause();
        this.setStepIndex(Math.max(0, this.state.currentStepIndex - 1));
      });

      this.dom.btnStepBack.addEventListener('click', () => {
        this.pause();
        this.setStepIndex(Math.min(this.state.numSteps, this.state.currentStepIndex + 1));
      });

      this.dom.progressSlider.addEventListener('input', (e) => {
        const revStepsDone = parseInt(e.target.value, 10);
        const stepIdx = Math.max(
          0,
          Math.min(this.state.numSteps, this.state.numSteps - revStepsDone)
        );
        this.pause();
        this.setStepIndex(stepIdx);
      });

      this.dom.speedButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          this.setSpeed(parseFloat(btn.getAttribute('data-rev-speed')));
        });
      });

      this.dom.stepCountButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          this.state.hasUserChangedSteps = true;
          const n = parseInt(btn.getAttribute('data-rev-steps'), 10);
          this.setNumSteps(n);
        });
      });

      this.dom.odeSolverButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          const solver = btn.getAttribute('data-ode-solver');
          this.setOdeSolver(solver);
        });
      });

      this.dom.etaSlider.addEventListener('input', (e) => {
        this.setEta(parseFloat(e.target.value));
      });
      this.dom.etaPresetButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          this.setEta(parseFloat(btn.getAttribute('data-rev-eta')));
        });
      });

      this.dom.initModeButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          this.setInitMode(btn.getAttribute('data-rev-init-mode'));
        });
      });
      this.dom.initModeRadios.forEach((radio) => {
        radio.addEventListener('change', (e) => {
          if (e.target.checked) {
            this.setInitMode(e.target.value);
          }
        });
      });

      this.dom.btnResampleReverseNoise.addEventListener('click', () => {
        const cur = parseInt(this.state.reverseSeed, 10);
        const nextSeed = Number.isFinite(cur) ? cur + 1 : 2027;
        this.setReverseSeed(nextSeed);
      });

      this.dom.reverseSeedInput.addEventListener('change', (e) => {
        this.setReverseSeed(e.target.value.trim() || '2026');
      });

      if (this.dom.btnResampleFmEndpoints) {
        this.dom.btnResampleFmEndpoints.addEventListener('click', () => {
          const cur = parseInt(this.state.fmDataSeed, 10);
          const nextSeed = Number.isFinite(cur) ? cur + 1 : 3031;
          this.setFmDataSeed(nextSeed);
        });
      }

      if (this.dom.fmDataSeedInput) {
        this.dom.fmDataSeedInput.addEventListener('change', (e) => {
          this.setFmDataSeed(e.target.value.trim() || '3030');
        });
      }

      this.dom.btnResampleInitNoise.addEventListener('click', () => {
        const cur = parseInt(this.state.initSeed, 10);
        const nextSeed = Number.isFinite(cur) ? cur + 1 : 102;
        this.setInitSeed(nextSeed);
      });

      this.dom.initSeedInput.addEventListener('change', (e) => {
        this.setInitSeed(e.target.value.trim() || '101');
      });

      this.dom.componentButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          this.setNumComponents(parseInt(btn.getAttribute('data-rev-components'), 10));
        });
      });

      this.dom.particleSlider.addEventListener('input', (e) => {
        this.setNumParticles(parseInt(e.target.value, 10));
      });

      this.dom.chkTrajectories.addEventListener('change', (e) => {
        const val = e.target.checked;
        this.leftCanvasViz.setOptions({ showSubsetTrajectories: val });
        this.rightCanvasViz.setOptions({ showSubsetTrajectories: val });
      });
      this.dom.chkTargetContours.addEventListener('change', (e) => {
        const val = e.target.checked;
        this.leftCanvasViz.setOptions({ showTargetContours: val });
        this.rightCanvasViz.setOptions({ showTargetContours: val });
      });
      if (this.dom.chkAnalyticalRef) {
        this.dom.chkAnalyticalRef.addEventListener('change', (e) => {
          this.state.showAnalyticalReference = e.target.checked;
          this.leftCanvasViz.setOptions({ showAnalyticalReference: e.target.checked });
          this.rightCanvasViz.setOptions({ showAnalyticalReference: e.target.checked });
          this._renderCurrentStep();
        });
      }
      if (this.dom.chkFmEndpoints) {
        this.dom.chkFmEndpoints.addEventListener('change', (e) => {
          this.state.showFmEndpoints = e.target.checked;
          this.leftCanvasViz.setOptions({ showFmEndpoints: e.target.checked });
          this.rightCanvasViz.setOptions({ showFmEndpoints: e.target.checked });
          this._renderCurrentStep();
        });
      }
      if (this.dom.chkScoreField) {
        this.dom.chkScoreField.addEventListener('change', (e) => {
          this.setVectorFieldMode(e.target.checked ? 'score' : 'none');
        });
      }

      this.dom.vectorFieldButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          this.setVectorFieldMode(btn.getAttribute('data-rev-vecfield'));
        });
      });
    }

    _isComparisonView(mode) {
      return typeof mode === 'string' && mode.startsWith('compare');
    }

    _isFlowMatchingView(mode) {
      return (
        mode === 'flow-matching' ||
        mode === 'fm-ode' ||
        mode === 'fm-conditional' ||
        mode === 'compare_fm_cond_vs_ode' ||
        mode === 'compare_fm_vs_vp_ode' ||
        mode === 'compare_fm_euler_vs_heun'
      );
    }

    /**
     * Resolve the active left and right sampler keys and dual-pane flag for the current viewMode.
     */
    _resolveActiveSamplers() {
      const mode = this.state.viewMode;
      const odeKey = this.state.odeSolver; // 'ode_heun' or 'ode_euler'
      const fmOdeKey = odeKey === 'ode_euler' ? 'fm_euler' : 'fm_heun';

      switch (mode) {
        case 'ddpm':
          return { leftKey: 'ddpm', rightKey: 'ddim', isDual: false };
        case 'ddim':
          return { leftKey: 'ddim', rightKey: 'ddpm', isDual: false };
        case 'reverse-sde':
          return { leftKey: 'reverse_sde', rightKey: odeKey, isDual: false };
        case 'pf-ode':
          return { leftKey: odeKey, rightKey: 'reverse_sde', isDual: false };
        case 'fm-conditional':
          return { leftKey: 'fm_conditional', rightKey: fmOdeKey, isDual: false };
        case 'flow-matching':
        case 'fm-ode':
          return { leftKey: fmOdeKey, rightKey: 'fm_conditional', isDual: false };
        case 'compare_fm_cond_vs_ode':
          return { leftKey: 'fm_conditional', rightKey: fmOdeKey, isDual: true };
        case 'compare_fm_vs_vp_ode':
          return { leftKey: fmOdeKey, rightKey: odeKey, isDual: true };
        case 'compare_fm_euler_vs_heun':
          return { leftKey: 'fm_euler', rightKey: 'fm_heun', isDual: true };
        case 'compare_sde_ode':
          return { leftKey: 'reverse_sde', rightKey: odeKey, isDual: true };
        case 'compare_ddpm_sde':
          return { leftKey: 'ddpm', rightKey: 'reverse_sde', isDual: true };
        case 'compare_ddim_ode':
          return { leftKey: 'ddim_det', rightKey: odeKey, isDual: true };
        case 'compare_ode_euler_heun':
          return { leftKey: 'ode_euler', rightKey: 'ode_heun', isDual: true };
        case 'compare_ddpm_ddim':
        case 'compare':
        default:
          return { leftKey: 'ddpm', rightKey: 'ddim', isDual: true };
      }
    }

    /**
     * Return the effective initialization mode for a given viewMode.
     * - All Flow Matching views and FM-vs-VP comparisons ('fm-conditional', 'fm-ode',
     *   'flow-matching', 'compare_fm_cond_vs_ode', 'compare_fm_vs_vp_ode',
     *   'compare_fm_euler_vs_heun') ALWAYS use standard Gaussian prior particles N(0, I_2).
     * - Diffusion-only views use the user's selected initMode ('prior' or 'exact_p1').
     */
    _getEffectiveInitMode(viewMode = this.state.viewMode) {
      if (this._isFlowMatchingView(viewMode)) {
        return 'prior';
      }
      return this.state.initMode === 'exact_p1' ? 'exact_p1' : 'prior';
    }

    /**
     * Ensure both priorInitialCoords (N(0, I_2)) and exactP1InitialCoords (p_1(x_1))
     * are populated for the current particle count, seed, and mixture configuration,
     * and point state.initialCoords to the active buffer for the current view mode.
     */
    _ensureInitialCoords(forceRegenerate = false) {
      const s = this.state;
      const expectedLen = 2 * s.numParticles;

      if (forceRegenerate || !s.priorInitialCoords || s.priorInitialCoords.length !== expectedLen) {
        s.priorInitialCoords = GAI.math.samplers.generateInitialParticles({
          numParticles: s.numParticles,
          initSeed: s.initSeed,
          initMode: 'prior',
          componentStd: s.componentStd
        });
      }

      if (
        forceRegenerate ||
        !s.exactP1InitialCoords ||
        s.exactP1InitialCoords.length !== expectedLen
      ) {
        const centers0 = GAI.math.distributions.getMixtureCenters(s.numComponents, s.radius);
        s.exactP1InitialCoords = GAI.math.samplers.generateInitialParticles({
          numParticles: s.numParticles,
          initSeed: s.initSeed,
          initMode: 'exact_p1',
          centers0,
          componentStd: s.componentStd
        });
      }

      const effMode = this._getEffectiveInitMode();
      s.initialCoords = effMode === 'exact_p1' ? s.exactP1InitialCoords : s.priorInitialCoords;
    }

    /**
     * Return the default side-by-side comparison most relevant to a standalone module view.
     */
    _getDefaultComparisonForView(viewMode) {
      switch (viewMode) {
        case 'ddpm':
        case 'ddim':
          return 'compare_ddpm_ddim';
        case 'reverse-sde':
          return 'compare_sde_ode';
        case 'pf-ode':
          return 'compare_ode_euler_heun';
        case 'fm-conditional':
        case 'fm-ode':
        case 'flow-matching':
          return 'compare_fm_cond_vs_ode';
        default:
          return 'compare_ddpm_ddim';
      }
    }

    /**
     * Metadata mapping each comparison view to its participating standalone views
     * and default return module if entered from an unrelated module.
     */
    _getComparisonMeta(compMode) {
      const map = {
        compare_ddpm_ddim: {
          participating: ['ddpm', 'ddim'],
          defaultSingle: 'ddpm',
          defaultNav: 'ddpm'
        },
        compare_sde_ode: {
          participating: ['reverse-sde', 'pf-ode'],
          defaultSingle: 'reverse-sde',
          defaultNav: 'reverse-sde'
        },
        compare_ddpm_sde: {
          participating: ['ddpm', 'reverse-sde'],
          defaultSingle: 'reverse-sde',
          defaultNav: 'reverse-sde'
        },
        compare_ddim_ode: {
          participating: ['ddim', 'pf-ode'],
          defaultSingle: 'ddim',
          defaultNav: 'ddim'
        },
        compare_ode_euler_heun: {
          participating: ['pf-ode'],
          defaultSingle: 'pf-ode',
          defaultNav: 'pf-ode'
        },
        compare_fm_cond_vs_ode: {
          participating: ['fm-conditional', 'fm-ode'],
          defaultSingle: 'fm-ode',
          defaultNav: 'flow-matching'
        },
        compare_fm_vs_vp_ode: {
          participating: ['fm-conditional', 'fm-ode', 'pf-ode'],
          defaultSingle: 'fm-ode',
          defaultNav: 'flow-matching'
        },
        compare_fm_euler_vs_heun: {
          participating: ['fm-conditional', 'fm-ode'],
          defaultSingle: 'fm-ode',
          defaultNav: 'flow-matching'
        }
      };
      return map[compMode] || map.compare_ddpm_ddim;
    }

    /**
     * Map any standalone viewMode to its primary top-navigation module ID.
     */
    _getNavIdForSingleView(singleView) {
      if (singleView === 'fm-conditional' || singleView === 'fm-ode' || singleView === 'flow-matching') {
        return 'flow-matching';
      }
      if (singleView === 'ddim' || singleView === 'reverse-sde' || singleView === 'pf-ode') {
        return singleView;
      }
      return 'ddpm';
    }

    /**
     * Human-readable labels for the active context badge and Exit Comparison button.
     */
    _getViewDisplayInfo(viewMode) {
      const singleNames = {
        ddpm: { title: '02 • DDPM', short: 'DDPM' },
        ddim: { title: '03 • DDIM', short: 'DDIM' },
        'reverse-sde': { title: '04 • Reverse-Time SDE', short: 'Reverse-Time SDE' },
        'pf-ode': { title: '05 • Probability Flow ODE', short: 'Probability Flow ODE' },
        'fm-conditional': { title: '06 • Flow Matching', short: 'Flow Matching' },
        'fm-ode': { title: '06 • Flow Matching', short: 'Flow Matching' }
      };
      const compNames = {
        compare_ddpm_ddim: 'DDPM vs. DDIM',
        compare_sde_ode: 'Reverse-Time SDE vs. Probability Flow ODE',
        compare_ddpm_sde: 'DDPM vs. Reverse-Time SDE',
        compare_ddim_ode: 'Deterministic DDIM (η=0) vs. Probability Flow ODE',
        compare_ode_euler_heun: 'PF-ODE: Explicit Euler vs. Heun (RK2)',
        compare_fm_cond_vs_ode: 'Flow Matching: Conditional Path vs. Marginal ODE',
        compare_fm_vs_vp_ode: 'Flow Matching ODE vs. VP Probability Flow ODE',
        compare_fm_euler_vs_heun: 'Flow Matching ODE: Explicit Euler vs. Heun (RK2)'
      };

      if (this._isComparisonView(viewMode)) {
        const returnInfo = singleNames[this.state.lastSingleView] || singleNames.ddpm;
        return {
          isComparison: true,
          tagText: 'SIDE-BY-SIDE',
          titleText: compNames[viewMode] || 'Side-by-Side Comparison',
          exitLabel: `← Exit to ${returnInfo.short}`
        };
      }

      const info = singleNames[viewMode] || singleNames.ddpm;
      return {
        isComparison: false,
        tagText: 'MODULE VIEW',
        titleText: info.title,
        exitLabel: 'Compare'
      };
    }

    /**
     * Synchronize all context-sensitive controls, labels, initialization indicators,
     * vector field buttons, and resampling controls for the currently active viewMode.
     */
    _syncInitAndResampleControls() {
      const mode = this.state.viewMode;
      const { leftKey, rightKey, isDual } = this._resolveActiveSamplers();
      const activeKeys = isDual ? [leftKey, rightKey] : [leftKey];
      const isFM = this._isFlowMatchingView(mode);
      const isMixedFmVp = mode === 'compare_fm_vs_vp_ode';
      const isStandaloneFM = mode === 'fm-conditional' || mode === 'fm-ode';
      const effMode = this._getEffectiveInitMode();

      // 1. Active context indicator & Flow Matching–only submode switcher
      const viewInfo = this._getViewDisplayInfo(mode);
      if (this.dom.activeContextBadge) {
        this.dom.activeContextBadge.classList.toggle('is-comparison', viewInfo.isComparison);
      }
      if (this.dom.contextModeTag) {
        this.dom.contextModeTag.textContent = viewInfo.tagText;
      }
      if (this.dom.contextTitle) {
        this.dom.contextTitle.textContent = viewInfo.titleText;
      }
      if (this.dom.fmSubmodeSwitcher) {
        this.dom.fmSubmodeSwitcher.hidden = !isStandaloneFM;
      }
      if (this.dom.btnQuickCompare) {
        this.dom.btnQuickCompare.classList.toggle('active', isDual);
        this.dom.btnQuickCompare.textContent = viewInfo.exitLabel;
      }

      // 2. Telemetry strip: 4 cards in standalone mode, 5 cards in side-by-side comparison mode
      if (this.dom.telemetryCardRight) {
        this.dom.telemetryCardRight.hidden = !isDual;
      }
      if (this.dom.telemetryGrid) {
        this.dom.telemetryGrid.classList.toggle('telemetry-grid-4', !isDual);
      }

      // 3. Context-sensitive ODE Numerical Solver selector
      //    Visible ONLY when an adjustable ODE solver is active (not in Euler-vs-Heun fixed comparisons,
      //    and not in DDPM / DDIM / Reverse-Time SDE / Conditional FM standalone views)
      const hasAdjustableOdeSolver = [
        'pf-ode',
        'fm-ode',
        'compare_sde_ode',
        'compare_ddim_ode',
        'compare_fm_cond_vs_ode',
        'compare_fm_vs_vp_ode'
      ].includes(mode);
      if (this.dom.odeSolverGroup) {
        this.dom.odeSolverGroup.hidden = !hasAdjustableOdeSolver;
      }
      if (this.dom.odeSolverLabel && hasAdjustableOdeSolver) {
        if (mode === 'compare_fm_vs_vp_ode') {
          this.dom.odeSolverLabel.textContent = 'ODE Numerical Solver (Both Panes)';
        } else if (isFM) {
          this.dom.odeSolverLabel.textContent = 'Flow Matching ODE Solver';
        } else {
          this.dom.odeSolverLabel.textContent = 'PF-ODE Numerical Solver';
        }
      }

      // 4. Context-sensitive DDIM Stochasticity eta slider
      //    Visible ONLY when adjustable DDIM is active ('ddim' or 'compare_ddpm_ddim')
      const hasAdjustableDdimEta = activeKeys.includes('ddim');
      if (this.dom.etaGroup) {
        this.dom.etaGroup.hidden = !hasAdjustableDdimEta;
      }

      // 5. Context-sensitive Reverse Noise vs Paired Endpoint Resampling & Seed Inputs
      const hasStochasticDiffusion =
        activeKeys.includes('ddpm') ||
        activeKeys.includes('reverse_sde') ||
        activeKeys.includes('ddim');
      const hasConditionalFM = activeKeys.includes('fm_conditional');

      if (this.dom.teachingBoxReverseNoise) {
        this.dom.teachingBoxReverseNoise.hidden = !hasStochasticDiffusion;
      }
      if (this.dom.teachingBoxFmEndpoints) {
        this.dom.teachingBoxFmEndpoints.hidden = !hasConditionalFM;
      }
      if (this.dom.reverseSeedGroup) {
        this.dom.reverseSeedGroup.hidden = !hasStochasticDiffusion;
      }
      if (this.dom.fmDataSeedGroup) {
        this.dom.fmDataSeedGroup.hidden = !hasConditionalFM;
      }
      if (this.dom.dualSeedGrid) {
        this.dom.dualSeedGrid.classList.toggle(
          'single-seed',
          !hasStochasticDiffusion && !hasConditionalFM
        );
      }
      if (this.dom.initSeedLabel) {
        this.dom.initSeedLabel.innerHTML = isFM
          ? `Initial Seed (${GAI.viz.math.latexToHTML('Z')})`
          : `Initial Seed (${GAI.viz.math.latexToHTML('X_N')})`;
      }

      // 6. Context-sensitive Conditional FM Paired Endpoints overlay checkbox
      if (this.dom.chkFmEndpointsLabel) {
        this.dom.chkFmEndpointsLabel.hidden = !hasConditionalFM;
      }

      // 7. Initialization distribution controls (fixed to Prior N(0, I_2) in Flow Matching views)
      this.dom.initModeButtons.forEach((btn) => {
        const btnMode = btn.getAttribute('data-rev-init-mode');
        const active = btnMode === effMode;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
        if (btnMode === 'exact_p1') {
          btn.disabled = isFM;
        }
      });

      this.dom.initModeRadios.forEach((r) => {
        r.checked = r.value === effMode;
      });

      if (this.dom.initModeLabel) {
        this.dom.initModeLabel.innerHTML = isFM
          ? `Initial Distribution at ${GAI.viz.math.latexToHTML('\\tau = 0')}`
          : `Terminal Initialization at ${GAI.viz.math.latexToHTML('t = 1')}`;
      }
      if (this.dom.initModeHint) {
        this.dom.initModeHint.textContent = isFM
          ? 'Fixed to N(0, I₂) in Flow Matching'
          : 'Marginal Equivalence';
      }

      // 8. Context-sensitive time/progress slider & playback labels
      if (this.dom.progressLabel) {
        this.dom.progressLabel.textContent = isFM ? 'Generation Progress' : 'Reverse Progress';
      }
      if (this.dom.btnStepForwardLabel) {
        this.dom.btnStepForwardLabel.textContent = isFM ? '+1 Step →' : '+1 Reverse Step →';
      }
      if (this.dom.btnResetLabel) {
        this.dom.btnResetLabel.innerHTML = isFM
          ? `Reset (${GAI.viz.math.latexToHTML('\\tau = 0')})`
          : `Reset (${GAI.viz.math.latexToHTML('t = 1')})`;
      }
      if (this.dom.sliderStartLabel && this.dom.sliderEndLabel) {
        if (isMixedFmVp) {
          this.dom.sliderStartLabel.innerHTML = `Initial Noise (${GAI.viz.math.latexToHTML('\\tau=0,\\ t=1')})`;
          this.dom.sliderEndLabel.innerHTML = `Target Output (${GAI.viz.math.latexToHTML('\\tau=1,\\ t=0')})`;
        } else if (isFM) {
          this.dom.sliderStartLabel.innerHTML = `Initial Noise (${GAI.viz.math.latexToHTML('g=0,\\ \\tau=0')})`;
          this.dom.sliderEndLabel.innerHTML = `Target Output (${GAI.viz.math.latexToHTML('g=N,\\ \\tau=1')})`;
        } else {
          this.dom.sliderStartLabel.innerHTML = `Initial State (${GAI.viz.math.latexToHTML('i=N,\\ t=1')})`;
          this.dom.sliderEndLabel.innerHTML = `Final Output (${GAI.viz.math.latexToHTML('i=0,\\ t=0')})`;
        }
      }

      // 9. Context-sensitive Vector Field buttons & automatic compatibility safeguard
      const allowedVecFields = isFM
        ? ['none', 'fm_velocity']
        : ['none', 'score', 'sde_drift', 'ode_velocity'];
      this.dom.vectorFieldButtons.forEach((btn) => {
        const vf = btn.getAttribute('data-rev-vecfield');
        btn.hidden = !allowedVecFields.includes(vf);
        if (vf === 'fm_velocity') {
          btn.innerHTML = isMixedFmVp
            ? `${GAI.viz.math.latexToHTML('v_\\tau')} / ${GAI.viz.math.latexToHTML('v_{\\mathrm{ODE}}')}`
            : `${GAI.viz.math.latexToHTML('v_\\tau')} (FM)`;
        }
      });

      if (!allowedVecFields.includes(this.state.vectorFieldMode)) {
        if (isFM && this.state.vectorFieldMode === 'ode_velocity') {
          this.setVectorFieldMode('fm_velocity');
        } else if (!isFM && this.state.vectorFieldMode === 'fm_velocity') {
          this.setVectorFieldMode(
            activeKeys.includes('ode_heun') || activeKeys.includes('ode_euler')
              ? 'ode_velocity'
              : 'none'
          );
        } else {
          this.setVectorFieldMode('none');
        }
      }
    }

    /**
     * Retrieve or lazily compute the trajectory for a sampler key.
     * Guarantees:
     *   - Flow Matching samplers ('fm_conditional', 'fm_heun', 'fm_euler') ALWAYS use
     *     standard Gaussian initial particles (priorInitialCoords).
     *   - Diffusion samplers ('ddpm', 'ddim', 'ddim_det', 'reverse_sde', 'ode_euler', 'ode_heun')
     *     use the effective initialization mode for the active view (which is 'prior' in
     *     'compare_fm_vs_vp_ode' and s.initMode in diffusion-only views).
     */
    _getTrajectory(samplerKey) {
      const s = this.state;
      this._ensureInitialCoords(false);

      const isFmSampler =
        samplerKey === 'fm_conditional' || samplerKey === 'fm_heun' || samplerKey === 'fm_euler';
      const effInitMode = isFmSampler ? 'prior' : this._getEffectiveInitMode();
      const cacheKey =
        samplerKey === 'fm_conditional'
          ? `fm_conditional__prior__${s.fmDataSeed}`
          : `${samplerKey}__${effInitMode}`;

      if (s.trajectoryCache[cacheKey]) {
        const cached = s.trajectoryCache[cacheKey];
        s.trajectoryCache[samplerKey] = cached;
        return cached;
      }

      let traj;
      if (samplerKey === 'fm_conditional') {
        traj = GAI.math.flowMatching.buildConditionalInterpolationTrajectory({
          numSteps: s.numSteps,
          numParticles: s.numParticles,
          numComponents: s.numComponents,
          initSeed: s.initSeed,
          dataSeed: s.fmDataSeed,
          radius: s.radius,
          componentStd: s.componentStd,
          initialCoords: s.priorInitialCoords
        });
      } else if (samplerKey === 'fm_heun' || samplerKey === 'fm_euler') {
        traj = GAI.math.flowMatching.simulateFlowMatchingOdeTrajectory({
          samplerType: samplerKey,
          numSteps: s.numSteps,
          numParticles: s.numParticles,
          numComponents: s.numComponents,
          initSeed: s.initSeed,
          reverseSeed: s.reverseSeed,
          radius: s.radius,
          componentStd: s.componentStd,
          initialCoords: s.priorInitialCoords
        });
      } else {
        const actualType = samplerKey === 'ddim_det' ? 'ddim' : samplerKey;
        const actualEta = samplerKey === 'ddim_det' ? 0.0 : s.eta;
        const coordsToUse =
          effInitMode === 'exact_p1' ? s.exactP1InitialCoords : s.priorInitialCoords;

        traj = GAI.math.samplers.simulateReverseTrajectory({
          samplerType: actualType,
          numSteps: s.numSteps,
          numParticles: s.numParticles,
          numComponents: s.numComponents,
          eta: actualEta,
          initSeed: s.initSeed,
          reverseSeed: s.reverseSeed,
          initMode: effInitMode,
          radius: s.radius,
          componentStd: s.componentStd,
          initialCoords: coordsToUse
        });
      }

      s.trajectoryCache[cacheKey] = traj;
      s.trajectoryCache[samplerKey] = traj;
      if (samplerKey === 'ddpm') s.ddpmTrajectory = traj;
      if (samplerKey === 'ddim') s.ddimTrajectory = traj;
      if (samplerKey === 'reverse_sde') s.sdeTrajectory = traj;
      if (samplerKey === s.odeSolver) s.odeTrajectory = traj;
      if (samplerKey === 'fm_heun' || samplerKey === 'fm_euler') s.fmOdeTrajectory = traj;

      return traj;
    }

    /**
     * Get or generate an independent reference sample from the exact analytical marginal
     * (either VP p_t or Flow Matching p_tau depending on isFM).
     */
    _getReferenceMarginalAtStep(stepIdx, centers0, isFM = false) {
      if (isFM) {
        if (this.state.referenceFmMarginalCache[stepIdx]) {
          return this.state.referenceFmMarginalCache[stepIdx];
        }
        const s = this.state;
        const tau = (s.numSteps - stepIdx) / Math.max(1, s.numSteps);
        const coords = GAI.math.flowMatching.sampleAnalyticalMarginalFM({
          numParticles: s.numParticles,
          tau,
          centers0,
          componentStd: s.componentStd,
          seed: `ref-fm-${s.initSeed}-${s.numComponents}`
        });
        this.state.referenceFmMarginalCache[stepIdx] = coords;
        return coords;
      }

      if (this.state.referenceMarginalCache[stepIdx]) {
        return this.state.referenceMarginalCache[stepIdx];
      }
      const s = this.state;
      const ti = stepIdx / Math.max(1, s.numSteps);
      const ab = GAI.math.schedules.alphaBar(ti);
      const coords = GAI.math.distributions.sampleAnalyticalMarginalAtTime({
        numParticles: s.numParticles,
        alphaBar: ab,
        centers0,
        componentStd: s.componentStd,
        seed: `ref-${s.initSeed}-${s.numComponents}`
      });
      this.state.referenceMarginalCache[stepIdx] = coords;
      return coords;
    }

    invalidateAndRecompute(regenerateInitial = false, onlyKeys = null) {
      const s = this.state;
      if (
        regenerateInitial ||
        !s.priorInitialCoords ||
        s.priorInitialCoords.length !== 2 * s.numParticles ||
        !s.exactP1InitialCoords ||
        s.exactP1InitialCoords.length !== 2 * s.numParticles
      ) {
        this._ensureInitialCoords(regenerateInitial);
        s.trajectoryCache = {};
        s.referenceMarginalCache = {};
        s.referenceFmMarginalCache = {};
      } else if (Array.isArray(onlyKeys)) {
        this._ensureInitialCoords(false);
        const cacheKeys = Object.keys(s.trajectoryCache);
        onlyKeys.forEach((k) => {
          delete s.trajectoryCache[k];
          cacheKeys.forEach((ck) => {
            if (ck === k || ck.startsWith(`${k}__`)) {
              delete s.trajectoryCache[ck];
            }
          });
        });
      } else {
        this._ensureInitialCoords(false);
        s.trajectoryCache = {};
      }

      const { leftKey, rightKey } = this._resolveActiveSamplers();
      this._getTrajectory(leftKey);
      this._getTrajectory(rightKey);

      this._updateDiagnosticsTable();
      this._renderCurrentStep();
    }

    recomputeAllTrajectories(regenerateInitial = false) {
      this.invalidateAndRecompute(regenerateInitial);
    }

    setViewMode(mode, syncTopNav = false) {
      let normalized = mode;
      if (mode === 'compare') normalized = 'compare_ddpm_ddim';
      else if (mode === 'flow-matching') normalized = 'fm-ode';

      const validModes = [
        'ddpm',
        'ddim',
        'reverse-sde',
        'pf-ode',
        'fm-conditional',
        'fm-ode',
        'compare_fm_cond_vs_ode',
        'compare_fm_vs_vp_ode',
        'compare_fm_euler_vs_heun',
        'compare_sde_ode',
        'compare_ddpm_sde',
        'compare_ddim_ode',
        'compare_ode_euler_heun',
        'compare_ddpm_ddim'
      ];
      const nextMode = validModes.includes(normalized) ? normalized : 'ddpm';

      if (!this._isComparisonView(nextMode)) {
        this.state.lastSingleView = nextMode;
      } else {
        const compMeta = this._getComparisonMeta(nextMode);
        if (!compMeta.participating.includes(this.state.lastSingleView)) {
          this.state.lastSingleView = compMeta.defaultSingle;
        }
      }

      // Use N = 250 as a convincing default step count when entering continuous-time SDE/ODE/FM
      // if the user hasn't manually chosen a step count yet
      const isContinuousMode =
        nextMode === 'reverse-sde' ||
        nextMode === 'pf-ode' ||
        nextMode === 'fm-conditional' ||
        nextMode === 'fm-ode' ||
        nextMode === 'compare_sde_ode' ||
        nextMode === 'compare_ode_euler_heun' ||
        nextMode === 'compare_fm_cond_vs_ode' ||
        nextMode === 'compare_fm_vs_vp_ode' ||
        nextMode === 'compare_fm_euler_vs_heun';
      if (isContinuousMode && !this.state.hasUserChangedSteps && this.state.numSteps === 100) {
        this.state.numSteps = 250;
        this.dom.progressSlider.max = '250';
        this.state.currentStepIndex = 250;
        this.state.floatStepIndex = 250;
        this.dom.stepCountButtons.forEach((btn) => {
          const btnN = parseInt(btn.getAttribute('data-rev-steps'), 10);
          const active = btnN === 250;
          btn.classList.toggle('active', active);
          btn.setAttribute('aria-pressed', String(active));
        });
        this.state.trajectoryCache = {};
        this.state.referenceMarginalCache = {};
        this.state.referenceFmMarginalCache = {};
      }

      this.state.viewMode = nextMode;

      // Sync view mode buttons
      this.dom.viewModeButtons.forEach((btn) => {
        const btnMode = btn.getAttribute('data-rev-view');
        const active =
          btnMode === nextMode || (btnMode === 'compare' && this._isComparisonView(nextMode));
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });

      if (this.dom.comparisonSelect) {
        this.dom.comparisonSelect.value = this._isComparisonView(nextMode)
          ? nextMode
          : this._getDefaultComparisonForView(nextMode);
      }

      const { leftKey, rightKey, isDual } = this._resolveActiveSamplers();

      if (isDual) {
        this.dom.stageContainer.className = 'rev-stage-grid dual-pane';
        this.dom.leftPane.hidden = false;
        this.dom.rightPane.hidden = false;
      } else {
        this.dom.stageContainer.className = 'rev-stage-grid single-pane';
        this.dom.leftPane.hidden = false;
        this.dom.rightPane.hidden = true;
      }

      // Toggle bottom Mathematical Foundations section between Reverse Diffusion (02-05) and Flow Matching (06)
      const isFMView = this._isFlowMatchingView(nextMode);
      if (this.dom.mathFoundationsReverse && this.dom.mathFoundationsFM) {
        this.dom.mathFoundationsReverse.hidden = isFMView;
        this.dom.mathFoundationsFM.hidden = !isFMView;
      }

      // Ensure active initialCoords and initialization/resampling UI controls reflect the current view mode
      this._ensureInitialCoords(false);
      this._syncInitAndResampleControls();

      if (syncTopNav && GAI.app) {
        const navId = this._isComparisonView(nextMode)
          ? this._getNavIdForSingleView(this.state.lastSingleView)
          : this._getNavIdForSingleView(nextMode);
        GAI.app.syncNavHighlightOnly(navId);
      }

      this._getTrajectory(leftKey);
      this._getTrajectory(rightKey);

      this.leftCanvasViz.resize();
      this.rightCanvasViz.resize();
      if (this.varianceViz) this.varianceViz.resize();

      this._updateDiagnosticsTable();
      this._renderCurrentStep();
    }

    setOdeSolver(solverKey) {
      const valid = solverKey === 'ode_euler' ? 'ode_euler' : 'ode_heun';
      this.state.odeSolver = valid;
      this.dom.odeSolverButtons.forEach((btn) => {
        const active = btn.getAttribute('data-ode-solver') === valid;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });

      const { leftKey, rightKey } = this._resolveActiveSamplers();
      this._getTrajectory(leftKey);
      this._getTrajectory(rightKey);
      this._updateDiagnosticsTable();
      this._renderCurrentStep();
    }

    setNumSteps(N) {
      if (![10, 20, 50, 100, 250, 500, 1000].includes(N)) return;
      const prevRatio =
        this.state.numSteps > 0 ? this.state.currentStepIndex / this.state.numSteps : 0.0;
      const mappedStep = Math.max(0, Math.min(N, Math.round(prevRatio * N)));

      this.state.numSteps = N;
      this.state.currentStepIndex = mappedStep;
      this.state.floatStepIndex = mappedStep;
      this.dom.progressSlider.max = String(N);
      this.dom.progressSlider.value = String(N - mappedStep);

      this.dom.stepCountButtons.forEach((btn) => {
        const btnN = parseInt(btn.getAttribute('data-rev-steps'), 10);
        const active = btnN === N;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });

      this.state.referenceMarginalCache = {};
      this.state.referenceFmMarginalCache = {};
      this.invalidateAndRecompute(false);
    }

    setEta(etaVal) {
      const parsed = Number(etaVal);
      const clamped = Number.isFinite(parsed) ? Math.max(0.0, Math.min(1.0, parsed)) : 0.0;
      this.state.eta = clamped;
      this.dom.etaSlider.value = clamped.toFixed(2);
      this.dom.etaValueLabel.textContent = clamped.toFixed(2);

      this.dom.etaPresetButtons.forEach((btn) => {
        const pEta = parseFloat(btn.getAttribute('data-rev-eta'));
        btn.classList.toggle('active', Math.abs(pEta - clamped) < 0.005);
      });

      this.invalidateAndRecompute(false, ['ddim']);
    }

    setReverseSeed(seedVal) {
      this.state.reverseSeed = seedVal;
      if (this.dom.reverseSeedInput) {
        this.dom.reverseSeedInput.value = String(seedVal);
      }
      // Only stochastic reverse diffusion samplers depend on reverseSeed;
      // deterministic ODE/DDIM and Flow Matching trajectories are strictly invariant.
      this.invalidateAndRecompute(false, ['ddpm', 'ddim', 'reverse_sde']);
    }

    setFmDataSeed(seedVal) {
      this.state.fmDataSeed = seedVal;
      if (this.dom.fmDataSeedInput) {
        this.dom.fmDataSeedInput.value = String(seedVal);
      }
      // Only Conditional Flow Matching pair endpoints X^{(m)} depend on fmDataSeed;
      // Marginal Flow Matching ODE trajectories ('fm_heun', 'fm_euler') are strictly invariant.
      this.invalidateAndRecompute(false, ['fm_conditional']);
    }

    setInitSeed(seedVal) {
      this.state.initSeed = seedVal;
      this.dom.initSeedInput.value = String(seedVal);
      this.invalidateAndRecompute(true);
    }

    setInitMode(mode) {
      this.state.initMode = mode === 'exact_p1' ? 'exact_p1' : 'prior';
      this._ensureInitialCoords(false);
      this._syncInitAndResampleControls();
      this.invalidateAndRecompute(false);
    }

    setVectorFieldMode(vfMode) {
      const valid = ['none', 'score', 'sde_drift', 'ode_velocity', 'fm_velocity'].includes(vfMode)
        ? vfMode
        : 'none';
      this.state.vectorFieldMode = valid;

      this.dom.vectorFieldButtons.forEach((btn) => {
        const active = btn.getAttribute('data-rev-vecfield') === valid;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });
      if (this.dom.chkScoreField) {
        this.dom.chkScoreField.checked = valid !== 'none';
      }

      this.leftCanvasViz.setOptions({ vectorFieldMode: valid });
      this.rightCanvasViz.setOptions({ vectorFieldMode: valid });
    }

    setNumComponents(K) {
      if (![2, 4, 8].includes(K)) return;
      this.state.numComponents = K;
      this.dom.componentButtons.forEach((btn) => {
        const btnK = parseInt(btn.getAttribute('data-rev-components'), 10);
        const active = btnK === K;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });
      this.state.referenceMarginalCache = {};
      this.state.referenceFmMarginalCache = {};
      this.state.exactP1InitialCoords = null;
      this.invalidateAndRecompute(false);
    }

    setNumParticles(M) {
      const clamped = Math.max(100, Math.min(2500, M));
      this.state.numParticles = clamped;
      this.dom.particleCountLabel.textContent = clamped.toLocaleString();
      this.invalidateAndRecompute(true);
    }

    setSpeed(spd) {
      this.state.speed = spd;
      this.dom.speedButtons.forEach((btn) => {
        const bSpd = parseFloat(btn.getAttribute('data-rev-speed'));
        const active = Math.abs(bSpd - spd) < 1e-4;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });
    }

    setStepIndex(stepIdx) {
      const N = this.state.numSteps;
      const clamped = Math.max(0, Math.min(N, Math.round(stepIdx)));
      this.state.currentStepIndex = clamped;
      this.state.floatStepIndex = clamped;

      const revStepsCompleted = N - clamped;
      this.dom.progressSlider.value = String(revStepsCompleted);
      this._renderCurrentStep();
    }

    _formatSamplerHeaderLatex(samplerKey, telem, stepIdx) {
      const s = this.state;
      if (samplerKey === 'ddpm') {
        return `x_{i-1} = \\tilde{\\mu}_i(x_i, t_i) + \\sqrt{\\tilde{\\beta}_i}\\,z_i \\quad (\\sqrt{\\tilde{\\beta}_{${stepIdx}}} = ${telem.injectedNoiseStd.toFixed(3)})`;
      }
      if (samplerKey === 'ddim' || samplerKey === 'ddim_det') {
        const etaVal = samplerKey === 'ddim_det' ? 0.0 : s.eta;
        return `x_{i-1} = \\sqrt{\\bar{\\alpha}_{i-1}}\\,\\hat{x}_0 + \\sqrt{1-\\bar{\\alpha}_{i-1}-\\sigma_i^2}\\,\\hat{\\varepsilon} + \\sigma_i z_i \\quad (\\eta=${etaVal.toFixed(2)},\\ \\sigma_{${stepIdx}}=${telem.injectedNoiseStd.toFixed(3)})`;
      }
      if (samplerKey === 'reverse_sde') {
        const stepDiffStd = Math.sqrt(10.0 * telem.h);
        return `X_{i-1} = X_i + [5X_i + 10 s_{t_i}(X_i)]h + \\sqrt{10h}\\,Z_i \\quad (h=${telem.h.toFixed(4)},\\ \\sqrt{10h}=${stepDiffStd.toFixed(3)})`;
      }
      if (samplerKey === 'ode_euler') {
        return `X_{i-1} = X_i + h[5X_i + 5 s_{t_i}(X_i)] \\quad (h=${telem.h.toFixed(4)},\\ \\sigma=0)`;
      }
      if (samplerKey === 'ode_heun') {
        return `X_{i-1} = X_i + \\tfrac{h}{2}[b(X_i, t_i) + b(\\widetilde{X}, t_{i-1})] \\quad (h=${telem.h.toFixed(4)},\\ \\text{RK2})`;
      }
      if (samplerKey === 'fm_conditional') {
        return `Y_\\tau = (1 - \\tau)Z + \\tau X, \\quad U = X - Z \\quad (\\tau = ${telem.tau.toFixed(3)})`;
      }
      if (samplerKey === 'fm_euler') {
        return `Y_{g+1} = Y_g + h\\,v_{\\tau_g}(Y_g) \\quad (\\tau = ${telem.tau.toFixed(3)},\\ h=${telem.h.toFixed(4)})`;
      }
      return `Y_{g+1} = Y_g + \\tfrac{h}{2}[v_{\\tau_g}(Y_g) + v_{\\tau_{g+1}}(\\widetilde{Y})] \\quad (\\tau = ${telem.tau.toFixed(3)},\\ h=${telem.h.toFixed(4)})`;
    }

    _renderCurrentStep() {
      const s = this.state;
      const N = s.numSteps;
      const i = Math.max(0, Math.min(N, s.currentStepIndex));
      s.currentStepIndex = i;
      const { leftKey, rightKey, isDual } = this._resolveActiveSamplers();

      const leftTraj = this._getTrajectory(leftKey);
      const rightTraj = this._getTrajectory(rightKey);
      const leftTelem = leftTraj.stepTelemetry[i];
      const rightTelem = rightTraj.stepTelemetry[i];
      const leftMeta = SAMPLER_META[leftKey];
      const rightMeta = SAMPLER_META[rightKey];
      const isFM = Boolean(leftTraj.isFlowMatching);
      const isMixedFmVp = Boolean(leftTraj.isFlowMatching) !== Boolean(rightTraj.isFlowMatching);
      const tau = (N - i) / Math.max(1, N);
      const tDiff = i / Math.max(1, N);

      // 1. Update slider readout
      if (isMixedFmVp) {
        this.dom.stepReadoutMono.textContent = `Step ${N - i}/${N} • τ = ${tau.toFixed(3)} (t = ${tDiff.toFixed(3)})`;
      } else if (isFM) {
        this.dom.stepReadoutMono.textContent = `Step ${N - i}/${N} • τ = ${tau.toFixed(3)}`;
      } else {
        this.dom.stepReadoutMono.textContent = `Step ${N - i}/${N} • t = ${tDiff.toFixed(3)}`;
      }

      // 2. Update 5-Card Live Telemetry Strip
      if (this.dom.metricStepSymbol) {
        GAI.viz.math.renderDynamicLatex(
          this.dom.metricStepSymbol,
          isFM ? 'g \\in \\{0, \\dots, N\\}' : 'i \\in \\{N, \\dots, 0\\}',
          false
        );
      }
      this.dom.metricStep.textContent = isFM ? `g = ${N - i}` : `i = ${i}`;
      this.dom.metricStepSub.textContent = `${N - i} of ${N} steps (h = ${leftTelem.h.toFixed(4)})`;

      if (isFM) {
        if (this.dom.metricTimeLabel) this.dom.metricTimeLabel.textContent = 'Generation Time';
        if (this.dom.metricTimeSymbol) {
          GAI.viz.math.renderDynamicLatex(this.dom.metricTimeSymbol, '\\tau_g = g / N', false);
        }
        this.dom.metricTime.textContent = tau.toFixed(3);
        GAI.viz.math.renderDynamicLatex(
          this.dom.metricAlphaBarSub,
          isMixedFmVp
            ? `\\tau = 1 - t_{\\mathrm{diff}} \\quad (t = ${tDiff.toFixed(3)})`
            : `q_{\\tau} = (1-\\tau)^2 + \\tau^2\\sigma_0^2 = ${leftTelem.qTau.toFixed(4)}`,
          false
        );
        if (this.dom.metricNoiseLabel) this.dom.metricNoiseLabel.textContent = 'Component Spread';
        if (this.dom.metricNoiseSymbol) {
          GAI.viz.math.renderDynamicLatex(this.dom.metricNoiseSymbol, '\\sqrt{q_{\\tau}}', false);
        }
        this.dom.metricNoiseLevel.textContent = leftTelem.componentStdTau.toFixed(4);
      } else {
        if (this.dom.metricTimeLabel) this.dom.metricTimeLabel.textContent = 'Diffusion Time';
        if (this.dom.metricTimeSymbol) {
          GAI.viz.math.renderDynamicLatex(this.dom.metricTimeSymbol, 't_i = i / N', false);
        }
        this.dom.metricTime.textContent = leftTelem.t.toFixed(3);
        const abStr =
          leftTelem.alphaBar >= 0.001 || leftTelem.alphaBar === 1
            ? leftTelem.alphaBar.toFixed(4)
            : leftTelem.alphaBar.toExponential(2);
        GAI.viz.math.renderDynamicLatex(
          this.dom.metricAlphaBarSub,
          `\\bar{\\alpha}_{${i}} = ${abStr}`,
          false
        );
        if (this.dom.metricNoiseLabel) this.dom.metricNoiseLabel.textContent = 'Marginal Noise';
        if (this.dom.metricNoiseSymbol) {
          GAI.viz.math.renderDynamicLatex(
            this.dom.metricNoiseSymbol,
            '\\sqrt{1 - \\bar{\\alpha}_i}',
            false
          );
        }
        this.dom.metricNoiseLevel.textContent = leftTelem.noiseLevel.toFixed(4);
      }

      if (this.dom.metricNoiseLevelSub) {
        GAI.viz.math.renderDynamicLatex(
          this.dom.metricNoiseLevelSub,
          isFM
            ? `V_{\\mathrm{FM}}(\\tau) = ${leftTelem.theoreticalVariance.toFixed(3)}`
            : `V(t_{${i}}) = ${leftTelem.theoreticalVariance.toFixed(3)}`,
          false
        );
      }

      // Card 4: Left Sampler Injected Noise & NFE/VFE
      const leftEvalWord = leftTraj.isFlowMatching ? 'VFE' : 'NFE';
      if (this.dom.metricLeftLabel) {
        this.dom.metricLeftLabel.textContent = `${leftMeta.shortName} Noise Std`;
      }
      this.dom.metricDdpmStd.textContent = leftTelem.injectedNoiseStd.toFixed(4);
      if (this.dom.metricLeftSub) {
        this.dom.metricLeftSub.textContent =
          leftKey === 'reverse_sde' && i === 0
            ? `t=0 complete (last step std = ${leftTelem.lastStepInjectedStd.toFixed(4)})`
            : `${leftEvalWord}: ${leftTelem.cumulativeNfePerParticle}/${leftTelem.totalNfePerParticle} evals/particle`;
      }

      // Card 5: Right Sampler Injected Noise & NFE/VFE
      const rightEvalWord = rightTraj.isFlowMatching ? 'VFE' : 'NFE';
      if (this.dom.metricRightLabel) {
        this.dom.metricRightLabel.textContent = `${rightMeta.shortName} Noise Std`;
      }
      this.dom.metricDdimStd.textContent = rightTelem.injectedNoiseStd.toFixed(4);
      if (this.dom.metricDdimStdSub) {
        this.dom.metricDdimStdSub.textContent =
          rightKey === 'reverse_sde' && i === 0
            ? `t=0 complete (last step std = ${rightTelem.lastStepInjectedStd.toFixed(4)})`
            : `${rightEvalWord}: ${rightTelem.cumulativeNfePerParticle}/${rightTelem.totalNfePerParticle} evals/particle`;
      }

      // 3. Update Left Pane Header
      if (this.dom.leftPaneTag) {
        this.dom.leftPaneTag.textContent = leftMeta.tag;
        this.dom.leftPaneTag.className = leftMeta.tagClass;
      }
      if (this.dom.leftPaneSubtitle) {
        this.dom.leftPaneSubtitle.textContent = leftMeta.subtitle;
      }
      if (this.dom.leftPaneNfe) {
        this.dom.leftPaneNfe.textContent =
          leftKey === 'fm_conditional'
            ? 'Analytic Pairing (0 VFE)'
            : `${leftTraj.totalNfePerParticle} ${leftEvalWord} (${leftTraj.scoreEvalsPerStep}/step)`;
      }
      if (this.dom.leftLegendLabel) {
        this.dom.leftLegendLabel.innerHTML = `${leftMeta.legendLabel} ${GAI.viz.math.latexToHTML(
          leftTraj.isFlowMatching ? 'Y_\\tau^{(m)}' : 'X_i^{(m)}'
        )}`;
      }
      if (this.dom.leftLegendSwatch) {
        this.dom.leftLegendSwatch.className = `legend-swatch ${leftMeta.swatchClass}`;
      }
      GAI.viz.math.renderDynamicLatex(
        this.dom.leftHeaderFormula,
        this._formatSamplerHeaderLatex(leftKey, leftTelem, i),
        false
      );
      GAI.viz.math.renderDynamicLatex(
        this.dom.leftPaneDiag,
        leftTraj.isFlowMatching
          ? `\\widehat{V}(\\tau) = ${leftTelem.empiricalVariance.toFixed(3)}`
          : `\\widehat{V}(t_{${i}}) = ${leftTelem.empiricalVariance.toFixed(3)}`,
        false
      );

      // 4. Update Right Pane Header
      if (this.dom.rightPaneTag) {
        this.dom.rightPaneTag.textContent = rightMeta.tag;
        this.dom.rightPaneTag.className = rightMeta.tagClass;
      }
      if (this.dom.rightPaneSubtitle) {
        this.dom.rightPaneSubtitle.textContent = rightMeta.subtitle;
      }
      if (this.dom.rightPaneNfe) {
        this.dom.rightPaneNfe.textContent =
          rightKey === 'fm_conditional'
            ? 'Analytic Pairing (0 VFE)'
            : `${rightTraj.totalNfePerParticle} ${rightEvalWord} (${rightTraj.scoreEvalsPerStep}/step)`;
      }
      if (this.dom.rightLegendLabel) {
        this.dom.rightLegendLabel.innerHTML = `${rightMeta.legendLabel} ${GAI.viz.math.latexToHTML(
          rightTraj.isFlowMatching ? 'Y_\\tau^{(m)}' : 'X_i^{(m)}'
        )}`;
      }
      if (this.dom.rightLegendSwatch) {
        this.dom.rightLegendSwatch.className = `legend-swatch ${rightMeta.swatchClass}`;
      }
      GAI.viz.math.renderDynamicLatex(
        this.dom.rightHeaderFormula,
        this._formatSamplerHeaderLatex(rightKey, rightTelem, i),
        false
      );
      GAI.viz.math.renderDynamicLatex(
        this.dom.rightPaneDiag,
        rightTraj.isFlowMatching
          ? `\\widehat{V}(\\tau) = ${rightTelem.empiricalVariance.toFixed(3)}`
          : `\\widehat{V}(t_{${i}}) = ${rightTelem.empiricalVariance.toFixed(3)}`,
        false
      );

      // 5. Optional exact analytical marginal reference samples (FM p_tau vs VP p_t)
      const leftRefCoords = s.showAnalyticalReference
        ? this._getReferenceMarginalAtStep(i, leftTraj.centers0, Boolean(leftTraj.isFlowMatching))
        : null;
      const rightRefCoords = s.showAnalyticalReference
        ? this._getReferenceMarginalAtStep(i, rightTraj.centers0, Boolean(rightTraj.isFlowMatching))
        : null;

      // 6. Render visible canvas(es)
      if (!this.dom.leftPane.hidden) {
        this.leftCanvasViz.renderReverse({
          trajectory: leftTraj,
          currentStepIndex: i,
          referenceMarginalCoords: leftRefCoords
        });
      }
      if (isDual && !this.dom.rightPane.hidden) {
        this.rightCanvasViz.renderReverse({
          trajectory: rightTraj,
          currentStepIndex: i,
          referenceMarginalCoords: rightRefCoords
        });
      }

      // 7. Render Time-Evolving Variance Diagnostic Chart
      if (this.varianceViz) {
        if (this.dom.varLegendLeft) this.dom.varLegendLeft.textContent = leftMeta.shortName;
        if (this.dom.varLegendRight) this.dom.varLegendRight.textContent = rightMeta.shortName;
        this.varianceViz.render({
          primaryTrajectory: leftTraj,
          secondaryTrajectory: rightTraj,
          currentStepIndex: i
        });
      }

      const activeIdObj = this.leftCanvasViz._getActiveReverseParticleId(s.numParticles);
      this._updateInspectorBar(
        activeIdObj ? activeIdObj.id : null,
        activeIdObj ? activeIdObj.pinned : false
      );
    }

    _updateDiagnosticsTable() {
      const s = this.state;
      const { leftKey, rightKey } = this._resolveActiveSamplers();
      const leftTraj = this._getTrajectory(leftKey);
      const rightTraj = this._getTrajectory(rightKey);
      if (!leftTraj || !rightTraj) return;

      const dLeft = leftTraj.finalDiagnostics;
      const dRight = rightTraj.finalDiagnostics;
      const leftMeta = SAMPLER_META[leftKey];
      const rightMeta = SAMPLER_META[rightKey];

      if (this.dom.diagColLeftHeader) this.dom.diagColLeftHeader.textContent = leftMeta.shortName;
      if (this.dom.diagColRightHeader) this.dom.diagColRightHeader.textContent = rightMeta.shortName;

      if (this.dom.diagTargetSpread) {
        this.dom.diagTargetSpread.textContent = dLeft.theoreticalComponentStd.toFixed(3);
        this.dom.diagDdpmSpread.textContent = Number.isFinite(dLeft.withinStdTrue)
          ? dLeft.withinStdTrue.toFixed(3)
          : 'NaN';
        this.dom.diagDdimSpread.textContent = Number.isFinite(dRight.withinStdTrue)
          ? dRight.withinStdTrue.toFixed(3)
          : 'NaN';

        this.dom.diagTargetVar.textContent = dLeft.theoreticalTargetVar.toFixed(3);
        this.dom.diagDdpmVar.textContent = Number.isFinite(dLeft.avgCoordVar)
          ? dLeft.avgCoordVar.toFixed(3)
          : 'NaN';
        this.dom.diagDdimVar.textContent = Number.isFinite(dRight.avgCoordVar)
          ? dRight.avgCoordVar.toFixed(3)
          : 'NaN';

        if (this.dom.diagDdpmMean) {
          this.dom.diagDdpmMean.textContent = Number.isFinite(dLeft.meanNorm)
            ? dLeft.meanNorm.toFixed(3)
            : 'NaN';
        }
        if (this.dom.diagDdimMean) {
          this.dom.diagDdimMean.textContent = Number.isFinite(dRight.meanNorm)
            ? dRight.meanNorm.toFixed(3)
            : 'NaN';
        }

        this.dom.diagDdpmOcc.textContent = `${(dLeft.maxOccupancyDeviation * 100).toFixed(1)}%`;
        this.dom.diagDdimOcc.textContent = `${(dRight.maxOccupancyDeviation * 100).toFixed(1)}%`;

        if (this.dom.diagDdpmNfe) {
          this.dom.diagDdpmNfe.textContent = `${leftTraj.totalNfePerParticle}`;
        }
        if (this.dom.diagDdimNfe) {
          this.dom.diagDdimNfe.textContent = `${rightTraj.totalNfePerParticle}`;
        }

        const fLeft0 = leftTraj.frames[0];
        const fRight0 = rightTraj.frames[0];
        const M = s.numParticles;
        let sumL2 = 0.0;
        let validPairs = 0;
        for (let m = 0; m < M; m++) {
          const dx = fLeft0[2 * m] - fRight0[2 * m];
          const dy = fLeft0[2 * m + 1] - fRight0[2 * m + 1];
          const dist = Math.hypot(dx, dy);
          if (Number.isFinite(dist)) {
            sumL2 += dist;
            validPairs++;
          }
        }
        const meanL2 = validPairs > 0 ? sumL2 / validPairs : NaN;
        this.dom.diagL2Diff.textContent = !Number.isFinite(meanL2)
          ? 'NaN'
          : meanL2 < 1e-9
          ? '0.000000 (Exact Match)'
          : meanL2.toFixed(4);
      }
    }

    _updateInspectorBar(particleId, pinned) {
      const bar = this.dom.inspectorBar;
      if (!bar) return;

      if (particleId === null || particleId === undefined) {
        if (bar._inspectorKey === 'default') return;
        bar._inspectorKey = 'default';
        const zMath = GAI.viz.math.latexToHTML('Z \\sim \\mathcal{N}(0, I_2)');
        const vMath = GAI.viz.math.latexToHTML('v_\\tau(Y_\\tau)');
        const uMath = GAI.viz.math.latexToHTML('U = X - Z');
        bar.innerHTML =
          `<span class="inspector-hint"><strong>Synchronized Trajectory &amp; Velocity Inspector:</strong> ` +
          `Hover or click any particle on either canvas to inspect its trajectory from initial noise ${zMath}, ` +
          `marginal velocity ${vMath}, conditional velocity ${uMath}, or Tweedie clean estimate.</span>`;
        return;
      }

      const s = this.state;
      const N = s.numSteps;
      const i = Math.max(0, Math.min(N, s.currentStepIndex));
      const { leftKey, rightKey } = this._resolveActiveSamplers();
      const leftTraj = this._getTrajectory(leftKey);
      const rightTraj = this._getTrajectory(rightKey);
      const leftMeta = SAMPLER_META[leftKey];
      const rightMeta = SAMPLER_META[rightKey];

      const fmt = (v) =>
        !Number.isFinite(v) ? 'NaN' : v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2);

      const fN = leftTraj.frames[N];
      const fLeftI = leftTraj.frames[i];
      const fRightI = rightTraj.frames[i];

      const zX = fN[2 * particleId];
      const zY = fN[2 * particleId + 1];
      const leftX = fLeftI[2 * particleId];
      const leftY = fLeftI[2 * particleId + 1];
      const rightX = fRightI[2 * particleId];
      const rightY = fRightI[2 * particleId + 1];

      const key = `${pinned ? 'P' : 'H'}|${particleId}|${i}|${leftKey}|${rightKey}|${fmt(leftX)}|${fmt(rightX)}`;
      if (bar._inspectorKey === key) return;
      bar._inspectorKey = key;

      const pinBadge = pinned
        ? `<span class="inspector-pin-badge">PINNED #${particleId} (click to unpin)</span>`
        : `<span class="inspector-hover-badge">HOVER #${particleId} (click to pin)</span>`;

      if (leftKey === 'fm_conditional' && leftTraj.xCoords && leftTraj.uCoords) {
        const xEndX = leftTraj.xCoords[2 * particleId];
        const xEndY = leftTraj.xCoords[2 * particleId + 1];
        const uX = leftTraj.uCoords[2 * particleId];
        const uY = leftTraj.uCoords[2 * particleId + 1];
        const tau = leftTraj.stepTelemetry[i].tau;
        const vMarg = GAI.math.flowMatching.exactMarginalVelocityFM(
          { x: leftX, y: leftY },
          tau,
          leftTraj.centers0,
          leftTraj.componentStd
        );
        const diffNorm = Math.hypot(uX - vMarg.x, uY - vMarg.y);

        const zLatex = GAI.viz.math.latexToHTML(`Z^{(${particleId})} = (${fmt(zX)},\\, ${fmt(zY)})`);
        const xLatex = GAI.viz.math.latexToHTML(`X^{(${particleId})} = (${fmt(xEndX)},\\, ${fmt(xEndY)})`);
        const yLatex = GAI.viz.math.latexToHTML(`Y_\\tau^{(${particleId})} = (${fmt(leftX)},\\, ${fmt(leftY)})`);
        const uLatex = GAI.viz.math.latexToHTML(`U = X-Z = (${fmt(uX)},\\, ${fmt(uY)})`);
        const vLatex = GAI.viz.math.latexToHTML(
          `v_\\tau(Y_\\tau) = (${fmt(vMarg.x)},\\, ${fmt(vMarg.y)}),\\ \\|U - v_\\tau\\|_2 = ${diffNorm.toFixed(2)}`
        );

        bar.innerHTML =
          `${pinBadge}` +
          `<span class="inspector-item">${zLatex}</span>` +
          `<span class="inspector-item">${xLatex}</span>` +
          `<span class="inspector-item">${yLatex}</span>` +
          `<span class="inspector-item">${uLatex}</span>` +
          `<span class="inspector-item">${vLatex}</span>`;
        return;
      }

      const startSym = leftTraj.isFlowMatching ? 'Z' : 'X_N';
      const stateSym = leftTraj.isFlowMatching ? 'Y' : 'X';
      const xNLatex = GAI.viz.math.latexToHTML(
        `${startSym}^{(${particleId})} = (${fmt(zX)},\\, ${fmt(zY)})`
      );
      const leftLatex = GAI.viz.math.latexToHTML(
        `${stateSym}_{\\text{${leftMeta.shortName}}}^{(${particleId})} = (${fmt(leftX)},\\, ${fmt(leftY)})`
      );
      const rightLatex = GAI.viz.math.latexToHTML(
        `${stateSym}_{\\text{${rightMeta.shortName}}}^{(${particleId})} = (${fmt(rightX)},\\, ${fmt(rightY)})`
      );

      bar.innerHTML =
        `${pinBadge}` +
        `<span class="inspector-item">${xNLatex}</span>` +
        `<span class="inspector-item">${leftLatex}</span>` +
        `<span class="inspector-item">${rightLatex}</span>`;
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
      if (this.state.currentStepIndex <= 0) {
        this.setStepIndex(this.state.numSteps);
      }
      this.state.isPlaying = true;
      this.state.floatStepIndex = this.state.currentStepIndex;
      this._syncPlayPauseUI();
      this.lastFrameTimestamp = null;

      const stepFrame = (timestamp) => {
        if (!this.state.isPlaying) return;
        if (this.lastFrameTimestamp === null) {
          this.lastFrameTimestamp = timestamp;
        }
        const dtSec = (timestamp - this.lastFrameTimestamp) / 1000.0;
        this.lastFrameTimestamp = timestamp;

        const stepsPerSec = (this.state.numSteps * this.state.speed) / this.baseDurationSeconds;
        this.state.floatStepIndex -= dtSec * stepsPerSec;

        if (this.state.floatStepIndex <= 0) {
          this.setStepIndex(0);
          this.pause();
          return;
        }

        const nextIntStep = Math.round(this.state.floatStepIndex);
        if (nextIntStep !== this.state.currentStepIndex) {
          const clamped = Math.max(0, Math.min(this.state.numSteps, nextIntStep));
          this.state.currentStepIndex = clamped;
          this.dom.progressSlider.value = String(this.state.numSteps - clamped);
          this._renderCurrentStep();
        }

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
      this.setStepIndex(this.state.numSteps);
    }

    _syncPlayPauseUI() {
      const playing = this.state.isPlaying;
      this.dom.btnPlayPause.classList.toggle('playing', playing);
      this.dom.iconPlay.style.display = playing ? 'none' : 'inline-block';
      this.dom.iconPause.style.display = playing ? 'inline-block' : 'none';
      this.dom.labelPlayPause.textContent = playing ? 'Pause' : 'Play Generation';
    }

    setTheme(theme) {
      if (this.leftCanvasViz) this.leftCanvasViz.setTheme(theme);
      if (this.rightCanvasViz) this.rightCanvasViz.setTheme(theme);
      if (this.varianceViz) this.varianceViz.setTheme(theme);
      this._renderCurrentStep();
    }

    setPresentationMode(enabled) {
      if (this.leftCanvasViz) this.leftCanvasViz.setPresentationMode(enabled);
      if (this.rightCanvasViz) this.rightCanvasViz.setPresentationMode(enabled);
      if (this.varianceViz) {
        this.varianceViz.resize();
        this._renderCurrentStep();
      }
    }
  }

  GAI.modules.ReverseSamplersModule = ReverseSamplersModule;
})(window);
