/**
 * Generative AI Playground
 * Module: js/app.js
 *
 * Application bootstrap, modular curriculum navigation bar,
 * KaTeX static & planned-module equation initialization,
 * classroom presentation/fullscreen controller, theme switcher, and keyboard shortcuts.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});

  const REVERSE_MODULE_IDS = ['ddpm', 'ddim', 'reverse-sde', 'pf-ode', 'flow-matching'];

  class PlaygroundApp {
    constructor() {
      this.activeModuleId = 'forward-diffusion';
      this.lastImplementedModuleId = 'forward-diffusion';
      this.theme = 'dark';
      this.presentationMode = false;
      this.forwardDiffusion = null;
      this.reverseSamplers = null;
    }

    init() {
      this._renderModuleNavigation();
      // Typeset all static LaTeX equations in the document once on startup
      if (GAI.viz && GAI.viz.math) {
        GAI.viz.math.renderStaticMath(document.body);
      }
      this._initModules();
      this._bindGlobalControls();
      this._bindKeyboardShortcuts();
    }

    _renderModuleNavigation() {
      const navContainer = document.getElementById('module-nav-list');
      if (!navContainer) return;

      const modules = GAI.modules.registry.CURRICULUM_MODULES;
      navContainer.innerHTML = '';

      modules.forEach((mod) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `module-nav-tab ${mod.id === this.activeModuleId ? 'active' : ''} ${
          mod.implemented ? 'implemented' : 'planned'
        }`;
        btn.setAttribute('data-module-id', mod.id);
        btn.setAttribute('aria-current', mod.id === this.activeModuleId ? 'page' : 'false');

        const badgeHTML = mod.implemented
          ? `<span class="mod-status-dot active-dot" title="Active Module"></span>`
          : `<span class="mod-badge-planned">Planned</span>`;

        btn.innerHTML = `
          <span class="mod-num">${mod.number}</span>
          <span class="mod-title">${mod.shortTitle}</span>
          ${badgeHTML}
        `;

        btn.addEventListener('click', () => {
          this.selectModule(mod.id);
        });

        navContainer.appendChild(btn);
      });
    }

    _initModules() {
      this.forwardDiffusion = new GAI.modules.ForwardDiffusionModule();
      this.forwardDiffusion.init();
      GAI.modules.registry.registerController('forward-diffusion', this.forwardDiffusion);

      if (GAI.modules.ReverseSamplersModule) {
        this.reverseSamplers = new GAI.modules.ReverseSamplersModule();
        this.reverseSamplers.init();
        REVERSE_MODULE_IDS.forEach((id) => {
          GAI.modules.registry.registerController(id, this.reverseSamplers);
        });
      }
    }

    syncNavHighlightOnly(moduleId) {
      this.activeModuleId = moduleId;
      this.lastImplementedModuleId = moduleId;
      const navTabs = document.querySelectorAll('.module-nav-tab');
      navTabs.forEach((tab) => {
        const isCurrent = tab.getAttribute('data-module-id') === moduleId;
        tab.classList.toggle('active', isCurrent);
        tab.setAttribute('aria-current', isCurrent ? 'page' : 'false');
      });
    }

    selectModule(moduleId) {
      const meta = GAI.modules.registry.getModuleMeta(moduleId);
      if (!meta) return;

      const navTabs = document.querySelectorAll('.module-nav-tab');
      navTabs.forEach((tab) => {
        const isCurrent = tab.getAttribute('data-module-id') === moduleId;
        tab.classList.toggle('active', isCurrent);
        tab.setAttribute('aria-current', isCurrent ? 'page' : 'false');
      });

      const forwardWorkspace = document.getElementById('workspace-forward-diffusion');
      const reverseWorkspace = document.getElementById('workspace-reverse-samplers');
      const plannedPreview = document.getElementById('workspace-planned-module');

      // Pause active animations on module switch
      if (this.forwardDiffusion) this.forwardDiffusion.pause();
      if (this.reverseSamplers) this.reverseSamplers.pause();

      if (moduleId === 'forward-diffusion') {
        this.activeModuleId = moduleId;
        this.lastImplementedModuleId = moduleId;
        forwardWorkspace.hidden = false;
        if (reverseWorkspace) reverseWorkspace.hidden = true;
        plannedPreview.hidden = true;
        if (this.forwardDiffusion && this.forwardDiffusion.scatterViz) {
          this.forwardDiffusion.scatterViz.resize();
          this.forwardDiffusion._updatePositionsAndRender();
        }
      } else if (REVERSE_MODULE_IDS.includes(moduleId)) {
        this.activeModuleId = moduleId;
        this.lastImplementedModuleId = moduleId;
        forwardWorkspace.hidden = true;
        if (reverseWorkspace) reverseWorkspace.hidden = false;
        plannedPreview.hidden = true;
        if (this.reverseSamplers) {
          this.reverseSamplers.setViewMode(moduleId, false);
        }
      } else {
        this.activeModuleId = moduleId;
        forwardWorkspace.hidden = true;
        if (reverseWorkspace) reverseWorkspace.hidden = true;
        plannedPreview.hidden = false;

        document.getElementById('planned-mod-number').textContent = `Module ${meta.number}`;
        document.getElementById('planned-mod-title').textContent = meta.title;
        document.getElementById('planned-mod-subtitle').textContent = meta.subtitle;

        const eqEl = document.getElementById('planned-mod-equation');
        GAI.viz.math.renderDynamicLatex(eqEl, meta.equationLatex, true);

        const descEl = document.getElementById('planned-mod-description');
        descEl.innerHTML = meta.description;
        GAI.viz.math.renderStaticMath(descEl);
      }
    }

    _bindGlobalControls() {
      const btnReturnForward = document.getElementById('btn-return-forward');
      if (btnReturnForward) {
        btnReturnForward.addEventListener('click', () => {
          this.selectModule(this.lastImplementedModuleId || 'forward-diffusion');
        });
      }

      const btnTheme = document.getElementById('btn-theme-toggle');
      if (btnTheme) {
        btnTheme.addEventListener('click', () => {
          this.toggleTheme();
        });
      }

      const btnPresent = document.getElementById('btn-presentation-mode');
      if (btnPresent) {
        btnPresent.addEventListener('click', () => {
          this.togglePresentationMode();
        });
      }

      document.addEventListener('fullscreenchange', () => {
        if (!document.fullscreenElement && this.presentationMode) {
          this._applyPresentationState(false);
        }
      });
    }

    toggleTheme() {
      this.theme = this.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', this.theme);
      const label = document.getElementById('theme-toggle-label');
      if (label) {
        label.textContent = this.theme === 'dark' ? 'Light Projector' : 'Dark Lab';
      }
      if (this.forwardDiffusion) {
        this.forwardDiffusion.setTheme(this.theme);
      }
      if (this.reverseSamplers) {
        this.reverseSamplers.setTheme(this.theme);
      }
    }

    togglePresentationMode() {
      const nextState = !this.presentationMode;
      this._applyPresentationState(nextState);

      if (nextState) {
        if (document.documentElement.requestFullscreen) {
          document.documentElement.requestFullscreen().catch(() => {});
        }
      } else {
        if (document.fullscreenElement && document.exitFullscreen) {
          document.exitFullscreen().catch(() => {});
        }
      }
    }

    _applyPresentationState(enabled) {
      this.presentationMode = enabled;
      document.body.classList.toggle('presentation-mode', enabled);
      const btnPresent = document.getElementById('btn-presentation-mode');
      const labelPresent = document.getElementById('presentation-mode-label');
      if (btnPresent) {
        btnPresent.classList.toggle('active', enabled);
        btnPresent.setAttribute('aria-pressed', String(enabled));
      }
      if (labelPresent) {
        labelPresent.textContent = enabled ? 'Exit Presentation' : 'Presentation Mode';
      }
      if (this.forwardDiffusion) {
        this.forwardDiffusion.setPresentationMode(enabled);
      }
      if (this.reverseSamplers) {
        this.reverseSamplers.setPresentationMode(enabled);
      }
    }

    _bindKeyboardShortcuts() {
      window.addEventListener('keydown', (e) => {
        if (
          document.activeElement &&
          (document.activeElement.tagName === 'INPUT' ||
            document.activeElement.tagName === 'TEXTAREA' ||
            document.activeElement.tagName === 'SELECT')
        ) {
          return;
        }

        const isForward = this.activeModuleId === 'forward-diffusion';
        const isReverse = REVERSE_MODULE_IDS.includes(this.activeModuleId);

        if (e.code === 'Space') {
          if (isForward) {
            e.preventDefault();
            this.forwardDiffusion.togglePlay();
          } else if (isReverse && this.reverseSamplers) {
            e.preventDefault();
            this.reverseSamplers.togglePlay();
          }
        } else if (e.key === 'r' || e.key === 'R') {
          if (isForward) {
            e.preventDefault();
            this.forwardDiffusion.reset();
          } else if (isReverse && this.reverseSamplers) {
            e.preventDefault();
            this.reverseSamplers.reset();
          }
        } else if (e.key === 'p' || e.key === 'P' || e.key === 'f' || e.key === 'F') {
          e.preventDefault();
          this.togglePresentationMode();
        } else if (e.key === 'ArrowRight') {
          if (isForward) {
            e.preventDefault();
            this.forwardDiffusion.pause();
            const step = e.shiftKey ? 0.05 : 0.01;
            this.forwardDiffusion.setTime(this.forwardDiffusion.state.t + step);
          } else if (isReverse && this.reverseSamplers) {
            e.preventDefault();
            this.reverseSamplers.pause();
            const stepCount = e.shiftKey ? 5 : 1;
            this.reverseSamplers.setStepIndex(
              this.reverseSamplers.state.currentStepIndex - stepCount
            );
          }
        } else if (e.key === 'ArrowLeft') {
          if (isForward) {
            e.preventDefault();
            this.forwardDiffusion.pause();
            const step = e.shiftKey ? 0.05 : 0.01;
            this.forwardDiffusion.setTime(this.forwardDiffusion.state.t - step);
          } else if (isReverse && this.reverseSamplers) {
            e.preventDefault();
            this.reverseSamplers.pause();
            const stepCount = e.shiftKey ? 5 : 1;
            this.reverseSamplers.setStepIndex(
              this.reverseSamplers.state.currentStepIndex + stepCount
            );
          }
        }
      });
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    const app = new PlaygroundApp();
    app.init();
    GAI.app = app;
  });
})(window);
