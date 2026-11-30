/**
 * Generative AI Playground
 * Module: js/modules/registry.js
 *
 * Central module registry defining the 6-module curriculum roadmap.
 * All 6 modules — 01 (Forward Diffusion), 02 (DDPM), 03 (DDIM),
 * 04 (Reverse-Time SDE), 05 (Probability Flow ODE), and 06 (Flow Matching) —
 * are fully implemented and active.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.modules = GAI.modules || {};

  const CURRICULUM_MODULES = [
    {
      id: 'forward-diffusion',
      number: '01',
      title: 'Forward Diffusion',
      shortTitle: 'Forward Diffusion',
      status: 'active',
      implemented: true,
      subtitle: 'Variance-Preserving Gaussian Marginal Corruption',
      equationLatex:
        'x_t = \\sqrt{\\bar{\\alpha}(t)}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}(t)}\\,\\varepsilon, \\qquad \\bar{\\alpha}(t) = \\exp(-10t)',
      description:
        'Maps a structured 2D Gaussian mixture data distribution \\(p_0(x_0)\\) continuously toward a terminal marginal \\(p_1(x_1) \\approx \\mathcal{N}(0, I_2)\\) via closed-form Gaussian transition kernels \\(q(x_t \\mid x_0)\\).'
    },
    {
      id: 'ddpm',
      number: '02',
      title: 'DDPM',
      shortTitle: 'DDPM',
      status: 'active',
      implemented: true,
      subtitle: 'Denoising Diffusion Probabilistic Models (Ho et al., 2020)',
      equationLatex:
        'x_{i-1} = \\frac{1}{\\sqrt{\\alpha_i}}\\left(x_i - \\frac{\\beta_i}{\\sqrt{1-\\bar{\\alpha}_i}}\\,\\hat{\\varepsilon}(x_i, t_i)\\right) + \\sqrt{\\tilde{\\beta}_i}\\,z_i, \\qquad z_i \\sim \\mathcal{N}(0, I_2)',
      description:
        'Discretized reverse-time ancestral Markov chain sampler that combines the predicted posterior mean with fresh Gaussian innovations \\(z_i \\sim \\mathcal{N}(0, I_2)\\) at each reverse step.'
    },
    {
      id: 'ddim',
      number: '03',
      title: 'DDIM',
      shortTitle: 'DDIM',
      status: 'active',
      implemented: true,
      subtitle: 'Denoising Diffusion Implicit Models (Song et al., 2021)',
      equationLatex:
        'x_{i-1} = \\sqrt{\\bar{\\alpha}_{i-1}}\\,\\hat{x}_0(x_i, t_i) + \\sqrt{1 - \\bar{\\alpha}_{i-1} - \\sigma_i^2}\\,\\hat{\\varepsilon}(x_i, t_i) + \\sigma_i z_i',
      description:
        'Reverse sampling family parameterized by \\(\\eta \\in [0, 1]\\), interpolating between a deterministic update (\\(\\eta = 0\\)) and the DDPM posterior-variance update (\\(\\eta = 1\\)).'
    },
    {
      id: 'reverse-sde',
      number: '04',
      title: 'Reverse-Time SDE',
      shortTitle: 'Reverse-Time SDE',
      status: 'active',
      implemented: true,
      subtitle: 'Continuous-Time Anderson Reverse Diffusion (Song et al., 2021)',
      equationLatex:
        '\\mathrm{d}X_t = \\left[-5X_t - 10 s_t(X_t)\\right]\\mathrm{d}t + \\sqrt{10}\\,\\mathrm{d}\\bar{W}_t',
      description:
        'Continuous-time stochastic generative process integrated from \\(t=1\\) to \\(t=0\\) via Euler-Maruyama with positive time step \\(h = t_i - t_{i-1} > 0\\) and reverse-time Brownian increments of covariance \\(h I_2\\).'
    },
    {
      id: 'pf-ode',
      number: '05',
      title: 'Probability Flow ODE',
      shortTitle: 'Probability Flow ODE',
      status: 'active',
      implemented: true,
      subtitle: 'Deterministic Score-Based Continuous Normalizing Flow',
      equationLatex:
        '\\frac{\\mathrm{d}X_t}{\\mathrm{d}t} = -5X_t - 5 s_t(X_t)',
      description:
        'Deterministic ordinary differential equation sharing the exact same theoretical time-marginal distributions \\(p_t\\) as the forward and reverse-time VP-SDEs when initialized from \\(p_1\\), integrated via Explicit Euler or Heun (RK2).'
    },
    {
      id: 'flow-matching',
      number: '06',
      title: 'Flow Matching',
      shortTitle: 'Flow Matching',
      status: 'active',
      implemented: true,
      subtitle: 'Simulation-Free Continuous Normalizing Flows & Linear Conditional Paths (Lipman et al., 2023)',
      equationLatex:
        '\\frac{\\mathrm{d}Y_\\tau}{\\mathrm{d}\\tau} = v_\\tau(Y_\\tau) = \\mathbb{E}[X - Z \\mid Y_\\tau], \\qquad Y_\\tau = (1 - \\tau)Z + \\tau X',
      description:
        'Constructs linear conditional interpolation paths under independent coupling \\((Z, X) \\sim \\mathcal{N}(0, I_2) \\times p_{\\mathrm{data}}\\) over positive generation time \\(\\tau \\in [0, 1]\\) and integrates the resulting posterior-averaged marginal velocity field \\(v_\\tau(y)\\) via Explicit Euler or Heun (RK2).'
    }
  ];

  const controllers = {};

  function registerController(moduleId, controller) {
    controllers[moduleId] = controller;
  }

  function getController(moduleId) {
    return controllers[moduleId] || null;
  }

  function getModuleMeta(moduleId) {
    return CURRICULUM_MODULES.find((m) => m.id === moduleId) || null;
  }

  GAI.modules.registry = {
    CURRICULUM_MODULES,
    registerController,
    getController,
    getModuleMeta
  };
})(window);
