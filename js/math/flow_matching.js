/**
 * Generative AI Playground
 * Module: js/math/flow_matching.js
 *
 * Mathematical core for Module 06: Flow Matching.
 * Uses positive generation time tau in [0, 1], where:
 *   - tau = 0 represents the standard normal base distribution Z ~ N(0, I_2)
 *   - tau = 1 represents the target Gaussian mixture data distribution X ~ p_data
 *
 * Implements:
 *   1. Independent noise-data coupling pairs (Z^{(m)}, X^{(m)}) and linear conditional
 *      interpolation paths Y_tau = (1 - tau) Z + tau X with conditional velocity U = X - Z.
 *   2. Exact analytical Flow Matching marginal distribution:
 *        p_tau(y) = (1 / K) sum_{k=1}^K N(y; tau * mu_k, q_tau I_2),
 *        q_tau = (1 - tau)^2 + tau^2 * sigma_0^2
 *      and theoretical average coordinate variance:
 *        V_FM(tau) = (1 - tau)^2 + tau^2 * (sigma_0^2 + R^2 / 2).
 *   3. Exact closed-form marginal velocity field v_tau(y) = E[X - Z | Y_tau = y]:
 *        v_tau(y) = sum_{k=1}^K r_k(y, tau) * v_{tau, k}(y),
 *        v_{tau, k}(y) = mu_k + ((tau * sigma_0^2 - (1 - tau)) / q_tau) * (y - tau * mu_k)
 *      using log-sum-exp stabilized posterior responsibilities r_k(y, tau).
 *   4. Actual deterministic ODE generation dY_tau / d(tau) = v_tau(Y_tau) via
 *      Explicit Euler (1 VFE/step) and Heun RK2 (2 VFE/step) from Y_0 = Z ~ N(0, I_2).
 *   5. Exact single-Gaussian analytical ODE trajectory benchmark:
 *        Y_tau = tau * mu + sqrt((1 - tau)^2 + tau^2 * sigma^2) * z.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.math = GAI.math || {};

  // Preallocated scratch buffers for zero-allocation responsibility calculations
  const scratchLogResp = new Float64Array(16);
  const scratchResp = new Float64Array(16);

  /**
   * Clamp generation time tau to [0, 1].
   * @param {number} tau
   * @returns {number}
   */
  function clampTau(tau) {
    if (Number.isNaN(tau) || tau <= 0.0) return 0.0;
    if (tau >= 1.0) return 1.0;
    return tau;
  }

  /**
   * Compute the per-component isotropic variance q_tau of the Flow Matching marginal p_tau:
   *   q_tau = (1 - tau)^2 + tau^2 * sigma_0^2
   *
   * Note: Since sigma_0 > 0, q_tau is strictly positive for all tau in [0, 1]
   * (reaching its minimum sigma_0^2 / (1 + sigma_0^2) at tau = 1 / (1 + sigma_0^2)).
   *
   * @param {number} tau - Generation time in [0, 1]
   * @param {number} [sigma0=0.25] - Target component standard deviation
   * @returns {number}
   */
  function componentVarianceQ(tau, sigma0 = GAI.math.distributions.DEFAULT_COMPONENT_STD) {
    const tc = clampTau(tau);
    const oneMinusTau = 1.0 - tc;
    return oneMinusTau * oneMinusTau + tc * tc * (sigma0 * sigma0);
  }

  /**
   * Compute the exact analytical Flow Matching marginal mixture parameters at generation time tau:
   *   p_tau(y) = (1 / K) sum_{k=1}^K N(y; tau * mu_k, q_tau I_2)
   *
   * @param {Array<{index: number, x: number, y: number, angle: number}>} centers0
   * @param {number} sigma0
   * @param {number} tau - Generation time in [0, 1]
   * @returns {{
   *   tau: number,
   *   centersTau: Array<{index: number, x: number, y: number, angle: number}>,
   *   qTau: number,
   *   componentStdTau: number
   * }}
   */
  function getAnalyticalMarginalFM(centers0, sigma0, tau) {
    const tc = clampTau(tau);
    const qTau = componentVarianceQ(tc, sigma0);
    const stdTau = Math.sqrt(Math.max(1e-12, qTau));
    const centersTau = centers0.map((c) => ({
      index: c.index,
      x: tc * c.x,
      y: tc * c.y,
      angle: c.angle
    }));
    return {
      tau: tc,
      centersTau,
      qTau,
      componentStdTau: stdTau
    };
  }

  /**
   * Compute the theoretical average coordinate variance V_FM(tau) of the Flow Matching marginal:
   *   V_FM(tau) = (1 - tau)^2 + tau^2 * (sigma_0^2 + R^2 / 2)
   *
   * @param {number} tau - Generation time in [0, 1]
   * @param {number} [sigma0=0.25]
   * @param {number} [radius=2.4]
   * @returns {number}
   */
  function computeTheoreticalVarianceFM(
    tau,
    sigma0 = GAI.math.distributions.DEFAULT_COMPONENT_STD,
    radius = GAI.math.distributions.DEFAULT_RING_RADIUS
  ) {
    const tc = clampTau(tau);
    const oneMinusTau = 1.0 - tc;
    return oneMinusTau * oneMinusTau + tc * tc * (sigma0 * sigma0 + 0.5 * radius * radius);
  }

  /**
   * Exact analytical log-density log p_tau(y) of the Flow Matching marginal at generation time tau.
   *
   * @param {{x: number, y: number}} y
   * @param {number} tau - Generation time in [0, 1]
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @returns {number}
   */
  function exactMarginalLogDensityFM(y, tau, centers0, sigma0) {
    const tc = clampTau(tau);
    const qTau = Math.max(1e-12, componentVarianceQ(tc, sigma0));
    const K = centers0.length;
    let maxLogW = -Infinity;

    for (let k = 0; k < K; k++) {
      const dx = y.x - tc * centers0[k].x;
      const dy = y.y - tc * centers0[k].y;
      const lw = -0.5 * (dx * dx + dy * dy) / qTau;
      scratchLogResp[k] = lw;
      if (lw > maxLogW) maxLogW = lw;
    }

    let sumExp = 0.0;
    for (let k = 0; k < K; k++) {
      sumExp += Math.exp(scratchLogResp[k] - maxLogW);
    }

    const logNorm = -Math.log(K) - Math.log(2.0 * Math.PI * qTau);
    return logNorm + maxLogW + Math.log(sumExp);
  }

  /**
   * Draw an independent Monte Carlo sample of M points directly from the exact analytical
   * Flow Matching marginal p_tau(y) = (1/K) sum_{k=1}^K N(y; tau * mu_k, q_tau I_2).
   *
   * @param {object} config
   * @param {number} config.numParticles
   * @param {number} config.tau
   * @param {Array<{x: number, y: number}>} config.centers0
   * @param {number} [config.componentStd=0.25]
   * @param {number|string} [config.seed=888]
   * @returns {Float64Array}
   */
  function sampleAnalyticalMarginalFM(config) {
    const M = Math.max(1, Math.min(5000, Math.floor(config.numParticles || 1000)));
    const tc = clampTau(config.tau ?? 0.5);
    const centers0 =
      config.centers0 ||
      GAI.math.distributions.getMixtureCenters(
        8,
        GAI.math.distributions.DEFAULT_RING_RADIUS
      );
    const K = centers0.length;
    const sigma0 = config.componentStd ?? GAI.math.distributions.DEFAULT_COMPONENT_STD;
    const stdTau = Math.sqrt(Math.max(1e-12, componentVarianceQ(tc, sigma0)));
    const prng = GAI.math.createPRNG(config.seed ?? 888);

    const coords = new Float64Array(2 * M);
    for (let m = 0; m < M; m++) {
      const z = prng.nextGaussian2D();
      const k = prng.nextInt(K);
      coords[2 * m] = tc * centers0[k].x + stdTau * z.x;
      coords[2 * m + 1] = tc * centers0[k].y + stdTau * z.y;
    }
    return coords;
  }

  /**
   * Compute the stabilized posterior mixture responsibilities:
   *   r_k(y, tau) = P(C = k | Y_tau = y)
   *               = exp(-||y - tau * mu_k||^2 / (2 q_tau)) / sum_j exp(-||y - tau * mu_j||^2 / (2 q_tau))
   *
   * @param {{x: number, y: number}} y
   * @param {number} tau - Generation time in [0, 1]
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @returns {Array<number>} Array of length K summing to 1.0
   */
  function computePosteriorResponsibilities(y, tau, centers0, sigma0) {
    const tc = clampTau(tau);
    const qTau = Math.max(1e-12, componentVarianceQ(tc, sigma0));
    const invTwoQ = 0.5 / qTau;
    const K = centers0.length;
    let maxLogW = -Infinity;

    for (let k = 0; k < K; k++) {
      const dx = y.x - tc * centers0[k].x;
      const dy = y.y - tc * centers0[k].y;
      const lw = -(dx * dx + dy * dy) * invTwoQ;
      scratchLogResp[k] = lw;
      if (lw > maxLogW) maxLogW = lw;
    }

    let sumW = 0.0;
    const resp = new Array(K);
    for (let k = 0; k < K; k++) {
      const w = Math.exp(scratchLogResp[k] - maxLogW);
      resp[k] = w;
      sumW += w;
    }

    for (let k = 0; k < K; k++) {
      resp[k] /= sumW;
    }
    return resp;
  }

  /**
   * Evaluate the exact analytical Flow Matching marginal velocity field:
   *   v_tau(y) = E[X - Z | Y_tau = y] = sum_{k=1}^K r_k(y, tau) * v_{tau, k}(y)
   * where:
   *   v_{tau, k}(y) = mu_k + ((tau * sigma_0^2 - (1 - tau)) / q_tau) * (y - tau * mu_k)
   *   q_tau = (1 - tau)^2 + tau^2 * sigma_0^2.
   *
   * Properties:
   *   - Remains strictly smooth and well-defined across the entire interval tau in [0, 1].
   *   - For any centered symmetric mixture (sum_k mu_k = 0), v_0(y) = -y and v_1(y) = y.
   *
   * @param {{x: number, y: number}} y
   * @param {number} tau - Generation time in [0, 1]
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @returns {{x: number, y: number}}
   */
  function exactMarginalVelocityFM(y, tau, centers0, sigma0) {
    const tc = clampTau(tau);
    const oneMinusTau = 1.0 - tc;
    const s2 = sigma0 * sigma0;
    const qTau = Math.max(1e-12, oneMinusTau * oneMinusTau + tc * tc * s2);
    const invTwoQ = 0.5 / qTau;
    const coeff = (tc * s2 - oneMinusTau) / qTau;
    const K = centers0.length;

    let maxLogW = -Infinity;
    for (let k = 0; k < K; k++) {
      const dx = y.x - tc * centers0[k].x;
      const dy = y.y - tc * centers0[k].y;
      const lw = -(dx * dx + dy * dy) * invTwoQ;
      scratchLogResp[k] = lw;
      if (lw > maxLogW) maxLogW = lw;
    }

    let sumW = 0.0;
    let vx = 0.0;
    let vy = 0.0;
    for (let k = 0; k < K; k++) {
      const w = Math.exp(scratchLogResp[k] - maxLogW);
      scratchResp[k] = w;
      sumW += w;

      const mukX = centers0[k].x;
      const mukY = centers0[k].y;
      const vkX = mukX + coeff * (y.x - tc * mukX);
      const vkY = mukY + coeff * (y.y - tc * mukY);
      vx += w * vkX;
      vy += w * vkY;
    }

    return {
      x: vx / sumW,
      y: vy / sumW
    };
  }

  /**
   * Generate reproducible independent noise-data pairs (Z^{(m)}, X^{(m)}) for Conditional Flow Matching.
   *
   * IMPORTANT: To guarantee that the initial noise particles Z^{(m)} at tau = 0 match the
   * exact same initial Gaussian particles used by the ODE and reverse-diffusion samplers
   * for a given `initSeed`, Z^{(0..M-1)} are drawn first from `createPRNG(initSeed)`,
   * and the target data endpoints X^{(0..M-1)} ~ p_data are drawn independently from
   * `createPRNG(dataSeed)`.
   *
   * @param {object} config
   * @param {number} config.numParticles - M
   * @param {number} config.numComponents - K in {2, 4, 8}
   * @param {number|string} config.initSeed - PRNG seed for Z ~ N(0, I_2)
   * @param {number|string} [config.dataSeed=2026] - Independent PRNG seed for X ~ p_data
   * @param {number} [config.radius=2.4]
   * @param {number} [config.componentStd=0.25]
   * @param {Float64Array} [config.initialCoords] - Optional pre-generated Z coordinates
   */
  function generateConditionalPairs(config) {
    const M = Math.max(1, Math.min(5000, Math.floor(config.numParticles || 1000)));
    const K = config.numComponents || 8;
    const radius = config.radius ?? GAI.math.distributions.DEFAULT_RING_RADIUS;
    const sigma0 = config.componentStd ?? GAI.math.distributions.DEFAULT_COMPONENT_STD;
    const centers0 = GAI.math.distributions.getMixtureCenters(K, radius);

    // 1. Initial Gaussian noise Z^{(m)} ~ N(0, I_2)
    const zCoords =
      config.initialCoords && config.initialCoords.length === 2 * M
        ? new Float64Array(config.initialCoords)
        : GAI.math.samplers.generateInitialParticles({
            numParticles: M,
            initSeed: config.initSeed ?? 101,
            initMode: 'prior',
            centers0,
            componentStd: sigma0
          });

    // 2. Independently coupled data samples X^{(m)} ~ p_data
    const dataPrng = GAI.math.createPRNG(`fm-data-${config.dataSeed ?? 2026}-${config.initSeed ?? 101}`);
    const xCoords = new Float64Array(2 * M);
    const uCoords = new Float64Array(2 * M); // Conditional velocity U = X - Z

    for (let m = 0; m < M; m++) {
      const k = dataPrng.nextInt(K);
      const eps = dataPrng.nextGaussian2D();
      const xx = centers0[k].x + sigma0 * eps.x;
      const xy = centers0[k].y + sigma0 * eps.y;
      xCoords[2 * m] = xx;
      xCoords[2 * m + 1] = xy;
      uCoords[2 * m] = xx - zCoords[2 * m];
      uCoords[2 * m + 1] = xy - zCoords[2 * m + 1];
    }

    return {
      numParticles: M,
      numComponents: K,
      radius,
      componentStd: sigma0,
      centers0,
      zCoords,
      xCoords,
      uCoords
    };
  }

  /**
   * Evaluate the conditional linear interpolation ensemble Y_tau = (1 - tau) Z + tau X
   * onto a discrete N-step generation grid tau_i = i / N (i = 0, ..., N) so it can be
   * scrubbed or compared step-for-step in sync with the Marginal ODE.
   *
   * Note: In conformity with the unified trajectory frame structure used across the
   * comparison engine (where step index i = N corresponds to initial noise at tau = 0
   * and step index i = 0 corresponds to final generated data at tau = 1, i.e.
   * generationStepsCompleted = N - i, tau = (N - i) / N), we store both `framesByGenStep[g]`
   * (g = 0..N, tau_g = g / N) and `frames[i]` (i = N - g) for seamless dual-pane synchronization!
   *
   * @param {object} config
   */
  function buildConditionalInterpolationTrajectory(config) {
    const N = Math.max(1, Math.min(2000, Math.floor(config.numSteps || 200)));
    const pairs = generateConditionalPairs(config);
    const M = pairs.numParticles;
    const { zCoords, xCoords, uCoords, centers0, componentStd, radius } = pairs;
    const viewportLimit = config.viewportLimit ?? GAI.math.samplers.DEFAULT_VIEWPORT_LIMIT;

    const frames = new Array(N + 1);
    const stepTelemetry = new Array(N + 1);
    const h = 1.0 / N;

    for (let g = 0; g <= N; g++) {
      const tau = g / N;
      const oneMinusTau = 1.0 - tau;
      const i = N - g; // Unified index: i = N at tau = 0 (start), i = 0 at tau = 1 (end)

      const frame = new Float64Array(2 * M);
      for (let m = 0; m < M; m++) {
        frame[2 * m] = oneMinusTau * zCoords[2 * m] + tau * xCoords[2 * m];
        frame[2 * m + 1] = oneMinusTau * zCoords[2 * m + 1] + tau * xCoords[2 * m + 1];
      }
      frames[i] = frame;

      const empStats = GAI.math.distributions.computeEmpiricalStats(frame);
      const bounds = GAI.math.samplers.inspectCoordinateBounds(frame, viewportLimit);
      const theorVar = computeTheoreticalVarianceFM(tau, componentStd, radius);
      const qTau = componentVarianceQ(tau, componentStd);

      stepTelemetry[i] = {
        stepIndex: i,
        genStepIndex: g,
        reverseStepsCompleted: g,
        totalSteps: N,
        tau,
        t: 1.0 - tau,
        h,
        qTau,
        componentStdTau: Math.sqrt(qTau),
        alphaBar: qTau,
        signalCoeff: tau,
        noiseLevel: 1.0 - tau,
        injectedNoiseStd: 0.0,
        lastStepInjectedStd: 0.0,
        scoreEvalsPerStep: 0,
        cumulativeNfePerParticle: 0,
        totalNfePerParticle: 0,
        theoreticalVariance: theorVar,
        empiricalVariance: empStats.avgVar,
        outOfViewportCount: bounds.outOfViewportCount,
        nonFiniteCount: bounds.nonFiniteCount,
        maxAbsCoord: bounds.maxAbsCoord
      };
    }

    const finalDiagnostics = GAI.math.samplers.evaluateGenerationDiagnostics(
      frames[0],
      centers0,
      componentStd,
      radius,
      viewportLimit
    );

    return {
      samplerType: 'fm_conditional',
      isFlowMatching: true,
      numSteps: N,
      numParticles: M,
      numComponents: pairs.numComponents,
      scoreEvalsPerStep: 0,
      totalNfePerParticle: 0,
      initSeed: config.initSeed ?? 101,
      reverseSeed: config.reverseSeed ?? 2026,
      radius,
      componentStd,
      centers0,
      zCoords,
      xCoords,
      uCoords,
      frames,
      stepTelemetry,
      finalDiagnostics
    };
  }

  /**
   * Perform a single Explicit Euler step for the Flow Matching ODE:
   *   dY_tau / d(tau) = v_tau(Y_tau)
   *   Y_{g+1} = Y_g + h * v_{tau_g}(Y_g),   h = tau_{g+1} - tau_g > 0
   *
   * Uses 1 velocity function evaluation (VFE) per step.
   */
  function fmOdeEulerStep(yg, tauG, h, centers0, sigma0, customVelocityFn) {
    const vel =
      typeof customVelocityFn === 'function'
        ? customVelocityFn(yg, tauG, centers0, sigma0)
        : exactMarginalVelocityFM(yg, tauG, centers0, sigma0);
    return {
      yNext: {
        x: yg.x + h * vel.x,
        y: yg.y + h * vel.y
      },
      velocity: vel,
      nfe: 1,
      vfe: 1
    };
  }

  /**
   * Perform a single Heun RK2 (2nd-order predictor-corrector) step for the Flow Matching ODE:
   *   \widetilde{Y} = Y_g + h * v_{tau_g}(Y_g)
   *   Y_{g+1} = Y_g + (h / 2) * [v_{tau_g}(Y_g) + v_{tau_{g+1}}(\widetilde{Y})]
   *
   * Evaluates Stage 1 at (Y_g, tau_g) and Stage 2 at (\widetilde{Y}, tau_{g+1} = tau_g + h).
   * Uses 2 velocity function evaluations (VFE) per step.
   */
  function fmOdeHeunStep(yg, tauG, tauNext, h, centers0, sigma0, customVelocityFn) {
    const evalVel =
      typeof customVelocityFn === 'function' ? customVelocityFn : exactMarginalVelocityFM;
    const v1 = evalVel(yg, tauG, centers0, sigma0);
    const yTilde = {
      x: yg.x + h * v1.x,
      y: yg.y + h * v1.y
    };
    const v2 = evalVel(yTilde, tauNext, centers0, sigma0);
    const avgVx = 0.5 * (v1.x + v2.x);
    const avgVy = 0.5 * (v1.y + v2.y);

    return {
      yNext: {
        x: yg.x + h * avgVx,
        y: yg.y + h * avgVy
      },
      predictor: yTilde,
      velocity: { x: avgVx, y: avgVy },
      v1,
      v2,
      nfe: 2,
      vfe: 2
    };
  }

  /**
   * Simulate actual deterministic Flow Matching ODE generation:
   *   dY_tau / d(tau) = v_tau(Y_tau),   tau in [0, 1],   Y_0 = Z ~ N(0, I_2)
   *
   * Does NOT assign target mixture components, target endpoints X, or inject random noise.
   *
   * @param {object} config
   * @param {'fm_heun'|'fm_euler'|'ode_heun'|'ode_euler'} [config.samplerType='fm_heun']
   * @param {'fm_heun'|'fm_euler'|'ode_heun'|'ode_euler'} [config.solverType]
   * @param {number} [config.numSteps=200]
   * @param {number} [config.numParticles=1000]
   * @param {number} [config.numComponents=8]
   * @param {number|string} [config.initSeed=101]
   * @param {number} [config.radius=2.4]
   * @param {number} [config.componentStd=0.25]
   * @param {Array<{x: number, y: number}>} [config.customCenters0] - Optional custom centers (e.g. single Gaussian benchmark)
   * @param {Array<{x: number, y: number}>} [config.customCenters] - Alias for customCenters0
   * @param {Float64Array} [config.initialCoords]
   */
  function simulateFlowMatchingOdeTrajectory(config) {
    const rawSolver = config.samplerType || config.solverType || 'fm_heun';
    const samplerType =
      rawSolver === 'fm_euler' || rawSolver === 'ode_euler' ? 'fm_euler' : 'fm_heun';
    const customCentersArr = config.customCenters0 || config.customCenters || null;
    const N = Math.max(1, Math.min(2000, Math.floor(config.numSteps || 200)));
    const M = Math.max(1, Math.min(5000, Math.floor(config.numParticles || 1000)));
    const K = customCentersArr ? customCentersArr.length : config.numComponents || 8;
    const radius = config.radius ?? GAI.math.distributions.DEFAULT_RING_RADIUS;
    const sigma0 = config.componentStd ?? GAI.math.distributions.DEFAULT_COMPONENT_STD;
    const viewportLimit = config.viewportLimit ?? GAI.math.samplers.DEFAULT_VIEWPORT_LIMIT;

    const centers0 =
      customCentersArr || GAI.math.distributions.getMixtureCenters(K, radius);
    const h = 1.0 / N;
    const vfePerStep = samplerType === 'fm_heun' ? 2 : 1;
    const totalNfePerParticle = N * vfePerStep;

    const initialCoords =
      config.initialCoords && config.initialCoords.length === 2 * M
        ? new Float64Array(config.initialCoords)
        : GAI.math.samplers.generateInitialParticles({
            numParticles: M,
            initSeed: config.initSeed ?? 101,
            initMode: 'prior',
            centers0,
            componentStd: sigma0
          });

    // Store frames indexed by i = N - g (i = N is tau = 0, i = 0 is tau = 1)
    const frames = new Array(N + 1);
    frames[N] = new Float64Array(initialCoords);

    const stepTelemetry = new Array(N + 1);
    const initStats = GAI.math.distributions.computeEmpiricalStats(frames[N]);
    const initBounds = GAI.math.samplers.inspectCoordinateBounds(frames[N], viewportLimit);

    stepTelemetry[N] = {
      stepIndex: N,
      genStepIndex: 0,
      reverseStepsCompleted: 0,
      totalSteps: N,
      tau: 0.0,
      t: 1.0,
      h,
      qTau: 1.0,
      componentStdTau: 1.0,
      alphaBar: 1.0,
      signalCoeff: 0.0,
      noiseLevel: 1.0,
      injectedNoiseStd: 0.0,
      lastStepInjectedStd: 0.0,
      scoreEvalsPerStep: vfePerStep,
      cumulativeNfePerParticle: 0,
      totalNfePerParticle,
      theoreticalVariance: computeTheoreticalVarianceFM(0.0, sigma0, radius),
      empiricalVariance: initStats.avgVar,
      outOfViewportCount: initBounds.outOfViewportCount,
      nonFiniteCount: initBounds.nonFiniteCount,
      maxAbsCoord: initBounds.maxAbsCoord
    };

    const pt = { x: 0.0, y: 0.0 };
    for (let g = 0; g < N; g++) {
      const tauG = g / N;
      const tauNext = (g + 1) / N;
      const currIdx = N - g;
      const nextIdx = N - (g + 1);
      const currFrame = frames[currIdx];
      const nextFrame = new Float64Array(2 * M);

      for (let m = 0; m < M; m++) {
        pt.x = currFrame[2 * m];
        pt.y = currFrame[2 * m + 1];

        const res =
          samplerType === 'fm_euler'
            ? fmOdeEulerStep(pt, tauG, h, centers0, sigma0)
            : fmOdeHeunStep(pt, tauG, tauNext, h, centers0, sigma0);

        nextFrame[2 * m] = res.yNext.x;
        nextFrame[2 * m + 1] = res.yNext.y;
      }

      frames[nextIdx] = nextFrame;

      const empStats = GAI.math.distributions.computeEmpiricalStats(nextFrame);
      const bounds = GAI.math.samplers.inspectCoordinateBounds(nextFrame, viewportLimit);
      const qNext = componentVarianceQ(tauNext, sigma0);
      const completed = g + 1;

      stepTelemetry[nextIdx] = {
        stepIndex: nextIdx,
        genStepIndex: completed,
        reverseStepsCompleted: completed,
        totalSteps: N,
        tau: tauNext,
        t: 1.0 - tauNext,
        h,
        qTau: qNext,
        componentStdTau: Math.sqrt(qNext),
        alphaBar: qNext,
        signalCoeff: tauNext,
        noiseLevel: 1.0 - tauNext,
        injectedNoiseStd: 0.0,
        lastStepInjectedStd: 0.0,
        scoreEvalsPerStep: vfePerStep,
        cumulativeNfePerParticle: completed * vfePerStep,
        totalNfePerParticle,
        theoreticalVariance: computeTheoreticalVarianceFM(tauNext, sigma0, radius),
        empiricalVariance: empStats.avgVar,
        outOfViewportCount: bounds.outOfViewportCount,
        nonFiniteCount: bounds.nonFiniteCount,
        maxAbsCoord: bounds.maxAbsCoord
      };
    }

    const finalDiagnostics = GAI.math.samplers.evaluateGenerationDiagnostics(
      frames[0],
      centers0,
      sigma0,
      radius,
      viewportLimit
    );

    return {
      samplerType,
      isFlowMatching: true,
      numSteps: N,
      numParticles: M,
      numComponents: K,
      scoreEvalsPerStep: vfePerStep,
      totalNfePerParticle,
      initSeed: config.initSeed ?? 101,
      reverseSeed: config.reverseSeed ?? 2026,
      radius,
      componentStd: sigma0,
      centers0,
      frames,
      stepTelemetry,
      finalDiagnostics
    };
  }

  /**
   * Closed-form exact analytical Flow Matching ODE trajectory for a single-Gaussian
   * target distribution X ~ N(mu, sigma^2 I_2) starting at Y_0 = z:
   *   Y_tau = tau * mu + sqrt((1 - tau)^2 + tau^2 * sigma^2) * z
   *
   * Used in GAI.validation.runAll() as an independent analytical benchmark across tau in [0, 1].
   *
   * @param {{x: number, y: number}} z - Initial position at tau = 0
   * @param {number} tau - Generation time in [0, 1]
   * @param {{x: number, y: number}} mu - Target Gaussian mean
   * @param {number} sigma - Target Gaussian standard deviation
   * @returns {{x: number, y: number}}
   */
  function singleGaussianExactTrajectoryFM(z, tau, mu, sigma) {
    const tc = clampTau(tau);
    const scale = Math.sqrt((1.0 - tc) * (1.0 - tc) + tc * tc * (sigma * sigma));
    return {
      x: tc * mu.x + scale * z.x,
      y: tc * mu.y + scale * z.y
    };
  }

  GAI.math.flowMatching = {
    clampTau,
    componentVarianceQ,
    getAnalyticalMarginalFM,
    computeTheoreticalVarianceFM,
    exactMarginalLogDensityFM,
    sampleAnalyticalMarginalFM,
    computePosteriorResponsibilities,
    exactMarginalVelocityFM,
    generateConditionalPairs,
    buildConditionalInterpolationTrajectory,
    fmOdeEulerStep,
    fmOdeHeunStep,
    simulateFlowMatchingOdeTrajectory,
    singleGaussianExactTrajectoryFM
  };
})(window);
