/**
 * Generative AI Playground
 * Module: js/math/samplers.js
 *
 * Reusable reverse-time sampling and differential equation integration engine implementing:
 *   - Optimal MMSE noise prediction hat{epsilon}(x_t, t) = -sqrt(1 - alpha_bar(t)) * s_t(x_t)
 *   - Tweedie clean data estimation hat{x}_0(x_t, t)
 *   - Module 02: DDPM stochastic ancestral reverse sampler
 *   - Module 03: DDIM non-Markovian reverse sampler with adjustable eta in [0, 1]
 *   - Module 04: Reverse-Time VP-SDE via Euler-Maruyama (with full diffusion on final step)
 *   - Module 05: Probability Flow VP-ODE via Explicit Euler (1st-order) and Heun (RK2, 2nd-order)
 *   - Precomputed trajectory caching, time-evolving variance tracking, NFE accounting,
 *     out-of-viewport / numerical instability detection (no silent clipping), and target diagnostics.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.math = GAI.math || {};

  const DEFAULT_VIEWPORT_LIMIT = 4.25;

  /**
   * Evaluate the Stein score s_t(x) = grad_x log p_t(x), supporting an optional custom
   * score override for analytical unit-Gaussian / stationary benchmarks.
   *
   * @param {{x: number, y: number}} x
   * @param {number} t
   * @param {number} alphaBar
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {Function} [customScoreFn]
   * @returns {{x: number, y: number}}
   */
  function evaluateScoreAt(x, t, alphaBar, centers0, sigma0, customScoreFn) {
    if (typeof customScoreFn === 'function') {
      return customScoreFn(x, t, alphaBar);
    }
    return GAI.math.distributions.exactMarginalScore(x, centers0, sigma0, alphaBar);
  }

  /**
   * Compute the exact Stein score s_t(x), optimal noise predictor hat{epsilon}(x, t),
   * and Tweedie clean data estimate hat{x}_0(x, t) at state x and cumulative signal alphaBar:
   *
   *   s_t(x) = grad_x log p_t(x)
   *   hat{epsilon}(x, t) = -sqrt(1 - alpha_bar(t)) * s_t(x)
   *   hat{x}_0(x, t) = (x - sqrt(1 - alpha_bar(t)) * hat{epsilon}(x, t)) / sqrt(alpha_bar(t))
   *
   * @param {{x: number, y: number}} x
   * @param {number} alphaBar - alpha_bar(t) in (0, 1]
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {Function} [customScoreFn]
   * @param {number} [t=0]
   */
  function predictDenoisingState(x, alphaBar, centers0, sigma0, customScoreFn, t = 0) {
    const ab = Math.max(1e-12, Math.min(1.0, alphaBar));
    const sigCoeff = Math.sqrt(ab);
    const noiCoeff = Math.sqrt(Math.max(0.0, 1.0 - ab));

    const score = evaluateScoreAt(x, t, ab, centers0, sigma0, customScoreFn);
    const epsHat = {
      x: -noiCoeff * score.x,
      y: -noiCoeff * score.y
    };
    const x0Hat = {
      x: (x.x - noiCoeff * epsHat.x) / sigCoeff,
      y: (x.y - noiCoeff * epsHat.y) / sigCoeff
    };

    return { score, epsHat, x0Hat };
  }

  /**
   * Evaluate the positive generation-time (tau = 1 - t) drift field of the Reverse-Time VP-SDE:
   *   Forward SDE:  dX_t = -5 X_t dt + sqrt(10) dW_t
   *   Reverse SDE:  dX_t = [-5 X_t - 10 s_t(X_t)] dt + sqrt(10) d\bar{W}_t   (dt < 0)
   *   Positive generation-time drift (for h = t_i - t_{i-1} > 0):
   *     b_SDE(x, t) = 5 x + 10 s_t(x)
   *
   * @param {{x: number, y: number}} x
   * @param {number} t
   * @param {number} alphaBar
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {Function} [customScoreFn]
   * @returns {{drift: {x: number, y: number}, score: {x: number, y: number}}}
   */
  function evaluateReverseSdeDrift(x, t, alphaBar, centers0, sigma0, customScoreFn) {
    const score = evaluateScoreAt(x, t, alphaBar, centers0, sigma0, customScoreFn);
    return {
      drift: {
        x: 5.0 * x.x + 10.0 * score.x,
        y: 5.0 * x.y + 10.0 * score.y
      },
      score
    };
  }

  /**
   * Evaluate the positive generation-time (tau = 1 - t) velocity field of the Probability Flow VP-ODE:
   *   Forward ODE:  dX_t / dt = -5 X_t - 5 s_t(X_t)
   *   Positive generation-time velocity (for h = t_i - t_{i-1} > 0):
   *     v_ODE(x, t) = b(x, t) = 5 x + 5 s_t(x)
   *
   * @param {{x: number, y: number}} x
   * @param {number} t
   * @param {number} alphaBar
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {Function} [customScoreFn]
   * @returns {{velocity: {x: number, y: number}, score: {x: number, y: number}}}
   */
  function evaluatePfOdeVelocity(x, t, alphaBar, centers0, sigma0, customScoreFn) {
    const score = evaluateScoreAt(x, t, alphaBar, centers0, sigma0, customScoreFn);
    return {
      velocity: {
        x: 5.0 * x.x + 5.0 * score.x,
        y: 5.0 * x.y + 5.0 * score.y
      },
      score
    };
  }

  /**
   * Module 02: Perform a single DDPM reverse transition from step i to step i - 1:
   *   x_{i-1} = (1 / sqrt(alpha_i)) * (x_i - (beta_i / sqrt(1 - alpha_bar_i)) * hat{epsilon}(x_i, t_i))
   *             + sqrt(tilde{beta}_i) * z_i
   *
   * where tilde{beta}_i = beta_i * (1 - alpha_bar_{i-1}) / (1 - alpha_bar_i).
   * At the final step i = 1 -> 0, tilde{beta}_1 = 0 and no Gaussian noise is injected.
   */
  function ddpmReverseStep(xi, stepObj, centers0, sigma0, zi, customScoreFn) {
    const ab = stepObj.alphaBar;
    const alpha_i = stepObj.alpha;
    const beta_i = stepObj.beta;
    const invSqrtAlpha = 1.0 / Math.sqrt(Math.max(1e-15, alpha_i));
    const noiCoeff = Math.max(1e-12, stepObj.noiseCoeff);
    const epsFactor = beta_i / noiCoeff;

    const { score, epsHat, x0Hat } = predictDenoisingState(
      xi,
      ab,
      centers0,
      sigma0,
      customScoreFn,
      stepObj.t
    );

    const meanX = invSqrtAlpha * (xi.x - epsFactor * epsHat.x);
    const meanY = invSqrtAlpha * (xi.y - epsFactor * epsHat.y);

    // No noise added at final step i = 1
    const noiseStd = stepObj.i > 1 ? stepObj.ddpmNoiseStd : 0.0;
    const zx = noiseStd > 0 && zi ? zi.x : 0.0;
    const zy = noiseStd > 0 && zi ? zi.y : 0.0;

    return {
      xPrev: {
        x: meanX + noiseStd * zx,
        y: meanY + noiseStd * zy
      },
      mean: { x: meanX, y: meanY },
      epsHat,
      x0Hat,
      score,
      noiseStd,
      nfe: 1
    };
  }

  /**
   * Module 03: Perform a single DDIM reverse transition from step i to step i - 1:
   *   x_{i-1} = sqrt(alpha_bar_{i-1}) * hat{x}_0(x_i, t_i)
   *             + sqrt(max(0, 1 - alpha_bar_{i-1} - sigma_i^2)) * hat{epsilon}(x_i, t_i)
   *             + sigma_i * z_i
   *
   * where:
   *   sigma_i = eta * sqrt((1 - alpha_bar_{i-1}) / (1 - alpha_bar_i)) * sqrt(1 - alpha_bar_i / alpha_bar_{i-1}).
   * At the final step i = 1 -> 0, alpha_bar_0 = 1 so sigma_1 = 0 and no noise is injected.
   */
  function ddimReverseStep(xi, stepObj, eta, centers0, sigma0, zi, customScoreFn) {
    const ab = stepObj.alphaBar;
    const abPrev = stepObj.alphaBarPrev;
    const sqrtAbPrev = Math.sqrt(Math.max(0.0, abPrev));

    const { score, epsHat, x0Hat } = predictDenoisingState(
      xi,
      ab,
      centers0,
      sigma0,
      customScoreFn,
      stepObj.t
    );

    const sigma_i = stepObj.i > 1 ? GAI.math.schedules.computeDdimSigma(stepObj, eta) : 0.0;
    const dirRadicand = Math.max(0.0, 1.0 - abPrev - sigma_i * sigma_i);
    const dirCoeff = Math.sqrt(dirRadicand);

    const meanX = sqrtAbPrev * x0Hat.x + dirCoeff * epsHat.x;
    const meanY = sqrtAbPrev * x0Hat.y + dirCoeff * epsHat.y;

    const zx = sigma_i > 0 && zi ? zi.x : 0.0;
    const zy = sigma_i > 0 && zi ? zi.y : 0.0;

    return {
      xPrev: {
        x: meanX + sigma_i * zx,
        y: meanY + sigma_i * zy
      },
      mean: { x: meanX, y: meanY },
      epsHat,
      x0Hat,
      score,
      noiseStd: sigma_i,
      nfe: 1
    };
  }

  /**
   * Module 04: Perform a single Euler-Maruyama reverse-time step for the Reverse-Time VP-SDE:
   *   dX_t = [-5 X_t - 10 s_t(X_t)] dt + sqrt(10) d\bar{W}_t
   *
   * With positive step size h = t_i - t_{i-1} > 0:
   *   X_{i-1} = X_i + [5 X_i + 10 s_{t_i}(X_i)] * h + sqrt(10 * h) * Z_i,   Z_i ~ N(0, I_2)
   *
   * IMPORTANT: Unlike discrete DDPM/DDIM, the Reverse-Time SDE has constant diffusion
   * coefficient g(t) = sqrt(10) throughout [0, 1], including the final integration interval
   * [t_0, t_1] = [0, h]. The stochastic innovation sqrt(10 * h) * Z_1 is NOT suppressed
   * on the final step, nor replaced by a Tweedie denoiser.
   *
   * @param {{x: number, y: number}} xi
   * @param {object} stepObj - steps[i] from buildDiscreteSchedule(N)
   * @param {number} h - Positive time step h = t_i - t_{i-1} = 1 / N > 0
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {{x: number, y: number}} zi - Independent standard normal innovation ~ N(0, I_2)
   * @param {Function} [customScoreFn]
   */
  function reverseSdeEulerMaruyamaStep(xi, stepObj, h, centers0, sigma0, zi, customScoreFn) {
    const posH = Math.max(1e-12, h);
    const { drift, score } = evaluateReverseSdeDrift(
      xi,
      stepObj.t,
      stepObj.alphaBar,
      centers0,
      sigma0,
      customScoreFn
    );

    const meanX = xi.x + drift.x * posH;
    const meanY = xi.y + drift.y * posH;
    const noiseStd = Math.sqrt(10.0 * posH);
    const zx = zi ? zi.x : 0.0;
    const zy = zi ? zi.y : 0.0;

    return {
      xPrev: {
        x: meanX + noiseStd * zx,
        y: meanY + noiseStd * zy
      },
      mean: { x: meanX, y: meanY },
      drift,
      score,
      noiseStd,
      nfe: 1
    };
  }

  /**
   * Module 05 (Solver A): Explicit Euler backward-time step for the Probability Flow VP-ODE:
   *   dX_t / dt = -5 X_t - 5 s_t(X_t)
   *
   * With positive step size h = t_i - t_{i-1} > 0:
   *   X_{i-1} = X_i + h * [5 X_i + 5 s_{t_i}(X_i)]
   *
   * Uses 1 score function evaluation per step and injects zero random noise.
   *
   * @param {{x: number, y: number}} xi
   * @param {object} stepObj - steps[i] from buildDiscreteSchedule(N)
   * @param {number} h - Positive time step h = t_i - t_{i-1} > 0
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {Function} [customScoreFn]
   */
  function pfOdeEulerStep(xi, stepObj, h, centers0, sigma0, customScoreFn) {
    const posH = Math.max(1e-12, h);
    const { velocity, score } = evaluatePfOdeVelocity(
      xi,
      stepObj.t,
      stepObj.alphaBar,
      centers0,
      sigma0,
      customScoreFn
    );

    const xPrev = {
      x: xi.x + posH * velocity.x,
      y: xi.y + posH * velocity.y
    };

    return {
      xPrev,
      mean: xPrev,
      velocity,
      score,
      noiseStd: 0.0,
      nfe: 1
    };
  }

  /**
   * Module 05 (Solver B): Heun's method (2nd-order Runge-Kutta / predictor-corrector)
   * backward-time step for the Probability Flow VP-ODE:
   *   b(x, t) = 5 x + 5 s_t(x)
   *   Stage 1 (predictor at t_i):
   *     \widetilde{X} = X_i + h * b(X_i, t_i)
   *   Stage 2 (corrector using t_{i-1} = t_i - h):
   *     X_{i-1} = X_i + (h / 2) * [b(X_i, t_i) + b(\widetilde{X}, t_{i-1})]
   *
   * Evaluates s_{t_i}(X_i) at alpha_bar(t_i) in Stage 1 and s_{t_{i-1}}(\widetilde{X})
   * at alpha_bar(t_{i-1}) in Stage 2. Uses 2 score evaluations per step and zero noise.
   *
   * @param {{x: number, y: number}} xi
   * @param {object} stepObj - steps[i] from buildDiscreteSchedule(N)
   * @param {object} prevStepObj - steps[i - 1] from buildDiscreteSchedule(N)
   * @param {number} h - Positive time step h = t_i - t_{i-1} > 0
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {Function} [customScoreFn]
   */
  function pfOdeHeunStep(xi, stepObj, prevStepObj, h, centers0, sigma0, customScoreFn) {
    const posH = Math.max(1e-12, h);

    // Stage 1 at (X_i, t_i)
    const stage1 = evaluatePfOdeVelocity(
      xi,
      stepObj.t,
      stepObj.alphaBar,
      centers0,
      sigma0,
      customScoreFn
    );
    const b1 = stage1.velocity;

    const xTilde = {
      x: xi.x + posH * b1.x,
      y: xi.y + posH * b1.y
    };

    // Stage 2 at (\widetilde{X}, t_{i-1})
    const tPrev = prevStepObj ? prevStepObj.t : Math.max(0.0, stepObj.t - posH);
    const abPrev = prevStepObj ? prevStepObj.alphaBar : GAI.math.schedules.alphaBar(tPrev);
    const stage2 = evaluatePfOdeVelocity(
      xTilde,
      tPrev,
      abPrev,
      centers0,
      sigma0,
      customScoreFn
    );
    const b2 = stage2.velocity;

    const avgVelX = 0.5 * (b1.x + b2.x);
    const avgVelY = 0.5 * (b1.y + b2.y);

    const xPrev = {
      x: xi.x + posH * avgVelX,
      y: xi.y + posH * avgVelY
    };

    return {
      xPrev,
      mean: xPrev,
      predictor: xTilde,
      velocity: { x: avgVelX, y: avgVelY },
      b1,
      b2,
      score: stage1.score,
      scoreNext: stage2.score,
      noiseStd: 0.0,
      nfe: 2
    };
  }

  /**
   * Generate initial particles x_N^{(0..M-1)} at t = 1 using the dedicated initial-noise seed.
   * Supports two initialization modes:
   *   - 'prior' (default): Standard normal prior N(0, I_2)
   *   - 'exact_p1': Exact analytical terminal marginal p_1(x_1) at t = 1
   */
  function generateInitialParticles(config) {
    const M = Math.max(1, Math.min(5000, Math.floor(config.numParticles || 1000)));
    const prng = GAI.math.createPRNG(config.initSeed ?? 101);
    const initMode = config.initMode === 'exact_p1' ? 'exact_p1' : 'prior';
    const coords = new Float64Array(2 * M);

    if (initMode === 'exact_p1' && config.centers0 && config.centers0.length > 0) {
      const centers0 = config.centers0;
      const K = centers0.length;
      const sigma0 = config.componentStd ?? GAI.math.distributions.DEFAULT_COMPONENT_STD;
      const ab1 = GAI.math.schedules.alphaBar(1.0);
      const sig1 = Math.sqrt(ab1);
      const std1 = Math.sqrt(ab1 * sigma0 * sigma0 + (1.0 - ab1));

      for (let m = 0; m < M; m++) {
        const z = prng.nextGaussian2D();
        const k = prng.nextInt(K);
        coords[2 * m] = sig1 * centers0[k].x + std1 * z.x;
        coords[2 * m + 1] = sig1 * centers0[k].y + std1 * z.y;
      }
    } else {
      for (let m = 0; m < M; m++) {
        const z = prng.nextGaussian2D();
        coords[2 * m] = z.x;
        coords[2 * m + 1] = z.y;
      }
    }

    return coords;
  }

  /**
   * Inspect a flat Float64Array(2 * M) coordinate buffer for non-finite values
   * or particles outside the visible plotting region [-viewportLimit, viewportLimit]^2.
   * Never clips or modifies any coordinate.
   *
   * @param {Float64Array} coords
   * @param {number} [viewportLimit=4.25]
   * @returns {{nonFiniteCount: number, outOfViewportCount: number, maxAbsCoord: number}}
   */
  function inspectCoordinateBounds(coords, viewportLimit = DEFAULT_VIEWPORT_LIMIT) {
    const M = coords.length >> 1;
    let nonFiniteCount = 0;
    let outOfViewportCount = 0;
    let maxAbsCoord = 0.0;

    for (let m = 0; m < M; m++) {
      const x = coords[2 * m];
      const y = coords[2 * m + 1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        nonFiniteCount++;
      } else {
        const ax = Math.abs(x);
        const ay = Math.abs(y);
        if (ax > maxAbsCoord) maxAbsCoord = ax;
        if (ay > maxAbsCoord) maxAbsCoord = ay;
        if (ax > viewportLimit || ay > viewportLimit) {
          outOfViewportCount++;
        }
      }
    }

    return { nonFiniteCount, outOfViewportCount, maxAbsCoord };
  }

  /**
   * Simulate and precompute a complete N-step reverse sampling trajectory from i = N (t = 1)
   * down to i = 0 (t = 0) for M particles.
   *
   * Supported samplerType values:
   *   - 'ddpm'        : Module 02 DDPM ancestral sampler (1 NFE/step)
   *   - 'ddim'        : Module 03 DDIM non-Markovian sampler with eta in [0, 1] (1 NFE/step)
   *   - 'reverse_sde' : Module 04 Reverse-Time VP-SDE via Euler-Maruyama (1 NFE/step)
   *   - 'ode_euler'   : Module 05 Probability Flow VP-ODE via Explicit Euler (1 NFE/step)
   *   - 'ode_heun'    : Module 05 Probability Flow VP-ODE via Heun RK2 (2 NFE/step)
   *
   * @param {object} config
   */
  function simulateReverseTrajectory(config) {
    const validTypes = ['ddpm', 'ddim', 'reverse_sde', 'ode_euler', 'ode_heun'];
    const samplerType = validTypes.includes(config.samplerType) ? config.samplerType : 'ddpm';
    const N = Math.max(1, Math.min(2000, Math.floor(config.numSteps || 100)));
    const M = Math.max(1, Math.min(5000, Math.floor(config.numParticles || 1000)));
    const K = config.numComponents || 8;

    // Robust default eta = 0.0 handling undefined or NaN values
    const parsedEta = Number(config.eta);
    const eta =
      samplerType === 'ddpm'
        ? 1.0
        : Number.isFinite(parsedEta)
        ? Math.max(0.0, Math.min(1.0, parsedEta))
        : 0.0;

    const radius = config.radius ?? GAI.math.distributions.DEFAULT_RING_RADIUS;
    const sigma0 = config.componentStd ?? GAI.math.distributions.DEFAULT_COMPONENT_STD;
    const initMode = config.initMode === 'exact_p1' ? 'exact_p1' : 'prior';
    const viewportLimit = config.viewportLimit ?? DEFAULT_VIEWPORT_LIMIT;
    const customScoreFn =
      typeof config.customScoreFn === 'function' ? config.customScoreFn : undefined;

    const centers0 = GAI.math.distributions.getMixtureCenters(K, radius);
    const discreteSchedule = GAI.math.schedules.buildDiscreteSchedule(N);
    const h = 1.0 / N;
    const sdeStepNoiseStd = Math.sqrt(10.0 * h);
    const scoreEvalsPerStep = samplerType === 'ode_heun' ? 2 : 1;
    const totalNfePerParticle = N * scoreEvalsPerStep;

    // 1. Initialize X_N at i = N (t = 1)
    const initialCoords =
      config.initialCoords && config.initialCoords.length === 2 * M
        ? config.initialCoords
        : generateInitialParticles({
            numParticles: M,
            initSeed: config.initSeed ?? 101,
            initMode,
            centers0,
            componentStd: sigma0
          });

    const frames = new Array(N + 1);
    frames[N] = new Float64Array(initialCoords);

    const stepTelemetry = new Array(N + 1);
    const initStats = GAI.math.distributions.computeEmpiricalStats(frames[N]);
    const initBounds = inspectCoordinateBounds(frames[N], viewportLimit);
    const initTheorVar = GAI.math.distributions.computeTheoreticalMarginalVariance(
      discreteSchedule[N].alphaBar,
      sigma0,
      radius
    );

    const computeTransitionNoiseStd = (stepIdx) => {
      if (stepIdx <= 0) {
        // No subsequent reverse transition occurs at step i = 0 (t = 0);
        // the final interval's injected innovation is recorded in lastStepInjectedStd.
        return 0.0;
      }
      if (samplerType === 'reverse_sde') {
        // Nonzero constant Euler-Maruyama step diffusion sqrt(10*h) on all intervals i = N..1
        return sdeStepNoiseStd;
      }
      if (samplerType === 'ddpm') {
        return stepIdx > 1 ? discreteSchedule[stepIdx].ddpmNoiseStd : 0.0;
      }
      if (samplerType === 'ddim') {
        return stepIdx > 1 ? GAI.math.schedules.computeDdimSigma(discreteSchedule[stepIdx], eta) : 0.0;
      }
      return 0.0; // ode_euler and ode_heun are purely deterministic
    };

    stepTelemetry[N] = {
      stepIndex: N,
      reverseStepsCompleted: 0,
      totalSteps: N,
      t: 1.0,
      h,
      alphaBar: discreteSchedule[N].alphaBar,
      signalCoeff: discreteSchedule[N].signalCoeff,
      noiseLevel: discreteSchedule[N].noiseCoeff,
      alpha: discreteSchedule[N].alpha,
      beta: discreteSchedule[N].beta,
      injectedNoiseStd: computeTransitionNoiseStd(N),
      lastStepInjectedStd: 0.0,
      scoreEvalsPerStep,
      cumulativeNfePerParticle: 0,
      totalNfePerParticle,
      theoreticalVariance: initTheorVar,
      empiricalVariance: initStats.avgVar,
      outOfViewportCount: initBounds.outOfViewportCount,
      nonFiniteCount: initBounds.nonFiniteCount,
      maxAbsCoord: initBounds.maxAbsCoord
    };

    // 2. Dedicated reverse-process PRNG for step innovations Z_i ~ N(0, I_2)
    const revPrng = GAI.math.createPRNG(config.reverseSeed ?? 2026);
    const zeroVec = { x: 0.0, y: 0.0 };
    const pt = { x: 0.0, y: 0.0 };

    // 3. Step backwards from i = N down to i = 1
    for (let i = N; i >= 1; i--) {
      const stepObj = discreteSchedule[i];
      const prevStepObj = discreteSchedule[i - 1];
      const currFrame = frames[i];
      const nextFrame = new Float64Array(2 * M);
      const stepH = stepObj.t - prevStepObj.t;
      const transitionStd = computeTransitionNoiseStd(i);

      for (let m = 0; m < M; m++) {
        pt.x = currFrame[2 * m];
        pt.y = currFrame[2 * m + 1];

        let res;
        if (samplerType === 'ddpm') {
          const zi = i > 1 ? revPrng.nextGaussian2D() : zeroVec;
          res = ddpmReverseStep(pt, stepObj, centers0, sigma0, zi, customScoreFn);
        } else if (samplerType === 'ddim') {
          // Consume PRNG in identical order as DDPM for i > 1 so eta = 1 matches DDPM
          const zi = i > 1 ? revPrng.nextGaussian2D() : zeroVec;
          res = ddimReverseStep(pt, stepObj, eta, centers0, sigma0, zi, customScoreFn);
        } else if (samplerType === 'reverse_sde') {
          // Reverse-Time SDE injects fresh Gaussian innovations on ALL steps i = N..1
          const zi = revPrng.nextGaussian2D();
          res = reverseSdeEulerMaruyamaStep(
            pt,
            stepObj,
            stepH,
            centers0,
            sigma0,
            zi,
            customScoreFn
          );
        } else if (samplerType === 'ode_euler') {
          res = pfOdeEulerStep(pt, stepObj, stepH, centers0, sigma0, customScoreFn);
        } else {
          res = pfOdeHeunStep(
            pt,
            stepObj,
            prevStepObj,
            stepH,
            centers0,
            sigma0,
            customScoreFn
          );
        }

        // Store raw numerical output directly without silent clipping or repair
        nextFrame[2 * m] = res.xPrev.x;
        nextFrame[2 * m + 1] = res.xPrev.y;
      }

      frames[i - 1] = nextFrame;

      const empStats = GAI.math.distributions.computeEmpiricalStats(nextFrame);
      const bounds = inspectCoordinateBounds(nextFrame, viewportLimit);
      const theorVar = GAI.math.distributions.computeTheoreticalMarginalVariance(
        prevStepObj.alphaBar,
        sigma0,
        radius
      );
      const completedSteps = N - (i - 1);

      stepTelemetry[i - 1] = {
        stepIndex: i - 1,
        reverseStepsCompleted: completedSteps,
        totalSteps: N,
        t: prevStepObj.t,
        h: stepH,
        alphaBar: prevStepObj.alphaBar,
        signalCoeff: prevStepObj.signalCoeff,
        noiseLevel: prevStepObj.noiseCoeff,
        alpha: prevStepObj.alpha,
        beta: prevStepObj.beta,
        injectedNoiseStd: computeTransitionNoiseStd(i - 1),
        lastStepInjectedStd: transitionStd,
        scoreEvalsPerStep,
        cumulativeNfePerParticle: completedSteps * scoreEvalsPerStep,
        totalNfePerParticle,
        theoreticalVariance: theorVar,
        empiricalVariance: empStats.avgVar,
        outOfViewportCount: bounds.outOfViewportCount,
        nonFiniteCount: bounds.nonFiniteCount,
        maxAbsCoord: bounds.maxAbsCoord
      };
    }

    const finalDiagnostics = evaluateGenerationDiagnostics(
      frames[0],
      centers0,
      sigma0,
      radius,
      viewportLimit
    );

    return {
      samplerType,
      numSteps: N,
      numParticles: M,
      numComponents: K,
      eta,
      scoreEvalsPerStep,
      totalNfePerParticle,
      initSeed: config.initSeed ?? 101,
      reverseSeed: config.reverseSeed ?? 2026,
      initMode,
      radius,
      componentStd: sigma0,
      centers0,
      discreteSchedule,
      frames,
      stepTelemetry,
      finalDiagnostics
    };
  }

  /**
   * Quantitatively compare a particle cloud against the target K-component isotropic
   * Gaussian mixture p_0(x_0) = (1/K) sum_{k=1}^K N(x_0; mu_k, sigma_0^2 I_2).
   *
   * Note: Nearest-mode assignments are geometric Voronoi proxies (arg min_k ||x - mu_k||_2)
   * rather than true latent component assignments, and are labeled as such in the UI.
   */
  function evaluateGenerationDiagnostics(
    coords,
    centers0,
    sigma0,
    radius,
    viewportLimit = DEFAULT_VIEWPORT_LIMIT
  ) {
    const M = coords.length >> 1;
    const K = centers0.length;
    const globalStats = GAI.math.distributions.computeEmpiricalStats(coords);
    const bounds = inspectCoordinateBounds(coords, viewportLimit);
    const theoreticalTargetVar = sigma0 * sigma0 + 0.5 * radius * radius;

    const counts = new Array(K).fill(0);
    const sumSqFromTrueCenter = new Array(K).fill(0.0);
    const clusterSumX = new Array(K).fill(0.0);
    const clusterSumY = new Array(K).fill(0.0);
    const assignments = new Int32Array(M);

    let totalSqFromTrueCenter = 0.0;
    let finiteParticles = 0;

    for (let m = 0; m < M; m++) {
      const px = coords[2 * m];
      const py = coords[2 * m + 1];
      if (!Number.isFinite(px) || !Number.isFinite(py)) {
        assignments[m] = -1;
        continue;
      }
      finiteParticles++;

      let bestK = 0;
      let bestDistSq = Infinity;
      for (let k = 0; k < K; k++) {
        const dx = px - centers0[k].x;
        const dy = py - centers0[k].y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestK = k;
        }
      }

      assignments[m] = bestK;
      counts[bestK] += 1;
      sumSqFromTrueCenter[bestK] += bestDistSq;
      totalSqFromTrueCenter += bestDistSq;
      clusterSumX[bestK] += px;
      clusterSumY[bestK] += py;
    }

    const withinStdAroundTrueCenters =
      finiteParticles > 0 ? Math.sqrt(totalSqFromTrueCenter / (2.0 * finiteParticles)) : NaN;

    let totalSqFromClusterMean = 0.0;
    for (let m = 0; m < M; m++) {
      const k = assignments[m];
      if (k < 0) continue;
      const cCount = Math.max(1, counts[k]);
      const cx = clusterSumX[k] / cCount;
      const cy = clusterSumY[k] / cCount;
      const dx = coords[2 * m] - cx;
      const dy = coords[2 * m + 1] - cy;
      totalSqFromClusterMean += dx * dx + dy * dy;
    }
    const withinStdAroundEmpiricalMeans =
      finiteParticles > K ? Math.sqrt(totalSqFromClusterMean / (2.0 * (finiteParticles - K))) : NaN;

    const idealFraction = 1.0 / K;
    const occupancyFractions = counts.map((c) => (finiteParticles > 0 ? c / finiteParticles : 0));
    let maxOccupancyDeviation = 0.0;
    let sumSqOccupancyErr = 0.0;
    for (let k = 0; k < K; k++) {
      const diff = Math.abs(occupancyFractions[k] - idealFraction);
      if (diff > maxOccupancyDeviation) maxOccupancyDeviation = diff;
      sumSqOccupancyErr += diff * diff;
    }
    const rmsOccupancyError = Math.sqrt(sumSqOccupancyErr / K);

    return {
      meanX: globalStats.meanX,
      meanY: globalStats.meanY,
      meanNorm: Math.hypot(globalStats.meanX, globalStats.meanY),
      avgCoordVar: globalStats.avgVar,
      theoreticalTargetVar,
      withinStdTrue: withinStdAroundTrueCenters,
      withinStdEmpirical: withinStdAroundEmpiricalMeans,
      theoreticalComponentStd: sigma0,
      counts,
      occupancyFractions,
      maxOccupancyDeviation,
      rmsOccupancyError,
      outOfViewportCount: bounds.outOfViewportCount,
      nonFiniteCount: bounds.nonFiniteCount,
      maxAbsCoord: bounds.maxAbsCoord
    };
  }

  GAI.math.samplers = {
    DEFAULT_VIEWPORT_LIMIT,
    evaluateScoreAt,
    predictDenoisingState,
    evaluateReverseSdeDrift,
    evaluatePfOdeVelocity,
    ddpmReverseStep,
    ddimReverseStep,
    reverseSdeEulerMaruyamaStep,
    pfOdeEulerStep,
    pfOdeHeunStep,
    generateInitialParticles,
    inspectCoordinateBounds,
    simulateReverseTrajectory,
    evaluateGenerationDiagnostics
  };
})(window);
