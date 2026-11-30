/**
 * Generative AI Playground
 * Module: js/math/schedules.js
 *
 * Continuous-time variance-preserving (VP) diffusion noise schedules,
 * forward marginal reparameterization functions, and discrete N-step schedule
 * discretization for DDPM, DDIM, Reverse-Time SDE, and Probability Flow ODE modules.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.math = GAI.math || {};

  /**
   * Default rate constant beta_0 = 10 for the continuous schedule:
   *   alpha_bar(t) = exp(-10 * t),  t in [0, 1].
   */
  const DEFAULT_BETA_RATE = 10.0;

  /**
   * Clamp time t to the interval [0, 1].
   * @param {number} t
   * @returns {number}
   */
  function clampTime(t) {
    if (Number.isNaN(t) || t <= 0) return 0;
    if (t >= 1) return 1;
    return t;
  }

  /**
   * Compute cumulative signal retention factor:
   *   alpha_bar(t) = exp(-10 * t)
   *
   * @param {number} t - Continuous time in [0, 1]
   * @param {number} [rate=10] - Exponential decay rate
   * @returns {number}
   */
  function alphaBar(t, rate = DEFAULT_BETA_RATE) {
    const tc = clampTime(t);
    if (tc === 0) return 1.0;
    return Math.exp(-rate * tc);
  }

  /**
   * Compute signal coefficient (mean scaling factor):
   *   s(t) = sqrt(alpha_bar(t)) = exp(-5 * t)
   *
   * @param {number} t - Continuous time in [0, 1]
   * @param {number} [rate=10]
   * @returns {number}
   */
  function signalCoeff(t, rate = DEFAULT_BETA_RATE) {
    const ab = alphaBar(t, rate);
    return Math.sqrt(ab);
  }

  /**
   * Compute noise coefficient (standard deviation of transition kernel):
   *   sigma(t) = sqrt(1 - alpha_bar(t))
   *
   * @param {number} t - Continuous time in [0, 1]
   * @param {number} [rate=10]
   * @returns {number}
   */
  function noiseCoeff(t, rate = DEFAULT_BETA_RATE) {
    const ab = alphaBar(t, rate);
    return Math.sqrt(Math.max(0.0, 1.0 - ab));
  }

  /**
   * Compute conventional diffusion schedule Signal-to-Noise Ratio:
   *   SNR(t) = alpha_bar(t) / (1 - alpha_bar(t))
   *
   * At t = 0, alpha_bar(0) = 1 so SNR(0) = Infinity.
   *
   * @param {number} t - Continuous time in [0, 1]
   * @param {number} [rate=10]
   * @returns {number}
   */
  function snr(t, rate = DEFAULT_BETA_RATE) {
    const tc = clampTime(t);
    if (tc === 0) return Infinity;
    const ab = alphaBar(tc, rate);
    const oneMinusAb = 1.0 - ab;
    if (oneMinusAb <= 0) return Infinity;
    return ab / oneMinusAb;
  }

  /**
   * Evaluate all continuous schedule metrics at time t in one call.
   *
   * @param {number} t - Continuous time in [0, 1]
   * @param {number} [rate=10]
   */
  function evaluateSchedule(t, rate = DEFAULT_BETA_RATE) {
    const tc = clampTime(t);
    const ab = tc === 0 ? 1.0 : Math.exp(-rate * tc);
    const oneMinusAb = Math.max(0.0, 1.0 - ab);
    const sig = Math.sqrt(ab);
    const noi = Math.sqrt(oneMinusAb);
    const snrVal = oneMinusAb <= 1e-15 ? Infinity : ab / oneMinusAb;
    const snrDb = Number.isFinite(snrVal) && snrVal > 0 ? 10.0 * Math.log10(snrVal) : Infinity;

    return {
      t: tc,
      alphaBar: ab,
      signalCoeff: sig,
      noiseCoeff: noi,
      noiseVariance: oneMinusAb,
      snr: snrVal,
      snrDb,
      beta: rate
    };
  }

  /**
   * Discretize [0, 1] into N uniform sampling steps:
   *   t_i = i / N,                 i = 0, 1, ..., N
   *   alpha_bar_i = alpha_bar(t_i)
   *   alpha_i = alpha_bar_i / alpha_bar_{i-1}
   *   beta_i = 1 - alpha_i
   *   tilde_beta_i = beta_i * (1 - alpha_bar_{i-1}) / (1 - alpha_bar_i)
   *
   * @param {number} numSteps - N in {10, 20, 50, 100, 250, 500}
   * @param {number} [rate=10]
   * @returns {Array<{
   *   i: number,
   *   t: number,
   *   alphaBar: number,
   *   alphaBarPrev: number,
   *   signalCoeff: number,
   *   noiseCoeff: number,
   *   alpha: number,
   *   beta: number,
   *   tildeBeta: number,
   *   ddpmNoiseStd: number
   * }>} Array of length N + 1 indexed by i = 0, ..., N
   */
  function buildDiscreteSchedule(numSteps, rate = DEFAULT_BETA_RATE) {
    const N = Math.max(1, Math.floor(numSteps || 100));
    const steps = new Array(N + 1);

    for (let i = 0; i <= N; i++) {
      const ti = i / N;
      const ab = i === 0 ? 1.0 : alphaBar(ti, rate);
      const sig = Math.sqrt(ab);
      const noi = Math.sqrt(Math.max(0.0, 1.0 - ab));

      if (i === 0) {
        steps[0] = {
          i: 0,
          t: 0.0,
          alphaBar: 1.0,
          alphaBarPrev: 1.0,
          signalCoeff: 1.0,
          noiseCoeff: 0.0,
          alpha: 1.0,
          beta: 0.0,
          tildeBeta: 0.0,
          ddpmNoiseStd: 0.0
        };
      } else {
        const abPrev = steps[i - 1].alphaBar;
        const alpha_i = ab / abPrev;
        const beta_i = Math.max(0.0, 1.0 - alpha_i);
        const denom = Math.max(1e-15, 1.0 - ab);
        const numer = Math.max(0.0, 1.0 - abPrev);
        // At i = 1, abPrev = alpha_bar_0 = 1.0 so numer = 0 and tildeBeta = 0.
        // Furthermore, no noise is added on the final reverse step i = 1 -> 0.
        const tildeBeta_i = i === 1 ? 0.0 : beta_i * (numer / denom);
        const ddpmNoiseStd = i === 1 ? 0.0 : Math.sqrt(Math.max(0.0, tildeBeta_i));

        steps[i] = {
          i,
          t: ti,
          alphaBar: ab,
          alphaBarPrev: abPrev,
          signalCoeff: sig,
          noiseCoeff: noi,
          alpha: alpha_i,
          beta: beta_i,
          tildeBeta: tildeBeta_i,
          ddpmNoiseStd
        };
      }
    }

    return steps;
  }

  /**
   * Compute the DDIM noise standard deviation sigma_i(eta) for transition i -> i-1:
   *   sigma_i = eta * sqrt((1 - alpha_bar_{i-1}) / (1 - alpha_bar_i)) * sqrt(1 - alpha_bar_i / alpha_bar_{i-1})
   *
   * Handles endpoint i = 1 (where alpha_bar_0 = 1 => sigma_1 = 0) and floating-point roundoff safely.
   *
   * @param {object} stepObj - Element steps[i] from buildDiscreteSchedule
   * @param {number} eta - Stochasticity parameter in [0, 1]
   * @returns {number}
   */
  function computeDdimSigma(stepObj, eta) {
    if (!stepObj || stepObj.i <= 1) return 0.0;
    const parsedEta = Number(eta);
    const clampedEta = Number.isFinite(parsedEta) ? Math.max(0.0, Math.min(1.0, parsedEta)) : 0.0;
    if (clampedEta === 0.0) return 0.0;

    const ab = stepObj.alphaBar;
    const abPrev = stepObj.alphaBarPrev;
    const ratio1 = Math.max(0.0, (1.0 - abPrev) / Math.max(1e-15, 1.0 - ab));
    const ratio2 = Math.max(0.0, 1.0 - ab / Math.max(1e-15, abPrev));
    return clampedEta * Math.sqrt(ratio1) * Math.sqrt(ratio2);
  }

  /**
   * Evaluate the variance-preserving forward diffusion reparameterization:
   *   x_t = sqrt(alpha_bar(t)) * x_0 + sqrt(1 - alpha_bar(t)) * epsilon
   *
   * @param {{x: number, y: number}} x0 - Initial data vector
   * @param {{x: number, y: number}} epsilon - Standard normal noise vector ~ N(0, I_2)
   * @param {number} sigCoeff - sqrt(alpha_bar(t))
   * @param {number} noiCoeff - sqrt(1 - alpha_bar(t))
   * @returns {{x: number, y: number}}
   */
  function forwardInterpolatePoint(x0, epsilon, sigCoeff, noiCoeff) {
    return {
      x: sigCoeff * x0.x + noiCoeff * epsilon.x,
      y: sigCoeff * x0.y + noiCoeff * epsilon.y
    };
  }

  GAI.math.schedules = {
    DEFAULT_BETA_RATE,
    clampTime,
    alphaBar,
    signalCoeff,
    noiseCoeff,
    snr,
    evaluateSchedule,
    buildDiscreteSchedule,
    computeDdimSigma,
    forwardInterpolatePoint
  };
})(window);
