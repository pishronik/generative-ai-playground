/**
 * Generative AI Playground
 * Module: js/math/distributions.js
 *
 * Two-dimensional equally weighted isotropic Gaussian Mixture Model (GMM)
 * arranged on a circle, coupled (x_0, epsilon) sample generation,
 * analytical marginal log-density log p_t(x_t), closed-form Stein score grad log p_t(x_t),
 * theoretical marginal average coordinate variance V(t), and exact marginal sampling.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.math = GAI.math || {};

  /**
   * Default geometric parameters for the circular Gaussian mixture p_0(x_0):
   *   p_0(x_0) = (1 / K) * sum_{k=1}^K N(x_0; mu_k, sigma_0^2 I_2)
   *   ||mu_k|| = R = 2.4,  sigma_0 = 0.25
   */
  const DEFAULT_RING_RADIUS = 2.4;
  const DEFAULT_COMPONENT_STD = 0.25;

  // Preallocated scratch buffer for zero-allocation log-sum-exp in inner solver loops
  const scratchLogWeights = new Float64Array(16);

  /**
   * Compute the K component centers arranged symmetrically on a circle of radius R:
   *   mu_k = [ R cos(2*pi*k / K), R sin(2*pi*k / K) ]^T,  k = 0, ..., K-1
   *
   * @param {number} numComponents - K in {2, 4, 8}
   * @param {number} [radius=2.4] - Circle radius R
   * @returns {Array<{index: number, x: number, y: number, angle: number}>}
   */
  function getMixtureCenters(numComponents, radius = DEFAULT_RING_RADIUS) {
    const K = Math.max(1, Math.floor(numComponents));
    const centers = [];
    for (let k = 0; k < K; k++) {
      const angle = (2.0 * Math.PI * k) / K;
      centers.push({
        index: k,
        x: radius * Math.cos(angle),
        y: radius * Math.sin(angle),
        angle
      });
    }
    return centers;
  }

  /**
   * Generate a deterministic, coupled ensemble of N particles for Forward Diffusion:
   *   - component index k^{(i)} ~ Uniform({0, ..., K-1})
   *   - initial data point x_0^{(i)} = mu_{k^{(i)}} + sigma_0 * z_0^{(i)},  z_0^{(i)} ~ N(0, I_2)
   *   - forward noise vector epsilon^{(i)} ~ N(0, I_2)
   *
   * @param {object} config
   * @param {number} config.numParticles - N
   * @param {number} config.numComponents - K in {2, 4, 8}
   * @param {number|string} config.seed - Reproducible PRNG seed
   * @param {number} [config.radius=2.4] - Circle radius R
   * @param {number} [config.componentStd=0.25] - Component standard deviation sigma_0
   */
  function generateCoupledEnsemble(config) {
    const N = Math.max(10, Math.min(10000, Math.floor(config.numParticles || 1000)));
    const K = config.numComponents || 8;
    const radius = config.radius ?? DEFAULT_RING_RADIUS;
    const sigma0 = config.componentStd ?? DEFAULT_COMPONENT_STD;
    const prng = GAI.math.createPRNG(config.seed ?? 42);
    const centers = getMixtureCenters(K, radius);

    const particles = new Array(N);
    for (let i = 0; i < N; i++) {
      const compIdx = prng.nextInt(K);
      const center = centers[compIdx];
      const z0 = prng.nextGaussian2D();
      const x0 = {
        x: center.x + sigma0 * z0.x,
        y: center.y + sigma0 * z0.y
      };
      const epsilon = prng.nextGaussian2D();

      particles[i] = {
        id: i,
        component: compIdx,
        x0,
        epsilon,
        xt: { x: x0.x, y: x0.y }
      };
    }

    return {
      particles,
      centers,
      radius,
      componentStd: sigma0
    };
  }

  /**
   * Update in-place the current positions x_t^{(i)} of all particles for time t:
   *   x_t = sqrt(alpha_bar(t)) * x_0 + sqrt(1 - alpha_bar(t)) * epsilon
   *
   * @param {Array} particles
   * @param {number} sigCoeff - sqrt(alpha_bar(t))
   * @param {number} noiCoeff - sqrt(1 - alpha_bar(t))
   */
  function updateEnsembleAtTime(particles, sigCoeff, noiCoeff) {
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      p.xt.x = sigCoeff * p.x0.x + noiCoeff * p.epsilon.x;
      p.xt.y = sigCoeff * p.x0.y + noiCoeff * p.epsilon.y;
    }
  }

  /**
   * Compute the exact analytical marginal Gaussian mixture parameters at time t:
   *   p_t(x_t) = (1 / K) * sum_{k=1}^K N(x_t; mu_k(t), sigma_t^2 I_2)
   * where:
   *   mu_k(t) = sqrt(alpha_bar(t)) * mu_k
   *   sigma_t^2 = alpha_bar(t) * sigma_0^2 + (1 - alpha_bar(t))
   *
   * @param {Array<{index: number, x: number, y: number, angle: number}>} centers0
   * @param {number} sigma0
   * @param {number} alphaBar
   */
  function getAnalyticalMarginal(centers0, sigma0, alphaBar) {
    const sig = Math.sqrt(Math.max(0.0, alphaBar));
    const componentVarianceT = alphaBar * (sigma0 * sigma0) + (1.0 - alphaBar);
    const componentStdT = Math.sqrt(Math.max(1e-12, componentVarianceT));
    const centersT = centers0.map((c) => ({
      index: c.index,
      x: sig * c.x,
      y: sig * c.y,
      angle: c.angle
    }));
    return {
      centersT,
      componentVarianceT,
      componentStdT
    };
  }

  /**
   * Compute the exact theoretical average coordinate variance V(t) of the marginal p_t:
   *   V(t) = (1/2) * (Var(X_{t,1}) + Var(X_{t,2}))
   *        = alpha_bar(t) * (sigma_0^2 + R^2 / 2) + (1 - alpha_bar(t))
   *
   * Note: For K in {4, 8}, the full covariance matrix of p_t is isotropic V(t) * I_2.
   * For K = 2 (modes at (+/-R, 0)), the full covariance matrix is anisotropic
   * diag(alpha_bar(t)*(sigma_0^2 + R^2) + 1 - alpha_bar(t), alpha_bar(t)*sigma_0^2 + 1 - alpha_bar(t)),
   * while its average coordinate variance (half-trace) is still exactly V(t).
   *
   * @param {number} alphaBar - alpha_bar(t) = exp(-10t)
   * @param {number} [sigma0=0.25]
   * @param {number} [radius=2.4]
   * @returns {number}
   */
  function computeTheoreticalMarginalVariance(
    alphaBar,
    sigma0 = DEFAULT_COMPONENT_STD,
    radius = DEFAULT_RING_RADIUS
  ) {
    const ab = Math.max(0.0, Math.min(1.0, alphaBar));
    return ab * (sigma0 * sigma0 + 0.5 * radius * radius) + (1.0 - ab);
  }

  /**
   * Draw an independent reference sample of M points directly from the exact analytical
   * marginal p_t(x) at a specified cumulative signal factor alphaBar.
   *
   * @param {object} config
   * @param {number} config.numParticles
   * @param {number} config.alphaBar
   * @param {Array<{x: number, y: number}>} config.centers0
   * @param {number} [config.componentStd=0.25]
   * @param {number|string} [config.seed=777]
   * @returns {Float64Array} Flat coordinate array [x0, y0, ...] of length 2 * M
   */
  function sampleAnalyticalMarginalAtTime(config) {
    const M = Math.max(10, Math.min(5000, Math.floor(config.numParticles || 1000)));
    const ab = Math.max(0.0, Math.min(1.0, config.alphaBar ?? 1.0));
    const centers0 = config.centers0 || getMixtureCenters(8, DEFAULT_RING_RADIUS);
    const K = centers0.length;
    const sigma0 = config.componentStd ?? DEFAULT_COMPONENT_STD;
    const prng = GAI.math.createPRNG(config.seed ?? 777);

    const sig = Math.sqrt(ab);
    const stdT = Math.sqrt(Math.max(1e-12, ab * sigma0 * sigma0 + (1.0 - ab)));
    const coords = new Float64Array(2 * M);

    for (let m = 0; m < M; m++) {
      const z = prng.nextGaussian2D();
      const k = prng.nextInt(K);
      coords[2 * m] = sig * centers0[k].x + stdT * z.x;
      coords[2 * m + 1] = sig * centers0[k].y + stdT * z.y;
    }
    return coords;
  }

  /**
   * Exact analytical log-density log p_t(x) of the diffused 2D Gaussian mixture at time t.
   * Uses the log-sum-exp trick for numerical stability across all t in [0, 1].
   *
   * @param {{x: number, y: number}} x
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {number} alphaBar
   * @returns {number} log p_t(x)
   */
  function exactMarginalLogDensity(x, centers0, sigma0, alphaBar) {
    const sig = Math.sqrt(Math.max(0.0, alphaBar));
    const varT = Math.max(1e-12, alphaBar * (sigma0 * sigma0) + (1.0 - alphaBar));
    const K = centers0.length;
    let maxLogW = -Infinity;

    for (let k = 0; k < K; k++) {
      const dx = x.x - sig * centers0[k].x;
      const dy = x.y - sig * centers0[k].y;
      const lw = -0.5 * (dx * dx + dy * dy) / varT;
      scratchLogWeights[k] = lw;
      if (lw > maxLogW) maxLogW = lw;
    }

    let sumExp = 0.0;
    for (let k = 0; k < K; k++) {
      sumExp += Math.exp(scratchLogWeights[k] - maxLogW);
    }

    const logNorm = -Math.log(K) - Math.log(2.0 * Math.PI * varT);
    return logNorm + maxLogW + Math.log(sumExp);
  }

  /**
   * Exact analytical Stein score function s_t(x) = grad_{x} log p_t(x)
   * of the diffused Gaussian mixture at time t.
   * Because sigma_0 > 0, varT = alpha_bar(t)*sigma_0^2 + (1 - alpha_bar(t)) >= sigma_0^2 > 0
   * for all t in [0, 1], so the score is strictly well-defined even at t = 0 (alpha_bar = 1).
   *
   * @param {{x: number, y: number}} x
   * @param {Array<{x: number, y: number}>} centers0
   * @param {number} sigma0
   * @param {number} alphaBar
   * @returns {{x: number, y: number}}
   */
  function exactMarginalScore(x, centers0, sigma0, alphaBar) {
    const sig = Math.sqrt(Math.max(0.0, alphaBar));
    const varT = Math.max(1e-12, alphaBar * (sigma0 * sigma0) + (1.0 - alphaBar));
    const invVarT = 1.0 / varT;
    const K = centers0.length;
    let maxLogW = -Infinity;

    for (let k = 0; k < K; k++) {
      const dx = x.x - sig * centers0[k].x;
      const dy = x.y - sig * centers0[k].y;
      const lw = -0.5 * (dx * dx + dy * dy) * invVarT;
      scratchLogWeights[k] = lw;
      if (lw > maxLogW) maxLogW = lw;
    }

    let sumW = 0.0;
    let scoreX = 0.0;
    let scoreY = 0.0;
    for (let k = 0; k < K; k++) {
      const w = Math.exp(scratchLogWeights[k] - maxLogW);
      sumW += w;
      const dx = x.x - sig * centers0[k].x;
      const dy = x.y - sig * centers0[k].y;
      scoreX -= w * dx * invVarT;
      scoreY -= w * dy * invVarT;
    }

    return {
      x: scoreX / sumW,
      y: scoreY / sumW
    };
  }

  /**
   * Compute live empirical summary statistics of a particle cloud.
   * Accepts either an array of {xt: {x, y}} objects or a flat Float64Array [x0, y0, x1, y1, ...].
   *
   * @param {Array<{xt: {x: number, y: number}}>|Float64Array} particlesOrCoords
   */
  function computeEmpiricalStats(particlesOrCoords) {
    if (!particlesOrCoords) {
      return { meanX: 0, meanY: 0, varX: 0, varY: 0, avgVar: 0 };
    }

    if (particlesOrCoords instanceof Float64Array) {
      const totalPairs = particlesOrCoords.length >> 1;
      if (totalPairs === 0) return { meanX: 0, meanY: 0, varX: 0, varY: 0, avgVar: 0 };
      let sumX = 0;
      let sumY = 0;
      let finiteCount = 0;
      for (let i = 0; i < totalPairs; i++) {
        const px = particlesOrCoords[2 * i];
        const py = particlesOrCoords[2 * i + 1];
        if (Number.isFinite(px) && Number.isFinite(py)) {
          sumX += px;
          sumY += py;
          finiteCount++;
        }
      }
      if (finiteCount === 0) {
        return { meanX: NaN, meanY: NaN, varX: NaN, varY: NaN, avgVar: NaN };
      }
      const meanX = sumX / finiteCount;
      const meanY = sumY / finiteCount;
      let sumSqX = 0;
      let sumSqY = 0;
      for (let i = 0; i < totalPairs; i++) {
        const px = particlesOrCoords[2 * i];
        const py = particlesOrCoords[2 * i + 1];
        if (Number.isFinite(px) && Number.isFinite(py)) {
          const dx = px - meanX;
          const dy = py - meanY;
          sumSqX += dx * dx;
          sumSqY += dy * dy;
        }
      }
      const denom = finiteCount > 1 ? finiteCount - 1 : 1;
      const varX = sumSqX / denom;
      const varY = sumSqY / denom;
      return { meanX, meanY, varX, varY, avgVar: 0.5 * (varX + varY) };
    }

    const n = particlesOrCoords.length;
    if (n === 0) {
      return { meanX: 0, meanY: 0, varX: 0, varY: 0, avgVar: 0 };
    }
    let sumX = 0;
    let sumY = 0;
    for (let i = 0; i < n; i++) {
      sumX += particlesOrCoords[i].xt.x;
      sumY += particlesOrCoords[i].xt.y;
    }
    const meanX = sumX / n;
    const meanY = sumY / n;

    let sumSqX = 0;
    let sumSqY = 0;
    for (let i = 0; i < n; i++) {
      const dx = particlesOrCoords[i].xt.x - meanX;
      const dy = particlesOrCoords[i].xt.y - meanY;
      sumSqX += dx * dx;
      sumSqY += dy * dy;
    }
    const denom = n > 1 ? n - 1 : 1;
    const varX = sumSqX / denom;
    const varY = sumSqY / denom;
    return {
      meanX,
      meanY,
      varX,
      varY,
      avgVar: 0.5 * (varX + varY)
    };
  }

  GAI.math.distributions = {
    DEFAULT_RING_RADIUS,
    DEFAULT_COMPONENT_STD,
    getMixtureCenters,
    generateCoupledEnsemble,
    updateEnsembleAtTime,
    getAnalyticalMarginal,
    computeTheoreticalMarginalVariance,
    sampleAnalyticalMarginalAtTime,
    exactMarginalLogDensity,
    exactMarginalScore,
    computeEmpiricalStats
  };
})(window);
