/**
 * Generative AI Playground
 * Module: js/math/validation.js
 *
 * Reproducible in-browser mathematical and numerical validation suite for:
 *   - Module 01: Forward Diffusion
 *   - Module 02: DDPM
 *   - Module 03: DDIM
 *   - Module 04: Reverse-Time VP-SDE (Euler-Maruyama)
 *   - Module 05: Probability Flow VP-ODE (Explicit Euler & Heun RK2)
 *   - Module 06: Flow Matching (Conditional Interpolation & Marginal ODE via Euler/Heun)
 *
 * Execute anytime from the browser DevTools console via:
 *   GAI.validation.runAll()
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});

  /**
   * Compute maximum absolute coordinate difference between two Float64Array buffers.
   * Explicitly returns NaN if any coordinate is non-finite so NaN values never pass silently.
   *
   * @param {Float64Array} arrA
   * @param {Float64Array} arrB
   * @returns {number}
   */
  function maxCoordDifference(arrA, arrB) {
    if (!arrA || !arrB || arrA.length !== arrB.length) return NaN;
    let maxDiff = 0.0;
    for (let i = 0; i < arrA.length; i++) {
      const a = arrA[i];
      const b = arrB[i];
      if (!Number.isFinite(a) || !Number.isFinite(b)) {
        return NaN;
      }
      const d = Math.abs(a - b);
      if (d > maxDiff) maxDiff = d;
    }
    return maxDiff;
  }

  /**
   * Verify that every coordinate across all frames in a trajectory is finite.
   *
   * @param {object} trajectory
   * @returns {boolean}
   */
  function allFramesFinite(trajectory) {
    if (!trajectory || !Array.isArray(trajectory.frames)) return false;
    for (let i = 0; i < trajectory.frames.length; i++) {
      const f = trajectory.frames[i];
      if (!f) return false;
      for (let j = 0; j < f.length; j++) {
        if (!Number.isFinite(f[j])) return false;
      }
    }
    return true;
  }

  function runAll() {
    const dist = GAI.math.distributions;
    const sched = GAI.math.schedules;
    const samp = GAI.math.samplers;
    const fm = GAI.math.flowMatching;

    const results = {
      timestamp: new Date().toISOString(),
      passed: [],
      failed: [],
      quantitativeStepSweep: [],
      continuousSolverStepSweep: [],
      flowMatchingStepSweep: [],
      initializationComparisonAtN100: {},
      initializationComparisonAtN250: {},
      stationaryGaussianBenchmark: {},
      odeConvergenceBenchmark: {},
      fmSingleGaussianBenchmark: {},
      fmUnitGaussianContractionBenchmark: {}
    };

    const assert = (cond, msg) => {
      if (cond === true) results.passed.push(msg);
      else results.failed.push(msg);
    };

    // Strict approximate equality that rejects NaN or Infinity
    const approx = (a, b, tol = 1e-8) =>
      Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= tol;

    // =========================================================================
    // 1. Analytical score vs central finite-difference gradient of log p_t(x)
    // =========================================================================
    const hFd = 1e-6;
    const testPoints = [
      { x: -2.4, y: 0.5 },
      { x: 0.3, y: -1.8 },
      { x: 1.7, y: 2.1 },
      { x: -0.05, y: 0.08 },
      { x: 3.1, y: -2.7 }
    ];
    const testTimes = [0.0, 0.02, 0.1, 0.25, 0.5, 0.9, 1.0];
    let maxScoreGradErr = 0.0;

    for (const K of [2, 4, 8]) {
      const centers = dist.getMixtureCenters(K, 2.4);
      for (const t of testTimes) {
        const ab = sched.alphaBar(t);
        for (const pt of testPoints) {
          const exact = dist.exactMarginalScore(pt, centers, 0.25, ab);
          const lpPx = dist.exactMarginalLogDensity({ x: pt.x + hFd, y: pt.y }, centers, 0.25, ab);
          const lpMx = dist.exactMarginalLogDensity({ x: pt.x - hFd, y: pt.y }, centers, 0.25, ab);
          const lpPy = dist.exactMarginalLogDensity({ x: pt.x, y: pt.y + hFd }, centers, 0.25, ab);
          const lpMy = dist.exactMarginalLogDensity({ x: pt.x, y: pt.y - hFd }, centers, 0.25, ab);

          const fdX = (lpPx - lpMx) / (2.0 * hFd);
          const fdY = (lpPy - lpMy) / (2.0 * hFd);
          const err = Math.hypot(exact.x - fdX, exact.y - fdY);
          if (!Number.isFinite(err)) {
            maxScoreGradErr = NaN;
            break;
          }
          if (err > maxScoreGradErr) maxScoreGradErr = err;
        }
      }
    }
    assert(
      Number.isFinite(maxScoreGradErr) && maxScoreGradErr < 1e-7,
      `Analytical score s_t(x) matches central finite-difference gradient of log p_t(x) across 105 states including t=0 (max L2 err = ${
        Number.isFinite(maxScoreGradErr) ? maxScoreGradErr.toExponential(2) : 'NaN'
      })`
    );

    // =========================================================================
    // 2. Discrete noise schedule verification across N in {10, 20, 50, 100, 250, 500, 1000}
    // =========================================================================
    for (const N of [10, 20, 50, 100, 250, 500, 1000]) {
      const ds = sched.buildDiscreteSchedule(N);
      let ok = ds.length === N + 1 && ds[0].alphaBar === 1.0 && ds[1].ddpmNoiseStd === 0.0;
      for (let i = 1; i <= N; i++) {
        const ti = i / N;
        const ab_i = Math.exp(-10.0 * ti);
        const ab_prev = Math.exp(-10.0 * ((i - 1) / N));
        const alpha_i = ab_i / ab_prev;
        const beta_i = 1.0 - alpha_i;
        const tildeBeta_i = i === 1 ? 0.0 : beta_i * ((1.0 - ab_prev) / (1.0 - ab_i));
        if (
          !approx(ds[i].alphaBar, ab_i, 1e-12) ||
          !approx(ds[i].alpha, alpha_i, 1e-12) ||
          !approx(ds[i].beta, beta_i, 1e-12) ||
          !approx(ds[i].tildeBeta, tildeBeta_i, 1e-12)
        ) {
          ok = false;
          break;
        }
      }
      assert(ok, `Discrete schedule parameters exact for N = ${N}`);
    }

    // =========================================================================
    // 3. Robust handling of undefined and NaN eta in simulateReverseTrajectory
    // =========================================================================
    const ddimUndefEta = samp.simulateReverseTrajectory({
      samplerType: 'ddim',
      numSteps: 20,
      numParticles: 100,
      numComponents: 4,
      eta: undefined,
      initSeed: 101,
      reverseSeed: 2026
    });
    const ddimNanEta = samp.simulateReverseTrajectory({
      samplerType: 'ddim',
      numSteps: 20,
      numParticles: 100,
      numComponents: 4,
      eta: NaN,
      initSeed: 101,
      reverseSeed: 2026
    });
    const ddimZeroEta = samp.simulateReverseTrajectory({
      samplerType: 'ddim',
      numSteps: 20,
      numParticles: 100,
      numComponents: 4,
      eta: 0.0,
      initSeed: 101,
      reverseSeed: 2026
    });
    assert(
      ddimUndefEta.eta === 0.0 &&
        ddimNanEta.eta === 0.0 &&
        allFramesFinite(ddimUndefEta) &&
        allFramesFinite(ddimNanEta) &&
        maxCoordDifference(ddimUndefEta.frames[0], ddimZeroEta.frames[0]) === 0.0 &&
        maxCoordDifference(ddimNanEta.frames[0], ddimZeroEta.frames[0]) === 0.0,
      'Undefined or NaN eta defaults cleanly to 0.0 with finite coordinates matching eta = 0.0'
    );

    // =========================================================================
    // 4. DDPM & DDIM final-step innovation invariance vs Reverse SDE final-step nonzero noise
    // =========================================================================
    const ds100 = sched.buildDiscreteSchedule(100);
    const centers8 = dist.getMixtureCenters(8, 2.4);
    const testPt = { x: 1.35, y: -0.75 };
    const step1 = ds100[1];
    const h100 = 0.01;

    const ddpmFinA = samp.ddpmReverseStep(testPt, step1, centers8, 0.25, { x: 0, y: 0 });
    const ddpmFinB = samp.ddpmReverseStep(testPt, step1, centers8, 0.25, { x: 50, y: -50 });
    const ddimFinA = samp.ddimReverseStep(testPt, step1, 1.0, centers8, 0.25, { x: 0, y: 0 });
    const ddimFinB = samp.ddimReverseStep(testPt, step1, 1.0, centers8, 0.25, { x: 50, y: -50 });
    assert(
      ddpmFinA.noiseStd === 0.0 &&
        ddpmFinA.xPrev.x === ddpmFinB.xPrev.x &&
        ddimFinA.noiseStd === 0.0 &&
        ddimFinA.xPrev.x === ddimFinB.xPrev.x,
      'DDPM and DDIM inject zero noise on final step i = 1 -> 0'
    );

    const sdeFinA = samp.reverseSdeEulerMaruyamaStep(testPt, step1, h100, centers8, 0.25, {
      x: 0.0,
      y: 0.0
    });
    const sdeFinB = samp.reverseSdeEulerMaruyamaStep(testPt, step1, h100, centers8, 0.25, {
      x: 1.0,
      y: -1.0
    });
    assert(
      approx(sdeFinA.noiseStd, Math.sqrt(10.0 * h100), 1e-12) &&
        approx(sdeFinB.xPrev.x - sdeFinA.xPrev.x, Math.sqrt(10.0 * h100), 1e-12) &&
        approx(sdeFinB.xPrev.y - sdeFinA.xPrev.y, -Math.sqrt(10.0 * h100), 1e-12),
      'Reverse-Time SDE maintains nonzero Euler-Maruyama innovation sqrt(10h)*Z_1 on the final step i = 1 -> 0'
    );

    // =========================================================================
    // 5. Reverse-Time SDE Drift Sign, Factor of 1/2 in PF-ODE, and Euler/Heun Updates
    // =========================================================================
    const step40 = ds100[40];
    const scoreAt40 = dist.exactMarginalScore(testPt, centers8, 0.25, step40.alphaBar);
    const sdeDriftObj = samp.evaluateReverseSdeDrift(
      testPt,
      step40.t,
      step40.alphaBar,
      centers8,
      0.25
    );
    const odeVelObj = samp.evaluatePfOdeVelocity(
      testPt,
      step40.t,
      step40.alphaBar,
      centers8,
      0.25
    );

    assert(
      approx(sdeDriftObj.drift.x, 5.0 * testPt.x + 10.0 * scoreAt40.x, 1e-12) &&
        approx(sdeDriftObj.drift.y, 5.0 * testPt.y + 10.0 * scoreAt40.y, 1e-12),
      'Reverse-Time SDE positive generation-time drift equals b_SDE(x,t) = 5x + 10 s_t(x)'
    );

    assert(
      approx(odeVelObj.velocity.x, 5.0 * testPt.x + 5.0 * scoreAt40.x, 1e-12) &&
        approx(odeVelObj.velocity.y, 5.0 * testPt.y + 5.0 * scoreAt40.y, 1e-12) &&
        approx(
          odeVelObj.velocity.x - 5.0 * testPt.x,
          0.5 * (sdeDriftObj.drift.x - 5.0 * testPt.x),
          1e-12
        ),
      'Probability Flow ODE velocity equals v_ODE(x,t) = 5x + 5 s_t(x) (exact factor of 1/2 on score correction)'
    );

    // Verify Heun stage evaluation times t_i and t_{i-1}
    const recordedStages = [];
    const spyScoreFn = (x, t, ab) => {
      recordedStages.push({ x: x.x, y: x.y, t, ab });
      return dist.exactMarginalScore(x, centers8, 0.25, ab);
    };
    const heunRes = samp.pfOdeHeunStep(
      testPt,
      ds100[40],
      ds100[39],
      h100,
      centers8,
      0.25,
      spyScoreFn
    );
    assert(
      recordedStages.length === 2 &&
        approx(recordedStages[0].t, ds100[40].t, 1e-12) &&
        approx(recordedStages[0].ab, ds100[40].alphaBar, 1e-12) &&
        approx(recordedStages[1].t, ds100[39].t, 1e-12) &&
        approx(recordedStages[1].ab, ds100[39].alphaBar, 1e-12) &&
        approx(recordedStages[1].x, heunRes.predictor.x, 1e-12) &&
        heunRes.nfe === 2 &&
        heunRes.noiseStd === 0.0,
      'Heun RK2 solver evaluates Stage 1 at (X_i, t_i) and Stage 2 at (X_tilde, t_{i-1}) with 2 NFE and zero noise'
    );

    // =========================================================================
    // 6. Seed Invariance of Deterministic Solvers vs Seed Sensitivity of Stochastic Solvers
    // =========================================================================
    const ddim0SeedA = samp.simulateReverseTrajectory({
      samplerType: 'ddim',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      eta: 0.0,
      initSeed: 101,
      reverseSeed: 2026
    });
    const ddim0SeedB = samp.simulateReverseTrajectory({
      samplerType: 'ddim',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      eta: 0.0,
      initSeed: 101,
      reverseSeed: 888888
    });
    const odeEulerSeedA = samp.simulateReverseTrajectory({
      samplerType: 'ode_euler',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026
    });
    const odeEulerSeedB = samp.simulateReverseTrajectory({
      samplerType: 'ode_euler',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 888888
    });
    const odeHeunSeedA = samp.simulateReverseTrajectory({
      samplerType: 'ode_heun',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026
    });
    const odeHeunSeedB = samp.simulateReverseTrajectory({
      samplerType: 'ode_heun',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 888888
    });

    assert(
      maxCoordDifference(ddim0SeedA.frames[0], ddim0SeedB.frames[0]) === 0.0 &&
        maxCoordDifference(odeEulerSeedA.frames[0], odeEulerSeedB.frames[0]) === 0.0 &&
        maxCoordDifference(odeHeunSeedA.frames[0], odeHeunSeedB.frames[0]) === 0.0,
      'Deterministic DDIM (eta=0), PF-ODE (Euler), and PF-ODE (Heun) are strictly invariant to reverseSeed'
    );

    const ddpmSeedA = samp.simulateReverseTrajectory({
      samplerType: 'ddpm',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026
    });
    const ddpmSeedB = samp.simulateReverseTrajectory({
      samplerType: 'ddpm',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2027
    });
    const sdeSeedA = samp.simulateReverseTrajectory({
      samplerType: 'reverse_sde',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026
    });
    const sdeSeedB = samp.simulateReverseTrajectory({
      samplerType: 'reverse_sde',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2027
    });

    assert(
      maxCoordDifference(ddpmSeedA.frames[100], ddpmSeedB.frames[100]) === 0.0 &&
        maxCoordDifference(ddpmSeedA.frames[0], ddpmSeedB.frames[0]) > 0.5 &&
        maxCoordDifference(sdeSeedA.frames[100], sdeSeedB.frames[100]) === 0.0 &&
        maxCoordDifference(sdeSeedA.frames[0], sdeSeedB.frames[0]) > 0.5,
      'Stochastic DDPM and Reverse-Time SDE preserve initial particles X_N while changing trajectories when reverseSeed changes'
    );

    // Identical initial particles across all 5 solvers
    assert(
      maxCoordDifference(ddpmSeedA.frames[100], ddim0SeedA.frames[100]) === 0.0 &&
        maxCoordDifference(ddpmSeedA.frames[100], sdeSeedA.frames[100]) === 0.0 &&
        maxCoordDifference(ddpmSeedA.frames[100], odeEulerSeedA.frames[100]) === 0.0 &&
        maxCoordDifference(ddpmSeedA.frames[100], odeHeunSeedA.frames[100]) === 0.0,
      'All synchronized solvers (DDPM, DDIM, Reverse SDE, PF-ODE Euler, PF-ODE Heun) share identical initial particles X_N'
    );

    // Numerical equivalence of DDPM and DDIM (eta = 1)
    const ddim1SeedA = samp.simulateReverseTrajectory({
      samplerType: 'ddim',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      eta: 1.0,
      initSeed: 101,
      reverseSeed: 2026
    });
    let maxDdpmDdim1Diff = 0.0;
    for (let i = 0; i <= 100; i++) {
      const d = maxCoordDifference(ddpmSeedA.frames[i], ddim1SeedA.frames[i]);
      if (!Number.isFinite(d) || d > maxDdpmDdim1Diff) maxDdpmDdim1Diff = d;
    }
    assert(
      Number.isFinite(maxDdpmDdim1Diff) && maxDdpmDdim1Diff < 1e-13,
      `DDPM and DDIM (eta = 1) coincide numerically across all steps (max diff = ${maxDdpmDdim1Diff.toExponential(
        2
      )})`
    );

    // Distinction at finite N between Deterministic DDIM (eta=0) and Euler/Heun PF-ODE
    const diffDdimEuler = maxCoordDifference(ddim0SeedA.frames[0], odeEulerSeedA.frames[0]);
    const diffDdimHeun = maxCoordDifference(ddim0SeedA.frames[0], odeHeunSeedA.frames[0]);
    const diffEulerHeun = maxCoordDifference(odeEulerSeedA.frames[0], odeHeunSeedA.frames[0]);
    assert(
      Number.isFinite(diffDdimEuler) &&
        Number.isFinite(diffDdimHeun) &&
        Number.isFinite(diffEulerHeun) &&
        diffDdimEuler > 1e-3 &&
        diffDdimHeun > 1e-3 &&
        diffEulerHeun > 1e-3,
      `Finite-step deterministic DDIM (eta=0), PF-ODE Euler, and PF-ODE Heun produce distinct trajectories at N=100 (max diffs: DDIM-Heun=${diffDdimHeun.toFixed(
        4
      )}, Euler-Heun=${diffEulerHeun.toFixed(4)})`
    );

    // =========================================================================
    // 7. Independent Benchmark A: Stationary Standard Normal Target N(0, I_2)
    //    For p_0 = N(0, I_2) (R = 0, sigma_0 = 1), exact score is s_t(x) = -x,
    //    PF-ODE velocity is identically 0, and Reverse SDE is stationary OU.
    // =========================================================================
    const stationaryCenters = [{ index: 0, x: 0.0, y: 0.0, angle: 0.0 }];
    const statScore = dist.exactMarginalScore({ x: 1.8, y: -2.3 }, stationaryCenters, 1.0, 0.35);
    const statOdeVel = samp.evaluatePfOdeVelocity(
      { x: 1.8, y: -2.3 },
      0.1,
      0.35,
      stationaryCenters,
      1.0
    );
    assert(
      approx(statScore.x, -1.8, 1e-14) &&
        approx(statScore.y, 2.3, 1e-14) &&
        approx(statOdeVel.velocity.x, 0.0, 1e-14) &&
        approx(statOdeVel.velocity.y, 0.0, 1e-14),
      'Stationary N(0, I_2) benchmark: exact score is s_t(x) = -x and PF-ODE velocity is identically 0'
    );

    const statOdeTraj = samp.simulateReverseTrajectory({
      samplerType: 'ode_heun',
      numSteps: 100,
      numParticles: 500,
      numComponents: 1,
      radius: 0.0,
      componentStd: 1.0,
      initSeed: 101,
      initMode: 'prior'
    });
    const statSdeTraj = samp.simulateReverseTrajectory({
      samplerType: 'reverse_sde',
      numSteps: 250,
      numParticles: 1000,
      numComponents: 1,
      radius: 0.0,
      componentStd: 1.0,
      initSeed: 101,
      reverseSeed: 2026,
      initMode: 'prior'
    });
    const statOdeMaxDisp = maxCoordDifference(statOdeTraj.frames[100], statOdeTraj.frames[0]);
    const statSdeFinalVar = statSdeTraj.finalDiagnostics.avgCoordVar;
    results.stationaryGaussianBenchmark = {
      odeMaxParticleDisplacement: statOdeMaxDisp,
      sdeFinalAvgCoordVariance: Number(statSdeFinalVar.toFixed(4))
    };
    assert(
      statOdeMaxDisp === 0.0 && Math.abs(statSdeFinalVar - 1.0) < 0.08,
      `Stationary N(0, I_2) benchmark: PF-ODE particles remain stationary (disp = 0.0) and Reverse SDE OU process preserves unit variance (Var = ${statSdeFinalVar.toFixed(
        3
      )})`
    );

    // =========================================================================
    // 8. Independent Benchmark B: Euler (1st-order) vs Heun (2nd-order) ODE Convergence
    //    Test ODE on [0.75, 1.0] (Delta tau = 0.25) with score s_t(x) = (-1 - 0.4 cos(2*pi*t)) x
    //    => generation-time velocity v_ODE(x, t) = 5x + 5 s_t(x) = -2 cos(2*pi*t) x.
    //    Exact analytical solution over tau in [0, 1] is X(tau) = X(0) * exp(-sin(2*pi*tau)/pi).
    //    Over full interval tau: 0 -> 1, test non-periodic score s_t(x) = (-1 - 0.2*t) x
    //    => v_ODE(x, t) = 5x + 5(-1 - 0.2*t)x = -t * x.
    //    Since dt/d(tau) = -1 (t = 1 - tau), dX/d(tau) = -(1 - tau) X
    //    => X(tau = 1) = X(0) * exp(-integral_0^1 (1 - tau) d(tau)) = X(0) * exp(-0.5).
    // =========================================================================
    const linearScoreFn = (x, t) => ({
      x: (-1.0 - 0.2 * t) * x.x,
      y: (-1.0 - 0.2 * t) * x.y
    });
    const initOneParticle = new Float64Array([2.0, -1.5]);
    const exactFinalX = 2.0 * Math.exp(-0.5);
    const exactFinalY = -1.5 * Math.exp(-0.5);

    const runOdeError = (solverType, stepsN) => {
      const tr = samp.simulateReverseTrajectory({
        samplerType: solverType,
        numSteps: stepsN,
        numParticles: 1,
        numComponents: 2,
        initialCoords: initOneParticle,
        customScoreFn: linearScoreFn
      });
      const f0 = tr.frames[0];
      return Math.hypot(f0[0] - exactFinalX, f0[1] - exactFinalY);
    };

    const eulerErr50 = runOdeError('ode_euler', 50);
    const eulerErr100 = runOdeError('ode_euler', 100);
    const heunErr50 = runOdeError('ode_heun', 50);
    const heunErr100 = runOdeError('ode_heun', 100);
    const eulerRatio = eulerErr50 / eulerErr100;
    const heunRatio = heunErr50 / heunErr100;

    results.odeConvergenceBenchmark = {
      eulerErr50,
      eulerErr100,
      eulerOrderRatio: Number(eulerRatio.toFixed(3)),
      heunErr50,
      heunErr100,
      heunOrderRatio: Number(heunRatio.toFixed(3))
    };

    assert(
      Number.isFinite(eulerRatio) &&
        Number.isFinite(heunRatio) &&
        eulerRatio > 1.92 &&
        eulerRatio < 2.08 &&
        heunRatio > 3.85 &&
        heunRatio < 4.15 &&
        heunErr100 < eulerErr100 * 0.01,
      `Analytical ODE convergence benchmark: Euler exhibits 1st-order ratio (${eulerRatio.toFixed(
        2
      )}x) and Heun exhibits 2nd-order ratio (${heunRatio.toFixed(2)}x)`
    );

    // =========================================================================
    // 9. Prior N(0, I_2) vs Exact p_1 Initialization & Step Sweep Tables
    // =========================================================================
    const trPriorSde100 = samp.simulateReverseTrajectory({
      samplerType: 'reverse_sde',
      numSteps: 100,
      numParticles: 1000,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026,
      initMode: 'prior'
    });
    const trExactSde100 = samp.simulateReverseTrajectory({
      samplerType: 'reverse_sde',
      numSteps: 100,
      numParticles: 1000,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026,
      initMode: 'exact_p1'
    });
    const trPriorOde100 = samp.simulateReverseTrajectory({
      samplerType: 'ode_heun',
      numSteps: 100,
      numParticles: 1000,
      numComponents: 8,
      initSeed: 101,
      initMode: 'prior'
    });
    const trExactOde100 = samp.simulateReverseTrajectory({
      samplerType: 'ode_heun',
      numSteps: 100,
      numParticles: 1000,
      numComponents: 8,
      initSeed: 101,
      initMode: 'exact_p1'
    });

    results.initializationComparisonAtN100 = {
      numSteps: 100,
      priorSdeVar: Number(trPriorSde100.finalDiagnostics.avgCoordVar.toFixed(4)),
      exactP1SdeVar: Number(trExactSde100.finalDiagnostics.avgCoordVar.toFixed(4)),
      priorOdeVar: Number(trPriorOde100.finalDiagnostics.avgCoordVar.toFixed(4)),
      exactP1OdeVar: Number(trExactOde100.finalDiagnostics.avgCoordVar.toFixed(4))
    };

    const trPriorSde250 = samp.simulateReverseTrajectory({
      samplerType: 'reverse_sde',
      numSteps: 250,
      numParticles: 1000,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026,
      initMode: 'prior'
    });
    const trExactSde250 = samp.simulateReverseTrajectory({
      samplerType: 'reverse_sde',
      numSteps: 250,
      numParticles: 1000,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026,
      initMode: 'exact_p1'
    });
    const trPriorOde250 = samp.simulateReverseTrajectory({
      samplerType: 'ode_heun',
      numSteps: 250,
      numParticles: 1000,
      numComponents: 8,
      initSeed: 101,
      initMode: 'prior'
    });
    const trExactOde250 = samp.simulateReverseTrajectory({
      samplerType: 'ode_heun',
      numSteps: 250,
      numParticles: 1000,
      numComponents: 8,
      initSeed: 101,
      initMode: 'exact_p1'
    });

    results.initializationComparisonAtN250 = {
      numSteps: 250,
      priorSdeVar: Number(trPriorSde250.finalDiagnostics.avgCoordVar.toFixed(4)),
      exactP1SdeVar: Number(trExactSde250.finalDiagnostics.avgCoordVar.toFixed(4)),
      priorOdeVar: Number(trPriorOde250.finalDiagnostics.avgCoordVar.toFixed(4)),
      exactP1OdeVar: Number(trExactOde250.finalDiagnostics.avgCoordVar.toFixed(4))
    };

    assert(
      allFramesFinite(trPriorSde100) &&
        allFramesFinite(trExactSde100) &&
        allFramesFinite(trPriorOde100) &&
        allFramesFinite(trExactOde100) &&
        allFramesFinite(trPriorSde250) &&
        allFramesFinite(trExactSde250) &&
        allFramesFinite(trPriorOde250) &&
        allFramesFinite(trExactOde250),
      'Both Prior N(0, I_2) and Exact p_1 initialization modes produce valid finite trajectories at N=100 and N=250 for Reverse SDE and PF-ODE'
    );

    // Section 12 check: stepTelemetry[0].injectedNoiseStd returns 0.0 at final output state t = 0 (i = 0)
    assert(
      trPriorSde100.stepTelemetry[0].injectedNoiseStd === 0.0 &&
        approx(trPriorSde100.stepTelemetry[0].lastStepInjectedStd, Math.sqrt(10.0 * 0.01), 1e-12),
      'At terminal state t = 0 (i = 0), stepTelemetry[0].injectedNoiseStd reports 0.0 upcoming transition noise while preserving lastStepInjectedStd = sqrt(10h)'
    );

    // Collect step sweep across N in {10, 20, 50, 100, 250, 500, 1000} for all solvers
    let allSupportedFinite = true;
    for (const N of [10, 20, 50, 100, 250, 500, 1000]) {
      const numP = N === 1000 ? 400 : 1000;
      const trDdpm = samp.simulateReverseTrajectory({
        samplerType: 'ddpm',
        numSteps: N,
        numParticles: numP,
        numComponents: 8,
        initSeed: 101,
        reverseSeed: 2026,
        initMode: 'prior'
      });
      const trDdim = samp.simulateReverseTrajectory({
        samplerType: 'ddim',
        numSteps: N,
        numParticles: numP,
        numComponents: 8,
        eta: 0.0,
        initSeed: 101,
        reverseSeed: 2026,
        initMode: 'prior'
      });
      const trSde = samp.simulateReverseTrajectory({
        samplerType: 'reverse_sde',
        numSteps: N,
        numParticles: numP,
        numComponents: 8,
        initSeed: 101,
        reverseSeed: 2026,
        initMode: 'prior'
      });
      const trEuler = samp.simulateReverseTrajectory({
        samplerType: 'ode_euler',
        numSteps: N,
        numParticles: numP,
        numComponents: 8,
        initSeed: 101,
        initMode: 'prior'
      });
      const trHeun = samp.simulateReverseTrajectory({
        samplerType: 'ode_heun',
        numSteps: N,
        numParticles: numP,
        numComponents: 8,
        initSeed: 101,
        initMode: 'prior'
      });

      if (
        !allFramesFinite(trDdpm) ||
        !allFramesFinite(trDdim) ||
        !allFramesFinite(trSde) ||
        !allFramesFinite(trEuler) ||
        !allFramesFinite(trHeun)
      ) {
        allSupportedFinite = false;
      }

      results.quantitativeStepSweep.push({
        N,
        numParticles: numP,
        ddpmWithinStd: Number(trDdpm.finalDiagnostics.withinStdTrue.toFixed(4)),
        ddpmCoordVar: Number(trDdpm.finalDiagnostics.avgCoordVar.toFixed(4)),
        ddimWithinStd: Number(trDdim.finalDiagnostics.withinStdTrue.toFixed(4)),
        ddimCoordVar: Number(trDdim.finalDiagnostics.avgCoordVar.toFixed(4))
      });

      results.continuousSolverStepSweep.push({
        N,
        numParticles: numP,
        sdeWithinStd: Number(trSde.finalDiagnostics.withinStdTrue.toFixed(4)),
        sdeCoordVar: Number(trSde.finalDiagnostics.avgCoordVar.toFixed(4)),
        sdeOutOfBounds: trSde.finalDiagnostics.outOfViewportCount,
        eulerWithinStd: Number(trEuler.finalDiagnostics.withinStdTrue.toFixed(4)),
        eulerCoordVar: Number(trEuler.finalDiagnostics.avgCoordVar.toFixed(4)),
        eulerOutOfBounds: trEuler.finalDiagnostics.outOfViewportCount,
        heunWithinStd: Number(trHeun.finalDiagnostics.withinStdTrue.toFixed(4)),
        heunCoordVar: Number(trHeun.finalDiagnostics.avgCoordVar.toFixed(4)),
        heunOutOfBounds: trHeun.finalDiagnostics.outOfViewportCount
      });
    }

    assert(
      allSupportedFinite,
      'Zero NaN or Infinity coordinates across all 5 diffusion solvers (DDPM, DDIM, Reverse SDE, Euler ODE, Heun ODE) and N in {10..1000}'
    );

    // Verify convergence toward analytical target moments as N increases from coarse (10) to fine (250)
    const coarseSdeVarErr = Math.abs(results.continuousSolverStepSweep[0].sdeCoordVar - 2.9425);
    const fineSdeVarErr = Math.abs(results.continuousSolverStepSweep[4].sdeCoordVar - 2.9425);
    const coarseHeunVarErr = Math.abs(results.continuousSolverStepSweep[0].heunCoordVar - 2.9425);
    const fineHeunVarErr = Math.abs(results.continuousSolverStepSweep[4].heunCoordVar - 2.9425);
    assert(
      fineSdeVarErr < coarseSdeVarErr * 0.25 && fineHeunVarErr < coarseHeunVarErr * 0.2,
      `Reverse SDE and PF-ODE (Heun) empirical moments converge toward analytical target V(0)=2.9425 as N increases from 10 to 250`
    );

    // =========================================================================
    // 10. Module 06 (Flow Matching): Endpoint Marginals, Responsibilities & Endpoint Velocities
    // =========================================================================
    const margTau0 = fm.getAnalyticalMarginalFM(centers8, 0.25, 0.0);
    const margTau1 = fm.getAnalyticalMarginalFM(centers8, 0.25, 1.0);
    let endMargOk =
      approx(margTau0.qTau, 1.0, 1e-15) &&
      approx(margTau0.componentStdTau, 1.0, 1e-15) &&
      approx(margTau1.qTau, 0.0625, 1e-15) &&
      approx(margTau1.componentStdTau, 0.25, 1e-15) &&
      approx(fm.computeTheoreticalVarianceFM(0.0, 0.25, 2.4), 1.0, 1e-15) &&
      approx(fm.computeTheoreticalVarianceFM(1.0, 0.25, 2.4), 2.9425, 1e-15);

    for (let k = 0; k < 8; k++) {
      if (
        !approx(margTau0.centersTau[k].x, 0.0, 1e-15) ||
        !approx(margTau0.centersTau[k].y, 0.0, 1e-15) ||
        !approx(margTau1.centersTau[k].x, centers8[k].x, 1e-15) ||
        !approx(margTau1.centersTau[k].y, centers8[k].y, 1e-15)
      ) {
        endMargOk = false;
        break;
      }
    }
    assert(
      endMargOk,
      'Flow Matching analytical marginal p_tau matches exact standard Gaussian N(0, I_2) at tau=0 (q_0=1) and exact target GMM p_data at tau=1 (q_1=sigma_0^2=0.0625)'
    );

    // Posterior responsibilities r_k(y, tau) finite, non-negative, and sum to 1 across points and times
    const fmTestTimes = [0.0, 0.05, 0.2, 0.5, 0.8, 0.98, 1.0];
    let respOk = true;
    for (const K of [2, 4, 8]) {
      const cK = dist.getMixtureCenters(K, 2.4);
      for (const tau of fmTestTimes) {
        for (const pt of testPoints) {
          const resp = fm.computePosteriorResponsibilities(pt, tau, cK, 0.25);
          let sumR = 0.0;
          for (let k = 0; k < K; k++) {
            const rk = resp[k];
            if (!Number.isFinite(rk) || rk < 0.0 || rk > 1.0 + 1e-12) {
              respOk = false;
              break;
            }
            sumR += rk;
          }
          if (!approx(sumR, 1.0, 1e-12)) {
            respOk = false;
            break;
          }
        }
      }
    }
    assert(
      respOk,
      'Flow Matching posterior responsibilities r_k(y, tau) are finite, non-negative, and sum to 1.0 across K in {2,4,8}, tau in [0,1], and representative points'
    );

    // Exact analytical endpoint velocities v_0(y) = -y and v_1(y) = y for centered symmetric mixtures
    let endVelOk = true;
    let maxEndVelErr = 0.0;
    for (const K of [2, 4, 8]) {
      const cK = dist.getMixtureCenters(K, 2.4);
      for (const pt of testPoints) {
        const v0 = fm.exactMarginalVelocityFM(pt, 0.0, cK, 0.25);
        const v1 = fm.exactMarginalVelocityFM(pt, 1.0, cK, 0.25);
        const err0 = Math.hypot(v0.x - -pt.x, v0.y - -pt.y);
        const err1 = Math.hypot(v1.x - pt.x, v1.y - pt.y);
        if (!Number.isFinite(err0) || !Number.isFinite(err1)) {
          endVelOk = false;
          break;
        }
        maxEndVelErr = Math.max(maxEndVelErr, err0, err1);
      }
    }
    assert(
      endVelOk && maxEndVelErr < 1e-13,
      `Flow Matching analytical endpoint velocities satisfy v_0(y) = -y and v_1(y) = y for centered symmetric mixtures K in {2,4,8} (max err = ${maxEndVelErr.toExponential(
        2
      )})`
    );

    // =========================================================================
    // 11. Flow Matching Seed Reproducibility, Euler/Heun Stage Verification & VFE Accounting
    // =========================================================================
    const fmCondA = fm.buildConditionalInterpolationTrajectory({
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101
    });
    const fmCondB = fm.buildConditionalInterpolationTrajectory({
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101
    });
    const fmEulerA = fm.simulateFlowMatchingOdeTrajectory({
      solverType: 'ode_euler',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026
    });
    const fmEulerB = fm.simulateFlowMatchingOdeTrajectory({
      solverType: 'ode_euler',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 999999
    });
    const fmHeunA = fm.simulateFlowMatchingOdeTrajectory({
      solverType: 'ode_heun',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 2026
    });
    const fmHeunB = fm.simulateFlowMatchingOdeTrajectory({
      solverType: 'ode_heun',
      numSteps: 100,
      numParticles: 400,
      numComponents: 8,
      initSeed: 101,
      reverseSeed: 999999
    });

    assert(
      maxCoordDifference(fmCondA.frames[0], fmCondB.frames[0]) === 0.0 &&
        maxCoordDifference(fmCondA.frames[100], fmEulerA.frames[100]) === 0.0 &&
        maxCoordDifference(fmCondA.frames[100], fmHeunA.frames[100]) === 0.0 &&
        maxCoordDifference(fmEulerA.frames[0], fmEulerB.frames[0]) === 0.0 &&
        maxCoordDifference(fmHeunA.frames[0], fmHeunB.frames[0]) === 0.0 &&
        maxCoordDifference(fmCondA.frames[0], fmHeunA.frames[0]) > 0.2,
      'Conditional Flow Matching and Marginal FM ODE share identical initial particles Z at tau=0, are seed-reproducible and strictly invariant to reverseSeed, and produce distinct final particle mappings'
    );

    // Verify FM Euler and Heun stage evaluation times (tau_g and tau_{g+1}) and VFE accounting
    const fmRecordedStages = [];
    const spyVelocityFn = (y, tau) => {
      fmRecordedStages.push({ x: y.x, y: y.y, tau });
      return fm.exactMarginalVelocityFM(y, tau, centers8, 0.25);
    };
    const fmEulerStepRes = fm.fmOdeEulerStep(testPt, 0.4, 0.01, centers8, 0.25);
    const fmHeunStepRes = fm.fmOdeHeunStep(testPt, 0.4, 0.41, 0.01, centers8, 0.25, spyVelocityFn);
    assert(
      fmEulerStepRes.vfe === 1 &&
        fmHeunStepRes.vfe === 2 &&
        fmRecordedStages.length === 2 &&
        approx(fmRecordedStages[0].tau, 0.4, 1e-12) &&
        approx(fmRecordedStages[1].tau, 0.41, 1e-12) &&
        approx(fmRecordedStages[1].x, fmHeunStepRes.predictor.x, 1e-12) &&
        fmEulerA.totalNfePerParticle === 100 &&
        fmHeunA.totalNfePerParticle === 200,
      'Flow Matching Euler (1 VFE/step) and Heun RK2 (2 VFE/step, evaluating at tau_g and tau_{g+1}) updates and VFE accounting are exact'
    );

    // =========================================================================
    // 12. Independent Single-Gaussian Flow Matching Benchmark: X ~ N(mu, sigma^2 I_2)
    //     Closed-form ODE trajectory: Y_tau = tau * mu + sqrt((1-tau)^2 + tau^2 * sigma^2) * z
    // =========================================================================
    const singleMu = { x: 1.75, y: -1.25 };
    const singleSigma = 0.35;
    const singleCenter = [{ index: 0, x: singleMu.x, y: singleMu.y, angle: 0.0 }];
    const zInit = { x: -1.4, y: 2.1 };
    const zInitBuf = new Float64Array([zInit.x, zInit.y]);

    const runSingleGaussianFmTest = (solverType, stepsN) => {
      const tr = fm.simulateFlowMatchingOdeTrajectory({
        solverType,
        numSteps: stepsN,
        numParticles: 1,
        numComponents: 1,
        componentStd: singleSigma,
        customCenters: singleCenter,
        initialCoords: zInitBuf
      });
      const checkTaus = [0.25, 0.5, 0.75, 1.0];
      let maxErrAcrossTaus = 0.0;
      const errByTau = {};
      for (const tau of checkTaus) {
        const g = Math.round(tau * stepsN);
        const idx = stepsN - g;
        const f = tr.frames[idx];
        const exact = fm.singleGaussianExactTrajectoryFM(zInit, tau, singleMu, singleSigma);
        const err = Math.hypot(f[0] - exact.x, f[1] - exact.y);
        errByTau[tau.toFixed(2)] = err;
        if (err > maxErrAcrossTaus) maxErrAcrossTaus = err;
      }
      return { maxErrAcrossTaus, errAt1: errByTau['1.00'], errByTau };
    };

    const fmSgEuler100 = runSingleGaussianFmTest('ode_euler', 100);
    const fmSgEuler200 = runSingleGaussianFmTest('ode_euler', 200);
    const fmSgHeun100 = runSingleGaussianFmTest('ode_heun', 100);
    const fmSgHeun200 = runSingleGaussianFmTest('ode_heun', 200);

    const fmSgEulerRatio = fmSgEuler100.maxErrAcrossTaus / fmSgEuler200.maxErrAcrossTaus;
    const fmSgHeunRatio = fmSgHeun100.maxErrAcrossTaus / fmSgHeun200.maxErrAcrossTaus;

    results.fmSingleGaussianBenchmark = {
      eulerMaxErrN100: fmSgEuler100.maxErrAcrossTaus,
      eulerMaxErrN200: fmSgEuler200.maxErrAcrossTaus,
      eulerOrderRatio: Number(fmSgEulerRatio.toFixed(3)),
      heunMaxErrN100: fmSgHeun100.maxErrAcrossTaus,
      heunMaxErrN200: fmSgHeun200.maxErrAcrossTaus,
      heunOrderRatio: Number(fmSgHeunRatio.toFixed(3))
    };

    assert(
      Number.isFinite(fmSgEulerRatio) &&
        Number.isFinite(fmSgHeunRatio) &&
        fmSgEulerRatio > 1.9 &&
        fmSgEulerRatio < 2.12 &&
        fmSgHeunRatio > 3.85 &&
        fmSgHeunRatio < 4.2 &&
        fmSgHeun100.maxErrAcrossTaus < 1e-4,
      `Single-Gaussian Flow Matching benchmark across tau in {0.25, 0.5, 0.75, 1.0}: Euler exhibits 1st-order ratio (${fmSgEulerRatio.toFixed(
        2
      )}x) and Heun exhibits 2nd-order ratio (${fmSgHeunRatio.toFixed(
        2
      )}x, max err at N=100 = ${fmSgHeun100.maxErrAcrossTaus.toExponential(2)})`
    );

    // =========================================================================
    // 13. Independent N(0, I_2) -> N(0, I_2) Flow Matching Contraction Benchmark (mu = 0, sigma = 1)
    //     Verify q_tau = (1-tau)^2 + tau^2 reaches q_{0.5} = 0.5 at tau = 0.5,
    //     and exact ODE trajectory contracts to Y_{0.5} = z / sqrt(2) before returning to Y_1 = z.
    // =========================================================================
    const zeroMu = { x: 0.0, y: 0.0 };
    const unitSigma = 1.0;
    const zeroCenter = [{ index: 0, x: 0.0, y: 0.0, angle: 0.0 }];
    const qAtHalf = fm.componentVarianceQ(0.5, unitSigma);
    const exactHalf = fm.singleGaussianExactTrajectoryFM(zInit, 0.5, zeroMu, unitSigma);
    const exactOne = fm.singleGaussianExactTrajectoryFM(zInit, 1.0, zeroMu, unitSigma);

    const trUnitHeun = fm.simulateFlowMatchingOdeTrajectory({
      solverType: 'ode_heun',
      numSteps: 100,
      numParticles: 1,
      numComponents: 1,
      componentStd: unitSigma,
      customCenters: zeroCenter,
      initialCoords: zInitBuf
    });
    const numHalfFrame = trUnitHeun.frames[50]; // i = 50 => g = 50 => tau = 0.5
    const numOneFrame = trUnitHeun.frames[0]; // i = 0 => g = 100 => tau = 1.0
    const errHalf = Math.hypot(numHalfFrame[0] - zInit.x / Math.SQRT2, numHalfFrame[1] - zInit.y / Math.SQRT2);
    const errOne = Math.hypot(numOneFrame[0] - zInit.x, numOneFrame[1] - zInit.y);

    results.fmUnitGaussianContractionBenchmark = {
      qAtHalf,
      theoreticalScaleAtHalf: Number((1.0 / Math.SQRT2).toFixed(6)),
      heunErrAtHalfN100: errHalf,
      heunErrAtOneN100: errOne
    };

    assert(
      approx(qAtHalf, 0.5, 1e-15) &&
        approx(exactHalf.x, zInit.x / Math.SQRT2, 1e-15) &&
        approx(exactHalf.y, zInit.y / Math.SQRT2, 1e-15) &&
        approx(exactOne.x, zInit.x, 1e-15) &&
        approx(exactOne.y, zInit.y, 1e-15) &&
        errHalf < 1e-4 &&
        errOne < 1e-4,
      `Independent N(0,I_2) -> N(0,I_2) FM benchmark: q_{0.5} = 0.5 and ODE trajectory contracts to z/sqrt(2) at tau=0.5 (Heun err=${errHalf.toExponential(
        2
      )}) before expanding back to z at tau=1 (Heun err=${errOne.toExponential(2)})`
    );

    // =========================================================================
    // 14. Empirical Flow Matching ODE Step Sweep Across N in {10, 20, 50, 100, 250, 500, 1000}
    // =========================================================================
    let allFmFinite = true;
    for (const N of [10, 20, 50, 100, 250, 500, 1000]) {
      const numP = N === 1000 ? 400 : 1000;
      const trFmEuler = fm.simulateFlowMatchingOdeTrajectory({
        solverType: 'ode_euler',
        numSteps: N,
        numParticles: numP,
        numComponents: 8,
        initSeed: 101
      });
      const trFmHeun = fm.simulateFlowMatchingOdeTrajectory({
        solverType: 'ode_heun',
        numSteps: N,
        numParticles: numP,
        numComponents: 8,
        initSeed: 101
      });

      if (!allFramesFinite(trFmEuler) || !allFramesFinite(trFmHeun)) {
        allFmFinite = false;
      }

      results.flowMatchingStepSweep.push({
        N,
        numParticles: numP,
        fmEulerWithinStd: Number(trFmEuler.finalDiagnostics.withinStdTrue.toFixed(4)),
        fmEulerCoordVar: Number(trFmEuler.finalDiagnostics.avgCoordVar.toFixed(4)),
        fmEulerOutOfBounds: trFmEuler.finalDiagnostics.outOfViewportCount,
        fmHeunWithinStd: Number(trFmHeun.finalDiagnostics.withinStdTrue.toFixed(4)),
        fmHeunCoordVar: Number(trFmHeun.finalDiagnostics.avgCoordVar.toFixed(4)),
        fmHeunOutOfBounds: trFmHeun.finalDiagnostics.outOfViewportCount
      });
    }

    assert(
      allFmFinite && allFramesFinite(fmCondA),
      'Zero NaN or Infinity coordinates across Flow Matching Conditional, FM ODE (Euler), and FM ODE (Heun) for all N in {10..1000}'
    );

    const fineFmHeunRow = results.flowMatchingStepSweep[4]; // N = 250
    assert(
      Math.abs(fineFmHeunRow.fmHeunWithinStd - 0.25) < 0.015 &&
        Math.abs(fineFmHeunRow.fmHeunCoordVar - 2.9425) < 0.08,
      `Flow Matching ODE (Heun, N=250) accurately recovers analytical target moments (proxy mode std = ${fineFmHeunRow.fmHeunWithinStd}, avg coord var = ${fineFmHeunRow.fmHeunCoordVar} vs target 2.9425)`
    );

    // =========================================================================
    // 15. Regression Test: Switching Between Exact p_1 Diffusion Initialization and Flow Matching,
    //     plus Independence of Marginal FM-ODE from Conditional Endpoint Resampling (fmDataSeed)
    // =========================================================================
    if (GAI.app && GAI.app.reverseSamplers) {
      const rev = GAI.app.reverseSamplers;
      const savedView = rev.state.viewMode;
      const savedInitMode = rev.state.initMode;
      const savedFmDataSeed = rev.state.fmDataSeed;
      const savedN = rev.state.numSteps;

      rev.setNumSteps(100);
      rev.setViewMode('compare_sde_ode', false);
      rev.setInitMode('exact_p1');

      const priorRef = samp.generateInitialParticles({
        numParticles: rev.state.numParticles,
        initSeed: rev.state.initSeed,
        initMode: 'prior',
        componentStd: rev.state.componentStd
      });
      const exactP1Ref = samp.generateInitialParticles({
        numParticles: rev.state.numParticles,
        initSeed: rev.state.initSeed,
        initMode: 'exact_p1',
        centers0: dist.getMixtureCenters(rev.state.numComponents, rev.state.radius),
        componentStd: rev.state.componentStd
      });

      const sdeExactTraj = rev._getTrajectory('reverse_sde');
      const odeExactTraj = rev._getTrajectory('ode_heun');
      const nDiff = sdeExactTraj.numSteps;
      const diffInDiffusionMode =
        maxCoordDifference(sdeExactTraj.frames[nDiff], exactP1Ref) === 0.0 &&
        maxCoordDifference(odeExactTraj.frames[nDiff], exactP1Ref) === 0.0 &&
        maxCoordDifference(sdeExactTraj.frames[nDiff], priorRef) > 1e-3;

      // Switch directly from exact_p1 diffusion mode to Flow Matching views
      rev.setViewMode('fm-ode', false);
      const fmOdeAfterSwitch = rev._getTrajectory('fm_heun');
      const fmCondAfterSwitch = rev._getTrajectory('fm_conditional');
      const nFm = fmOdeAfterSwitch.numSteps;
      const fmUsesPrior =
        rev._getEffectiveInitMode() === 'prior' &&
        maxCoordDifference(fmOdeAfterSwitch.frames[nFm], priorRef) === 0.0 &&
        maxCoordDifference(fmCondAfterSwitch.frames[nFm], priorRef) === 0.0;

      // Switch to Flow Matching vs VP Probability Flow ODE comparison while initMode is still 'exact_p1'
      rev.setViewMode('compare_fm_vs_vp_ode', false);
      const fmInComparison = rev._getTrajectory('fm_heun');
      const vpOdeInComparison = rev._getTrajectory('ode_heun');
      const nComp = fmInComparison.numSteps;
      const compSharesPrior =
        maxCoordDifference(fmInComparison.frames[nComp], priorRef) === 0.0 &&
        maxCoordDifference(vpOdeInComparison.frames[nComp], priorRef) === 0.0 &&
        maxCoordDifference(fmInComparison.frames[nComp], vpOdeInComparison.frames[nComp]) === 0.0;

      // Switch back to diffusion-only view and confirm exact_p1 is restored
      rev.setViewMode('compare_sde_ode', false);
      const sdeRestored = rev._getTrajectory('reverse_sde');
      const odeRestored = rev._getTrajectory('ode_heun');
      const nRest = sdeRestored.numSteps;
      const diffusionRestoresExactP1 =
        rev._getEffectiveInitMode() === 'exact_p1' &&
        maxCoordDifference(sdeRestored.frames[nRest], exactP1Ref) === 0.0 &&
        maxCoordDifference(odeRestored.frames[nRest], exactP1Ref) === 0.0;

      assert(
        diffInDiffusionMode && fmUsesPrior && compSharesPrior && diffusionRestoresExactP1,
        'Switching from exact_p1 diffusion initialization to Flow Matching guarantees N(0, I_2) initial particles for all FM views and FM-vs-VP comparisons while preserving exact_p1 for diffusion-only views'
      );

      // Verify changing Conditional FM data endpoints (fmDataSeed) changes conditional paths
      // while keeping initial Gaussian particles Z and Marginal FM-ODE trajectories strictly invariant
      rev.setViewMode('compare_fm_cond_vs_ode', false);
      rev.setFmDataSeed(3030);
      const condSeedA = rev._getTrajectory('fm_conditional');
      const fmOdeSeedA = rev._getTrajectory('fm_heun');

      rev.setFmDataSeed(3031);
      const condSeedB = rev._getTrajectory('fm_conditional');
      const fmOdeSeedB = rev._getTrajectory('fm_heun');
      const nCond = condSeedA.numSteps;

      const endpointResampleOk =
        maxCoordDifference(condSeedA.frames[nCond], condSeedB.frames[nCond]) === 0.0 &&
        maxCoordDifference(condSeedA.frames[0], condSeedB.frames[0]) > 0.5 &&
        maxCoordDifference(fmOdeSeedA.frames[0], fmOdeSeedB.frames[0]) === 0.0 &&
        maxCoordDifference(fmOdeSeedA.frames[Math.floor(nCond / 2)], fmOdeSeedB.frames[Math.floor(nCond / 2)]) === 0.0;

      assert(
        endpointResampleOk,
        'Resampling Conditional FM data endpoints (fmDataSeed) updates conditional paths while keeping initial Gaussian particles Z and Marginal FM-ODE trajectories strictly invariant'
      );

      // Restore previous UI state
      rev.setFmDataSeed(savedFmDataSeed);
      rev.setInitMode(savedInitMode);
      rev.setNumSteps(savedN);
      rev.setViewMode(savedView, false);
    }

    return results;
  }

  GAI.validation = {
    maxCoordDifference,
    allFramesFinite,
    runAll
  };
})(window);
