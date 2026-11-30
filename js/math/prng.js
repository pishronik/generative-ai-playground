/**
 * Generative AI Playground
 * Module: js/math/prng.js
 *
 * Deterministic Pseudo-Random Number Generator (Mulberry32) and
 * exact Box-Muller standard normal sampler for reproducible scientific simulations.
 */

(function (global) {
  'use strict';

  const GAI = (global.GAI = global.GAI || {});
  GAI.math = GAI.math || {};

  /**
   * Hash an arbitrary string or numeric seed into an unsigned 32-bit integer.
   * Uses MurmurHash3-style avalanche mixing so adjacent integer seeds (e.g. 42, 43)
   * produce completely uncorrelated streams.
   *
   * @param {number|string} seedInput
   * @returns {number} Unsigned 32-bit integer state
   */
  function hashSeed(seedInput) {
    const str = String(seedInput ?? '42').trim() || '42';
    let h = 2166136261 >>> 0;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    h ^= h >>> 16;
    h = Math.imul(h, 0x85ebca6b);
    h ^= h >>> 13;
    h = Math.imul(h, 0xc2b2ae35);
    h ^= h >>> 16;
    return (h >>> 0) || 0x6d2b79f5;
  }

  /**
   * Create a deterministic PRNG instance using Mulberry32.
   * Provides uniform random numbers in (0, 1) and standard normal samples via Box-Muller.
   *
   * @param {number|string} seed
   */
  function createPRNG(seed) {
    let state = hashSeed(seed);
    let spareNormal = null;
    let hasSpare = false;

    /**
     * Draw a uniform random float in [0, 1).
     * @returns {number}
     */
    function nextUniform() {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }

    /**
     * Draw a uniform random float strictly inside (0, 1) to avoid log(0) in Box-Muller.
     * @returns {number}
     */
    function nextUniformOpen() {
      let u = nextUniform();
      while (u <= 1e-12 || u >= 1.0) {
        u = nextUniform();
      }
      return u;
    }

    /**
     * Draw an independent sample from the 1D standard normal distribution N(0, 1)
     * using the polar/trigonometric Box-Muller transform.
     *
     * @returns {number}
     */
    function nextGaussian() {
      if (hasSpare) {
        hasSpare = false;
        return spareNormal;
      }
      const u1 = nextUniformOpen();
      const u2 = nextUniform();
      const radius = Math.sqrt(-2.0 * Math.log(u1));
      const theta = 2.0 * Math.PI * u2;
      spareNormal = radius * Math.sin(theta);
      hasSpare = true;
      return radius * Math.cos(theta);
    }

    /**
     * Draw a 2D isotropic standard normal vector epsilon ~ N(0, I_2).
     * Always consumes one Box-Muller pair deterministically.
     *
     * @returns {{x: number, y: number}}
     */
    function nextGaussian2D() {
      const u1 = nextUniformOpen();
      const u2 = nextUniform();
      const radius = Math.sqrt(-2.0 * Math.log(u1));
      const theta = 2.0 * Math.PI * u2;
      return {
        x: radius * Math.cos(theta),
        y: radius * Math.sin(theta)
      };
    }

    /**
     * Draw a random integer in [0, maxExclusive - 1].
     * @param {number} maxExclusive
     * @returns {number}
     */
    function nextInt(maxExclusive) {
      return Math.floor(nextUniform() * maxExclusive);
    }

    return {
      seed,
      nextUniform,
      nextGaussian,
      nextGaussian2D,
      nextInt
    };
  }

  GAI.math.hashSeed = hashSeed;
  GAI.math.createPRNG = createPRNG;
})(window);
