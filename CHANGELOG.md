# Changelog

All notable changes to **Generative AI Playground** are documented in this file.

## [1.0.0] — 2026-11-30

### Initial Public Release (Version 1.0)
- **Author & Attribution:** Hossein Pishro-Nik, University of Massachusetts Amherst.
- **Complete 6-Module Graduate Curriculum:**
  - **Module 01 — Forward Diffusion:** Continuous-time Variance-Preserving (VP) Gaussian marginal corruption $x_t = \sqrt{\bar{\alpha}(t)}x_0 + \sqrt{1 - \bar{\alpha}(t)}\varepsilon$ ($\bar{\alpha}(t) = \exp(-10t), t \in [0, 1]$) on circular 2D Gaussian mixtures ($K \in \{2, 4, 8\}, R = 2.4, \sigma_0 = 0.25$), with exact analytical time-marginals $p_t(x)$, schedule SNR crossover ($t^* = \frac{\ln 2}{10} \approx 0.0693$), interactive schedule scrubbing chart, and single-particle reparameterization inspector.
  - **Module 02 — DDPM:** Discretized reverse-time stochastic ancestral Markov chain using exact analytical Stein scores $s_t(x) = \nabla_x \log p_t(x)$, Tweedie predictors $(\hat{\varepsilon}, \hat{x}_0)$, and posterior variance $\tilde{\beta}_i$.
  - **Module 03 — DDIM:** Reverse transition family parameterized by $\eta \in [0, 1]$ ($\sigma_i = \eta\sqrt{\tilde{\beta}_i}$), continuously interpolating between deterministic DDIM ($\eta = 0$) and DDPM ($\eta = 1$).
  - **Module 04 — Reverse-Time VP-SDE:** Continuous-time reverse diffusion $\mathrm{d}X_t = [-5X_t - 10s_t(X_t)]\mathrm{d}t + \sqrt{10}\mathrm{d}\bar{W}_t$ integrated backward from $t = 1$ to $t = 0$ via Euler-Maruyama with positive step size $h = t_i - t_{i-1} = 1/N > 0$ and full final-interval diffusion $\sqrt{10h}\,Z_1$.
  - **Module 05 — Probability Flow VP-ODE:** Deterministic score-based continuous normalizing flow $\mathrm{d}X_t/\mathrm{d}t = -5X_t - 5s_t(X_t)$ sharing identical theoretical one-time marginals $p_t(x)$ with the VP-SDE, integrated via Explicit Euler (1 NFE/step) or Heun RK2 (2 NFE/step).
  - **Module 06 — Flow Matching:** Positive generation-time ($\tau \in [0, 1]$) conditional linear interpolation paths $Y_\tau = (1-\tau)Z + \tau X$ under independent coupling $(Z, X) \sim \mathcal{N}(0, I_2) \times p_{\mathrm{data}}$, closed-form posterior responsibilities $r_k(y, \tau)$, and exact marginal velocity field $v_\tau(y) = \mathbb{E}[X - Z \mid Y_\tau = y]$ integrated via Explicit Euler (1 VFE/step) or Heun RK2 (2 VFE/step).
- **Eight Synchronized Side-by-Side Comparison Views:**
  1. Flow Matching: Conditional Path vs. Marginal ODE
  2. Flow Matching ODE vs. VP Probability Flow ODE
  3. Flow Matching ODE: Explicit Euler vs. Heun (RK2)
  4. Reverse-Time SDE vs. Probability Flow ODE
  5. DDPM vs. Reverse-Time SDE
  6. Deterministic DDIM ($\eta = 0$) vs. Probability Flow ODE
  7. PF-ODE: Explicit Euler vs. Heun (RK2)
  8. DDPM vs. DDIM (Adjustable $\eta \in [0, 1]$)
- **Mathematical Consistency & Initialization Safeguards:**
  - Enforced strict separation between standard Gaussian prior initial particles (`priorInitialCoords`, $\mathcal{N}(0, I_2)$) and exact VP terminal marginal initial particles (`exactP1InitialCoords`, $p_1(x_1)$) so Flow Matching views and FM-vs-VP comparisons always use $\mathcal{N}(0, I_2)$ initial particles while diffusion-only views preserve the `Exact p_1(x_1)` option.
  - Separated reverse diffusion innovation resampling (`reverseSeed`, $Z_i$) from Conditional Flow Matching paired endpoint resampling (`fmDataSeed`, $X^{(m)}$), demonstrating that Marginal Flow Matching ODE trajectories are strictly invariant to conditional endpoint resampling.
- **Bundled Offline KaTeX & Classroom Presentation Features:**
  - Bundled official KaTeX distribution locally in `vendor/katex/` with cached dynamic rendering (`js/viz/math_renderer.js`), Dark Lab and Light Projector themes, and fullscreen Presentation Mode.
- **Documentation & Reproducible Validation Suite:**
  - Added 37-check in-browser mathematical validation suite (`GAI.validation.runAll()` in `js/math/validation.js`) and offline headless verification runner (`tests/verify_offline_suite.py`, `tests/validation_report_v1.json`).
  - Published [`docs/Student_Guide.pdf`](docs/Student_Guide.pdf) (`docs/Student_Guide.tex`) and [`docs/Instructor_Guide.pdf`](docs/Instructor_Guide.pdf) (`docs/Instructor_Guide.tex`).
