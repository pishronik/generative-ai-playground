# Changelog

All notable changes to **Generative AI Playground** are documented in this file.

## [1.0.0 Beta] — 2026-11-30

### Interface Simplification, Beta Designation & Public Resource Refinements
- **Beta Release Designation:** Added subtle theme-compatible `Beta` badge next to the application title and in the footer About section, retained version `v1.0`, added the beta notice to the About section and `README.md`, and updated the GitHub repository description.
- **Simplified Single-Bar Navigation:** Removed the redundant secondary module bar below the primary navigation bar so the top module bar (`01`–`06`) serves as the single mechanism for switching between mathematical modules.
- **Flow Matching Sub-Mode Switcher:** Retained a context-specific selector in standalone Module 06 views to switch between **Conditional Interpolation** and **Marginal ODE Generation**.
- **Context-Aware Side-by-Side Comparisons:** Preserved all 8 side-by-side comparison views while automatically defaulting the selector to the comparison most relevant to the active module, paired with an explicit `MODULE VIEW` / `SIDE-BY-SIDE` context pill and synchronized **Compare** / **← Exit to [Module]** button.
- **Context-Sensitive Simulation Control Panel:** Updated the right-hand control panel to show only parameters, solvers, resampling actions, telemetry cards, and vector field overlays applicable to the active module or side-by-side comparison. Recovered vertical space was allocated to enlarging the 2D visualization stage.
- **Streamlined Public Documentation:** Standardized public-facing documentation around the interactive application and the 8-page Graduate Student Guide ([`docs/Student_Guide.pdf`](docs/Student_Guide.pdf)), updated Student Guide interface references and embedded Figures 1–5 to match the revised interface, and added [`HANDOFF.md`](HANDOFF.md) for future maintenance sessions.
- **Validation:** Confirmed **37 / 37** offline mathematical and regression checks (`GAI.validation.runAll()`, `tests/verify_offline_suite.py`) and **37 / 37** UX/context-sensitivity checks across all 6 modules and all 8 comparison views, with zero KaTeX rendering errors both offline and live on GitHub Pages.

### Initial Public Release (Version 1.0)
- **Author & Attribution:** Hossein Pishro-Nik, University of Massachusetts Amherst (MIT License).
- **Complete 6-Module Graduate Curriculum:**
  - **Module 01 — Forward Diffusion:** Continuous-time Variance-Preserving (VP) Gaussian marginal corruption $x_t = \sqrt{\bar{\alpha}(t)}x_0 + \sqrt{1 - \bar{\alpha}(t)}\varepsilon$ ($\bar{\alpha}(t) = \exp(-10t), t \in [0, 1]$) on circular 2D Gaussian mixtures ($K \in \{2, 4, 8\}, R = 2.4, \sigma_0 = 0.25$), with exact analytical time-marginals $p_t(x)$, schedule SNR crossover ($t^* = \frac{\ln 2}{10} \approx 0.0693$), interactive schedule scrubbing chart, and single-particle reparameterization inspector.
  - **Module 02 — DDPM:** Discretized reverse-time stochastic ancestral Markov chain using exact analytical Stein scores $s_t(x) = \nabla_x \log p_t(x)$, Tweedie predictors $(\hat{\varepsilon}, \hat{x}_0)$, and posterior variance $\tilde{\beta}_i$.
  - **Module 03 — DDIM:** Reverse transition family parameterized by $\eta \in [0, 1]$ ($\sigma_i = \eta\sqrt{\tilde{\beta}_i}$), continuously interpolating between deterministic DDIM ($\eta = 0$) and DDPM ($\eta = 1$).
  - **Module 04 — Reverse-Time VP-SDE:** Continuous-time reverse diffusion $\mathrm{d}X_t = [-5X_t - 10s_t(X_t)]\mathrm{d}t + \sqrt{10}\mathrm{d}\bar{W}_t$ integrated backward from $t = 1$ to $t = 0$ via Euler-Maruyama with positive step size $h = t_i - t_{i-1} = 1/N > 0$ and full final-interval diffusion $\sqrt{10h}\,Z_1$.
  - **Module 05 — Probability Flow VP-ODE:** Deterministic score-based continuous normalizing flow $\mathrm{d}X_t/\mathrm{d}t = -5X_t - 5s_t(X_t)$ sharing identical theoretical one-time marginals $p_t(x)$ with the VP-SDE, integrated via Explicit Euler (1 NFE/step) or Heun RK2 (2 NFE/step).
  - **Module 06 — Flow Matching:** Positive generation-time ($\tau \in [0, 1]$) conditional linear interpolation paths $Y_\tau = (1-\tau)Z + \tau X$ under independent coupling $(Z, X) \sim \mathcal{N}(0, I_2) \times p_{\mathrm{data}}$, closed-form posterior responsibilities $r_k(y, \tau)$, and exact marginal velocity field $v_\tau(y) = \mathbb{E}[X - Z \mid Y_\tau = y]$ integrated via Explicit Euler (1 VFE/step) or Heun RK2 (2 VFE/step).
- **Eight Synchronized Side-by-Side Comparison Views:**
  1. DDPM vs. DDIM (Adjustable $\eta \in [0, 1]$)
  2. Reverse-Time SDE vs. Probability Flow ODE
  3. DDPM vs. Reverse-Time SDE
  4. Deterministic DDIM ($\eta = 0$) vs. Probability Flow ODE
  5. PF-ODE: Explicit Euler vs. Heun (RK2)
  6. Flow Matching: Conditional Path vs. Marginal ODE
  7. Flow Matching ODE vs. VP Probability Flow ODE
  8. Flow Matching ODE: Explicit Euler vs. Heun (RK2)
- **Mathematical Consistency & Initialization Safeguards:**
  - Enforced strict separation between standard Gaussian prior initial particles (`priorInitialCoords`, $\mathcal{N}(0, I_2)$) and exact VP terminal marginal initial particles (`exactP1InitialCoords`, $p_1(x_1)$) so Flow Matching views and FM-vs-VP comparisons always use $\mathcal{N}(0, I_2)$ initial particles while diffusion-only views preserve the `Exact p_1(x_1)` option.
  - Separated reverse diffusion innovation resampling (`reverseSeed`, $Z_i$) from Conditional Flow Matching paired endpoint resampling (`fmDataSeed`, $X^{(m)}$), demonstrating that Marginal Flow Matching ODE trajectories are strictly invariant to conditional endpoint resampling.
- **Bundled Offline KaTeX & Classroom Presentation Features:**
  - Bundled official KaTeX distribution locally in `vendor/katex/` with cached dynamic rendering (`js/viz/math_renderer.js`), Dark Lab and Light Projector themes, and fullscreen Presentation Mode.
- **Documentation & Reproducible Validation Suite:**
  - Added 37-check in-browser mathematical validation suite (`GAI.validation.runAll()` in `js/math/validation.js`) and offline headless verification runner (`tests/verify_offline_suite.py`, `tests/validation_report_v1.json`).
  - Published [`docs/Student_Guide.pdf`](docs/Student_Guide.pdf) (`docs/Student_Guide.tex`).
