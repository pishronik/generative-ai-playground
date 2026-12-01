# HANDOFF.md — Technical Handoff Guide for Future Sessions

**Project:** Generative AI Playground — Mathematical Foundations of Generative AI  
**Status:** **Version 1.0 (Beta) — Frozen for Classroom Use** (awaiting academic review, classroom experience, and student feedback before new feature development)  
**Author & License:** Hossein Pishro-Nik, University of Massachusetts Amherst • MIT License (`LICENSE`)  
**Live Application:** [https://pishronik.github.io/generative-ai-playground/](https://pishronik.github.io/generative-ai-playground/)  
**GitHub Repository:** [https://github.com/pishronik/generative-ai-playground](https://github.com/pishronik/generative-ai-playground)  
**Student Guide PDF:** [`docs/Student_Guide.pdf`](docs/Student_Guide.pdf) (LaTeX source: [`docs/Student_Guide.tex`](docs/Student_Guide.tex))

---

## 1. Project Objectives & Current Implementation Status

Generative AI Playground is an interactive, zero-build, 100% offline-capable educational web laboratory for a graduate course on the mathematical foundations of diffusion models and flow matching. It uses **exact closed-form analytical score and velocity fields** on a 2D circular Gaussian mixture so students can directly inspect mathematical formulations, time conventions, stochastic vs. deterministic dynamics, and numerical solver discretization error without conflating them with neural network training error.

**Current Status (Complete & Verified for v1.0 Beta):**
- All **6 curriculum modules** implemented and active:
  - `01` Forward Diffusion (Variance-Preserving Gaussian marginal corruption)
  - `02` DDPM (Ho et al., 2020)
  - `03` DDIM (Song et al., 2021; continuous $\eta \in [0, 1]$)
  - `04` Reverse-Time VP-SDE (Euler-Maruyama)
  - `05` Probability Flow VP-ODE (Explicit Euler & Heun RK2)
  - `06` Flow Matching (Lipman et al., 2023; **Conditional Interpolation** & **Marginal ODE Generation** sub-modes, Explicit Euler & Heun RK2)
- All **8 synchronized side-by-side comparisons** active with context-aware default selection per module.
- **Simplified single-bar primary navigation** (`01`–`06`), Flow Matching–only sub-mode switcher (`#fm-submode-switcher`), context-sensitive simulation control panel, Dark Lab & Light Projector themes, fullscreen Presentation Mode, and locally bundled offline KaTeX (`vendor/katex/`).
- **8-page Graduate Student Guide** ([`docs/Student_Guide.pdf`](docs/Student_Guide.pdf)) synchronized with the current UI and figures.
- **Validation:** 37 / 37 automated mathematical & regression checks (`GAI.validation.runAll()`) and 37 / 37 UX/context-sensitivity checks pass offline and live on GitHub Pages.

---

## 2. Application Architecture & Important Source Files

The application uses plain HTML5, CSS3, ES6 JavaScript (IIFE modules attached to `window.GAI`), HTML5 Canvas, and locally bundled KaTeX. **There is no bundler, package manager, framework, or backend server**—`index.html` must always run directly over `file://` with zero network calls.

### Namespace Layout (`window.GAI`)
- `GAI.math`: Pure mathematical kernels (no DOM dependencies)
  - `js/math/prng.js` — Deterministic Mulberry32 PRNG and Box-Muller Gaussian sampler.
  - `js/math/schedules.js` — Continuous VP schedule $\bar{\alpha}(t) = \exp(-10t)$, $\beta(t) = 10$, SNR, and uniform $N$-step discrete schedule builder ($t_i = i/N$).
  - `js/math/distributions.js` — Circular 2D GMM ($K \in \{2,4,8\}, R=2.4, \sigma_0=0.25$), exact marginal $\log p_t(x)$, exact Stein score $s_t(x) = \nabla_x \log p_t(x)$, and theoretical average coordinate variance $V_{\mathrm{VP}}(t)$.
  - `js/math/samplers.js` — Tweedie predictors $(\hat{\varepsilon}, \hat{x}_0)$, DDPM, DDIM ($\eta \in [0, 1]$), Reverse-Time SDE (Euler-Maruyama), Probability Flow ODE (Explicit Euler & Heun RK2), initial particle generation (`prior` vs. `exact_p1`), and final-time quantitative diagnostics.
  - `js/math/flow_matching.js` — Conditional linear paths $Y_\tau = (1-\tau)Z + \tau X$, closed-form mixture marginal $p_\tau(y)$ with variance $q_\tau = (1-\tau)^2 + \tau^2\sigma_0^2$, log-sum-exp posterior responsibilities $r_k(y,\tau)$, exact marginal velocity $v_\tau(y) = \mathbb{E}[X - Z \mid Y_\tau = y]$, and FM ODE solvers (Explicit Euler & Heun RK2).
  - `js/math/validation.js` — Permanent 37-check in-browser mathematical & regression test suite (`GAI.validation.runAll()`).
- `GAI.viz`: Rendering and mathematical typesetting utilities
  - `js/viz/palette.js` — Perceptually distinct component color palettes and Dark Lab / Light Projector canvas tokens.
  - `js/viz/math_renderer.js` — Static (`renderStaticMath`) and cached dynamic (`renderDynamicLatex`, `latexToHTML`) KaTeX wrapper.
  - `js/viz/scatter_canvas.js` — High-DPI 2D scatter plot, 1σ/2σ contours, trajectory trails, 5-way vector field overlays, pinned particle inspector, and unclipped out-of-viewport reporting.
  - `js/viz/schedule_canvas.js` — Interactive continuous schedule scrubber for Module 01.
  - `js/viz/variance_canvas.js` — Interactive time-evolving average coordinate variance chart ($V_{\mathrm{VP}}(t)$ / $V_{\mathrm{FM}}(\tau)$).
- `GAI.modules` & Bootstrap
  - `js/modules/registry.js` — Central metadata registry for Modules `01`–`06`.
  - `js/modules/forward_diffusion.js` — Controller for Module `01` (Forward Diffusion).
  - `js/modules/reverse_samplers.js` — Unified controller for Modules `02`–`06` and all 8 side-by-side comparisons. Key UI synchronization methods: `setViewMode`, `_resolveActiveSamplers`, `_getDefaultComparisonForView`, `_getComparisonMeta`, `_getViewDisplayInfo`, `_ensureInitialCoords`, and `_syncInitAndResampleControls`.
  - `js/app.js` — Top module navigation bar (`selectModule`, `syncNavHighlightOnly`), theme switcher, Presentation Mode (`P`/`F`), and global keyboard shortcuts (`Space`, `R`, `←`/`→`).
- Markup, Styling & Docs
  - `index.html` — Single-page application shell, Beta/v1.0 pills, Student Guide link, Module 01 & Modules 02–06 workspaces, and collapsible Mathematical Foundations cards.
  - `css/styles.css` — CSS custom properties for Dark Lab & Light Projector themes, Presentation Mode rules, single-row stage header, and dual-pane alignment.
  - `vendor/katex/` — Official KaTeX CSS, JS, fonts, and MIT license (do not replace with CDN links).
  - `docs/Student_Guide.tex`, `docs/Student_Guide.pdf`, `docs/figures/fig_01..05_*.png` — Graduate Student Guide and embedded figures.
  - `tests/verify_offline_suite.py`, `tests/validation_report_v1.json` — Offline headless Chromium validation runner and recorded validation output.

---

## 3. Mathematical Assumptions & Key Design Decisions

Preserve these mathematical invariants in any future changes:

1. **Shared Target Mixture:** Equally weighted $K$-component 2D circular Gaussian mixture ($K \in \{2, 4, 8\}$, $R = 2.4$, $\sigma_0 = 0.25$, $\sigma_0^2 = 0.0625$, centered $\sum_k \mu_k = 0$, theoretical average coordinate variance $V(0) = \sigma_0^2 + R^2/2 = 2.9425$).
2. **Strict Time Conventions:**
   - Diffusion modules (`01`–`05`): diffusion time $t \in [0, 1]$ ($t = 0$ is data, $t = 1$ is noise), grid $t_i = i/N$, step size $h = 1/N > 0$.
   - Flow Matching (`06`): positive generation time $\tau \in [0, 1]$ ($\tau = 0$ is Gaussian noise $Z$, $\tau = 1$ is data $X$), synchronized with diffusion comparisons via $\tau = 1 - t_{\mathrm{diffusion}}$.
3. **Initialization Separation (Critical Regression Invariant):**
   - `reverse_samplers.js` maintains **two separate initial coordinate buffers**: `priorInitialCoords` ($\mathcal{N}(0, I_2)$) and `exactP1InitialCoords` ($p_1(x_1)$).
   - All Flow Matching views (`fm-conditional`, `fm-ode`, `compare_fm_cond_vs_ode`, `compare_fm_vs_vp_ode`, `compare_fm_euler_vs_heun`) **always** use `priorInitialCoords` ($\mathcal{N}(0, I_2)$). Switching from `exact_p1` diffusion to Flow Matching must never pass `exact_p1` particles to Flow Matching or to the VP pane in `compare_fm_vs_vp_ode`.
   - Diffusion-only views preserve the `Prior N(0, I_2)` vs. `Exact p_1(x_1)` toggle.
4. **Seed Separation (Critical Pedagogical Invariant):**
   - `initSeed`: initial noise coordinates $X_N$ / $Z$.
   - `reverseSeed`: stochastic step innovations $Z_i$ for DDPM, DDIM ($\eta > 0$), and Reverse-Time SDE. Deterministic solvers (DDIM $\eta=0$, PF-ODE, FM-ODE) must remain strictly invariant to `reverseSeed`.
   - `fmDataSeed`: target data endpoints $X^{(m)}$ for Conditional Flow Matching. Changing `fmDataSeed` must update Conditional FM straight paths while keeping initial $Z^{(m)}$ and Marginal FM-ODE trajectories bit-for-bit invariant.
5. **Exact Final-Step & Drift Accounting:**
   - DDPM and DDIM inject zero noise on the final step $i = 1 \to 0$ ($\tilde{\beta}_1 = 0$).
   - Reverse-Time SDE injects full Euler-Maruyama noise $\sqrt{10h}\,Z_1$ on $i = 1 \to 0$; at terminal state $i = 0$, `stepTelemetry[0].injectedNoiseStd === 0.0` (no subsequent transition) while `lastStepInjectedStd === Math.sqrt(10h)`.
   - Probability Flow ODE velocity carries the exact factor of $\frac{1}{2}$ on the score term ($5x + 5s_t(x)$ vs. Reverse-Time SDE positive generation-time drift $5x + 10s_t(x)$).
   - Score/velocity evaluations are tracked honestly as **NFE** (diffusion) and **VFE** (Flow Matching): Explicit Euler = 1/step, Heun RK2 = 2/step, Conditional FM = 0 VFE (analytic pairing).
6. **No Silent Numerical Clipping:** Coarse-step instabilities (e.g., VP PF-ODE Heun at $N = 10$ near stiff $t = 0$) are reported transparently in canvas notes and diagnostics rather than silently clipped.

---

## 4. Development & Testing Procedures

1. **Manual Local Run:** Open `index.html` directly in Chrome, Firefox, Edge, or Safari over `file://`.
2. **In-Browser Validation:** Open browser DevTools console (`F12`) and run `GAI.validation.runAll()`. Confirm `37` passed, `0` failed.
3. **Automated Offline Verification Suite:**
   ```bash
   python tests/verify_offline_suite.py
   ```
   Launches headless Chrome over `file://`, enforces offline network emulation (`Network.emulateNetworkConditions(offline=True)`), executes `GAI.validation.runAll()`, verifies `0` `.katex-error` nodes, and updates `tests/validation_report_v1.json`.
   *(Note: requires Google Chrome installed at `C:\Program Files\Google\Chrome\Application\chrome.exe`, or edit `CHROME_PATH` in `tests/verify_offline_suite.py`.)*
4. **Recompiling the Student Guide PDF** (only if `docs/Student_Guide.tex` or `docs/figures/*.png` changes):
   ```bash
   cd docs
   pdflatex -interaction=nonstopmode Student_Guide.tex
   pdflatex -interaction=nonstopmode Student_Guide.tex
   ```
   Remove `.aux`, `.log`, and `.out` afterward so no build artifacts are committed.
5. **Visual QA Checklist (when editing UI/CSS):** Verify all 6 standalone modules (including both Flow Matching sub-modes), all 8 side-by-side comparisons, Dark Lab theme, Light Projector theme, and Presentation Mode (`P`), checking single-row stage headers, dual-pane alignment, and zero `.katex-error` nodes.

---

## 5. GitHub Repository & Deployment Workflow

- **Repository:** `https://github.com/pishronik/generative-ai-playground` (public, MIT License, default branch `main`).
- **GitHub Pages:** Deploys automatically from the root `/` of branch `main` with `.nojekyll` enabled to `https://pishronik.github.io/generative-ai-playground/`.
- **Publishing an Update:**
  1. Verify locally with `python tests/verify_offline_suite.py` (37 / 37 pass).
  2. Commit and push to `main`:
     ```bash
     git add -A
     git commit -m "Clear description of change"
     git push origin main
     ```
  3. If `docs/Student_Guide.pdf` changed and a GitHub Release exists (currently `v1.0.0`), refresh the release asset:
     ```bash
     gh release upload v1.0.0 docs/Student_Guide.pdf --clobber --repo pishronik/generative-ai-playground
     ```
  4. Confirm GitHub Pages build reaches `status: "built"` for the latest commit and verify the live URL in a clean unauthenticated browser session (checking `GAI.validation.runAll()` and HTTP 200 on `docs/Student_Guide.pdf`).
- **Permanent External Backups:** Stored outside the repository in Dropbox (`../Generative-AI-Playground-Backups/`). Do not store ZIP backups inside the Git repository.

---

## 6. Known Limitations & Unresolved Issues

- **Unresolved Bugs:** None known in Version 1.0 (Beta). All 37 mathematical checks and 37 UX/context-sensitivity checks pass offline and live.
- **Intentional Pedagogical / Mathematical Limitations (Documented in UI & Student Guide):**
  1. **Exact Analytical Fields vs. Neural Approximations:** Vector fields are exact closed-form analytical expressions rather than trained neural networks $s_\theta, v_\theta$.
  2. **Benchmark-Specific Step-Count Comparisons:** Coarse-step advantages of Flow Matching Heun over VP PF-ODE Heun reflect the unrescaled exponential VP schedule $\bar{\alpha}(t) = e^{-10t}$ on uniform $t_i = i/N$ grids vs. linear conditional paths on this 2D Gaussian mixture, not a general ranking across high-dimensional data or time-rescaled diffusion schedules.
  3. **Coupled Marginal Paths vs. Autonomous Sample Paths:** Module `01` ($x_t = \sqrt{\bar{\alpha}(t)}x_0 + \sqrt{1-\bar{\alpha}(t)}\varepsilon$) and Module `06` Conditional Interpolation ($Y_\tau = (1-\tau)Z + \tau X$) require paired endpoints and are not autonomous generative trajectories.
  4. **Independent Coupling vs. Optimal Transport:** Linear conditional paths under independent coupling $(Z, X) \sim \mathcal{N}(0, I_2) \times p_{\mathrm{data}}$ yield curved marginal ODE flows (including mid-time contraction for $\mathcal{N}(0, I_2) \to \mathcal{N}(0, I_2)$) rather than Wasserstein-2 optimal transport geodesics.
  5. **Empirical Metrics:** Within-mode spread $\hat{\sigma}_{\text{within}}$ uses Voronoi nearest-mode assignment and carries $\mathcal{O}(1/\sqrt{M})$ Monte Carlo variability.
  6. **Coarse-Step Stiffness:** At $N = 10$ ($h = 0.1$), VP PF-ODE Heun's Stage 2 evaluation at $t = 0$ exceeds the explicit stability boundary on outlier particles due to $\sigma_0^2 = 0.0625$ stiffness; this is displayed transparently as a pedagogical feature.

---

## 7. Potential Future Improvements *(Not Currently Approved — Deferred Until Post-Classroom Review)*

> **Important:** Version 1.0 (Beta) is frozen for classroom use. Do **not** implement any of the items below unless explicitly requested after academic review and student feedback.

- Optional comparison of alternative diffusion noise schedules (e.g., cosine or time-rescaled VP schedules) to illustrate how schedule parameterization affects coarse-step stiffness.
- Optional minibatch optimal-transport coupling vs. independent coupling demonstration in Flow Matching to contrast curved vs. straighter marginal ODE trajectories.
- Optional synthetic score/velocity perturbation mode (controlled bias/noise added to analytical $s_t$ or $v_\tau$) to bridge exact analytical dynamics and imperfect neural network training.
- Optional higher-order ODE integrators (e.g., RK4 or DPM-Solver++) or adaptive step-size comparison.
- Additional 2D target geometries beyond circular Gaussian mixtures (e.g., anisotropic or unequal-weight Gaussian mixtures that preserve closed-form scores/velocities).
- Accessibility and narrow-screen/tablet responsive polish informed by classroom and student feedback.
