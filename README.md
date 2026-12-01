# Generative AI Playground

**Mathematical Foundations of Generative AI — Version 1.0 (Beta)**  
**Author:** Hossein Pishro-Nik • University of Massachusetts Amherst

> This educational resource is currently in beta. Feedback and suggestions for improvement are welcome.

- **Live Web Application (GitHub Pages):** [https://pishronik.github.io/generative-ai-playground/](https://pishronik.github.io/generative-ai-playground/)
- **GitHub Source Repository:** [https://github.com/pishronik/generative-ai-playground](https://github.com/pishronik/generative-ai-playground)
- **Graduate Student Guide (PDF, 8 pages):** [`docs/Student_Guide.pdf`](docs/Student_Guide.pdf) (LaTeX source: [`docs/Student_Guide.tex`](docs/Student_Guide.tex))

Designed for both classroom projector demonstrations and individual graduate-level mathematical exploration, **Generative AI Playground** is built with **plain HTML5, CSS3, JavaScript, HTML Canvas, and a locally bundled KaTeX distribution**—requiring **no build tools, no server, and no internet connection at runtime**.

---

## How to Run the Application

### Option 1: Online via GitHub Pages (Zero Setup)
Open **[https://pishronik.github.io/generative-ai-playground/](https://pishronik.github.io/generative-ai-playground/)** in any modern browser (Chrome, Firefox, Edge, or Safari). Students and instructors do **not** need a GitHub account or login.

### Option 2: Offline Local Execution (`file://`)
1. Clone or download this repository to your computer:
   ```text
   generative-ai-playground/
   ```
2. Double-click **`index.html`** (or right-click `index.html` and choose **Open with** → Chrome, Edge, Firefox, or Safari).
3. The application runs immediately over the `file://` protocol with zero installation, zero build process, and 100% offline mathematical typesetting via `vendor/katex/`.

---

## Complete 6-Module Course Curriculum (Version 1.0)

All six modules compute **exact analytical Stein score fields** $s_t(x) = \nabla_x \log p_t(x)$ and **exact closed-form marginal velocity fields** $v_\tau(y) = \mathbb{E}[X - Z \mid Y_\tau = y]$ on a 2D circular Gaussian mixture ($K \in \{2, 4, 8\}$ modes, radius $R = 2.4$, component standard deviation $\sigma_0 = 0.25$) rather than trained neural network approximations, isolating the mathematical formulations and numerical discretization schemes:

| Module | Topic | Governing Equation | Status |
| :---: | :--- | :--- | :---: |
| **01** | **Forward Diffusion** | $x_t = \sqrt{\bar{\alpha}(t)}\,x_0 + \sqrt{1 - \bar{\alpha}(t)}\,\varepsilon, \quad \bar{\alpha}(t) = e^{-10t}, \quad t \in [0, 1]$ | **Active (v1.0)** |
| **02** | **DDPM** (Ho et al., 2020) | $x_{i-1} = \frac{1}{\sqrt{\alpha_i}}\!\left(x_i - \frac{\beta_i}{\sqrt{1-\bar{\alpha}_i}}\hat{\varepsilon}(x_i, t_i)\right) + \sqrt{\tilde{\beta}_i}\,z_i$ | **Active (v1.0)** |
| **03** | **DDIM** (Song et al., 2021) | $x_{i-1} = \sqrt{\bar{\alpha}_{i-1}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{i-1} - \sigma_i^2}\,\hat{\varepsilon} + \sigma_i z_i, \quad \sigma_i = \eta\sqrt{\tilde{\beta}_i}$ | **Active (v1.0)** |
| **04** | **Reverse-Time SDE** | $\mathrm{d}X_t = \left[-5X_t - 10 s_t(X_t)\right]\mathrm{d}t + \sqrt{10}\,\mathrm{d}\bar{W}_t$ (Euler-Maruyama) | **Active (v1.0)** |
| **05** | **Probability Flow ODE** | $\frac{\mathrm{d}X_t}{\mathrm{d}t} = -5X_t - 5 s_t(X_t)$ (Explicit Euler & Heun RK2) | **Active (v1.0)** |
| **06** | **Flow Matching** (Lipman et al., 2023) | $Y_\tau = (1-\tau)Z + \tau X, \quad \frac{\mathrm{d}Y_\tau}{\mathrm{d}\tau} = v_\tau(Y_\tau) = \mathbb{E}[X - Z \mid Y_\tau]$ | **Active (v1.0)** |

### Interface Design & Context-Sensitive Controls
- **Single Primary Navigation:** The top module bar switches cleanly across all six modules (`01`–`06`). In **Module 06 (Flow Matching)**, a dedicated context-specific selector switches between **Conditional Interpolation** and **Marginal ODE Generation**.
- **Context-Sensitive Simulation Controls:** The right-hand control panel adapts to the active module or comparison pair—displaying only applicable parameters (such as the ODE numerical solver in ODE views, DDIM stochasticity $\eta$ in DDIM views, Reverse Noise resampling in stochastic diffusion views, and Paired Data Endpoints resampling in Conditional Flow Matching views) alongside context-filtered vector field overlays.
- **Synchronized Side-by-Side Comparisons:** All eight comparisons remain accessible from the **Side-by-Side** selector, which automatically defaults to the comparison most relevant to the active module and provides an explicit **Compare** / **← Exit** toggle.

### Eight Synchronized Side-by-Side Classroom Comparisons
1. **DDPM vs. DDIM (Adjustable $\eta \in [0, 1]$)** (`compare_ddpm_ddim`)
2. **Reverse-Time SDE vs. Probability Flow ODE** (`compare_sde_ode`)
3. **DDPM vs. Reverse-Time SDE** (`compare_ddpm_sde`)
4. **Deterministic DDIM ($\eta = 0$) vs. Probability Flow ODE** (`compare_ddim_ode`)
5. **PF-ODE: Explicit Euler (1 NFE/step) vs. Heun RK2 (2 NFE/step)** (`compare_ode_euler_heun`)
6. **Flow Matching: Conditional Path vs. Marginal ODE** (`compare_fm_cond_vs_ode`)
7. **Flow Matching ODE vs. VP Probability Flow ODE** (`compare_fm_vs_vp_ode`, synchronized via $\tau = 1 - t_{\mathrm{diffusion}}$)
8. **Flow Matching ODE: Explicit Euler (1 VFE/step) vs. Heun RK2 (2 VFE/step)** (`compare_fm_euler_vs_heun`)

---

## Student Guide (PDF & LaTeX)

- **[`docs/Student_Guide.pdf`](docs/Student_Guide.pdf) (8 Pages):** Self-contained mathematical overview of all six modules, control reference, keyboard shortcuts, seven structured interactive experiments with expected observations and conceptual study questions, and key theoretical distinctions.

---

## Reproducible Mathematical & Browser Validation Suite

To run the automated mathematical and numerical validation suite in-browser at any time, open the browser Developer Tools Console (`F12`) and execute:

```javascript
GAI.validation.runAll()
```

Or run the automated offline headless browser test suite from a terminal:

```bash
python tests/verify_offline_suite.py
```

All **37 mathematical validation checks** pass (`tests/validation_report_v1.json`), covering analytical score gradients vs. finite differences, discrete schedules ($N \in \{10 \dots 1000\}$), SDE drift signs and final-interval innovation $\sqrt{10h}\,Z_1$, the factor of $\frac{1}{2}$ in the PF-ODE velocity, Heun RK2 two-stage time evaluations, stationary $\mathcal{N}(0, I_2)$ and analytical ODE convergence benchmarks, Flow Matching endpoint velocities $v_0(y) = -y$ and $v_1(y) = y$, single-Gaussian closed-form FM trajectory benchmarks, the $\mathcal{N}(0, I_2) \to \mathcal{N}(0, I_2)$ mid-time contraction benchmark ($q_{0.5} = 0.5, Y_{0.5} = z/\sqrt{2}$), initialization separation when switching between `exact_p1` diffusion and Flow Matching, and invariance of Marginal FM-ODE trajectories to conditional endpoint resampling.

---

## Known Mathematical & Numerical Limitations

1. **Analytical Vector Fields vs. Trained Neural Networks:** By design, the application uses exact analytical scores $s_t(x)$ and velocities $v_\tau(y)$ so numerical discretization effects are not obscured by neural training error.
2. **Benchmark-Specific Coarse-Step Comparisons:** Observed step-count differences between Flow Matching ODE and VP Probability Flow ODE reflect the specific unrescaled exponential VP schedule $\bar{\alpha}(t) = e^{-10t}$ on uniform $t_i = i/N$ steps versus linear interpolation on this 2D Gaussian mixture benchmark, rather than a universal ranking across arbitrary high-dimensional datasets or time-rescaled diffusion schedules.
3. **Coupled Reparameterizations vs. Autonomous Trajectories:** Fixed-pair reparameterization curves in Module 01 ($x_t = \sqrt{\bar{\alpha}(t)}x_0 + \sqrt{1-\bar{\alpha}(t)}\varepsilon$) and Module 06A ($Y_\tau = (1-\tau)Z + \tau X$) require knowing target endpoints in advance and are not autonomous SDE/ODE sample paths.
4. **Voronoi Nearest-Mode Proxy & Monte Carlo Variance:** Final-time within-mode spread $\hat{\sigma}_{\text{within}}$ uses geometric Voronoi nearest-mode assignment and carries $\mathcal{O}(1/\sqrt{M})$ Monte Carlo sampling fluctuation.

---

## Maintaining and Publishing Future Updates

Because the application is a zero-build static web application deployed from the `main` branch root via GitHub Pages:
1. Edit the relevant source files (`index.html`, `css/styles.css`, `js/**`, or `docs/*.tex`).
2. Recompile the Student Guide PDF if `docs/Student_Guide.tex` was modified:
   ```bash
   cd docs && pdflatex Student_Guide.tex && pdflatex Student_Guide.tex
   ```
3. Run the offline verification suite to ensure all 37 checks pass:
   ```bash
   python tests/verify_offline_suite.py
   ```
4. Commit and push to `main`:
   ```bash
   git add -A
   git commit -m "Describe update"
   git push origin main
   ```
   GitHub Pages automatically deploys the updated static files from `main` to `https://pishronik.github.io/generative-ai-playground/`.

---

## Repository Structure

```text
generative-ai-playground/
├── index.html                        # Main application entry point (works offline via file://)
├── .nojekyll                         # Ensures GitHub Pages serves all static assets directly
├── .gitignore                        # Excludes OS/editor/LaTeX temp files and backup archives
├── LICENSE                           # MIT License
├── README.md                         # Overview, usage instructions & maintenance workflow
├── PROJECT.md                        # Complete mathematical derivations & validation report
├── CHANGELOG.md                      # Release history (Version 1.0 Beta)
├── HANDOFF.md                        # Technical handoff guide for future development sessions
├── css/
│   └── styles.css                    # Scientific UI styling, dual-pane stage, dark/light themes
├── docs/
│   ├── Student_Guide.pdf             # 8-page Graduate Student Guide (PDF)
│   ├── Student_Guide.tex             # Editable LaTeX source for Student Guide
│   └── figures/                      # Application screenshots embedded in the Student Guide
├── tests/
│   ├── verify_offline_suite.py       # Reproducible offline headless browser validation runner
│   └── validation_report_v1.json     # Recorded output of all 37 mathematical validation checks
├── vendor/
│   └── katex/                        # Locally bundled official KaTeX distribution & MIT license
└── js/
    ├── math/
    │   ├── prng.js                   # Deterministic Mulberry32 PRNG & Box-Muller Gaussian sampler
    │   ├── schedules.js              # Continuous VP schedule & N-step discrete schedule builder
    │   ├── distributions.js          # Circular 2D GMM, log p_t(x), score s_t(x), and theoretical V(t)
    │   ├── samplers.js               # DDPM, DDIM, Reverse-Time SDE, & PF-ODE (Euler/Heun) engine
    │   ├── flow_matching.js          # Conditional FM paths, closed-form velocity v_tau(y) & FM ODE solvers
    │   └── validation.js             # Reproducible 37-check in-browser mathematical test suite
    ├── viz/
    │   ├── palette.js                # Perceptually distinct component palettes & theme canvas tokens
    │   ├── math_renderer.js          # Reusable KaTeX static & cached dynamic mathematical typesetting utility
    │   ├── scatter_canvas.js         # High-DPI 2D scatter plot, 5-way vector fields, contours & inspector
    │   ├── schedule_canvas.js        # Interactive continuous-time schedule curve renderer
    │   └── variance_canvas.js        # Interactive time-evolving marginal variance V(t) / V_FM(tau) plot
    ├── modules/
    │   ├── registry.js               # Central registry for all 6 active curriculum modules
    │   ├── forward_diffusion.js      # Module 01 (Forward Diffusion) controller
    │   └── reverse_samplers.js       # Modules 02–06 unified controller & 8 side-by-side comparisons
    └── app.js                        # Global navigation, theme switcher, presentation mode & shortcuts
```
