# PROJECT.md — Mathematical Specification, Validation Report & Version 1.0 Architecture

- **Release Version:** Version 1.0 (Beta) — Frozen for Classroom Use
- **Author & Attribution:** Hossein Pishro-Nik, University of Massachusetts Amherst
- **Live Web Application (GitHub Pages):** [https://pishronik.github.io/generative-ai-playground/](https://pishronik.github.io/generative-ai-playground/)
- **GitHub Source Repository:** [https://github.com/pishronik/generative-ai-playground](https://github.com/pishronik/generative-ai-playground)
- **Student Guide PDF (8 Pages):** [`docs/Student_Guide.pdf`](docs/Student_Guide.pdf) (LaTeX source: [`docs/Student_Guide.tex`](docs/Student_Guide.tex))
- **Session Handoff Guide:** [`HANDOFF.md`](HANDOFF.md)

## 1. Purpose and Scope

**Generative AI Playground** is an interactive pedagogical application designed for a graduate-level course on the mathematical foundations of generative modeling. All six core curriculum modules (**01 Forward Diffusion**, **02 DDPM**, **03 DDIM**, **04 Reverse-Time SDE**, **05 Probability Flow ODE**, and **06 Flow Matching**) are fully implemented, verified, and released as **Version 1.0 (Beta)**. The application prioritizes:
- **Mathematical Exactness:** Closed-form analytical marginals for both Variance-Preserving diffusion and Flow Matching, exact analytical Stein score $s_t(x) = \nabla_x \log p_t(x)$ verified against numerical finite differences across $t \in [0, 1]$, exact closed-form Flow Matching marginal velocity $v_\tau(y) = \mathbb{E}[X - Z \mid Y_\tau = y]$, exact Box-Muller Gaussian sampling, and deterministic seeded reproducibility.
- **Publication-Quality Offline Mathematical Typesetting:** Locally bundled **KaTeX** (`vendor/katex/`) paired with a high-performance static/dynamic rendering layer (`js/viz/math_renderer.js`) as the standard typesetting solution across all modules.
- **Streamlined Classroom Interface:** A single top module navigation bar (`01`–`06`), a Flow Matching–only sub-mode switcher (**Conditional Interpolation** vs. **Marginal ODE Generation**), context-aware default side-by-side comparison selection across all 8 comparison pairs, a context-sensitive simulation control panel showing only controls relevant to the active algorithm(s), an enlarged high-DPI visualization stage, Dark Lab / Light Projector themes, and fullscreen Presentation Mode.
- **Pedagogical Clarity & Honest Numerical Reporting:** Clear distinction among *marginal distribution couplings*, *discrete Markov/non-Markov reverse transitions*, *stochastic reverse-time SDE trajectories*, *deterministic probability flow ODE trajectories*, and *linear conditional interpolation paths vs. curved marginal Flow Matching ODE trajectories*, together with unclipped transparent reporting of finite-step discretization errors, low-noise stiffness, viewport bounds, and Monte Carlo variability.
- **Zero-Build Modularity:** Pure HTML5, CSS3, JavaScript, HTML Canvas, and local KaTeX assets organized into reusable mathematical (`GAI.math`), visualization (`GAI.viz`), validation (`GAI.validation`), and curriculum module (`GAI.modules`) namespaces that execute directly from `index.html` over `file://` with zero network dependency.

---

## 2. Mathematical Typesetting Standard (Bundled KaTeX)

The official KaTeX distribution is bundled locally inside `vendor/katex/` (`katex.min.css`, `katex.min.js`, `contrib/auto-render.min.js`, `fonts/*`, `LICENSE`, `README.md`) and accessed via `js/viz/math_renderer.js` (`GAI.viz.math`):
- **`GAI.viz.math.renderStaticMath(rootElement)`:** Renders static `[data-latex]`, `[data-latex-display]`, and `\(...\)` / `\[...\]` delimiters once on startup and marks nodes with `data-math-rendered="true"` so static formulas are never re-rendered during animations.
- **`GAI.viz.math.renderDynamicLatex(element, latex, displayMode)` & `GAI.viz.math.latexToHTML(latex, displayMode)`:** Animation-safe dynamic renderer with per-element dirty checking (`_lastLatex`) and a bounded in-memory `Map` cache over `katex.renderToString`, maintaining $<3\text{ ms}$ full-frame updates during 60fps playback.

---

## 3. Mathematical Formulation: Module 01 (Forward Diffusion)

### 3.1 Target Data Distribution $p_0(x_0) = p_{\mathrm{data}}(x)$
The target data distribution on $\mathbb{R}^2$ is an equally weighted Gaussian mixture with $K \in \{2, 4, 8\}$ components and isotropic component covariances:
$$p_0(x_0) = \frac{1}{K} \sum_{k=1}^{K} \mathcal{N}\!\left(x_0;\, \mu_k,\, \sigma_0^2 I_2\right), \qquad \mu_k = R \begin{bmatrix} \cos\left(\frac{2\pi(k-1)}{K}\right) \\ \sin\left(\frac{2\pi(k-1)}{K}\right) \end{bmatrix}, \quad k = 1, \dots, K$$
with circle radius $R = 2.4$ and isotropic component standard deviation $\sigma_0 = 0.25$ ($\sigma_0^2 = 0.0625$).
- Because the component centers are arranged symmetrically around the origin, $\sum_{k=1}^K \mu_k = 0$ for all $K \in \{2, 4, 8\}$.
- For $K \in \{4, 8\}$, the full covariance matrix of $p_0$ is isotropic: $\operatorname{Cov}(x_0) = \left(\sigma_0^2 + \frac{1}{2}R^2\right)I_2 = 2.9425\,I_2$.
- For $K = 2$ (modes at $(\pm R, 0)$), the full covariance matrix of $p_0$ is anisotropic: $\operatorname{Cov}(x_0) = \operatorname{diag}(\sigma_0^2 + R^2,\, \sigma_0^2)$, while its **average coordinate variance** $\frac{1}{2}\operatorname{Tr}(\operatorname{Cov}(x_0)) = \frac{1}{2}(\operatorname{Var}(x_{0,1}) + \operatorname{Var}(x_{0,2}))$ is still given by $\sigma_0^2 + \frac{1}{2}R^2 = 2.9425$.

### 3.2 Variance-Preserving (VP) Forward Diffusion & Continuous Schedule
For continuous diffusion time $t \in [0, 1]$ ($t = 0$ data, $t = 1$ noise), the forward transition kernel conditioned on $x_0$ is:
$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\, \sqrt{\bar{\alpha}(t)}\,x_0,\, \left(1 - \bar{\alpha}(t)\right) I_2\right)$$
with reparameterization:
$$x_t = \sqrt{\bar{\alpha}(t)}\, x_0 + \sqrt{1 - \bar{\alpha}(t)}\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I_2), \qquad \bar{\alpha}(t) = \exp(-10t)$$
This schedule corresponds to the continuous-time forward VP-SDE with constant rate $\beta(t) = -\frac{\mathrm{d}}{\mathrm{d}t}\ln\bar{\alpha}(t) = 10$:
$$\mathrm{d}X_t = f(X_t, t)\,\mathrm{d}t + g(t)\,\mathrm{d}W_t = -\frac{1}{2}\beta(t)X_t\,\mathrm{d}t + \sqrt{\beta(t)}\,\mathrm{d}W_t = -5 X_t\,\mathrm{d}t + \sqrt{10}\,\mathrm{d}W_t$$
where $f(x, t) = -\frac{1}{2}\beta(t)x = -5x$ and $g(t) = \sqrt{\beta(t)} = \sqrt{10}$.

### 3.3 Analytical Time-Marginals $p_t(x)$ & Theoretical Average Coordinate Variance $V_{\mathrm{VP}}(t)$
At every diffusion time $t \in [0, 1]$, the marginal density $p_t(x)$ is an exact $K$-component Gaussian mixture:
$$p_t(x) = \frac{1}{K} \sum_{k=1}^{K} \mathcal{N}\!\left(x;\, \mu_k(t),\, \sigma_t^2 I_2\right), \qquad \mu_k(t) = e^{-5t}\mu_k, \qquad \sigma_t^2 = e^{-10t}\sigma_0^2 + 1 - e^{-10t}$$
Its theoretical average coordinate variance $V_{\mathrm{VP}}(t) = \frac{1}{2}\left(\operatorname{Var}(X_{t,1}) + \operatorname{Var}(X_{t,2})\right)$ is:
$$V_{\mathrm{VP}}(t) = e^{-10t}\!\left(\sigma_0^2 + \frac{R^2}{2}\right) + 1 - e^{-10t}$$
And its exact analytical Stein score $s_t(x) = \nabla_x \log p_t(x)$ is (`GAI.math.distributions.exactMarginalScore`):
$$s_t(x) = \nabla_x \log p_t(x) = \frac{\sum_{k=1}^K w_k(x, t) \left(-\frac{x - \mu_k(t)}{\sigma_t^2}\right)}{\sum_{k=1}^K w_k(x, t)}, \qquad w_k(x, t) = \exp\!\left(-\frac{\|x - \mu_k(t)\|_2^2}{2\sigma_t^2}\right)$$
Because $\sigma_0 = 0.25 > 0$, $\sigma_t^2 \ge \sigma_0^2 = 0.0625 > 0$ for all $t \in [0, 1]$, so $s_t(x)$ is strictly smooth and well-defined everywhere including at $t = 0$.

---

## 4. Mathematical Formulations: Modules 02 & 03 (DDPM and DDIM)

### 4.1 Discrete Time Grid & Tweedie Predictors
On the uniform $N$-step grid $t_i = \frac{i}{N}$ ($i = 0, 1, \dots, N$), with $\bar{\alpha}_i = \bar{\alpha}(t_i) = \exp(-10 t_i)$, $\alpha_i = \frac{\bar{\alpha}_i}{\bar{\alpha}_{i-1}}$, and $\beta_i = 1 - \alpha_i$:
$$\hat{\varepsilon}(x_t, t) = -\sqrt{1 - \bar{\alpha}(t)}\, s_t(x_t), \qquad \hat{x}_0(x_t, t) = \frac{x_t - \sqrt{1 - \bar{\alpha}(t)}\,\hat{\varepsilon}(x_t, t)}{\sqrt{\bar{\alpha}(t)}}$$

### 4.2 Module 02: DDPM Stochastic Reverse Update
$$x_{i-1} = \frac{1}{\sqrt{\alpha_i}}\!\left(x_i - \frac{\beta_i}{\sqrt{1 - \bar{\alpha}_i}}\,\hat{\varepsilon}(x_i, t_i)\right) + \sqrt{\tilde{\beta}_i}\,z_i, \qquad \tilde{\beta}_i = \beta_i\frac{1 - \bar{\alpha}_{i-1}}{1 - \bar{\alpha}_i}, \quad z_i \sim \mathcal{N}(0, I_2)$$
Fresh independent Gaussian innovations $z_i \sim \mathcal{N}(0, I_2)$ are injected for $i = N, \dots, 2$, while at the final reverse step ($i = 1 \to 0$) $\tilde{\beta}_1 = 0$ and no noise is added.

### 4.3 Module 03: DDIM Reverse Update
$$x_{i-1} = \sqrt{\bar{\alpha}_{i-1}}\,\hat{x}_0(x_i, t_i) + \sqrt{\max\!\left(0,\, 1 - \bar{\alpha}_{i-1} - \sigma_i^2\right)}\,\hat{\varepsilon}(x_i, t_i) + \sigma_i z_i, \qquad \sigma_i(\eta) = \eta\sqrt{\tilde{\beta}_i}$$
- **Deterministic DDIM ($\eta = 0$):** Sets $\sigma_i = 0$, yielding a deterministic update that is strictly invariant to `reverseSeed`.
- **Equivalence at $\eta = 1$:** Coincides algebraically and numerically with the DDPM posterior-variance update on the same time grid when driven by identical Gaussian innovations $z_i$.

---

## 5. Mathematical Formulations: Modules 04 & 05 (Reverse-Time SDE and Probability Flow ODE)

### 5.1 Module 04: Reverse-Time VP-SDE & Euler-Maruyama Integration
Integrating backward in time from $t = 1$ to $t = 0$, the reverse-time SDE (Anderson, 1982; Song et al., 2021) is:
$$\mathrm{d}X_t = \left[f(X_t, t) - g(t)^2 s_t(X_t)\right]\mathrm{d}t + g(t)\,\mathrm{d}\bar{W}_t = \left[-5 X_t - 10 s_t(X_t)\right]\mathrm{d}t + \sqrt{10}\,\mathrm{d}\bar{W}_t$$
With positive time step $h = t_i - t_{i-1} = \frac{1}{N} > 0$ ($\mathrm{d}t = -h < 0$) and positive generation-time ($\tau = 1 - t$) drift $b_{\mathrm{SDE}}(x, t) = 5x + 10 s_t(x)$, the **Euler-Maruyama** numerical update (`GAI.math.samplers.reverseSdeEulerMaruyamaStep`) for $i = N, N-1, \dots, 1$ is:
$$X_{i-1} = X_i + \left[5 X_i + 10 s_{t_i}(X_i)\right]h + \sqrt{10 h}\,Z_i, \qquad Z_i \sim \mathcal{N}(0, I_2)$$
- **Nonzero Final-Step Diffusion & Terminal Telemetry:** Unlike discrete DDPM/DDIM, the reverse-time SDE injects nonzero innovation $\sqrt{10h}\,Z_1$ on the final interval $[t_0, t_1] = [0, h]$. At the terminal output state $t = 0$ ($i = 0$), `stepTelemetry[0].injectedNoiseStd` reports `0.0` (because no subsequent transition occurs after $t = 0$), while `stepTelemetry[0].lastStepInjectedStd` records the final step's injected innovation std $\sqrt{10h}$.
- **Euler-Maruyama Convergence Order Note:** For general Itô SDEs, Euler-Maruyama has strong order $1/2$ and weak order $1$, while additive-noise SDEs with constant diffusion $g(t) = \sqrt{10}$ can exhibit higher strong order under suitable drift smoothness conditions.

### 5.2 Module 05: Probability Flow VP-ODE & Numerical Solvers (Euler and Heun RK2)
The deterministic Probability Flow ODE sharing the same Fokker-Planck marginal evolution as the VP-SDE is:
$$\frac{\mathrm{d}X_t}{\mathrm{d}t} = f(X_t, t) - \frac{1}{2}g(t)^2 s_t(X_t) = -5 X_t - 5 s_t(X_t)$$
In positive generation time ($\tau = 1 - t$), the velocity field is $v_{\mathrm{ODE}}(x, t) = b(x, t) = 5x + 5 s_t(x)$, integrated via **Explicit Euler** (1 NFE/step) or **Heun RK2** (2 NFE/step).

---

## 6. Mathematical Formulations: Module 06 (Flow Matching)

Implemented in `js/math/flow_matching.js` (`GAI.math.flowMatching`):

### 6.1 Positive Generation Time Convention ($\tau \in [0, 1]$) & Independent Coupling
To avoid confusion with diffusion time $t \in [0, 1]$ ($t = 0$ data, $t = 1$ noise), Flow Matching uses positive generation time $\tau \in [0, 1]$ ($\tau = 1 - t_{\mathrm{diffusion}}$), where $\tau = 0$ is the standard Gaussian prior and $\tau = 1$ is the target data distribution:
$$Z \sim \mathcal{N}(0, I_2), \qquad X \sim p_{\mathrm{data}}(x) = \frac{1}{K}\sum_{k=1}^{K}\mathcal{N}\!\left(x;\, \mu_k,\, \sigma_0^2 I_2\right)$$
under independent coupling $(Z, X) \sim \mathcal{N}(0, I_2) \times p_{\mathrm{data}}$.

### 6.2 Conditional Linear Probability Path & Conditional Flow Matching Objective
For a paired sample $(Z, X)$, the conditional linear interpolation path and its constant conditional velocity are:
$$Y_\tau = (1 - \tau)Z + \tau X, \qquad u_\tau(Y_\tau \mid Z, X) = \frac{\mathrm{d}Y_\tau}{\mathrm{d}\tau} = X - Z$$
The Conditional Flow Matching (CFM; Lipman et al., 2023) regression objective is:
$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{\tau, Z, X}\!\left[\left\|v_\theta(Y_\tau, \tau) - (X - Z)\right\|^2\right]$$
Because conditional expectation is the unique $L^2$ minimizer of quadratic loss, the exact optimal marginal velocity field is:
$$v_\tau(y) = \mathbb{E}\!\left[X - Z \mid Y_\tau = y\right]$$

### 6.3 Exact Closed-Form Mixture Marginals, Responsibilities & Marginal Velocity Field
Conditioned on mixture component $C = k$ ($X \mid C = k \sim \mathcal{N}(\mu_k, \sigma_0^2 I_2)$ independently of $Z \sim \mathcal{N}(0, I_2)$), $Y_\tau = (1 - \tau)Z + \tau X$ is Gaussian with mean $\tau\mu_k$ and isotropic variance $q_\tau$:
$$q_\tau = (1 - \tau)^2 + \tau^2\sigma_0^2, \qquad p_\tau(y) = \frac{1}{K}\sum_{k=1}^{K}\mathcal{N}\!\left(y;\, \tau\mu_k,\, q_\tau I_2\right)$$
with theoretical average coordinate variance:
$$V_{\mathrm{FM}}(\tau) = (1 - \tau)^2 + \tau^2\!\left(\sigma_0^2 + \frac{R^2}{2}\right)$$
Since $\sigma_0 = 0.25 > 0$, $q_\tau \ge \frac{\sigma_0^2}{1 + \sigma_0^2} \approx 0.0588 > 0$ for all $\tau \in [0, 1]$, so $p_\tau(y)$ and $v_\tau(y)$ are strictly nonsingular everywhere on $[0, 1]$.

By Bayes' rule with equal mixture weights $1/K$, the posterior component responsibilities $r_k(y, \tau) = \mathbb{P}(C = k \mid Y_\tau = y)$ are computed via log-sum-exp stabilization (`GAI.math.flowMatching.computePosteriorResponsibilities`):
$$r_k(y, \tau) = \frac{\exp\!\left(-\frac{\|y - \tau\mu_k\|^2}{2q_\tau}\right)}{\sum_{j=1}^{K}\exp\!\left(-\frac{\|y - \tau\mu_j\|^2}{2q_\tau}\right)}$$
Conditioned on $C = k$, the joint distribution of $(X - Z, Y_\tau)$ is Gaussian with:
$$\mathbb{E}[X - Z \mid C = k] = \mu_k, \qquad \mathbb{E}[Y_\tau \mid C = k] = \tau\mu_k, \qquad \operatorname{Cov}(X - Z, Y_\tau \mid C = k) = \left[\tau\sigma_0^2 - (1 - \tau)\right]I_2$$
Applying standard Gaussian conditioning gives the exact component-conditioned velocity $v_{\tau, k}(y)$ and full marginal velocity $v_\tau(y)$ (`GAI.math.flowMatching.exactMarginalVelocityFM`):
$$v_{\tau, k}(y) = \mathbb{E}[X - Z \mid Y_\tau = y, C = k] = \mu_k + \frac{\tau\sigma_0^2 - (1 - \tau)}{q_\tau}(y - \tau\mu_k), \qquad v_\tau(y) = \sum_{k=1}^{K} r_k(y, \tau)\,v_{\tau, k}(y)$$
- **Exact Endpoint Velocities:** For our centered symmetric mixtures ($\sum_{k=1}^K \mu_k = 0$):
  - At $\tau = 0$: $q_0 = 1$, $r_k(y, 0) = \frac{1}{K}$, and $v_{0, k}(y) = \mu_k - y$, so $v_0(y) = \frac{1}{K}\sum_{k=1}^K \mu_k - y = -y$.
  - At $\tau = 1$: $q_1 = \sigma_0^2$ and $v_{1, k}(y) = \mu_k + \frac{\sigma_0^2}{\sigma_0^2}(y - \mu_k) = y$ for every $k$, so $v_1(y) = \sum_{k=1}^K r_k(y, 1)\,y = y$.

### 6.4 Generative Flow Matching ODE & Key Pedagogical Distinctions
Actual generative sampling integrates the autonomous ODE from $Y_0 = Z \sim \mathcal{N}(0, I_2)$ over $\tau_g = \frac{g}{N}$ ($g = 0, \dots, N-1$, step size $h = \frac{1}{N} > 0$) without target endpoints $X$ or component labels:
$$\frac{\mathrm{d}Y_\tau}{\mathrm{d}\tau} = v_\tau(Y_\tau) \quad \Longrightarrow \quad \begin{cases} \text{Explicit Euler (1 VFE/step):} & Y_{g+1} = Y_g + h\,v_{\tau_g}(Y_g) \\ \text{Heun RK2 (2 VFE/step):} & \widetilde{Y}_{g+1} = Y_g + h\,v_{\tau_g}(Y_g), \quad Y_{g+1} = Y_g + \frac{h}{2}\!\left[v_{\tau_g}(Y_g) + v_{\tau_{g+1}}(\widetilde{Y}_{g+1})\right] \end{cases}$$
- **Straight Conditional Paths vs. Curved Marginal ODE Trajectories:** Individual conditional lines $Y_\tau = (1-\tau)Z + \tau X$ connect a specific noise realization $Z$ to a specific target realization $X$ and cross one another at intermediate $(y, \tau)$. Because the marginal velocity field $v_\tau(y) = \mathbb{E}[X - Z \mid Y_\tau = y]$ averages over all conditional lines passing through $(y, \tau)$, its deterministic integral curves cannot cross and are generally **curved**.
- **Independent Coupling vs. Globally Optimal Transport:** Even for a single Gaussian target $X \sim \mathcal{N}(\mu, \sigma^2 I_2)$, independent coupling yields the closed-form ODE solution $Y_\tau = \tau\mu + \sqrt{(1-\tau)^2 + \tau^2\sigma^2}\,z$. In particular, for $\mathcal{N}(0, I_2) \to \mathcal{N}(0, I_2)$ ($\mu = 0, \sigma = 1$), $q_\tau = (1-\tau)^2 + \tau^2$ dips to $q_{0.5} = 0.5$ at $\tau = 0.5$, so the ODE trajectory contracts to $Y_{0.5} = \frac{1}{\sqrt{2}}z$ at $\tau = 0.5$ before expanding back to $Y_1 = z$ at $\tau = 1$.

---

## 7. Mathematical & Numerical Validation Report

All mathematical validation tests are permanently available in `js/math/validation.js` (`GAI.validation.runAll()`), automated via `tests/verify_offline_suite.py` (results recorded in `tests/validation_report_v1.json`), and verified both over `file://` in strict offline Chromium mode and live on GitHub Pages. In addition, 37 automated UX and context-sensitivity checks were executed across all 6 standalone modules (including both Flow Matching sub-modes) and all 8 side-by-side comparison views, confirming zero `.katex-error` nodes, accurate navigation/exit synchronization, and strict context-sensitive control visibility.

### 7.1 Summary of Automated Verification Checks (37 / 37 Passing)
1. **Analytical Score vs. Finite-Difference Gradient of $\log p_t(x)$ (including $t = 0$):** Max L2 error $8.04 \times 10^{-9}$ across 105 states (`PASS`).
2. **Discrete VP Schedule ($N \in \{10, 20, 50, 100, 250, 500, 1000\}$) & Safe `eta` Defaulting:** Exact schedule parameters and clean `0.0` fallback for `undefined` / `NaN` $\eta$ (`PASS`).
3. **Final-Step Innovation & Terminal Telemetry ($i = 1 \to 0$):** Zero noise on final step of DDPM/DDIM, nonzero $\sqrt{10h}\,Z_1$ on final step of Reverse-Time SDE, and `stepTelemetry[0].injectedNoiseStd === 0.0` with `lastStepInjectedStd === Math.sqrt(10h)` (`PASS`).
4. **Reverse-Time Drift Signs, Factor of $\frac{1}{2}$, & Heun Stage Evaluation Times:** Verified for both VP PF-ODE and Flow Matching ODE (`PASS`).
5. **Stationary $\mathcal{N}(0, I_2)$ Benchmark & Linear VP-ODE Convergence Benchmark:** PF-ODE max displacement $0.0$, Reverse SDE variance $0.971 \approx 1.0$, Euler order ratio $2.00\times$, Heun order ratio $3.90\times$ (`PASS`).
6. **Flow Matching Endpoint Marginals, Responsibilities & Endpoint Velocities:**
   - Verified $q_0 = 1, \mu_k(0) = 0, V_{\mathrm{FM}}(0) = 1.0$ at $\tau = 0$ and $q_1 = \sigma_0^2 = 0.0625, \mu_k(1) = \mu_k, V_{\mathrm{FM}}(1) = 2.9425$ at $\tau = 1$ (`PASS`).
   - Verified $r_k(y, \tau) \ge 0$ and $\sum_{k=1}^K r_k(y, \tau) = 1.0$ to $10^{-12}$ across all $K \in \{2, 4, 8\}$, $\tau \in [0, 1]$, and test points (`PASS`).
   - Verified $v_0(y) = -y$ and $v_1(y) = y$ across $K \in \{2, 4, 8\}$ with **max error $6.28 \times 10^{-16}$** (`PASS`).
7. **Independent Single-Gaussian Flow Matching Benchmark ($X \sim \mathcal{N}(\mu, \sigma^2 I_2)$, $\mu = (1.75, -1.25), \sigma = 0.35$):**
   - Verified against closed-form analytical solution $Y_\tau = \tau\mu + \sqrt{(1-\tau)^2 + \tau^2\sigma^2}\,z$ across $\tau \in \{0.25, 0.50, 0.75, 1.00\}$:
     - **Explicit Euler:** Max error drops from $1.541 \times 10^{-2}$ ($N = 100$) to $7.737 \times 10^{-3}$ ($N = 200$), ratio **$1.991\times$** (1st-order $\mathcal{O}(h)$).
     - **Heun (RK2):** Max error drops from $8.668 \times 10^{-5}$ ($N = 100$) to $2.193 \times 10^{-5}$ ($N = 200$), ratio **$3.952\times$** (2nd-order $\mathcal{O}(h^2)$, `PASS`).
8. **Independent $\mathcal{N}(0, I_2) \to \mathcal{N}(0, I_2)$ Flow Matching Contraction Benchmark ($\mu = 0, \sigma = 1$):**
   - Verified $q_{0.5} = 0.5$ exactly and confirmed that the numerical Heun trajectory at $N = 100$ contracts to $Y_{0.5} = \frac{1}{\sqrt{2}}z$ at $\tau = 0.5$ (**L2 error:** $6.63 \times 10^{-5}$) before expanding back to $Y_1 = z$ at $\tau = 1.0$ (**L2 error:** $1.69 \times 10^{-6}$, `PASS`).
9. **Initialization Separation Regression Check (`exact_p1` Diffusion $\leftrightarrow$ Flow Matching):**
   - Verified that switching from `exact_p1` diffusion initialization to Flow Matching views (`fm-ode`, `fm-conditional`, and `compare_fm_vs_vp_ode`) guarantees standard Gaussian $\mathcal{N}(0, I_2)$ initial particles (`priorInitialCoords`) for all Flow Matching views and for both panes of `compare_fm_vs_vp_ode`, while returning to diffusion-only views restores `exact_p1` initialization (`PASS`).
10. **Conditional Endpoint Resampling vs. Marginal FM-ODE Invariance (`fmDataSeed` vs. `reverseSeed`):**
    - Verified that resampling Conditional Flow Matching target endpoints (`fmDataSeed`) updates the paired conditional interpolation paths while keeping initial Gaussian particles $Z^{(m)}$ and the entire Marginal Flow Matching ODE trajectory (`fm_heun`, `fm_euler`) bit-for-bit invariant (`maxCoordDifference === 0.0`, `PASS`).

### 7.2 Quantitative Step-Sweep Comparison Across All 7 Solvers ($N \in \{10 \dots 1000\}$)
Target distribution: $K = 8$ circular modes, $R = 2.4$, $\sigma_0 = 0.2500$, theoretical target average coordinate variance $V = \sigma_0^2 + \frac{1}{2}R^2 = 2.9425$, `initSeed = 101`, `reverseSeed = 2026` ($M = 1,000$ particles for $N \le 500$; $M = 400$ for $N = 1,000$):

| Steps $N$ | Step $h = 1/N$ | DDPM $\hat{\sigma}_{\text{within}}$ / $\widehat{V}$ | DDIM ($\eta=0$) $\hat{\sigma}_{\text{within}}$ / $\widehat{V}$ | Reverse SDE $\hat{\sigma}_{\text{within}}$ / $\widehat{V}$ | VP PF-ODE Euler $\hat{\sigma}_{\text{within}}$ / $\widehat{V}$ | VP PF-ODE Heun $\hat{\sigma}_{\text{within}}$ / $\widehat{V}$ | FM ODE Euler $\hat{\sigma}_{\text{within}}$ / $\widehat{V}$ | FM ODE Heun $\hat{\sigma}_{\text{within}}$ / $\widehat{V}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | $0.100$ | $0.6116$ / $1.7260$ | $0.5731$ / $1.8323$ | $0.7860$ / $2.5023$ | $0.6762$ / $2.1326$ | $1.4637$ / $8.1238$ | $0.2582$ / $2.7081$ | **$0.2548$ / $2.9258$** |
| **20** | $0.050$ | $0.4054$ / $2.3913$ | $0.3839$ / $2.4726$ | $0.6361$ / $2.8042$ | $0.5293$ / $2.5531$ | $0.3685$ / $3.4644$ | $0.2499$ / $2.8119$ | **$0.2503$ / $2.9240$** |
| **50** | $0.020$ | $0.2590$ / $2.7346$ | $0.2614$ / $2.7684$ | $0.4670$ / $2.9035$ | $0.3953$ / $2.8033$ | $0.1528$ / $2.9294$ | $0.2480$ / $2.8780$ | **$0.2486$ / $2.9239$** |
| **100** | $0.010$ | $0.2153$ / $2.8450$ | $0.2122$ / $2.8444$ | $0.3846$ / $2.9224$ | $0.3291$ / $2.8708$ | $0.2258$ / $2.9190$ | $0.2479$ / $2.9008$ | **$0.2483$ / $2.9239$** |
| **250** | $0.004$ | $0.1982$ / $2.8821$ | $0.2049$ / $2.8855$ | $0.3052$ / $2.8983$ | $0.2808$ / $2.9047$ | $0.2453$ / $2.9228$ | $0.2480$ / $2.9146$ | **$0.2482$ / $2.9239$** |
| **500** | $0.002$ | $0.2104$ / $2.9132$ | $0.2172$ / $2.9009$ | $0.2705$ / $2.9222$ | $0.2642$ / $2.9147$ | $0.2476$ / $2.9236$ | $0.2481$ / $2.9193$ | **$0.2482$ / $2.9239$** |
| **1000** | $0.001$ | $0.2202$ / $2.9167$ | $0.2279$ / $2.9056$ | $0.2564$ / $2.9102$ | $0.2571$ / $2.9237$ | $0.2481$ / $2.9280$ | $0.2482$ / $2.9255$ | **$0.2482$ / $2.9278$** |

**Key Pedagogical Insight & Benchmark Caveat from the Step-Sweep Table:**
Compare the coarse-step columns ($N = 10$ and $N = 20$) between **Flow Matching ODE (Heun)** and **VP Probability Flow ODE (Heun)**:
- Under the unrescaled VP schedule $\bar{\alpha}(t) = e^{-10t}$ on uniform $t_i = i/N$ steps, component means evolve as $e^{-5(1-\tau)}\mu_k$, compressing mode separation into late generation times where the score $s_t(x)$ has stiffness $\sim 1/\sigma_0^2 = 16$. Under the linear conditional path $Y_\tau = (1-\tau)Z + \tau X$, component means move at constant speed $\tau\mu_k$ across $[0, 1]$, allowing Flow Matching ODE (Heun) to reach $\hat{\sigma}_{\text{within}} = 0.2548$ and $\widehat{V}(1) = 2.9258$ at $N = 10$ steps ($20\text{ VFE}$) on this example.
- **Scope Caveat:** This quantitative difference is specific to the chosen probability paths (linear vs. unrescaled exponential VP schedule $\bar{\alpha}(t) = e^{-10t}$), solvers, exact analytical vector fields, and this 2D circular Gaussian mixture benchmark; it should not be interpreted as a universal ranking across arbitrary high-dimensional datasets or time-rescaled diffusion schedules.

---

## 8. Local & Live Maintenance Workflow

1. **Local Verification (`file://` Offline Mode):**
   - Execute `python tests/verify_offline_suite.py` (or open `index.html` in a browser and run `GAI.validation.runAll()` in the DevTools console) to confirm all 37 mathematical checks pass.
2. **Updating the Student Guide PDF:**
   - Edit `docs/Student_Guide.tex` and recompile via `pdflatex` inside `docs/`.
3. **Publishing Updates to GitHub Pages:**
   - Commit and push changes to the `main` branch of `https://github.com/pishronik/generative-ai-playground`. GitHub Pages deploys directly from the root of `main` (with `.nojekyll` enabled) to `https://pishronik.github.io/generative-ai-playground/`.
