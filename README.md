# Macroscopic Brownian Motion of a Floating Disk on a Vibrated Granular Bed

Technical synthesis of the theoretical framework, the estimation methodology and the interpretation of the outputs of `brownian_analysis.py`.
Mathematical expressions use LaTeX and render on GitHub.

> **Status:** working document. Statements marked *preliminary* rest on the 10 s dataset (one video per frequency) and must be revisited with the 30 s dataset.

---

## 1. Objective and scope

A white disk (diameter 6 mm) moves on a bed of metallic beads (diameter 1.5 mm) that is vertically vibrated by a loudspeaker. The collisions with the beads act as a random forcing on the disk, in analogy with the molecular bombardment of a pollen grain in Brown's experiment. The goals are:

1. To characterise the stochastic motion of the disk as a function of the driving frequency $f \in [30, 80]$ Hz (steps of 2 Hz).
2. To identify which stochastic model (ballistic, diffusive, confined) describes the data, and to estimate its parameters.
3. To model the beads as a gas of colliding particles and to relate its properties to the parameters measured on the disk.
4. To use the system as a pedagogical entry point to stochastic calculus (Wiener process, stochastic differential equations, Itô calculus).

**Not an objective:** measuring a thermodynamic temperature. The system is driven and dissipative; only *effective* quantities can be defined (Section 4.4).

---

## 2. Notation

### 2.1 Angle brackets $\langle\cdot\rangle$

The symbol $\langle\cdot\rangle$ denotes an **average** (expectation value) of the enclosed random quantity. It is the standard notation of statistical physics, where it is equivalent to the operator $\mathbb{E}[\cdot]$ used in probability theory. Three distinct averages share this symbol and must be distinguished.

| Average | Definition | Where it appears |
|---|---|---|
| **Ensemble average** | $\langle A\rangle = \int A(\mathbf{x})\,p(\mathbf{x})\,d\mathbf{x}$, over the probability density $p$ (equivalently, over infinitely many independent realisations) | Theoretical predictions (Eqs. 3, 8, 9) |
| **Time average** | $\overline{A} = \dfrac{1}{T}\displaystyle\int_0^T A(t)\,dt$ | Estimation from one long trajectory |
| **Sample average** | $\hat{A} = \dfrac{1}{N}\displaystyle\sum_{i=1}^{N} A_i$ | Every numerical estimate |

Useful properties:

- Linearity: $\langle aX + bY\rangle = a\langle X\rangle + b\langle Y\rangle$.
- In general $\langle X^2\rangle \neq \langle X\rangle^2$. Their difference is the variance, $\mathrm{Var}(X) = \langle X^2\rangle - \langle X\rangle^2 \geq 0$.
- A subscript indicates the variable being averaged, e.g. $\langle\cdot\rangle_t$ (average over the time origin $t$).

**Why squared quantities.** For isotropic random motion the mean displacement vanishes, $\langle\Delta\mathbf{r}\rangle = 0$, and therefore carries no information about the spreading. The first non-trivial statistic is the second moment, $\langle|\Delta\mathbf{r}|^2\rangle$.

**Ergodicity.** A process is called ergodic when time averages computed over a sufficiently long trajectory converge to ensemble averages. Because only one video per frequency is available, this hypothesis is essential here: windows of a single trajectory are treated as replicas of the ensemble. It fails near the walls (confinement) and when the disk is partially buried (non-stationarity).

### 2.2 Symbols

| Symbol | Meaning | Unit |
|---|---|---|
| $\mathbf{r}(t) = (x, y)$ | disk-centre position (YOLO output, converted to mm) | mm |
| $\delta t$ | time between frames ($1/30$ s) | s |
| $\Delta t = n\,\delta t$ | lag (time interval between two compared positions) | s |
| $\mathrm{MSD}(\Delta t)$ | mean squared displacement | mm² |
| $D$ | diffusion coefficient | mm²/s |
| $\tau_c = m/\gamma$ | velocity-memory (crossover) time | s |
| $m,\ \gamma$ | disk mass; friction coefficient | kg; kg/s |
| $\sigma$ | static localisation error of the tracker (per coordinate) | mm |
| $T_\mathrm{exp}$ | camera exposure time | s |
| $b$ | intercept of the linear MSD fit | mm² |
| $\alpha$ | MSD exponent | – |
| $\mathbf{u}$ | constant drift velocity | mm/s |
| $\theta$ | confinement rate (Section 4.3) | 1/s |
| $W(t)$ | Wiener process | $\sqrt{\text{time}}$ |

---

## 3. Observables

**Displacement and MSD.** For a lag $\Delta t$,

$$
\mathrm{MSD}(\Delta t) = \big\langle |\mathbf{r}(t+\Delta t) - \mathbf{r}(t)|^2 \big\rangle_t. \tag{1}
$$

From a discrete trajectory $\{\mathbf{r}_i\}_{i=1}^{N}$ sampled every $\delta t$, the **time-averaged MSD** for $\Delta t = n\,\delta t$ is

$$
\overline{\delta^2}(n\,\delta t) = \frac{1}{N-n}\sum_{i=1}^{N-n} |\mathbf{r}_{i+n} - \mathbf{r}_i|^2. \tag{2}
$$

Frames in which the tracker fails are stored as `NaN` and excluded from the sums; trajectories are never interpolated across occlusions.

**Velocity autocorrelation function (VACF).**

$$
\mathrm{VACF}(\Delta t) = \langle \mathbf{v}(t)\cdot\mathbf{v}(t+\Delta t)\rangle_t. \tag{3}
$$

**Local exponent.** $\alpha(\Delta t) = \dfrac{d\ln \mathrm{MSD}}{d\ln \Delta t}$, i.e. the slope on a log–log plot.

| $\alpha$ | Regime |
|---|---|
| $2$ | ballistic motion |
| $1$ | normal diffusion |
| $<1$ | subdiffusion (confinement, trapping) |
| $1<\alpha<2$ | superdiffusion (drift, persistent motion) |

---

## 4. Stochastic models

### 4.1 Wiener process and overdamped Brownian motion

The Wiener process $W(t)$ is defined by $W(0)=0$, continuous paths, independent increments, and $W(t)-W(s)\sim\mathcal{N}(0,\,t-s)$ for $t>s$. The overdamped (inertia-free) dynamics of the disk is the Itô stochastic differential equation

$$
d\mathbf{X}_t = \sqrt{2D}\,d\mathbf{W}_t, \tag{4}
$$

whose solution is a Gaussian process with $\mathrm{MSD}(\Delta t) = 4D\,\Delta t$ in two dimensions (Einstein, 1905). Because the noise amplitude is constant (additive noise), the Itô and Stratonovich interpretations coincide; the distinction becomes relevant only for multiplicative noise (e.g. a position-dependent $D$).

**Exact simulation.** Eq. (4) is integrated without discretisation error by $\mathbf{X}_{k+1} = \mathbf{X}_k + \sqrt{2D\,\delta t}\,\boldsymbol{\xi}_k$, with $\boldsymbol{\xi}_k\sim\mathcal{N}(\mathbf{0},\mathbf{I}_2)$ (Euler–Maruyama scheme).

### 4.2 Underdamped (Langevin) dynamics

Including the inertia of the disk (Langevin, 1908):

$$
m\,\dot{\mathbf{v}} = -\gamma\,\mathbf{v} + \mathbf{F}(t), \qquad \langle F_i(t)F_j(t')\rangle = 2\gamma k_B T_\mathrm{eff}\,\delta_{ij}\,\delta(t-t'), \tag{5}
$$

where $\mathbf{F}$ is white Gaussian noise. With $\tau_c = m/\gamma$ and $D = k_B T_\mathrm{eff}/\gamma$, the stationary statistics are

$$
\langle|\mathbf{v}|^2\rangle = \frac{2D}{\tau_c}, \qquad
\mathrm{VACF}(\Delta t) = \frac{2D}{\tau_c}\,e^{-\Delta t/\tau_c}, \tag{6}
$$

$$
\mathrm{MSD}(\Delta t) = 4D\tau_c\left(\frac{\Delta t}{\tau_c} - 1 + e^{-\Delta t/\tau_c}\right), \tag{7}
$$

with the asymptotic limits

$$
\mathrm{MSD}(\Delta t)\simeq
\begin{cases}
\dfrac{2D}{\tau_c}\,\Delta t^2 & \Delta t \ll \tau_c \quad(\text{ballistic}),\\[2mm]
4D\,(\Delta t - \tau_c) & \Delta t \gg \tau_c \quad(\text{diffusive}).
\end{cases} \tag{8}
$$

This is the model of Barotta et al. (2025). Brigante et al. (2024) show that a disk only about six times larger than the beads is a marginal Brownian regime, so the validity of the white-noise assumption must be tested, not assumed.

### 4.3 Confinement

A harmonic restoring force of rate $\theta$ gives an Ornstein–Uhlenbeck process in position, $d\mathbf{X}_t = -\theta\mathbf{X}_t\,dt + \sqrt{2D}\,d\mathbf{W}_t$, for which

$$
\mathrm{MSD}(\Delta t) = \frac{4D}{\theta}\left(1 - e^{-\theta\Delta t}\right) \;\xrightarrow{\;\Delta t\to\infty\;}\; \frac{4D}{\theta}. \tag{9}
$$

The MSD saturates at a plateau; for $\Delta t\ll\theta^{-1}$ it recovers $4D\Delta t$. A constant drift $\mathbf{u}$ (for instance from a tilted bath) adds $|\mathbf{u}|^2\Delta t^2$ to the MSD.

### 4.4 Effective temperature and the bead gas (modelling goal)

For the driven system, $T_\mathrm{eff}$ in Eq. (5) is *defined* through $D = k_B T_\mathrm{eff}/\gamma$; it is not a thermodynamic temperature. For the beads one may define a granular temperature $T_g = m_b\langle|\mathbf{v}_b|^2\rangle/(2k_B)$ in two dimensions. Granular gases do not satisfy equipartition between species, so $T_\mathrm{eff}\neq T_g$ is expected, and their ratio is itself a quantity to discuss. Modelling the collisions as random impulses with rate $\lambda$ and, by the central limit theorem, Gaussian total forcing when $m_b\ll m$, yields Eq. (5) with coefficients determined by the bead number density, bead mass and speed (up to order-one factors that depend on the restitution coefficient). Verifying this relation requires the disk and bead masses, which have not yet been measured.

---

## 5. Estimation methodology

1. **Tracking.** YOLOv8 provides the disk centre in pixels. The scale (mm/pixel) is obtained from the disk radius reported by the detector and must be cross-checked against the bath diameter.
2. **Windowing.** Each trajectory is divided into non-overlapping windows of approximately 2.5 s (the number of windows is chosen so that all frames are used).
3. **MSD.** Eq. (2) is evaluated in each window for lags up to 1.5 s; the window-averaged MSD is the estimator.
4. **Fits.**
   - Overdamped regime (used for the sweep): $\mathrm{MSD}(\Delta t) = 4D\,\Delta t + b$, fitted for $\Delta t \geq 0.1$ s with relative weights $1/\mathrm{MSD}$.
   - Underdamped model, Eq. (7) plus an offset $4\sigma^2$: computed for diagnosis only (see limitations).
5. **Uncertainty.** Bootstrap over windows (resampling windows with replacement).
6. **Simulation.** Synthetic trajectories of identical length and frame rate are processed by the same pipeline, so that estimators, not idealised curves, are compared.

**Interpretation of the intercept.** To leading order, for $\Delta t \gg \tau_c, T_\mathrm{exp}$,

$$
b \approx 4\sigma^2 \;-\; 4D\tau_c \;-\; \tfrac{4}{3}\,D\,T_\mathrm{exp}. \tag{10}
$$

The first term (static localisation noise) is positive. The second (finite memory) and third (averaging of the position over the exposure) are negative. At 30 fps, $\tau_c$ and $T_\mathrm{exp}$ cannot be separated, so a negative $b$ constrains their sum only.

### 5.1 Known limitations

- **Finite frame time.** Whenever $\tau_c \lesssim \delta t = 0.033$ s the ballistic regime is not resolved, and $\tau_c$ is bounded from above, not measured. The finite-difference estimate of $\langle|\mathbf{v}|^2\rangle$ then scales as $4D/\delta t$ and depends on the sampling interval; it is **not** an intrinsic property of the process, and the quantity $2D/\tau_c$ computed from a pinned $\tau_c$ is an artefact.
- **Statistical precision.** A Monte Carlo test (synthetic Brownian trajectories, 10 s at 30 fps) shows that $D$ is estimated without bias but with a dispersion of about 25–35 % per video. Bootstrap errors with four windows underestimate that dispersion by a factor of roughly 1.2–1.6, so plotted error bars are lower bounds.
- **Uncontrolled amplitude.** The driving amplitude depends on the speaker and plate response, which is not flat in frequency. $D(f)$ therefore mixes the dependence on frequency with the dependence on amplitude. An amplitude proxy should be recorded.
- **Non-stationarity.** Trajectories in which the disk is buried or pinned at the wall violate the ergodic hypothesis and produce non-monotonic MSD curves.
- **Drift removal** is disabled by default: subtracting the mean velocity per window forces zero net displacement and biases $D$ and $\tau_c$ downward.

---

## 6. Reading the outputs

### 6.1 `msd_all.png` (log–log, one curve per frequency)

Since $\ln\mathrm{MSD} = \ln(4D) + \alpha\ln\Delta t$, a diffusive curve is a straight line of slope 1 whose vertical position encodes $D$. Worked check: $\mathrm{MSD}(1\,\mathrm{s})\approx 20\ \mathrm{mm^2}$ gives $D\approx 5\ \mathrm{mm^2/s}$.

| Observation | Interpretation |
|---|---|
| straight line, slope 1 | normal diffusion |
| slope 2 at short lags, 1 at long lags | resolved ballistic–diffusive crossover; $\tau_c$ measurable |
| flattening at long lags | confinement, Eq. (9) |
| slope above 1 at long lags | drift or persistent motion |
| decreasing curve | non-stationary trajectory or insufficient statistics |
| large value at the first lag | localisation noise |

### 6.2 `sweep.png`

- **Left panel:** $D(f)$ from the linear fit. Features should be accepted only if they are also visible in `msd_all.png`.
- **Right panel:** intercept $b(f)$; should be small and approximately constant. Large positive values indicate localisation noise or a distorted fit; negative values are interpreted through Eq. (10).

Since version 2 the figure has a third panel with the local exponent $\alpha$ at short lags (1–4 frames) and at mid lags (0.2–1 s). Values of $\alpha$ obtained from 10 s videos are noisy (a purely Brownian synthetic trajectory gave $\alpha_\mathrm{mid}$ between 0.9 and 1.2); the 30 s dataset is preferable.

### 6.3 `summary_by_frequency.csv`

| Column | Status at 30 fps |
|---|---|
| `D_lin`, `D_lin_err` | reliable (errors are lower bounds) |
| `intercept_mm2`, `intercept_err` | reliable as a fit result; interpret with Eq. (10) |
| `n_windows` | number of windows used by the bootstrap (≥ 4 recommended) |
| `tau`, `tau_err`, `v2`, `v2_err`, `sigma_mm` | **not reliable** when $\tau_c\lesssim\delta t$; diagnostic only |

---

## 6.4 Comparing two runs

```
python brownian_analysis.py <csv_folder_10s> --tmax 10 --tag set10s_
python brownian_analysis.py <csv_folder_30s> --tmax 30 --tag set30s_
python compare_sets.py set10s_summary_by_frequency.csv set30s_summary_by_frequency.csv --labels 10s 30s
```

`compare_sets.py` reports, per frequency, the standardised difference $z$ (with bootstrap errors inflated by 1.5) and the global $\chi^2/\mathrm{ndof}$: a value near 1 indicates statistical compatibility, a value much larger than 1 indicates different experimental conditions or underestimated errors.

---

## 7. Preliminary observations (10 s and 30 s datasets)

Numerical values below are read from the figures; the exact values are in `summary_by_frequency.csv`.

- **Regime.** In both datasets the MSD has slope close to 1 from the first lag (0.033 s) to about 1.5 s. The motion is diffusive over the accessible range and $\tau_c \lesssim 1$–$2$ frames; the ballistic regime is not resolved at 30 fps.
- **$D(f)$, 30 s dataset.** For $30\lesssim f\lesssim 58$ Hz, $D\approx 1.6$–$4.3$ mm²/s without a structure that clearly exceeds the dispersion of the estimator. Between 60 Hz ($\approx 1.6$ mm²/s) and 62 Hz ($\approx 0.7$ mm²/s) $D$ decreases abruptly, and it falls again to $\approx 0.3$ mm²/s above 76 Hz. In `msd_all.png` the curves separate into two bands, below and above approximately 60 Hz.
- **The 40 Hz maximum is not reproduced.** The 10 s dataset gave $D\approx 5.4$ mm²/s at 40 Hz; the 30 s dataset gives $\approx 2.8$ mm²/s. With a single-video dispersion of 25–35 %, the difference is about 1.5 combined standard deviations, so the peak is not established. An earlier statement that it was robust has been withdrawn.
- **Intercepts.** Most values are compatible with zero within their errors. For $30\le f\le 60$ Hz the mean is about $-0.2$ mm² (visual estimate), the order of magnitude predicted by exposure averaging alone, $-\tfrac{4}{3}DT_\mathrm{exp}\approx -0.1$ mm² for $D\approx 3$ mm²/s and $T_\mathrm{exp}\lesssim 1/30$ s. The negative intercepts of the 10 s dataset at 40 and 48 Hz are not reproduced at those frequencies. There is therefore **no evidence for a resolved $\tau_c$**.
- **Anomalous point.** The 30 Hz trajectory of the 10 s dataset has a non-monotonic MSD; in the 30 s dataset $D(30\,\mathrm{Hz})\approx 2.2$ mm²/s is consistent with its neighbours.
- **Working hypothesis (untested).** The abrupt decrease near 60 Hz may reflect a change in the state of the bed (reduced fluidisation of the beads) or a plate resonance. Distinguishing them requires a measurement of the driving amplitude or of the bead agitation as a function of $f$.

Comparison between datasets: `compare_sets.py` (Section 6.4).

---

## 8. Suggested repository structure

```
brownian-disk-beads/
├── README.md
├── requirements.txt
├── .gitignore                  # excludes raw videos and model weights
├── data/
│   ├── metadata.md             # fps, scale, bead/disk sizes, frequency list, dates
│   ├── raw/                    # videos (not versioned in git; store externally)
│   └── tracked/
│       ├── set_10s/            # f_30Hz.csv ... f_80Hz.csv
│       └── set_30s/
├── models/                     # YOLO weights (not versioned, or use Git LFS)
├── src/
│   ├── tracking/               # detection scripts
│   ├── analysis/
│   │   └── brownian_analysis.py
│   └── simulation/             # Euler–Maruyama, bead-gas collision model
├── results/
│   └── YYYY-MM-DD_set10s/      # figures and summary CSV of each run
├── docs/
│   └── theory.md               # theoretical derivations (versioned)
└── article/                    # manuscript and presentation sources
```

Recommendations: use directory and file names without spaces or accents; record in `data/metadata.md` every parameter that is needed to reproduce a run; tag dataset-dependent results (e.g. `results-10s-v1`); commit with explicit messages ("analysis: weight MSD fit by 1/MSD").

---

## 9. Pending work

1. Run the analysis on the 30 s dataset and compare $D(f)$ with the 10 s dataset.
2. Inspect the 30 Hz trajectory (absolute positions, wall proximity, burial).
3. Weigh the disk and a known number of beads; record the bead count and bath diameter.
4. Simulate Eq. (4) with the fitted $D(f)$ and process it with the same pipeline.
5. Develop the bead-gas collision simulation and test the relation between $T_g$, $\gamma$ and $D$.
6. Test the Gaussianity of displacements (histograms, Q–Q plots) and the white-noise hypothesis (autocorrelation of displacements).
7. Draft the theory section of the article from Sections 2–4.

---

## 10. References

1. J.-W. Barotta, C. M. Barotta, E. Silver and D. M. Harris, *Macroscopic Brownian Motion on a Chaotic Fluid Interface*, arXiv:2512.15917 (2025).
2. A. M. Brigante, C. Révora, G. F. Volonnino, M. D. Perez, G. Pasquini and M. G. Capeluto, *Experimentation on stochastic trajectories: from Brownian motion to inertial confined dynamics*, Am. J. Phys. **92**, 280 (2024); arXiv:2312.01208.
3. A. Khalid and M. S. Anwar, *Tracking Brownian motion through video microscopy*, LUMS School of Science and Engineering (2010).
4. A. Einstein, Ann. Phys. **17** (1905).
5. P. Langevin, C. R. Acad. Sci. **146**, 530 (1908).
6. K. J. Welch, I. Hastings-Hauss, R. Parthasarathy and E. I. Corwin, Phys. Rev. E **89**, 042143 (2014).
