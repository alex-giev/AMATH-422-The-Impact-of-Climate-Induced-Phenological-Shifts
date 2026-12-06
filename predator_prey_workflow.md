# Two-delay predator–prey simulation

[predator_prey_extension.py](predator_prey_extension.py) extends the predator–prey model of Wafula and Apima (2025) by giving predation pressure and predator population growth their own delays. It runs a grid of delay combinations, measures late-time population behavior, checks numerical accuracy, and generates seven figures.

## The model

Let $N(t)$ be the prey population and $P(t)$ the predator population. The extended model is

$$
\begin{aligned}
\frac{dN}{dt}
&= rN(t)\left(1-\frac{N(t)}{K}\right)
-\frac{\alpha N(t)P(t-\tau_1)}{1+\alpha hN(t)}, \\[4pt]
\frac{dP}{dt}
&= \frac{\beta\alpha N(t-\tau_2)P(t-\tau_2)}
{1+\alpha hN(t-\tau_2)}
-dP(t).
\end{aligned}
$$

In the prey equation, $\tau_1$ delays the predator abundance that contributes to predation pressure. The prey abundance in that term is current. In the predator equation, $\tau_2$ delays both populations in the birth term. Predator deaths depend on the current predator abundance. Setting $\tau_1=\tau_2=\tau$ recovers Equation 1 in the paper.

| Parameter | Meaning | Value |
| --- | --- | ---: |
| $r$ | Intrinsic prey growth rate | 1.0 |
| $K$ | Prey carrying capacity | 10.0 |
| $\alpha$ | Predator attack rate | 0.1 |
| $h$ | Prey handling time | 0.1 |
| $\beta$ | Conversion efficiency | 0.5 |
| $d$ | Predator mortality rate | 0.1 |

A delayed equation needs a **history** because the first derivative evaluations can refer to times before $t=0$. The paper gives no simulation history functions, so every run uses the constant histories $N(t)=5$ and $P(t)=2$ for $t\leq0$. Holding the histories and model parameters fixed makes the runs directly comparable.

## Why the solver uses log prey

The solver evolves the state $(x,P)$ with $x=\log N$. Starting from $N(0)=5$, it initializes $x(0)=\log 5$. The chain rule gives $dx/dt=(1/N)\,dN/dt$. Substituting $N=e^x$ yields

$$
\frac{dx}{dt}
= r\left(1-\frac{e^{x(t)}}{K}\right)
-\frac{\alpha P(t-\tau_1)}{1+\alpha h e^{x(t)}}.
$$

The predator variable stays in population units. Its birth term uses $e^{x(t-\tau_2)}$ for delayed prey and $P(t-\tau_2)$ for delayed predators. When $\tau_2=0$, both values come from the current solver state. The transformation is exact for positive prey populations, and the script converts all sampled prey values back with $N=e^x$ before computing metrics or plotting.

The transformation matters when prey nearly disappear. The smallest sampled prey abundance in the sweep was approximately $3.76\times10^{-9}$. At that scale, a small absolute error in $N$ can be a substantial fraction of the prey population and shift the timing of recovery. For small errors, $\Delta \log N \approx \Delta N/N$, so resolving changes in $x$ helps resolve relative changes in $N$. Exponentiating also gives positive prey values as long as the exponent stays in range. The script checks the reconstructed values for underflow and other invalid results.

For the delay pair $(5,0)$, an exploratory direct-prey run differed from its tighter-tolerance rerun by about $0.06$ population units at the most discrepant sample. With the log-prey formulation, the discrepancy for that same pair dropped to about $10^{-5}$.

## How the method of steps solves the DDE

SciPy's **solve_ivp** integrates ODE initial-value problems. The method of steps makes it applicable here by supplying all positive-delay terms from data available at the start of each interval.

For a step interval $[a,b]$, the script chooses a width at most as large as the smallest positive delay. This guarantees that any positive-delay query satisfies $t-\tau_i\leq b-\tau_i\leq a$ during that interval. The delayed value therefore comes from the constant history, a completed interval, or the known state at $a$.

The table traces the first three intervals for $(\tau_1,\tau_2)=(1,2)$.

| Interval being solved | Predation pressure uses $P(t-1)$ | Predator births use $N(t-2)$ and $P(t-2)$ |
| --- | --- | --- |
| $[0,1]$ | History at $[-1,0]$ | History at $[-2,-1]$ |
| $[1,2]$ | Solution on $[0,1]$ | History at $[-1,0]$ |
| $[2,3]$ | Solution on $[1,2]$ | Solution on $[0,1]$ |

For each interval, **simulate** performs these steps.

1. Take the initial state from the history or from the end of the preceding interval.
2. Call **solve_ivp** with adaptive RK45 and **dense output** enabled. RK45 evaluates the right-hand side at intermediate times and can reduce its internal step size to meet the error tolerances.
3. Save the interval's continuous interpolant. A later interval can find it by its end time and evaluate the delayed state at the requested time, including times between output samples.
4. Evaluate the interpolant at the requested output times in this interval and carry its final state forward.

The method-of-steps intervals, the adaptive RK45 steps inside them, and the uniform output sampling grid serve different purposes. In particular, the $0.05$ output spacing controls how closely the saved samples capture peaks and troughs. RK45 chooses its internal steps using the solver tolerances and the configured maximum step size.

A zero delay takes its corresponding values directly from the current RK45 state. With one zero delay, the other delay sets the maximum interval width. With both delays zero, **simulate** makes a single **solve_ivp** call over the full duration.

## Computational experiments and figures

The script runs all 441 combinations of $\tau_1,\tau_2\in\{0,0.25,\ldots,5\}$. Each baseline run ends at $t=1500$ and is sampled every $0.05$ time units. The four heatmaps use samples from $[900,1500]$. For either population $X$, the script calculates

$$
\operatorname{amplitude}(X) = \frac{\max X-\min X}{2}
$$

and reports the sampled minimum over the same window. Columns represent $\tau_1$ and rows represent $\tau_2$. The dashed diagonal identifies the original single-delay model.

For a finite-time persistence check, the script compares amplitudes in $[900,1200]$ and $[1200,1500]$. It flags a pair as persistent when both late-window amplitudes are at least $10^{-3}$ and each changes by at most 5% of its late-window value. Runs with measurable, changing amplitudes are repeated to $t=6000$, with comparisons between $[3000,3300]$ and $[5700,6000]$ to make slow changes easier to detect. The heatmaps retain the common $[900,1500]$ window for every pair. A low minimum or a large amplitude on a heatmap describes behavior within that window, and the persistence check supplies additional evidence about whether the behavior continues.

| Figure | What it shows |
| --- | --- |
| [Paper Figure 3 reproduction attempt](figures/paper_figure_3_attempt.png) | Equal delays of 1 over $t=0$ to $5$ |
| [Paper Figure 4 reproduction attempt](figures/paper_figure_4_attempt.png) | Equal delays of 2 over $t=0$ to $50$ |
| [Prey amplitude](figures/prey_amplitude.png) | Prey half-range across the delay grid |
| [Predator amplitude](figures/predator_amplitude.png) | Predator half-range across the delay grid |
| [Minimum prey population](figures/minimum_prey.png) | Lowest sampled prey population for each pair |
| [Minimum predator population](figures/minimum_predator.png) | Lowest sampled predator population for each pair |
| [Representative trajectories](figures/representative_trajectories.png) | Early and late trajectories for $(0,0)$, $(1,1)$, $(2,2)$, $(2,0)$, $(0,2)$, $(1,2)$, and $(2,1)$ |

The representative plot shows $[0,150]$ alongside $[1350,1500]$. Each row uses the same vertical scale in both panels so that changes in amplitude are visible.

## Numerical checks and findings

The baseline solver uses a relative tolerance of $10^{-8}$, an absolute tolerance of $10^{-10}$, and a maximum internal step of $1.0$. For the representative pairs and selected grid cells, the verification reruns tighten both tolerances by a factor of 100, halve the maximum internal step, and sample every $0.025$ time units.

The script compares both integrations on the original sampling grid to measure the effect of solver refinement. It then compares the original and finer grids using the same refined integration to measure the effect of output sampling on maxima and minima. The largest observed trajectory difference was $2.36\times10^{-5}$ population units. The largest difference in the four metrics was $4.26\times10^{-7}$ from solver refinement and $2.48\times10^{-5}$ from finer output sampling. These are observed differences for the checked pairs. The script also checks the numerical states for nonfinite values and the reconstructed populations for invalid values. All 441 baseline runs passed those checks.

- **The predation-pressure delay had the stronger destabilizing effect for these parameters and histories.** With the other delay held at zero, the first persistent cycles on the grid appeared at $\tau_1=2.75$ and $\tau_2=4.50$, respectively. The $(2,1)$ trajectory sustained oscillations, while $(1,2)$ approached equilibrium. The grid onsets are finite-time observations at $0.25$ delay resolution.
- **The equal-delay runs agreed with the paper's stated stability pattern.** At equal delays of 1, the oscillations decayed to a coexistence equilibrium near $(N,P)=(2.041,8.122)$. At equal delays of 2, the simulation sustained oscillations with a period of about 32.8 time units. Figure 4 of the paper shows cycles about four time units apart, so the reproduction differs substantially in timing.
- **Some near-boundary runs were still decaying at $t=6000$.** The half-range and the follow-up trend together give a fuller picture of those cases than the heatmap color alone.

## Running and navigating the script

Open the project folder in VS Code, select an Anaconda Python interpreter with NumPy, SciPy, and Matplotlib, and run [predator_prey_extension.py](predator_prey_extension.py) using **Run Python File**. The script takes no command-line arguments. Initial histories, model parameters, delay values, time windows, and tolerances are near the top of the file. The script saves all seven PNGs at 350 DPI in the **figures/** folder beside the script, then opens the figures through Matplotlib on an interactive backend.

| Function | Role |
| --- | --- |
| **main** | Builds the delay and time grids and runs the experiments in order |
| **simulate** | Integrates one delay pair and returns sampled prey and predator populations |
| **window_metrics** and **sweep** | Compute the post-transient metrics at every delay pair |
| **oscillation_status** and **follow_up** | Compare late-window amplitudes and extend changing cases |
| **verify** | Compares baseline and refined trajectories and metrics |
| **make_figures** | Saves the four heatmaps, two reproduction attempts, and representative trajectories |

## Reference

Wafula, N. K., and Apima, S. B. (2025). *Mathematical Modeling of Ecological Consequences of Climate-Induced Phenological Shifts on Predator-Prey Dynamics*. Asian Journal of Probability and Statistics, 27(4), 28–43. [DOI](https://doi.org/10.9734/ajpas/2025/v27i4737) · [Project copy of the paper](predator_prey_original_paper.pdf)
