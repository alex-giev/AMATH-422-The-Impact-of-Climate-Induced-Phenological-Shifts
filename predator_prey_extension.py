"""Simulate the two-delay extension of Wafula and Apima (2025), Eq. (1).

Paper DOI 10.9734/ajpas/2025/v27i4737. Equal delays give Eq. (1).
Run this file with an Anaconda Python interpreter and a Matplotlib GUI backend.
"""

from bisect import bisect_left
from math import ceil, exp, log
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


# Table 1 of the paper.
R, K = 1.0, 10.0
ALPHA, H = 0.1, 0.1
BETA, D = 0.5, 0.1

# The paper does not specify the simulation histories. Both populations are
# constant for t <= 0 in every run, including the figure reproduction attempts.
HISTORY = np.array([5.0, 2.0]) # [initial N, initial P]

MAX_DELAY = 5.0
DELAY_STEP = 0.25
END_TIME = 1500.0
TRANSIENT_END = 900.0
LATE_WINDOW_START = 1200.0
FOLLOWUP_END = 6000.0
SAMPLE_INTERVAL = 0.05

RTOL, ATOL = 1e-8, 1e-10
MAX_SOLVER_STEP = 1.0
REFINEMENT_FACTOR = 100.0
TRAJECTORY_ERROR_LIMIT = 1e-3
METRIC_ERROR_LIMIT = 1e-4

# An operational test for persistence across two late windows. Units are
# populations for the amplitude floor and a fractional change for the drift.
AMPLITUDE_FLOOR = 1e-3
MAX_AMPLITUDE_DRIFT = 0.05

REPRESENTATIVE_PAIRS = [(0, 0), (1, 1), (2, 2), (2, 0), (0, 2), (1, 2), (2, 1)]
PAPER_FIGURES = [(3, 1, 5.0), (4, 2, 50.0)]
FIGURE_DIR = Path(__file__).resolve().parent / "figures"
FIGURE_DPI = 350
PREY_COLOR, PREDATOR_COLOR = "#0072b2", "#d55e00"


def simulate(tau1, tau2, times, *, rtol=RTOL, atol=ATOL, max_step=MAX_SOLVER_STEP):
    """Return populations sampled at increasing times starting at zero.

    Integrate log(N) to preserve relative accuracy when prey nearly vanish.
    The predator coordinate is P and the returned samples are both populations.
    """
    if not np.isfinite([tau1, tau2]).all() or min(tau1, tau2) < 0:
        raise ValueError("Delays must be finite and nonnegative.")
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Sample times must increase from zero and be finite.")

    # Each ODE interval is at most as long as the shortest nonzero delay.
    # Its delayed arguments therefore fall inside the known history or in a
    # completed interval, even when solve_ivp takes an intermediate RK stage.
    # With both delays zero there is just one ordinary differential equation.
    end_time = times[-1]
    positive_delays = [delay for delay in (tau1, tau2) if delay > 0]
    width = min(positive_delays, default=end_time)
    ends, interpolants = [], []
    start = 0.0
    history_state = np.array([log(HISTORY[0]), HISTORY[1]])
    state_at_start = history_state
    samples = np.empty((2, len(times)))
    samples[:, 0] = state_at_start
    sample_start = 1
    roundoff = 8 * np.spacing(end_time)

    def past_state(query):
        if query <= 0:
            return history_state
        if query >= start:
            if query - start > roundoff:
                raise RuntimeError("A delayed query reached beyond the known history.")
            # A query at the current interval boundary can round slightly up.
            return state_at_start
        index = bisect_left(ends, query)
        return interpolants[index](query)

    def rhs(time, state):
        log_prey, predator = state
        prey = exp(log_prey)
        if tau2 == 0:
            growth_prey, growth_predator = prey, predator
        else:
            past_log_prey, growth_predator = past_state(time - tau2)
            growth_prey = exp(past_log_prey)

        if tau1 == tau2:
            predation_predator = growth_predator
        elif tau1 == 0:
            predation_predator = predator
        else:
            predation_predator = past_state(time - tau1)[1]

        # Divide the prey equation by N to obtain d(log N)/dt.
        predation_per_prey = ALPHA * predation_predator / (1 + ALPHA * H * prey)
        births = (
            BETA * ALPHA * growth_prey * growth_predator / (1 + ALPHA * H * growth_prey)
        )
        return [R * (1 - prey / K) - predation_per_prey, births - D * predator]

    for segment in range(1, ceil(end_time / width) + 1):
        end = min(segment * width, end_time)
        if end <= start:
            continue
        # Try the full available step first. RK45 can reject it and take
        # smaller internal steps to meet the requested error tolerances.
        step = solve_ivp(
            rhs, (start, end), state_at_start, method="RK45",
            rtol=rtol, atol=atol, max_step=max_step,
            first_step=min(end - start, max_step), dense_output=True,
        )
        if not step.success:
            raise RuntimeError(f"Integration failed for {(tau1, tau2)} at {start}: {step.message}")
        if not np.isfinite(step.y).all() or np.any(step.y[1] < 0):
            raise RuntimeError(f"Invalid population for {(tau1, tau2)} on [{start}, {end}].")

        # Sample this interval in one vectorized call. Save its continuous
        # solution so later intervals can evaluate arbitrary delayed times.
        sample_end = times.searchsorted(end, side="right")
        if sample_end > sample_start:
            samples[:, sample_start:sample_end] = step.sol(times[sample_start:sample_end])
        sample_start = sample_end
        ends.append(end)
        interpolants.append(step.sol)
        start, state_at_start = end, step.y[:, -1]

    if sample_start != len(times):
        raise RuntimeError("Integration ended before the final sample.")
    np.exp(samples[0], out=samples[0])
    if not np.isfinite(samples).all() or np.any(samples[0] <= 0) or np.any(samples[1] < 0):
        raise RuntimeError(f"Invalid sampled population for {(tau1, tau2)}.")
    return samples


def window_metrics(populations):
    """Return prey and predator half-ranges, followed by their minima."""
    minima = np.min(populations, axis=1)
    return np.concatenate(((np.max(populations, axis=1) - minima) / 2, minima))


def oscillation_status(early, late):
    """Use successive half-ranges to describe finite-time behavior."""
    measurable = late >= AMPLITUDE_FLOOR
    if np.all(measurable & (np.abs(late - early) <= MAX_AMPLITUDE_DRIFT * late)):
        return "persistent"
    if np.any(measurable):
        return "still changing"
    return "below the amplitude floor"


def sweep(delays, times):
    """Run every pair and retain full trajectories for the requested plots."""
    before = (times >= TRANSIENT_END) & (times <= LATE_WINDOW_START)
    after = times >= LATE_WINDOW_START
    metrics = np.empty((len(delays), len(delays), 4))
    sustained = np.zeros((len(delays), len(delays)), dtype=bool)
    changing = sustained.copy()
    trajectories = {}
    global_minimum = np.full(2, np.inf)

    # Rows are tau2 and columns are tau1, matching the plotted y and x axes.
    for row, tau2 in enumerate(delays.tolist()):
        for col, tau1 in enumerate(delays.tolist()):
            pair = (tau1, tau2)
            populations = simulate(*pair, times)
            global_minimum = np.minimum(global_minimum, populations.min(axis=1))
            early = window_metrics(populations[:, before])[:2]
            late = window_metrics(populations[:, after])[:2]
            metrics[row, col] = window_metrics(populations[:, before | after])

            # Require both species to have measurable, nearly unchanged
            # amplitudes. The other above-floor cases are still changing.
            status = oscillation_status(early, late)
            sustained[row, col] = status == "persistent"
            changing[row, col] = status == "still changing"
            if pair in REPRESENTATIVE_PAIRS:
                trajectories[pair] = populations
                print(f"  {pair} late half-ranges {early} -> {late}", flush=True)

        print(f"Sweep row {row + 1}/{len(delays)} complete (tau2 = {tau2:g})", flush=True)

    print(f"Smallest sampled populations over all full runs (N, P): {global_minimum}")
    return metrics, sustained, changing, trajectories


def follow_up(delays, changing):
    """Extend the runs whose measurable amplitudes are still changing."""
    if not changing.any():
        return
    window_length = END_TIME - LATE_WINDOW_START
    times = np.linspace(0, FOLLOWUP_END, round(FOLLOWUP_END / SAMPLE_INTERVAL) + 1)
    # Leave a gap between windows so a small decay per cycle can accumulate.
    early_start = FOLLOWUP_END / 2
    late_start = FOLLOWUP_END - window_length
    before = (times >= early_start) & (times <= early_start + window_length)
    after = times >= late_start
    print(
        f"\nFollow-up half-ranges for [{early_start:g}, {early_start + window_length:g}]"
        f" and [{late_start:g}, {FOLLOWUP_END:g}]",
        flush=True,
    )
    for row, col in np.argwhere(changing):
        pair = (float(delays[col]), float(delays[row]))
        populations = simulate(*pair, times)
        early = window_metrics(populations[:, before])[:2]
        late = window_metrics(populations[:, after])[:2]
        status = oscillation_status(early, late)
        if status == "still changing" and np.all(late < early):
            status = "still decaying"
        print(f"  {pair}: {early} -> {late} ({status})", flush=True)


def verify(delays, times, metrics, sustained, changing, trajectories):
    """Refine solver tolerances and sampling on representative grid cells."""
    strongest_row, strongest_col = np.unravel_index(
        np.argmax(metrics[:, :, 0]), sustained.shape
    )
    pairs = dict.fromkeys([
        *REPRESENTATIVE_PAIRS, (MAX_DELAY, 0), (0, MAX_DELAY), (MAX_DELAY, MAX_DELAY),
        (float(delays[strongest_col]), float(delays[strongest_row])),
    ])
    # Test the least pronounced persistent case and the largest still-changing
    # case because both lie closer to the limit of the late-window diagnosis.
    for mask, choose in [(sustained, np.argmin), (changing, np.argmax)]:
        if mask.any():
            rows, cols = np.nonzero(mask)
            index = choose(metrics[rows, cols, 0])
            pairs[(float(delays[cols[index]]), float(delays[rows[index]]))] = None

    # The refined grid contains the baseline grid at every second point.
    fine_times = np.linspace(0, END_TIME, 2 * (len(times) - 1) + 1)
    keep = times >= TRANSIENT_END
    fine_keep = fine_times >= TRANSIENT_END
    max_errors = np.zeros(3)
    print("\nRefinement errors (trajectory, solver metrics, sampling metrics)")
    for pair in pairs:
        baseline = trajectories.get(pair)
        if baseline is None:
            baseline = simulate(*pair, times)
        fine = simulate(
            *pair, fine_times, rtol=RTOL / REFINEMENT_FACTOR,
            atol=ATOL / REFINEMENT_FACTOR, max_step=MAX_SOLVER_STEP / 2,
        )
        fine_on_base = fine[:, ::2]
        base_metrics = window_metrics(baseline[:, keep])
        solver_metrics = window_metrics(fine_on_base[:, keep])
        fine_metrics = window_metrics(fine[:, fine_keep])
        errors = np.array([
            np.max(np.abs(baseline - fine_on_base)),
            np.max(np.abs(base_metrics - solver_metrics)),
            np.max(np.abs(solver_metrics - fine_metrics)),
        ])
        print(f"  {pair}: {errors[0]:.2e}, {errors[1]:.2e}, {errors[2]:.2e}", flush=True)
        max_errors = np.maximum(max_errors, errors)

    print(f"Largest refinement errors: {max_errors}")
    if max_errors[0] > TRAJECTORY_ERROR_LIMIT or np.any(max_errors[1:] > METRIC_ERROR_LIMIT):
        raise RuntimeError("Refinement exceeded the configured accuracy limits.")


def report_sweep(delays, metrics, sustained, changing):
    """Compare equal-delay runs and one-delay slices using late-time data."""
    print(f"\nHeatmap window [{TRANSIENT_END:g}, {END_TIME:g}]")
    print(f"Persistent in both late windows: {sustained.sum()}/{sustained.size}")
    print(f"Still changing above the amplitude floor: {changing.sum()}/{changing.size}")
    diagonal = np.arange(len(delays))
    for label, mask, amplitudes in [
        ("tau1 alone", sustained[0, :], metrics[0, :, :2]),
        ("tau2 alone", sustained[:, 0], metrics[:, 0, :2]),
        ("equal delays", sustained.diagonal(), metrics[diagonal, diagonal, :2]),
    ]:
        observed = delays[mask]
        onset = f"{observed[0]:g}" if observed.size else "none on the grid"
        print(f"{label}: first persistent delay {onset}; at delay {delays[-1]:g}, half-ranges {amplitudes[-1]}")
    # Swapping the two delays compares increasing one delay versus the other
    # at the same total delay across all off-diagonal pairs.
    rows, cols = np.tril_indices(len(delays), k=-1)
    differences = metrics[cols, rows, :2] - metrics[rows, cols, :2]
    print(f"Mean half-range difference (larger tau1 minus larger tau2): {differences.mean(axis=0)}")


def plot_populations(ax, times, populations):
    ax.plot(times, populations[0], color=PREY_COLOR, label="Prey (N)")
    ax.plot(times, populations[1], color=PREDATOR_COLOR, label="Predator (P)")
    ax.set_xlim(times[0], times[-1])
    ax.grid(alpha=0.22)


def make_figures(delays, times, metrics, trajectories):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for number, delay, plot_end in PAPER_FIGURES:
        selected = times <= plot_end
        fig, ax = plt.subplots(figsize=(6.6, 4.1), layout="constrained")
        plot_populations(ax, times[selected], trajectories[(delay, delay)][:, selected])
        ax.set(
            title=rf"Paper Figure {number} reproduction attempt ($\tau_1=\tau_2={delay}$)",
            xlabel="Time", ylabel="Population", ylim=(0, None),
        )
        ax.legend()
        fig.savefig(FIGURE_DIR / f"paper_figure_{number}_attempt.png", dpi=FIGURE_DPI)

    heatmaps = [
        ("Prey oscillation amplitude", "Half-range", "prey_amplitude"),
        ("Predator oscillation amplitude", "Half-range", "predator_amplitude"),
        ("Minimum prey population", "Prey population", "minimum_prey"),
        ("Minimum predator population", "Predator population", "minimum_predator"),
    ]
    for index, (title, color_label, filename) in enumerate(heatmaps):
        fig, ax = plt.subplots(figsize=(6.6, 5.5), layout="constrained")
        mesh = ax.pcolormesh(delays, delays, metrics[:, :, index], shading="nearest", cmap="viridis")
        # Half-cell padding keeps the grid endpoints centered in their cells.
        edge = DELAY_STEP / 2
        ax.set(
            title=f"{title} for t = {TRANSIENT_END:g}–{END_TIME:g}",
            xlabel=r"Predation pressure delay $\tau_1$",
            ylabel=r"Predator growth delay $\tau_2$",
            xlim=(delays[0] - edge, delays[-1] + edge),
            ylim=(delays[0] - edge, delays[-1] + edge),
            aspect="equal",
        )
        ax.plot(delays, delays, color="white", linestyle="--", linewidth=1.4,
                label=r"Original model ($\tau_1=\tau_2$)")
        ax.legend(loc="upper left", labelcolor="white", facecolor="#252525", framealpha=0.9)
        fig.colorbar(mesh, ax=ax, label=color_label)
        fig.savefig(FIGURE_DIR / f"{filename}.png", dpi=FIGURE_DPI)

    # Each pair uses the same vertical scale across its early and late panels.
    fig, axes = plt.subplots(len(REPRESENTATIVE_PAIRS), 2, sharey="row", sharex="col",
                             figsize=(10.5, 13), layout="constrained")
    fig.suptitle("Representative prey and predator trajectories")
    early = times <= 150
    late = times >= END_TIME - 150
    for row, pair in enumerate(REPRESENTATIVE_PAIRS):
        populations = trajectories[pair]
        for ax, selected in zip(axes[row], (early, late)):
            plot_populations(ax, times[selected], populations[:, selected])
        axes[row, 0].set_ylim(0, 1.06 * populations[:, early | late].max())
        axes[row, 0].set_ylabel(rf"$({pair[0]},\,{pair[1]})$")
    axes[0, 0].set_title(r"Early time   |   Rows show $(\tau_1,\tau_2)$")
    axes[0, 1].set_title("Late time")
    axes[0, 1].legend(loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("Time")
    fig.supylabel("Population")
    fig.savefig(FIGURE_DIR / "representative_trajectories.png", dpi=FIGURE_DPI)


def main():
    delays = np.linspace(0, MAX_DELAY, round(MAX_DELAY / DELAY_STEP) + 1)
    times = np.linspace(0, END_TIME, round(END_TIME / SAMPLE_INTERVAL) + 1)
    prey_eq = D / (ALPHA * (BETA - D * H))
    predator_eq = R * (1 - prey_eq / K) * (1 + ALPHA * H * prey_eq) / ALPHA
    print(f"Coexistence equilibrium (N, P): ({prey_eq:.6f}, {predator_eq:.6f})")
    print(f"Constant history (N, P): {HISTORY}\n")
    metrics, sustained, changing, trajectories = sweep(delays, times)
    report_sweep(delays, metrics, sustained, changing)
    follow_up(delays, changing)
    verify(delays, times, metrics, sustained, changing, trajectories)
    make_figures(delays, times, metrics, trajectories)
    print(f"\nSaved {len(plt.get_fignums())} figures to {FIGURE_DIR}", flush=True)
    plt.show()


if __name__ == "__main__":
    main()
