"""Plot a frequency sweep for the live application's coupled pipe and membrane.

Run with ``uv run python frequency_sweep.py``.
"""

from dataclasses import replace
from math import ceil
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from pipe_wave.analysis import (
    reflection_coefficient,
    simulated_specific_mechanical_impedance,
    simulated_reflection_coefficient,
    specific_mechanical_impedance,
)
from pipe_wave.config import MembraneConfig, PipeConfig, default_coupled_configs
from pipe_wave.system import CoupledPipeSystem


FREQUENCIES = np.arange(10.0, 201.0, 1.0)
DAMPING_COEFFICIENTS = (0.2, 4.12, 15.0)
SETTLING_DURATION = 0.3
MINIMUM_MEASUREMENT_DURATION = 0.2


def measurement_steps(frequency: float, dt: float) -> int:
    """Return steps for at least 0.2 s and an integer number of drive cycles."""
    measurement_cycles = ceil(MINIMUM_MEASUREMENT_DURATION * frequency)
    return round(measurement_cycles / (frequency * dt))


def steady_state_response(
    pipe_config: PipeConfig, membrane_config: MembraneConfig
) -> tuple[complex, complex]:
    """Return simulated impedance and reflection coefficient from a late window."""
    system = CoupledPipeSystem.from_configs(pipe_config, membrane_config)
    system.advance(SETTLING_DURATION)

    sample_count = measurement_steps(
        pipe_config.source_frequency,
        pipe_config.dt,
    )
    pressure_samples = np.empty(sample_count)
    velocity_samples = np.empty(sample_count)
    time_samples = np.empty(sample_count)
    for step in range(sample_count):
        system.step()
        assert system.membrane is not None
        pressure_samples[step] = system.membrane.pressure_difference
        velocity_samples[step] = system.membrane.velocity
        time_samples[step] = system.membrane.time

    return (
        simulated_specific_mechanical_impedance(
            pressure_samples,
            velocity_samples,
            time_samples,
            pipe_config.source_frequency,
        ),
        simulated_reflection_coefficient(
            pressure_samples,
            velocity_samples,
            time_samples,
            pipe_config.source_frequency,
            density=pipe_config.density,
            sound_speed=pipe_config.sound_speed,
        ),
    )


def show_progress(completed: int, total: int, started_at: float) -> None:
    """Print a single-line progress bar for the simulated sweep points."""
    elapsed = perf_counter() - started_at
    fraction = completed / total
    bar_width = 30
    filled_width = round(bar_width * fraction)
    bar = "#" * filled_width + "-" * (bar_width - filled_width)
    estimated_remaining = elapsed * (1 / fraction - 1)
    print(
        f"\rSweep [{bar}] {completed}/{total} ({fraction:.0%}) "
        f"elapsed {elapsed:.0f}s, ETA {estimated_remaining:.0f}s",
        end="",
        flush=True,
    )


def main() -> None:
    """Run the analytical and simulated membrane frequency sweep."""
    base_pipe_config, base_membrane_config = default_coupled_configs()

    figure, (impedance_ax, phase_ax, reflection_ax) = plt.subplots(
        1,
        3,
        figsize=(15, 4),
        layout="constrained",
    )

    impedance_ax.set_ylabel("|Zₛ| (Pa·s/m)")
    impedance_ax.set_title("Specific mechanical impedance magnitude")

    phase_ax.set_ylabel("Phase of Zₛ (degrees)")
    phase_ax.set_title("Specific mechanical impedance phase")

    reflection_ax.set_xlabel("Frequency (Hz)")
    reflection_ax.set_ylabel("|Γ|")
    reflection_ax.set_title("Reflection-coefficient magnitude")

    total_points = len(DAMPING_COEFFICIENTS) * len(FREQUENCIES)
    completed_points = 0
    started_at = perf_counter()
    print(f"Running {total_points} simulated sweep points.")

    for damping in DAMPING_COEFFICIENTS:
        membrane_config = replace(base_membrane_config, damping=damping)
        impedance = np.asarray(
            [
                specific_mechanical_impedance(membrane_config, frequency)
                for frequency in FREQUENCIES
            ]
        )
        simulated_impedances = []
        simulated_reflections = []
        for frequency in FREQUENCIES:
            simulated_impedance, simulated_reflection = steady_state_response(
                replace(base_pipe_config, source_frequency=frequency),
                membrane_config,
            )
            simulated_impedances.append(simulated_impedance)
            simulated_reflections.append(simulated_reflection)
            completed_points += 1
            show_progress(completed_points, total_points, started_at)
        label = f"Damping = {damping:g} N·s/m"
        color = f"C{DAMPING_COEFFICIENTS.index(damping)}"
        simulated_impedances = np.asarray(simulated_impedances)
        analytical_reflections = np.asarray(
            [
                reflection_coefficient(
                    value,
                    density=base_pipe_config.density,
                    sound_speed=base_pipe_config.sound_speed,
                )
                for value in impedance
            ]
        )
        simulated_reflections = np.asarray(simulated_reflections)

        impedance_ax.plot(
            FREQUENCIES,
            np.abs(impedance),
            color=color,
            label=f"Analytical, {label}",
        )
        impedance_ax.plot(
            FREQUENCIES,
            np.abs(simulated_impedances),
            color=color,
            linestyle="--",
            label=f"Simulation, {label}",
        )
        phase_ax.plot(
            FREQUENCIES,
            np.degrees(np.angle(impedance)),
            color=color,
            label=f"Analytical, {label}",
        )
        phase_ax.plot(
            FREQUENCIES,
            np.degrees(np.angle(simulated_impedances)),
            color=color,
            linestyle="--",
            label=f"Simulation, {label}",
        )
        reflection_ax.plot(
            FREQUENCIES,
            np.abs(analytical_reflections),
            color=color,
            label=f"Analytical, {label}",
        )
        reflection_ax.plot(
            FREQUENCIES,
            np.abs(simulated_reflections),
            color=color,
            linestyle="--",
            label=f"Simulation, {label}",
        )

    for axis in (impedance_ax, phase_ax, reflection_ax):
        axis.grid()
        axis.legend()

    print("\nSweep complete.")
    plt.show()


if __name__ == "__main__":
    main()
