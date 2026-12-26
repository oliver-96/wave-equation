"""Validate the coupled distributed membrane with a frequency sweep.

Run with ``uv run python membrane_frequency_sweep.py``.  At each drive
frequency the script solves for phasors of the final pipe-cell pressure, the
pipe-end (disk-average) velocity, and the membrane-centre displacement.
"""

from dataclasses import replace
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from pipe_wave.analysis import (
    measurement_steps,
    membrane_frequency_response,
    reflection_coefficient,
    single_frequency_phasor,
)
from pipe_wave.config import MembraneConfig, PipeConfig, default_membrane_configs
from pipe_wave.system import CoupledPipeSystem


# Covers the first three axisymmetric modes (about 121, 278, and 434 Hz).
FREQUENCIES = np.linspace(50.0, 500.0, 9001)
SETTLING_DURATION = 0.25
MINIMUM_MEASUREMENT_DURATION = 0.2


def steady_state_phasors(
    pipe_config: PipeConfig,
    membrane_config: MembraneConfig,
    *,
    settling_duration: float = SETTLING_DURATION,
    minimum_measurement_duration: float = MINIMUM_MEASUREMENT_DURATION,
) -> tuple[complex, complex, complex]:
    """Estimate phasors by time stepping for comparison with the direct solve."""
    system = CoupledPipeSystem.from_configs(
        pipe_config,
        membrane_config=membrane_config,
    )
    system.advance(settling_duration)

    sample_count = measurement_steps(
        pipe_config.source_frequency,
        pipe_config.dt,
        minimum_duration=minimum_measurement_duration,
    )
    pressure_samples = np.empty(sample_count)
    velocity_samples = np.empty(sample_count)
    centre_displacement_samples = np.empty(sample_count)
    time_samples = np.empty(sample_count)

    for step in range(sample_count):
        system.step()
        assert system.membrane is not None
        # ``velocity[-1]`` is set from the membrane's disk-area-average velocity.
        pressure_samples[step] = system.pipe.pressure[-1]
        velocity_samples[step] = system.pipe.velocity[-1]
        centre_displacement_samples[step] = system.membrane.displacement[0]
        time_samples[step] = system.pipe.time

    frequency = pipe_config.source_frequency
    return (
        single_frequency_phasor(pressure_samples, time_samples, frequency),
        single_frequency_phasor(velocity_samples, time_samples, frequency),
        single_frequency_phasor(
            centre_displacement_samples,
            time_samples,
            frequency,
        ),
    )


def show_progress(completed: int, total: int, started_at: float) -> None:
    """Print a single-line progress bar for the frequency sweep."""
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
    """Sweep the full coupled pipe and distributed membrane system."""
    base_pipe_config, membrane_config = default_membrane_configs()
    centre_displacements = []
    boundary_impedances = []
    reflections = []
    started_at = perf_counter()
    print(f"Running {len(FREQUENCIES)} coupled membrane sweep points.")

    for completed, frequency in enumerate(FREQUENCIES, start=1):
        pipe_config = replace(base_pipe_config, source_frequency=frequency)
        response = membrane_frequency_response(pipe_config, membrane_config)
        pressure = response.pressure[-1]
        average_velocity = response.velocity[-1]
        centre_displacement = response.displacement[0]
        if average_velocity == 0:
            raise ValueError("membrane boundary velocity phasor must not be zero")
        impedance = pressure / average_velocity
        boundary_impedances.append(impedance)
        reflections.append(
            reflection_coefficient(
                impedance,
                density=pipe_config.density,
                sound_speed=pipe_config.sound_speed,
            )
        )
        centre_displacements.append(abs(centre_displacement))
        if completed % 100 == 0 or completed == len(FREQUENCIES):
            show_progress(completed, len(FREQUENCIES), started_at)

    centre_displacements = np.asarray(centre_displacements)
    boundary_impedances = np.asarray(boundary_impedances)
    reflections = np.asarray(reflections)

    figure, (displacement_ax, impedance_ax, reflection_ax) = plt.subplots(
        3,
        1,
        figsize=(9, 10),
        sharex=True,
        layout="constrained",
    )

    displacement_ax.semilogy(FREQUENCIES, centre_displacements, color="tab:orange")
    displacement_ax.set_ylabel(r"$|\hat w(0)|$ (m)")
    displacement_ax.set_title("Membrane centre displacement")

    impedance_ax.semilogy(
        FREQUENCIES,
        np.abs(boundary_impedances),
        color="tab:blue",
        label=r"$|z_{boundary}|$",
    )
    impedance_ax.set_ylabel("Impedance (Pa·s/m)")
    phase_ax = impedance_ax.twinx()
    phase_ax.plot(
        FREQUENCIES,
        np.degrees(np.angle(boundary_impedances)),
        color="tab:red",
        label="phase",
    )
    phase_ax.set_ylabel("Phase (degrees)", color="tab:red")
    impedance_ax.set_title("Boundary impedance")

    reflection_ax.plot(FREQUENCIES, np.abs(reflections), color="tab:green")
    reflection_ax.set_xlabel("Drive frequency (Hz)")
    reflection_ax.set_ylabel(r"$|\Gamma|$")
    reflection_ax.set_title("Boundary reflection coefficient")

    for axis in (displacement_ax, impedance_ax, reflection_ax):
        axis.grid()

    print("\nSweep complete.")
    plt.show()


if __name__ == "__main__":
    main()
