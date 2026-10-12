"""Live matplotlib visualization for the wave-equation simulation.

Keeps the animation/UI wiring (figure, FuncAnimation) separate from
the physics in :mod:`pipe_wave.acoustic_simulation`.
"""

from collections import deque

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from pipe_wave.config import default_membrane_configs
from pipe_wave.system import CoupledPipeSystem


def run_app() -> None:
    pipe_config, membrane_config = default_membrane_configs()
    system = CoupledPipeSystem.from_configs(
        pipe_config,
        membrane_config=membrane_config,
    )
    pipe_sim = system.pipe
    distributed_membrane = system.membrane

    sim_time_per_frame = 0.00005
    history_duration = 0.05
    membrane_display_limit = 1e-8
    displacement_times: deque[float] = deque([0.0])
    displacement_history: deque[float] = deque([0.0])

    fig, (pressure_ax, boundary_ax) = plt.subplots(
        2,
        1,
        height_ratios=(3, 2),
        layout="constrained",
    )

    pressure_line, = pressure_ax.plot(pipe_sim.x_pressure, pipe_sim.pressure)

    pressure_ax.set_xlim(0, pipe_sim.length)
    pressure_ax.set_ylim(-1.1, 1.1)
    pressure_ax.set_xlabel("Position (m)")
    pressure_ax.set_ylabel("Pressure (Pa)")

    time_text = pressure_ax.text(0.02, 0.95, "", transform=pressure_ax.transAxes)

    if distributed_membrane is not None:
        membrane_x = np.concatenate((-distributed_membrane.r[:0:-1], distributed_membrane.r))
        membrane_displacement = np.concatenate(
            (
                distributed_membrane.displacement[:0:-1],
                distributed_membrane.displacement,
            )
        )
        boundary_line, = boundary_ax.plot(membrane_x, membrane_displacement, color="tab:orange")
        boundary_ax.axhline(0.0, color="black", linewidth=0.8)
        boundary_ax.set_xlim(-distributed_membrane.radius, distributed_membrane.radius)
        boundary_ax.set_ylim(-membrane_display_limit, membrane_display_limit)
        boundary_ax.set_xlabel("Membrane diameter position (m)")
        boundary_ax.set_ylabel("Displacement (m)")
        boundary_ax.set_title("Membrane cross-section at pipe end")
    else:
        boundary_line, = boundary_ax.plot([], [], color="tab:orange")
        boundary_ax.set_xlim(0, history_duration)
        boundary_ax.set_xlabel("Time (s)")
        boundary_ax.set_ylabel("End displacement (m)")
        boundary_ax.set_title("Mass-spring end displacement")

    def update(_frame: int):
        nonlocal membrane_display_limit

        system.advance(sim_time_per_frame)
        pressure_line.set_ydata(pipe_sim.pressure)

        if distributed_membrane is not None:
            membrane_displacement = np.concatenate(
                (
                    distributed_membrane.displacement[:0:-1],
                    distributed_membrane.displacement,
                )
            )
            boundary_line.set_ydata(membrane_displacement)
            displacement_scale = np.max(np.abs(membrane_displacement))
            if displacement_scale > membrane_display_limit:
                membrane_display_limit = 1.2 * displacement_scale
                boundary_ax.set_ylim(
                    -membrane_display_limit,
                    membrane_display_limit,
                )
        else:
            assert system.mass_spring is not None
            displacement_times.append(pipe_sim.time)
            displacement_history.append(system.mass_spring.displacement)
            while displacement_times[0] < pipe_sim.time - history_duration:
                displacement_times.popleft()
                displacement_history.popleft()

            history_times = np.fromiter(displacement_times, dtype=float)
            history_displacements = np.fromiter(displacement_history, dtype=float)
            boundary_line.set_data(history_times, history_displacements)
            boundary_ax.set_xlim(
                max(0.0, pipe_sim.time - history_duration),
                max(history_duration, pipe_sim.time),
            )
            displacement_scale = max(np.max(np.abs(history_displacements)), 1e-12)
            boundary_ax.set_ylim(-1.2 * displacement_scale, 1.2 * displacement_scale)

        # Update displayed time
        time_text.set_text(
            f"t = {pipe_sim.time:.4f} s"
        )
        return pressure_line, boundary_line, time_text

    _animation = FuncAnimation(
        fig,
        update,
        interval=10,
        blit=False,
    )

    plt.show()
