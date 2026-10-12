import numpy as np


class Membrane:
    def __init__(
        self,
        radius: float,
        radial_cells: int,
        surface_density: float,
        tension: float,
        damping: float,
        dt: float,
    ) -> None:
        if radius <= 0:
            raise ValueError("radius must be positive")
        if radial_cells < 1:
            raise ValueError("radial_cells must be at least one")
        if surface_density <= 0:
            raise ValueError("surface_density must be positive")
        if tension < 0:
            raise ValueError("tension must be non-negative")
        if damping < 0:
            raise ValueError("damping must be non-negative")
        if dt <= 0:
            raise ValueError("dt must be positive")

        self.radius = radius
        self.N = radial_cells
        self.surface_density = surface_density
        self.tension = tension
        self.damping = damping
        self.dt = dt

        self.dr = radius / radial_cells

        self.r = np.linspace(
            0.0,
            radius,
            radial_cells + 1,
        )

        self.displacement = np.zeros(radial_cells + 1)
        self.velocity = np.zeros(radial_cells + 1)

        self.time = 0.0

    def laplacian(self) -> np.ndarray:
        lap = np.zeros_like(self.displacement)

        w = self.displacement
        r = self.r
        dr = self.dr

        # Centre of membrane
        lap[0] = (
            4 * (w[1] - w[0])
            / dr**2
        )

        # Interior nodes
        lap[1:self.N] = (
            (w[2:] - 2 * w[1:self.N] + w[:-2])
            / dr**2
            +
            (w[2:] - w[:-2])
            / (
                2
                * dr
                * r[1:self.N]
            )
        )

        return lap

    def apply_boundary_conditions(self) -> None:
        # Fixed outer edge
        self.displacement[-1] = 0.0
        self.velocity[-1] = 0.0

    def step(self, pressure: float) -> None:
        """Advance the membrane using the uniform pipe-end pressure."""
        lap = self.laplacian()

        acceleration = (
            pressure
            - self.damping * self.velocity
            + self.tension * lap
        ) / self.surface_density

        self.velocity += (
            acceleration * self.dt
        )

        self.displacement += (
            self.velocity * self.dt
        )

        self.apply_boundary_conditions()

        self.time += self.dt

    def average_velocity(self) -> float:
        """Return the disk-area-average normal velocity.

        The axisymmetric area element is ``2 * pi * r * dr``.  The common
        factors cancel when taking the disk average, leaving the radial
        trapezoidal integral below (``np.trapezoid`` is NumPy's current
        replacement for the removed ``np.trapz``).
        """
        return 2 * np.trapezoid(self.velocity * self.r, self.r) / self.radius**2


def simulate() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    membrane = Membrane(
        radius=0.05,
        radial_cells=100,
        surface_density=0.2,
        tension=50.0,
        damping=1.0,
        dt=1e-6,
    )

    # -----------------------------
    # Pressure forcing
    # -----------------------------

    pressure_amplitude = 10.0  # Pa
    frequency = 120.0          # Hz

    # Analytical fundamental frequency
    alpha_1 = 2.4048255577

    expected_frequency = (
        alpha_1
        / (
            2
            * np.pi
            * membrane.radius
        )
        * np.sqrt(
            membrane.tension
            / membrane.surface_density
        )
    )

    print(
        f"Expected fundamental frequency: "
        f"{expected_frequency:.2f} Hz"
    )

    # -----------------------------
    # Full-diameter display
    # -----------------------------

    x_display = np.concatenate((
        -membrane.r[:0:-1],
        membrane.r,
    ))

    w_display = np.concatenate((
        membrane.displacement[:0:-1],
        membrane.displacement,
    ))

    # -----------------------------
    # Plot setup
    # -----------------------------

    fig, ax = plt.subplots()

    line, = ax.plot(
        x_display,
        w_display,
    )

    ax.axhline(
        0.0,
        linewidth=0.8,
    )

    time_text = ax.text(
        0.02,
        0.95,
        "",
        transform=ax.transAxes,
    )

    pressure_text = ax.text(
        0.02,
        0.89,
        "",
        transform=ax.transAxes,
    )

    frequency_text = ax.text(
        0.02,
        0.83,
        (
            f"Drive f = {frequency:.1f} Hz\n"
            f"Natural f₁ = {expected_frequency:.1f} Hz"
        ),
        transform=ax.transAxes,
    )

    ax.set_xlim(
        -membrane.radius,
        membrane.radius,
    )

    ax.set_ylim(
        -0.005,
        0.005,
    )

    ax.set_xlabel(
        "Diameter position (m)"
    )

    ax.set_ylabel(
        "Displacement (m)"
    )

    ax.set_title(
        "Pressure-driven axisymmetric membrane"
    )

    # -----------------------------
    # Animation settings
    # -----------------------------

    simulation_time_per_frame = 0.0002

    steps_per_frame = round(
        simulation_time_per_frame
        / membrane.dt
    )

    def update(frame):
        pressure = 0.0

        for _ in range(
            steps_per_frame
        ):
            pressure = (
                pressure_amplitude
                * np.sin(
                    2
                    * np.pi
                    * frequency
                    * membrane.time
                )
            )

            membrane.step(
                pressure
            )

        # Mirror radial solution
        # for full-diameter display

        w_display = np.concatenate((
            membrane.displacement[:0:-1],
            membrane.displacement,
        ))

        line.set_ydata(
            w_display
        )

        time_text.set_text(
            f"t = {membrane.time:.4f} s"
        )

        pressure_text.set_text(
            f"Pressure = {pressure:.2f} Pa"
        )

        return (
            line,
            time_text,
            pressure_text,
            frequency_text,
        )

    animation = FuncAnimation(
        fig,
        update,
        interval=20,
        blit=True,
    )

    plt.show()


if __name__ == "__main__":
    simulate()
