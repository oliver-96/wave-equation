"""Analytical quantities for coupled pipe and membrane models."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from pipe_wave.config import MassSpringConfig, MembraneConfig, PipeConfig
from pipe_wave.system import CoupledPipeSystem


def measurement_steps(
    frequency: float, dt: float, *, minimum_duration: float
) -> int:
    """Return steps covering ``minimum_duration`` and whole drive cycles."""
    measurement_cycles = ceil(minimum_duration * frequency)
    return round(measurement_cycles / (frequency * dt))


def specific_mechanical_impedance(
    mass_spring_config: MassSpringConfig, frequency: float
) -> complex:
    """Return the membrane pressure-to-normal-velocity impedance in Pa·s/m."""
    if frequency <= 0:
        raise ValueError("frequency must be positive")

    angular_frequency = 2 * np.pi * frequency
    return (
        mass_spring_config.damping
        + 1j
        * (
            angular_frequency * mass_spring_config.mass
            - mass_spring_config.stiffness / angular_frequency
        )
    ) / mass_spring_config.area


def reflection_coefficient(
    specific_impedance: complex, *, density: float, sound_speed: float
) -> complex:
    """Return the pressure reflection coefficient at a boundary."""
    characteristic_impedance = density * sound_speed
    return (
        specific_impedance - characteristic_impedance
    ) / (specific_impedance + characteristic_impedance)


def reflection_coefficient_magnitude(
    specific_impedance: complex, *, density: float, sound_speed: float
) -> float:
    """Return the pressure reflection-coefficient magnitude at a boundary."""
    return float(
        abs(
            reflection_coefficient(
                specific_impedance,
                density=density,
                sound_speed=sound_speed,
            )
        )
    )


def single_frequency_phasor(
    samples: np.ndarray, time_samples: np.ndarray, frequency: float
) -> complex:
    """Return the complex amplitude of a real signal at one frequency."""
    if frequency <= 0:
        raise ValueError("frequency must be positive")
    if samples.shape != time_samples.shape:
        raise ValueError("samples and time_samples must have the same shape")
    if samples.size == 0:
        raise ValueError("samples must not be empty")

    angular_frequency = 2 * np.pi * frequency
    return complex(
        2 * np.mean(samples * np.exp(-1j * angular_frequency * time_samples))
    )


def simulated_specific_mechanical_impedance(
    pressure_samples: np.ndarray,
    velocity_samples: np.ndarray,
    time_samples: np.ndarray,
    frequency: float,
) -> complex:
    """Return pressure-to-normal-velocity impedance from simulation samples."""
    pressure_phasor = single_frequency_phasor(
        pressure_samples,
        time_samples,
        frequency,
    )
    velocity_phasor = single_frequency_phasor(
        velocity_samples,
        time_samples,
        frequency,
    )
    if velocity_phasor == 0:
        raise ValueError("velocity phasor must not be zero")
    return pressure_phasor / velocity_phasor


def simulated_reflection_coefficient(
    pressure_samples: np.ndarray,
    velocity_samples: np.ndarray,
    time_samples: np.ndarray,
    frequency: float,
    *,
    density: float,
    sound_speed: float,
) -> complex:
    """Return reflection from simulated incident and reflected pressure waves."""
    pressure_phasor = single_frequency_phasor(
        pressure_samples,
        time_samples,
        frequency,
    )
    velocity_phasor = single_frequency_phasor(
        velocity_samples,
        time_samples,
        frequency,
    )
    characteristic_impedance = density * sound_speed
    incident_pressure = (pressure_phasor + characteristic_impedance * velocity_phasor) / 2
    reflected_pressure = (pressure_phasor - characteristic_impedance * velocity_phasor) / 2
    if incident_pressure == 0:
        raise ValueError("incident pressure phasor must not be zero")
    return reflected_pressure / incident_pressure


@dataclass(frozen=True)
class MembraneResponse:
    """Peak phasors at the simulation's stored time, using exp(+iωt).

    Pressure is cell-centred, velocity is on pipe faces and displacement
    includes both the membrane centre and the fixed rim.
    """

    frequency: float
    pressure: np.ndarray
    velocity: np.ndarray
    displacement: np.ndarray

    def displacement_at(self, time: float) -> np.ndarray:
        """Reconstruct the settled radial profile in metres at time in seconds."""
        return (self.displacement * np.exp(2j * np.pi * self.frequency * time)).real


def membrane_frequency_response(
    pipe_config: PipeConfig, membrane_config: MembraneConfig
) -> MembraneResponse:
    """Solve the linear, velocity-driven pipe with a right-hand membrane.

    Use the actual leapfrog differences, including velocity decay and the
    source's one-step offset. The result is the periodic particular solution
    for a stable grid and a nonsingular drive frequency.
    """
    if (pipe_config.left_boundary, pipe_config.right_boundary) != (
        "velocity_source", "membrane"
    ):
        raise ValueError("expected a left velocity_source and a right membrane")
    dt = pipe_config.dt
    f = pipe_config.source_frequency
    if dt <= 0 or not 0 < f < 0.5 / dt:
        raise ValueError("require positive dt and frequency below Nyquist")
    if min(
        pipe_config.cells, pipe_config.length, pipe_config.density, pipe_config.sound_speed
    ) <= 0:
        raise ValueError("pipe cells, length, density and sound speed must be positive")

    system = CoupledPipeSystem.from_configs(pipe_config, membrane_config=membrane_config)
    pipe = system.pipe
    m = system.membrane
    assert m is not None

    # Advancing one step multiplies a phasor by exp(iθ). The stored
    # membrane velocity is the backward difference of displacement.
    theta = 2 * np.pi * f * dt
    backward = -np.expm1(-1j * theta) / dt
    acceleration = -(2 * np.sin(theta / 2) / dt) ** 2

    # March from right to left: U[j] = U[j+1] + a P[j], then
    # P[j-1] = P[j] + b U[j]. Only interior faces use the decay factor.
    a = backward * pipe.dx / (pipe.rho * pipe.c**2)
    b = pipe.rho * pipe.dx * np.expm1(1j * theta + pipe.velocity_decay_rate * dt) / dt
    transfer = np.array([[1 + a * b, b], [a, 1]])
    pressure_gain, velocity_gain = np.linalg.matrix_power(transfer, pipe.N)[1]

    # Unknowns are the free radial nodes and final-cell pressure. Keeping
    # pressure in the solve avoids dividing by an isolated resonance.
    n = m.N
    matrix = np.zeros((n + 1, n + 1), dtype=complex)
    stiffness = m.tension / m.dr**2
    dynamic = m.surface_density * acceleration + m.damping * backward
    j = np.arange(1, n)
    matrix[j, j] = dynamic + 2 * stiffness
    matrix[j, j - 1] = -stiffness * (1 - 0.5 / j)
    matrix[j[:-1], j[:-1] + 1] = -stiffness * (1 + 0.5 / j[:-1])
    matrix[0, 0] = dynamic + 4 * stiffness
    if n > 1:
        matrix[0, 1] = -4 * stiffness
    matrix[:n, n] = -1

    # The last row imposes the source through the disk-average velocity.
    weights = 2 * m.dr * m.r[:-1] / m.radius**2
    matrix[n, :n] = velocity_gain * backward * weights
    matrix[n, n] = pressure_gain
    rhs = np.zeros(n + 1, dtype=complex)
    rhs[n] = -1j * pipe.source_amplitude * np.exp(-1j * theta)
    solution = np.linalg.solve(matrix, rhs)

    displacement = np.append(solution[:-1], 0j)
    pressure = np.empty(pipe.N, dtype=complex)
    velocity = np.empty(pipe.N + 1, dtype=complex)
    pressure[-1] = solution[-1]
    velocity[-1] = backward * (weights @ solution[:-1])
    for i in range(pipe.N - 1, -1, -1):
        velocity[i] = velocity[i + 1] + a * pressure[i]
        if i:
            pressure[i - 1] = pressure[i] + b * velocity[i]
    if not np.isclose(velocity[0], rhs[n], rtol=1e-7, atol=0):
        raise ArithmeticError("ill-conditioned pipe response, check grid and frequency")
    return MembraneResponse(f, pressure, velocity, displacement)
