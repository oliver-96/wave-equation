"""Analytical quantities for coupled pipe and membrane models."""

from math import ceil

import numpy as np

from pipe_wave.config import MassSpringConfig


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
