"""Configuration objects for assembling pipe-wave simulations."""

from dataclasses import dataclass
from math import pi

from pipe_wave.boundaries import LeftBoundaryKind, RightBoundaryKind


@dataclass(frozen=True)
class PipeConfig:
    """Parameters used to construct a :class:`WaveSimulation`."""

    length: float = 1.0
    cells: int = 200
    sound_speed: float = 343.0
    density: float = 1.2
    dt: float = 1e-6
    left_boundary: LeftBoundaryKind = "open"
    right_boundary: RightBoundaryKind = "open"
    source_amplitude: float = 1.0
    source_frequency: float = 100.0
    cross_sectional_area: float = 1.0
    velocity_decay_rate: float = 0.0


@dataclass(frozen=True)
class MassSpringConfig:
    """Parameters used to construct a :class:`MassSpring`."""

    mass: float
    damping: float
    stiffness: float
    area: float
    dt: float
    back_pressure: float = 0.0


@dataclass(frozen=True)
class MembraneConfig:
    """Parameters used to construct a distributed :class:`Membrane`."""

    radius: float
    radial_cells: int
    surface_density: float
    tension: float
    damping: float
    dt: float


def default_mass_spring_configs() -> tuple[PipeConfig, MassSpringConfig]:
    """Return the pipe and mass-spring settings used by the live application."""
    mass_spring_config = MassSpringConfig(
        mass=0.01,
        damping=4.12,
        stiffness=2900.0,
        area=0.01,
        dt=10e-6,
    )
    pipe_config = PipeConfig(
        dt=mass_spring_config.dt,
        left_boundary="velocity_source",
        right_boundary="mass_spring",
        source_amplitude=0.0001,
        source_frequency=80,
        cross_sectional_area=mass_spring_config.area,
        velocity_decay_rate=0.0,
    )
    return pipe_config, mass_spring_config


def default_membrane_configs() -> tuple[PipeConfig, MembraneConfig]:
    """Return the distributed-membrane settings used by the live application."""
    membrane_config = MembraneConfig(
        radius=0.05,
        radial_cells=100,
        surface_density=0.2,
        tension=50.0,
        damping=1.0,
        dt=1e-6,
    )
    pipe_config = PipeConfig(
        dt=membrane_config.dt,
        left_boundary="velocity_source",
        right_boundary="membrane",
        source_amplitude=0.0001,
        source_frequency=277.8,
        cross_sectional_area=pi * membrane_config.radius**2,
        velocity_decay_rate=0.0,
    )
    return pipe_config, membrane_config
