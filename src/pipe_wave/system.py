"""Composition helpers for complete pipe-wave simulations."""

from dataclasses import asdict

from pipe_wave.acoustic_simulation import WaveSimulation
from pipe_wave.config import MassSpringConfig, MembraneConfig, PipeConfig
from pipe_wave.mass_spring import MassSpring
from pipe_wave.membrane import Membrane


class CoupledPipeSystem:
    """A pipe simulation with optional mass-spring or distributed boundaries."""

    def __init__(
        self,
        pipe: WaveSimulation,
        mass_spring: MassSpring | None = None,
        membrane: Membrane | None = None,
    ) -> None:
        self.pipe = pipe
        self.mass_spring = mass_spring
        self.membrane = membrane

    @classmethod
    def from_configs(
        cls,
        pipe_config: PipeConfig,
        mass_spring_config: MassSpringConfig | None = None,
        membrane_config: MembraneConfig | None = None,
    ) -> "CoupledPipeSystem":
        mass_spring = (
            MassSpring(**asdict(mass_spring_config))
            if mass_spring_config is not None
            else None
        )
        membrane = (
            Membrane(**asdict(membrane_config))
            if membrane_config is not None
            else None
        )
        pipe = WaveSimulation.from_config(
            pipe_config,
            mass_spring=mass_spring,
            membrane=membrane,
        )
        return cls(pipe, mass_spring, membrane)

    def step(self) -> None:
        """Advance the complete coupled system by one time step."""
        self.pipe.step()

    def advance(self, duration: float) -> None:
        """Advance the complete coupled system by ``duration`` seconds."""
        self.pipe.advance(duration)
