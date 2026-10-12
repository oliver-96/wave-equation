"""Boundary types shared by acoustic models and boundary devices."""

from typing import Literal, Protocol


LeftBoundaryKind = Literal[
    "open", "closed", "pressure_source", "velocity_source", "mass_spring", "membrane"
]
RightBoundaryKind = Literal["open", "closed", "mass_spring", "membrane"]

_VALID_LEFT_BOUNDARIES: set[LeftBoundaryKind] = {
    "open",
    "closed",
    "pressure_source",
    "velocity_source",
    "mass_spring",
    "membrane",
}
_VALID_RIGHT_BOUNDARIES: set[RightBoundaryKind] = {
    "open",
    "closed",
    "mass_spring",
    "membrane",
}


class MassSpringBoundary(Protocol):
    """A movable boundary that couples itself to the final pipe half-cell."""

    dt: float

    def step_from_pipe_cell(
        self,
        cell_pressure: float,
        *,
        density: float,
        half_cell_width: float,
        pipe_area: float,
    ) -> float:
        """Advance the boundary and return its outward volume velocity."""


class MembraneBoundary(Protocol):
    """A distributed membrane boundary driven by its adjacent pipe pressure."""

    dt: float

    def step(self, pressure: float) -> None:
        """Advance the membrane with the pipe-end pressure."""

    def average_velocity(self) -> float:
        """Return the disk-area-average outward normal velocity."""
