# Architecture

## Layout

```
wave-equation/
├── pyproject.toml              console-script: wave-equation = "pipe_wave:simulate"
├── README.md
├── AGENTS.md
├── ARCHITECTURE.md             (this file)
├── frequency_sweep.py          analytical/simulated mass-spring comparison plot
├── membrane_frequency_sweep.py coupled distributed-membrane validation plot
└── src/pipe_wave/
    ├── __init__.py             re-exports the supported package API
    ├── run.py                  thin entry point: simulate() -> app.run_app()
    ├── boundaries.py           side-specific boundary types and device protocol
    ├── config.py               immutable PipeConfig, MembraneConfig, and MassSpringConfig values
    ├── analysis.py              impedance, reflection, and phasor helpers
    ├── membrane.py             distributed axisymmetric membrane model (Membrane)
    ├── mass_spring.py          lumped mass–spring–damper boundary model
    ├── acoustic_simulation.py  acoustic numerical model (WaveSimulation)
    ├── system.py               CoupledPipeSystem composition wrapper
    └── app.py                  matplotlib figure/animation setup — the UI layer
```

**Import direction**: `run.py` → `app.py` → (`system.py`, `config.py`), with
`system.py` composing `acoustic_simulation.py`,
`membrane.py`, `mass_spring.py`, and `config.py`.
`acoustic_simulation.py` depends only on the boundary-device protocol in
`boundaries.py`, not on a concrete membrane. The physics and analysis modules
have no knowledge of matplotlib or how the simulation is visualized, so they
can be imported and driven headlessly (scripts, tests, notebooks) without
pulling in a plotting backend.

## The physics model (`acoustic_simulation.py`)

`WaveSimulation` solves the 1D acoustic wave equation with an explicit
**leapfrog** scheme on a **staggered grid**:

- `pressure` lives at `N` cell centers (`x_pressure`).
- `velocity` lives at `N + 1` cell faces (`x_velocity`), including
  both domain boundaries (indices `0` and `N`).

`step()` and `advance(duration)` retain the pipe-only API. A boundary device is
provided once when constructing a `WaveSimulation` with either a `membrane` or
`mass_spring` boundary.

Each call to `step()` does, in order:

1. Update interior velocity faces from the local pressure gradient.
2. Apply optional distributed velocity decay, multiplying interior faces by
   `exp(-velocity_decay_rate * dt)`.
3. Apply boundary conditions — this is the only place `velocity[0]`
   and `velocity[N]` get their final values for the step.
4. Update pressure from the velocity divergence.
5. Advance `time` and the source oscillator's `phase`.

`advance(duration)` just calls `step()` enough times to cover
`duration` seconds at the configured `dt`.

### Boundary conditions

Set independently via `LeftBoundaryKind` / `RightBoundaryKind` in
`boundaries.py`. The left end accepts every kind below; the right end accepts
`open`, `closed`, `mass_spring`, and `membrane` only. Unsupported side/kind combinations are
rejected during construction.

| Kind               | Physical meaning                                   |
|--------------------|-----------------------------------------------------|
| `closed`           | Rigid wall — velocity pinned to zero                |
| `open`             | Free end — simple outward-radiating (absorbing) end |
| `pressure_source`  | Drives the boundary pressure toward the source wave |
| `velocity_source`  | Drives the boundary velocity directly with the source wave |
| `mass_spring`      | End follows the coupled lumped mass–spring model's volume velocity |
| `membrane`         | End follows the disk-average velocity of a tensioned axisymmetric membrane |

For a `mass_spring` boundary, the pipe gives the device the nearest cell pressure
and final half-cell geometry. The mass-spring model solves for its wall pressure using
the acoustic momentum equation over that half-cell, advances its mechanics,
then returns outward volume velocity. The pipe converts this to end-face
particle velocity by dividing by `cross_sectional_area`.

For a `membrane` boundary, the pipe passes its adjacent cell pressure directly to
the axisymmetric membrane model.  The model advances its radial displacement
and velocity fields, then calculates the disk-area-average velocity as
`2 / R² ∫₀ᴿ v(r) r dr` with NumPy's trapezoidal integration.  That average is
the pipe-end velocity (with the sign reversed at the left end because its
outward normal points in the negative pipe direction).

The driving waveform is a sine oscillator (`source_input()`) built
from an accumulated `phase` (incremented each step by `2π ·
source_frequency · dt`) rather than `sin(2π · f · t)` directly — this
means `source_frequency` can be changed mid-run without a phase
discontinuity (no sudden jump/impulse injected into the pipe).

`PipeConfig.velocity_decay_rate` is an optional, frequency-independent
distributed loss rate in s⁻¹. It defaults to `0.0`, preserving the lossless
model. Positive values decay interior particle velocity each time step; the
source and boundary-device velocity faces are applied afterwards and are not
damped by this model.

## The mass–spring model (`mass_spring.py`)

`MassSpring` represents a lumped mass–spring–damper system. It is initialized
with `mass`, `damping`, `stiffness`, `area`, and `dt`; its state is
`displacement`, `velocity`, and `time`. Its low-level `step(pressure)` method
advances from a pressure difference. Its `step_from_pipe_cell(...)` boundary
method combines that mechanics with the final half-cell acoustic momentum
equation, then returns outward volume velocity. This keeps membrane-specific
mass, damping, stiffness, and displacement out of the acoustic solver.

## The distributed membrane model (`membrane.py`)

`Membrane` is a tensioned, damped radial membrane with a fixed
outer rim.  It uses the axisymmetric radial Laplacian, is driven by the pipe
pressure at a `membrane` boundary, and supplies its disk-area-average velocity
back to the pipe.  This is an alternative to—not a replacement for—the
lumped `MassSpring` boundary.

## Analytical and measurement helpers (`analysis.py`)

`analysis.py` provides analytical quantities for a configured mass-spring model and
single-frequency measurements from simulation samples:

- `specific_mechanical_impedance()` returns pressure-to-normal-velocity
  impedance in Pa·s/m.
- `reflection_coefficient()` and `reflection_coefficient_magnitude()` convert
  a specific impedance to the pressure reflection coefficient using the pipe
  characteristic impedance, `density * sound_speed`.
- `single_frequency_phasor()` extracts a complex amplitude from equally shaped
  signal and time arrays; the simulated impedance/reflection helpers use it to
  measure a boundary response in a late, steady-state window.
- `measurement_steps()` selects a sample count that covers a caller-specified
  minimum duration and an integer number of drive cycles.

`frequency_sweep.py` is a standalone plotting script. It sweeps 10–200 Hz
for several damping coefficients, lets each coupled model settle, measures an
integer number of drive cycles (and at least 0.2 s), then overlays the
analytical and simulated impedance, phase, and reflection magnitude.

`membrane_frequency_response()` solves the linear coupled response at one
frequency. It uses peak phasors with the convention `Re(X exp(iωt))` at the
stored simulation time. With `q = exp(iωdt)`, the stored membrane velocity
is `(1 - 1/q) W / dt`. The sine source is sampled before the time increment,
so the stored left velocity has phasor `-i A / q`.

A two-by-two transfer matrix propagates final-cell pressure and disk-average
velocity back to the source through the staggered pipe, including exponential
decay on interior faces. The resulting source constraint closes the radial
finite-difference equations with final-cell pressure as an additional unknown.
The solver then reconstructs every pipe pressure and face velocity.
Use a stable, spatially resolved grid as for time stepping.

`membrane_frequency_sweep.py` uses this direct solution from 50–500 Hz in
0.05 Hz steps. It retains `steady_state_phasors()` for time-domain comparisons.
Impedance uses final-cell pressure divided by stored end velocity. Reflection
uses the existing lossless reference impedance ρc. Both are grid-based
estimates subject to the half-cell and half-step offsets.

## The visualization layer (`app.py`)

`run_app()` owns everything matplotlib-related:

- Builds `PipeConfig` and `MembraneConfig` values, then creates one
  `CoupledPipeSystem` with a pipe and right-boundary distributed membrane.
- Sets up a `matplotlib` figure with an instantaneous pressure-profile plot,
  an instantaneous full-diameter membrane cross-section for a distributed
  membrane, or a rolling end-displacement trace for a mass–spring boundary,
  plus an elapsed-time text label.
- Drives the simulation forward with `FuncAnimation`, calling
  `system.advance(...)` once per animation frame and updating the line
  data. Blitting is disabled because the plot limits and boundary display can
  change as the simulation advances.

The mass-spring history trace is intentionally bounded to a short rolling
window so the live display stays responsive during long simulations.

## Entry point (`run.py` / `__init__.py`)

`pyproject.toml` points the `wave-equation` console script at
`pipe_wave:simulate`, which resolves through `__init__.py` →
`run.py`'s `simulate()` → `app.run_app()`. `run.py` is deliberately
kept to just that wrapper — new functionality should go in
`acoustic_simulation.py`, `membrane.py`, `mass_spring.py`, `system.py`, or `app.py`, not here.

`pipe_wave` exports `WaveSimulation`, `Membrane`, `MassSpring`, `PipeConfig`,
`MembraneConfig`, `MassSpringConfig`, `CoupledPipeSystem`, and `simulate` as
its supported public API.
