# wave-equation

A 1D acoustic wave-equation simulator on a staggered grid (pressure at
cell centers, velocity at cell faces). A live matplotlib animation shows a
velocity-driven pipe coupled at its right end to a distributed axisymmetric
membrane.

The membrane is driven by the adjacent pipe pressure; its disk-area-average
velocity sets the pipe-end velocity.

## Run

```sh
uv sync
uv run wave-equation
```

## Verify

```sh
uv run python -m unittest discover -s tests -v
```

The checks cover configuration, the half-cell mass–spring coupling, the rigid
mass–spring limit (which approaches a closed pipe), and the expected reduction
and broadening of resonance response as mass–spring damping increases. They also
cover the analytical and simulated mechanical-impedance/reflection helpers.

Boundary conditions and source parameters (amplitude, frequency,
left/right boundary kind) are currently set in code. The acoustic model is
`WaveSimulation` in `src/pipe_wave/acoustic_simulation.py`; the coupled
distributed membrane model is `Membrane` in `src/pipe_wave/membrane.py`; the
lumped model is `MassSpring` in `src/pipe_wave/mass_spring.py`. Reusable
`PipeConfig`, `MembraneConfig`, and `MassSpringConfig` values are assembled into a
`CoupledPipeSystem` in `src/pipe_wave/system.py`.

`PipeConfig.velocity_decay_rate` adds optional, frequency-independent
distributed pipe loss in s⁻¹. It defaults to `0.0` (the original lossless
pipe); a positive value exponentially damps interior particle velocity at each
time step without changing the boundary-device models.

The live display shows the instantaneous pressure profile along the tube and
the instantaneous full-diameter cross-section of the distributed membrane.
When configured with a mass-spring boundary instead, the second plot shows its
end displacement over time.

## Frequency sweep

To compare the analytical mass–spring impedance and reflection coefficient with
late-window measurements from the coupled simulation, run:

```sh
uv run python frequency_sweep.py
```

The sweep opens three plots across 10–200 Hz for several damping values. It
simulates each point to steady state before measuring, so it takes noticeably
longer than the live animation.

To validate the full distributed membrane coupling, run:

```sh
uv run python membrane_frequency_sweep.py
```

It sweeps 50–500 Hz and plots the membrane-centre displacement, the measured
pipe-end impedance magnitude and phase, and the boundary reflection magnitude.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for how the code is laid out
and how the numerical model works, and [`AGENTS.md`](AGENTS.md) for
conventions and commands if you're working on this with an AI coding
agent.
