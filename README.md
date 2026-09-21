# wave-equation

A 1D acoustic wave-equation simulator on a staggered grid (pressure at
cell centers, velocity at cell faces). A live matplotlib animation shows a
velocity-driven pipe coupled at its right end to a simple mass–spring–damper
membrane.

The membrane is coupled through the final acoustic half-cell: it reconstructs
the pressure at its physical face, advances its mechanical state, and returns
the resulting volume velocity to the pipe boundary.

## Run

```sh
uv sync
uv run wave-equation
```

## Verify

```sh
uv run python -m unittest discover -s tests -v
```

The checks cover configuration, the half-cell membrane coupling, the rigid
membrane limit (which approaches a closed pipe), and the expected reduction
and broadening of resonance response as membrane damping increases. They also
cover the analytical and simulated mechanical-impedance/reflection helpers.

Boundary conditions and source parameters (amplitude, frequency,
left/right boundary kind) are currently set in code. The acoustic model is
`WaveSimulation` in `src/pipe_wave/acoustic_simulation.py`; the coupled
membrane model is `Membrane` in `src/pipe_wave/membrane.py`. Reusable
`PipeConfig` and `MembraneConfig` values are assembled into a
`CoupledPipeSystem` in `src/pipe_wave/system.py`.

The live display shows both the instantaneous pressure profile along the tube
and a rolling trace of membrane displacement. It also reports the membrane's
analytical specific mechanical impedance and pressure reflection-coefficient
magnitude at the current source frequency.

## Frequency sweep

To compare the analytical membrane impedance and reflection coefficient with
late-window measurements from the coupled simulation, run:

```sh
uv run python frequency_sweep.py
```

The sweep opens three plots across 10–200 Hz for several damping values. It
simulates each point to steady state before measuring, so it takes noticeably
longer than the live animation.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for how the code is laid out
and how the numerical model works, and [`AGENTS.md`](AGENTS.md) for
conventions and commands if you're working on this with an AI coding
agent.
