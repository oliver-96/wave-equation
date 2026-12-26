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

For the separate physical speaker signal generator, run:

```sh
uv run python -m pipe_wave.sine
```

Its dashboard mixes multiple zero-phase tones with individually adjustable
frequency and amplitude sliders (with numeric inputs for precise values). Select
a tone to cycle through a frequency range; other tones keep playing. Choose
stepped mode with a step and dwell time, or enable smooth glide and set the
duration for a full cycle. Choose whether each cycle returns to the start or
goes up and down. For a smooth up-and-down cycle, the duration covers the full
round trip. Cycles repeat until stopped, using the selected tone's mix level. Changes to cycle settings
take effect when you start the sweep again.
The waveform plot is a static preview of the combined tones against time in
milliseconds. Its adjustable time window defaults to 20 ms. It updates when
tone settings change, including the displayed frequency during a sweep.
Each amplitude ranges from 0 to 1. When their sum exceeds 1, all tones are
scaled proportionally to keep the combined signal within the output range.
Each row's output level shows its effective amplitude after this scaling.
Use the X beside a tone to remove it; start the physical amplifier at low volume.

In **Pair profiling**, set the range, frequency step, amplitude per tone and
seconds per pair. The dashboard estimates the total run time before you start.
It includes 0 Hz once even if the range starts above zero. Each unordered
pair plays once, grouped by increasing higher frequency. The first pair
(0, 0) is silent, (0, f) plays one tone, and (f, f) adds two identical tones.
Each pair starts at zero phase. The mixer limit caps each equal amplitude
at 0.5 even for a silent partner. The run stops automatically after the last
pair. **Stop output** ends it early and **Play tones** restores the mixer.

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

The linear frequency-domain solver sweeps 50–500 Hz in 0.05 Hz steps.
It plots centre displacement, pipe-end impedance magnitude and phase, and
reflection magnitude. Each point solves directly for the periodic response
without a settling interval. The live simulator still uses time stepping.

To reconstruct a settled membrane profile at any time, use the same configs
as the live model. The drive frequency comes from `pipe.source_frequency`.

```python
from pipe_wave.analysis import membrane_frequency_response
from pipe_wave.config import default_membrane_configs

pipe, membrane = default_membrane_configs()
response = membrane_frequency_response(pipe, membrane)
print(abs(response.displacement[0]))  # centre peak amplitude in metres
profile = response.displacement_at(0.002)  # radial displacement after 2 ms
```

The solver supports a left velocity source and a right axisymmetric membrane.
For multiple tones, solve once per tone and sum the profiles at the same time.
This assumes linear motion and excludes startup transients and harmonic generation.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for how the code is laid out
and how the numerical model works, and [`AGENTS.md`](AGENTS.md) for
conventions and commands if you're working on this with an AI coding
agent.
