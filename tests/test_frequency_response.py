from dataclasses import replace
import unittest

import numpy as np

from pipe_wave.analysis import membrane_frequency_response
from pipe_wave.config import default_membrane_configs
from pipe_wave.system import CoupledPipeSystem


class FrequencyResponseTests(unittest.TestCase):
    def test_periodic_solution_follows_time_stepper(self) -> None:
        base, membrane = default_membrane_configs()
        for frequency, loss in [(97.99, 0.0), (280.0, 10.0), (435.0, 0.0)]:
            with self.subTest(frequency=frequency, loss=loss):
                pipe = replace(base, source_frequency=frequency, velocity_decay_rate=loss)
                response = membrane_frequency_response(pipe, membrane)
                system = CoupledPipeSystem.from_configs(pipe, membrane_config=membrane)
                m = system.membrane
                assert m is not None
                dt = pipe.dt
                omega = 2 * np.pi * frequency
                expected_source = -1j * pipe.source_amplitude * np.exp(-1j * omega * dt)
                np.testing.assert_allclose(response.velocity[0], expected_source, rtol=1e-9)
                self.assertEqual(response.displacement[-1], 0j)

                # Start on the predicted orbit, including staggered velocities.
                system.pipe.pressure[:] = response.pressure.real
                system.pipe.velocity[:] = response.velocity.real
                m.displacement[:] = response.displacement_at(0)
                m.velocity[:] = (m.displacement - response.displacement_at(-dt)) / dt
                for _ in range(4):
                    system.advance(0.0005)
                    t = system.pipe.time
                    phase = np.exp(1j * omega * t)
                    for actual, expected in (
                        (system.pipe.pressure, response.pressure * phase),
                        (system.pipe.velocity, response.velocity * phase),
                        (m.displacement, response.displacement * phase),
                    ):
                        np.testing.assert_allclose(
                            actual, expected.real, atol=1e-8 * np.max(abs(expected)), rtol=0
                        )

    def test_response_scales_with_drive(self) -> None:
        pipe, m = default_membrane_configs()
        first = membrane_frequency_response(pipe, m)
        second = membrane_frequency_response(replace(pipe, source_amplitude=-0.0002), m)
        np.testing.assert_allclose(second.displacement, -2 * first.displacement)

    def test_rejects_unsupported_inputs(self) -> None:
        pipe, m = default_membrane_configs()
        for invalid in (
            replace(pipe, left_boundary="closed"),
            replace(pipe, right_boundary="open"),
            replace(pipe, source_frequency=0),
            replace(pipe, source_frequency=0.5 / pipe.dt),
            replace(pipe, dt=pipe.dt / 2),
            replace(pipe, velocity_decay_rate=-1),
        ):
            with self.subTest(pipe=invalid), self.assertRaises(ValueError):
                membrane_frequency_response(invalid, m)
