"""Structural and configuration tests for the public simulation API."""

import math
import unittest

import numpy as np

from membrane_frequency_sweep import steady_state_phasors
from pipe_wave import (
    CoupledPipeSystem,
    MassSpring,
    MassSpringConfig,
    Membrane,
    MembraneConfig,
    PipeConfig,
    WaveSimulation,
)
from pipe_wave.analysis import (
    measurement_steps,
    reflection_coefficient_magnitude,
    simulated_reflection_coefficient,
    simulated_specific_mechanical_impedance,
    specific_mechanical_impedance,
)
from pipe_wave.config import (
    default_mass_spring_configs,
    default_membrane_configs,
)


class WaveSimulationConfigurationTests(unittest.TestCase):
    def test_sweep_samples_an_integer_number_of_cycles_for_at_least_0_2_s(self) -> None:
        duration = 0.2
        self.assertEqual(
            measurement_steps(10.0, 10e-6, minimum_duration=duration),
            20_000,
        )
        self.assertEqual(
            measurement_steps(11.0, 10e-6, minimum_duration=duration),
            27_273,
        )
        self.assertEqual(
            measurement_steps(200.0, 10e-6, minimum_duration=duration),
            20_000,
        )

    def test_simulated_impedance_uses_single_frequency_phasors(self) -> None:
        frequency = 5.0
        time_samples = np.arange(1_000) / 1_000
        angular_frequency = 2 * math.pi * frequency
        pressure_phasor = 3.0 + 4.0j
        velocity_phasor = 1.0 - 2.0j
        pressure_samples = np.real(
            pressure_phasor * np.exp(1j * angular_frequency * time_samples)
        )
        velocity_samples = np.real(
            velocity_phasor * np.exp(1j * angular_frequency * time_samples)
        )

        impedance = simulated_specific_mechanical_impedance(
            pressure_samples,
            velocity_samples,
            time_samples,
            frequency,
        )

        expected_impedance = pressure_phasor / velocity_phasor
        self.assertTrue(math.isclose(abs(impedance), abs(expected_impedance)))
        self.assertTrue(
            math.isclose(
                np.angle(impedance),
                np.angle(expected_impedance),
            )
        )

        reflection = simulated_reflection_coefficient(
            pressure_samples,
            velocity_samples,
            time_samples,
            frequency,
            density=1.0,
            sound_speed=1.0,
        )
        expected_reflection = (pressure_phasor - velocity_phasor) / (
            pressure_phasor + velocity_phasor
        )
        self.assertTrue(np.allclose(reflection, expected_reflection))

    def test_mass_spring_records_the_applied_pressure_difference(self) -> None:
        mass_spring = MassSpring(
            mass=0.01,
            damping=0.02,
            stiffness=100.0,
            area=0.01,
            dt=1e-6,
        )

        mass_spring.step(2.5)

        self.assertEqual(mass_spring.pressure_difference, 2.5)

    def test_default_mass_spring_configs_share_a_safe_time_step(self) -> None:
        pipe_config, mass_spring_config = default_mass_spring_configs()

        self.assertEqual(pipe_config.dt, 10e-6)
        self.assertEqual(mass_spring_config.dt, 10e-6)
        self.assertEqual(pipe_config.left_boundary, "velocity_source")
        self.assertEqual(pipe_config.right_boundary, "mass_spring")

    def test_default_membrane_configs_share_a_safe_time_step(self) -> None:
        pipe_config, membrane_config = default_membrane_configs()

        self.assertEqual(pipe_config.dt, membrane_config.dt)
        self.assertEqual(pipe_config.right_boundary, "membrane")

    def test_membrane_sweep_extracts_finite_boundary_phasors(self) -> None:
        pipe_config, membrane_config = default_membrane_configs()
        pressure, average_velocity, centre_displacement = steady_state_phasors(
            pipe_config,
            membrane_config,
            settling_duration=0.004,
            minimum_measurement_duration=0.004,
        )

        self.assertTrue(np.isfinite(pressure))
        self.assertTrue(np.isfinite(average_velocity))
        self.assertTrue(np.isfinite(centre_displacement))
        self.assertNotEqual(average_velocity, 0)

    def test_mass_spring_specific_impedance_and_reflection_magnitude(self) -> None:
        mass_spring_config = MassSpringConfig(
            mass=1.0,
            damping=2.0,
            stiffness=0.0,
            area=2.0,
            dt=1e-6,
        )

        impedance = specific_mechanical_impedance(mass_spring_config, frequency=1.0)

        self.assertTrue(math.isclose(abs(impedance), math.sqrt(1 + math.pi**2)))
        self.assertTrue(
            math.isclose(
                math.degrees(np.angle(impedance)),
                math.degrees(math.atan(math.pi)),
            )
        )

        reflection_magnitude = reflection_coefficient_magnitude(
            impedance,
            density=1.0,
            sound_speed=1.0,
        )
        expected_reflection = abs((impedance - 1.0) / (impedance + 1.0))
        self.assertTrue(math.isclose(reflection_magnitude, expected_reflection))

    def test_left_source_boundaries_are_supported(self) -> None:
        for boundary in ("pressure_source", "velocity_source"):
            with self.subTest(boundary=boundary):
                simulation = WaveSimulation(left_boundary=boundary)  # type: ignore[arg-type]
                self.assertEqual(simulation.left_boundary, boundary)

    def test_right_source_boundary_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid right boundary"):
            WaveSimulation(right_boundary="velocity_source")  # type: ignore[arg-type]

    def test_negative_or_non_finite_velocity_decay_rate_is_rejected(self) -> None:
        for decay_rate in (-1.0, math.inf, math.nan):
            with self.subTest(decay_rate=decay_rate):
                with self.assertRaisesRegex(
                    ValueError,
                    "velocity_decay_rate must be finite and non-negative",
                ):
                    WaveSimulation(velocity_decay_rate=decay_rate)

    def test_zero_velocity_decay_rate_matches_lossless_update(self) -> None:
        settings = {
            "cells": 20,
            "dt": 1e-6,
            "left_boundary": "closed",
            "right_boundary": "closed",
        }
        implicit_lossless = WaveSimulation(**settings)
        explicit_lossless = WaveSimulation(velocity_decay_rate=0.0, **settings)
        pressure = np.linspace(-1.0, 1.0, implicit_lossless.N)
        velocity = np.linspace(-0.1, 0.1, implicit_lossless.N + 1)
        implicit_lossless.pressure[:] = pressure
        explicit_lossless.pressure[:] = pressure
        implicit_lossless.velocity[:] = velocity
        explicit_lossless.velocity[:] = velocity

        for _ in range(20):
            implicit_lossless.step()
            explicit_lossless.step()

        np.testing.assert_allclose(implicit_lossless.pressure, explicit_lossless.pressure)
        np.testing.assert_allclose(implicit_lossless.velocity, explicit_lossless.velocity)

    def test_velocity_decay_rate_applies_exact_interior_decay(self) -> None:
        dt = 1e-3
        decay_rate = 20.0
        simulation = WaveSimulation(
            cells=5,
            dt=dt,
            left_boundary="closed",
            right_boundary="closed",
            velocity_decay_rate=decay_rate,
        )
        simulation.velocity[1:-1] = 0.3

        simulation.step()

        expected_velocity = 0.3 * math.exp(-decay_rate * dt)
        np.testing.assert_allclose(simulation.velocity[1:-1], expected_velocity)
        self.assertEqual(simulation.velocity[0], 0.0)
        self.assertEqual(simulation.velocity[-1], 0.0)

    def test_velocity_decay_rate_reduces_closed_pipe_energy(self) -> None:
        settings = {
            "length": 1.0,
            "cells": 40,
            "dt": 1e-5,
            "left_boundary": "closed",
            "right_boundary": "closed",
        }
        lossless = WaveSimulation(**settings)
        lossy = WaveSimulation(velocity_decay_rate=200.0, **settings)
        initial_pressure = np.cos(math.pi * lossless.x_pressure / lossless.length)
        lossless.pressure[:] = initial_pressure
        lossy.pressure[:] = initial_pressure

        for _ in range(500):
            lossless.step()
            lossy.step()

        def acoustic_energy(simulation: WaveSimulation) -> float:
            pressure_energy = np.sum(
                simulation.pressure**2 / (2 * simulation.rho * simulation.c**2)
            ) * simulation.dx
            velocity_energy = np.sum(
                simulation.rho * simulation.velocity[1:-1] ** 2 / 2
            ) * simulation.dx
            return float(pressure_energy + velocity_energy)

        self.assertLess(acoustic_energy(lossy), acoustic_energy(lossless))

    def test_coupled_system_advances_pipe_and_mass_spring(self) -> None:
        dt = 1e-6
        system = CoupledPipeSystem.from_configs(
            PipeConfig(
                dt=dt,
                left_boundary="velocity_source",
                right_boundary="mass_spring",
                cross_sectional_area=0.01,
            ),
            MassSpringConfig(
                mass=0.01,
                damping=0.02,
                stiffness=100.0,
                area=0.01,
                dt=dt,
            ),
        )

        system.step()

        self.assertEqual(system.pipe.time, dt)
        self.assertIsNotNone(system.mass_spring)
        assert system.mass_spring is not None
        self.assertEqual(system.mass_spring.time, dt)

    def test_mass_spring_uses_half_cell_wall_pressure(self) -> None:
        mass_spring = MassSpring(
            mass=0.01,
            damping=0.0,
            stiffness=0.0,
            area=0.01,
            dt=1e-6,
        )

        volume_velocity = mass_spring.step_from_pipe_cell(
            2.0,
            density=1.2,
            half_cell_width=0.0025,
            pipe_area=0.01,
        )

        acoustic_conductance = 1 / (1.2 * 0.0025)
        mechanical_conductance = 0.01 / 0.01 * 0.01 / 0.01
        expected_wall_pressure = 2.0 * acoustic_conductance / (
            acoustic_conductance + mechanical_conductance
        )
        expected_velocity = expected_wall_pressure * 0.01 / 0.01 * 1e-6

        self.assertTrue(math.isclose(mass_spring.velocity, expected_velocity))
        self.assertTrue(
            math.isclose(volume_velocity, mass_spring.area * expected_velocity)
        )

    def test_membrane_boundary_uses_area_average_velocity(self) -> None:
        dt = 1e-6
        membrane = Membrane(
            radius=0.05,
            radial_cells=10,
            surface_density=0.2,
            tension=0.0,
            damping=0.0,
            dt=dt,
        )
        simulation = WaveSimulation(
            dt=dt,
            right_boundary="membrane",
            membrane=membrane,
        )
        simulation.pressure[-1] = 2.0

        simulation.apply_boundary_conditions()

        # The rim is fixed, so the final radial node contributes zero velocity.
        expected_velocity = 0.9 * (2.0 / membrane.surface_density * dt)
        self.assertTrue(math.isclose(membrane.average_velocity(), expected_velocity))
        self.assertTrue(math.isclose(simulation.velocity[-1], expected_velocity))

    def test_coupled_system_can_use_membrane_boundary(self) -> None:
        dt = 1e-6
        system = CoupledPipeSystem.from_configs(
            PipeConfig(dt=dt, right_boundary="membrane"),
            membrane_config=MembraneConfig(
                radius=0.05,
                radial_cells=10,
                surface_density=0.2,
                tension=50.0,
                damping=1.0,
                dt=dt,
            ),
        )

        system.step()

        self.assertIsNotNone(system.membrane)
        assert system.membrane is not None
        self.assertEqual(system.membrane.time, dt)

    def test_rigid_mass_spring_matches_closed_pipe(self) -> None:
        source_amplitude = 1e-5
        pipe_settings = {
            "length": 1.0,
            "cells": 200,
            "dt": 1e-6,
            "left_boundary": "velocity_source",
            "source_amplitude": source_amplitude,
            "source_frequency": 171.5,
            "cross_sectional_area": 0.01,
        }
        closed_pipe = WaveSimulation(right_boundary="closed", **pipe_settings)
        rigid_mass_spring = MassSpring(
            mass=1e6,
            damping=0.02,
            stiffness=1e12,
            area=0.01,
            dt=1e-6,
        )
        mass_spring_pipe = WaveSimulation(
            right_boundary="mass_spring",
            mass_spring=rigid_mass_spring,
            **pipe_settings,
        )

        for _ in range(10_000):
            closed_pipe.step()
            mass_spring_pipe.step()

        self.assertLess(abs(mass_spring_pipe.velocity[-1]), source_amplitude * 1e-5)
        np.testing.assert_allclose(
            mass_spring_pipe.pressure,
            closed_pipe.pressure,
            rtol=1e-5,
            atol=1e-10,
        )

    def test_higher_mass_spring_damping_lowers_and_broadens_response(self) -> None:
        frequencies = np.arange(300.0, 701.0, 50.0)

        def displacement_amplitudes(damping: float) -> np.ndarray:
            amplitudes = []
            for frequency in frequencies:
                dt = 5e-6
                mass_spring = MassSpring(
                    mass=0.01,
                    damping=damping,
                    stiffness=100_000.0,
                    area=0.01,
                    dt=dt,
                )
                simulation = WaveSimulation(
                    length=0.1,
                    cells=20,
                    dt=dt,
                    left_boundary="velocity_source",
                    right_boundary="mass_spring",
                    source_amplitude=1e-3,
                    source_frequency=frequency,
                    cross_sectional_area=0.01,
                    mass_spring=mass_spring,
                )

                steady_displacements = []
                for step in range(12_000):
                    simulation.step()
                    if step >= 6_000:
                        steady_displacements.append(mass_spring.displacement)

                amplitudes.append(
                    (max(steady_displacements) - min(steady_displacements)) / 2
                )
            return np.asarray(amplitudes)

        low_damping = displacement_amplitudes(damping=2.0)
        high_damping = displacement_amplitudes(damping=20.0)

        self.assertLess(high_damping.max(), low_damping.max())

        def half_power_width(amplitudes: np.ndarray) -> float:
            half_power = amplitudes.max() / math.sqrt(2)
            frequencies_above_half_power = frequencies[amplitudes >= half_power]
            return frequencies_above_half_power[-1] - frequencies_above_half_power[0]

        self.assertGreater(
            half_power_width(high_damping),
            half_power_width(low_damping),
        )
