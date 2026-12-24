"""Tests for speaker signal levels without opening an audio device."""

import unittest

import numpy as np

from pipe_wave.sine import Profile, SpeakerSignal, combined_waveform, cycle_frequency, normalized_amplitudes


class SpeakerSignalTests(unittest.TestCase):
    def test_profile_includes_zero_and_unique_pairs(self) -> None:
        profile = Profile(100, 250, 100, 0.2, 1)
        self.assertEqual([profile.pair(i) for i in range(profile.count)], [
            (0, 0), (0, 100), (100, 100), (0, 200), (100, 200), (200, 200)
        ])
        self.assertEqual(Profile(0, 500, 5, 0.02, 2).count, 5151)
        self.assertEqual(Profile(0, 0.3, 0.1, 0.02, 2).count, 10)

    def test_profile_spans_blocks_and_stops_with_saved_mix(self) -> None:
        source = SpeakerSignal()
        source.set_tones([(789, 0.3)])
        source.start_profile(Profile(0, 100, 100, 0.8, 4 / 44100))
        result = np.concatenate([source.render(6), source.render(9)])
        wave = np.sin(2 * np.pi * 100 * np.arange(4) / 44100)
        expected = np.concatenate([np.zeros(4), 0.5 * wave, wave, np.zeros(3)])
        np.testing.assert_allclose(result, expected)
        self.assertFalse(source.enabled)
        self.assertEqual(source.tones, [(789, 0.3)])

    def test_cycle_directions_in_stepped_and_smooth_modes(self) -> None:
        positions = np.arange(8)
        np.testing.assert_array_equal(cycle_frequency(100, 300, 100, 1, positions, False, True), [100, 200, 300, 200, 100, 200, 300, 200])
        np.testing.assert_array_equal(cycle_frequency(100, 300, 100, 1, positions, False, False), [100, 200, 300, 100, 200, 300, 100, 200])
        np.testing.assert_array_equal(cycle_frequency(100, 300, 100, 4, positions, True, True), [100, 200, 300, 200, 100, 200, 300, 200])
        np.testing.assert_array_equal(cycle_frequency(100, 100, 100, 1, positions, False, True), np.full(8, 100))

    def test_normalized_amplitudes_show_effective_levels(self) -> None:
        np.testing.assert_allclose(normalized_amplitudes([(100, 1), (200, 0.5)]), [2 / 3, 1 / 3])
        np.testing.assert_allclose(normalized_amplitudes([(100, 0.02), (200, 0.03)]), [0.02, 0.03])
        self.assertEqual(normalized_amplitudes([]), [])

    def test_static_waveform_combines_frequency_and_normalization(self) -> None:
        x = np.array([0.0, 0.0025, 0.005])
        tones = [(100.0, 1.0), (200.0, 0.5)]
        expected = (np.sin(2 * np.pi * 100 * x) + 0.5 * np.sin(2 * np.pi * 200 * x)) / 1.5
        np.testing.assert_allclose(combined_waveform(tones, x), expected)
        np.testing.assert_array_equal(combined_waveform([], x), np.zeros_like(x))

    def test_tones_are_scaled_proportionally_when_sum_exceeds_one(self) -> None:
        source = SpeakerSignal()
        source.set_tones([(100.0, 1.0), (200.0, 0.5)])
        source.enabled = True
        signal = source.render(1000)
        self.assertAlmostEqual(signal[0], 0.0)
        self.assertLessEqual(np.max(np.abs(signal)), 1.0)

    def test_quiet_tone_is_not_amplified(self) -> None:
        source = SpeakerSignal()
        source.set_tones([(100.0, 0.02)])
        source.enabled = True
        self.assertAlmostEqual(source.render(2)[1], 0.02 * np.sin(2 * np.pi * 100 / 44_100))

    def test_empty_tones_are_silent_and_cannot_sweep(self) -> None:
        source = SpeakerSignal()
        source.set_tones([])
        source.enabled = True
        np.testing.assert_array_equal(source.render(4), np.zeros(4))
        with self.assertRaisesRegex(ValueError, "Select a tone"):
            source.start_sweep(-1, 100.0, 200.0, 10.0, 1.0)

    def test_sweep_cycles_selected_tone_while_other_tones_play(self) -> None:
        source = SpeakerSignal()
        source.set_tones([(300.0, 0.3), (400.0, 0.2)])
        source.start_sweep(1, 100.0, 200.0, 100.0, 2 / 44_100)
        samples = source.render(6)
        sweep_phases = 2 * np.pi * np.array([0, 100, 200, 400, 600, 700]) / 44_100
        expected = 0.3 * np.sin(2 * np.pi * 300 * np.arange(6) / 44_100) + 0.2 * np.sin(sweep_phases)
        np.testing.assert_allclose(samples, expected)
        self.assertTrue(source.enabled)
        source.remove_tone(0)
        self.assertEqual(source.sweep[0], 0)
        source.remove_tone(0)
        self.assertIsNone(source.sweep)

    def test_smooth_sweep_glides_and_repeats_without_resetting_phase(self) -> None:
        source = SpeakerSignal()
        source.set_tones([(500.0, 0.5), (300.0, 0.2)])
        source.start_sweep(0, 100.0, 300.0, 10.0, 4 / 44_100, smooth=True)
        samples = np.concatenate((source.render(3), source.render(4)))
        sweep_phases = 2 * np.pi * np.array([0, 100, 250, 450, 700, 800, 950]) / 44_100
        expected = 0.5 * np.sin(sweep_phases) + 0.2 * np.sin(2 * np.pi * 300 * np.arange(7) / 44_100)
        np.testing.assert_allclose(samples, expected, atol=1e-15)

    def test_invalid_amplitudes_are_rejected(self) -> None:
        source = SpeakerSignal()
        for amplitude in (-0.01, 1.01, float("nan")):
            with self.subTest(amplitude=amplitude):
                with self.assertRaises(ValueError):
                    source.set_tones([(100.0, amplitude)])

    def test_zero_and_low_frequencies_are_supported(self) -> None:
        source = SpeakerSignal()
        source.set_tones([(0.0, 0.25), (0.001, 0.5)])
        source.enabled = True
        self.assertAlmostEqual(source.render(1)[0], 0.0)
        x = np.array([0.0, 250.0])
        np.testing.assert_allclose(combined_waveform(source.tones, x), [0.0, 0.5])
        np.testing.assert_allclose(combined_waveform([(0.0, 0.25)], x), [0.0, 0.0])
        source.set_tones([(0.0, 0.5)])
        source.start_sweep(0, 0.0, 1.0, 0.1, 1.0)
        np.testing.assert_array_equal(source.render(2), np.zeros(2))
        with self.assertRaises(ValueError):
            source.set_tones([(-1.0, 0.1)])

    def test_mixer_level_change_preserves_running_phase(self) -> None:
        source = SpeakerSignal()
        source.set_tones([(100.0, 0.2)])
        source.enabled = True
        source.render(100)
        source.set_tones([(100.0, 0.5)])
        self.assertAlmostEqual(
            source.render(1)[0], 0.5 * np.sin(2 * np.pi * 100 * 100 / 44_100)
        )


if __name__ == "__main__":
    unittest.main()
