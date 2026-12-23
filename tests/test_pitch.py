import unittest

import numpy as np

from ddsp.pitch import fit_pitch_for_instrument, fit_pitch_to_range, hz_to_midi


class FitPitchToRangeTests(unittest.TestCase):
    def test_instrument_mapping_selects_configured_range(self):
        pitch = np.array([440.0], dtype=np.float32)
        config = {
            "data": {
                "instrument_classes": {"flute": 0, "violin": 1},
                "instrument_pitch_ranges": {"flute": [60, 72], "violin": [72, 84]},
            }
        }

        flute_pitch = fit_pitch_for_instrument(pitch, config, 0)
        violin_pitch = fit_pitch_for_instrument(pitch, config, 1)
        unchanged_pitch = fit_pitch_for_instrument(pitch, {"data": {}}, 0)

        np.testing.assert_allclose(hz_to_midi(flute_pitch), [69.0], atol=1e-5)
        np.testing.assert_allclose(hz_to_midi(violin_pitch), [81.0], atol=1e-5)
        np.testing.assert_array_equal(unchanged_pitch, pitch)

    def test_octave_folding_preserves_pitch_class_and_fits_range(self):
        source_midi = np.array([48.0, 60.0, 72.0, 84.0, 108.0])
        source_hz = 440.0 * np.exp2((source_midi - 69.0) / 12.0)

        result = fit_pitch_to_range(
            source_hz,
            60,
            96,
            use_global_shift=False,
        )
        result_midi = hz_to_midi(result)

        np.testing.assert_allclose(result_midi, [60.0, 72.0, 72.0, 84.0, 96.0])
        np.testing.assert_array_less(result_midi, 96.01)
        np.testing.assert_array_less(59.99, result_midi)

    def test_hysteresis_prevents_vibrato_octave_jumps(self):
        source_midi = np.array([59.8, 60.2, 59.9, 60.1])
        source_hz = 440.0 * np.exp2((source_midi - 69.0) / 12.0)

        result = fit_pitch_to_range(
            source_hz,
            60,
            96,
            use_global_shift=False,
        )

        np.testing.assert_allclose(hz_to_midi(result), source_midi + 12.0, atol=1e-5)

    def test_unvoiced_frames_are_preserved_and_reset_octave_state(self):
        source_midi = np.array([59.5, 0.0, 59.5])
        source_hz = 440.0 * np.exp2((source_midi - 69.0) / 12.0)
        source_hz[1] = 0.0

        result = fit_pitch_to_range(
            source_hz,
            60,
            96,
            use_global_shift=False,
        )

        np.testing.assert_allclose(hz_to_midi(result[[0, 2]]), [71.5, 71.5], atol=1e-5)
        self.assertEqual(result[1], 0.0)

    def test_invalid_ranges_are_rejected(self):
        with self.assertRaises(ValueError):
            fit_pitch_to_range(np.array([440.0]), 60, 71)


if __name__ == "__main__":
    unittest.main()
