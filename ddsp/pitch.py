from typing import Optional

import numpy as np


def hz_to_midi(f0_hz: np.ndarray) -> np.ndarray:
    """Convert positive frequencies in Hz to MIDI note numbers."""
    return 69.0 + 12.0 * np.log2(np.maximum(f0_hz, 1e-5) / 440.0)


def midi_to_hz(midi: np.ndarray) -> np.ndarray:
    """Convert MIDI note numbers to frequencies in Hz."""
    return 440.0 * np.exp2((midi - 69.0) / 12.0)


def fit_pitch_for_instrument(
    pitch: np.ndarray,
    config: dict,
    instrument_id: int,
) -> np.ndarray:
    """Apply configured octave folding for the selected target instrument."""
    data_config = config.get("data", {})
    instrument_classes = data_config.get("instrument_classes", {})
    instrument_ranges = data_config.get("instrument_pitch_ranges", {})
    instrument = next(
        (name for name, class_id in instrument_classes.items() if class_id == instrument_id),
        None,
    )
    if instrument is None or instrument not in instrument_ranges:
        return pitch

    midi_min, midi_max = instrument_ranges[instrument]
    return fit_pitch_to_range(pitch, midi_min, midi_max)


def fit_pitch_to_range(
    f0_hz: np.ndarray,
    midi_min: float,
    midi_max: float,
    target_mean_midi: Optional[float] = None,
    use_global_shift: bool = True,
) -> np.ndarray:
    """Octave-fold an f0 contour into an instrument range without vibrato jumps."""
    if midi_max - midi_min < 12:
        raise ValueError("Instrument pitch range must span at least 12 semitones.")

    f0 = np.asarray(f0_hz, dtype=np.float32)
    if f0.ndim != 1:
        raise ValueError(f"Expected a one-dimensional pitch contour, got shape {f0.shape}.")

    voiced = np.isfinite(f0) & (f0 > 20.0)
    if not np.any(voiced):
        return f0.copy()

    midi = np.zeros_like(f0)
    midi[voiced] = hz_to_midi(f0[voiced])
    active_midi = midi[voiced]

    if use_global_shift:
        center = (
            target_mean_midi
            if target_mean_midi is not None
            else 0.5 * (midi_min + midi_max)
        )
        octave_shift = np.round((center - np.mean(active_midi)) / 12.0)
        midi[voiced] += 12.0 * octave_shift

    out_midi = midi.copy()
    octave_shift = 0
    for frame in range(len(midi)):
        if not voiced[frame]:
            octave_shift = 0
            continue

        if (
            octave_shift != 0
            and midi_min + 2.0 <= midi[frame] <= midi_max - 2.0
            and frame > 0
            and voiced[frame - 1]
            and abs(midi[frame] - midi[frame - 1]) > 4.0
        ):
            octave_shift = 0

        current_midi = midi[frame] + 12.0 * octave_shift
        if current_midi < midi_min:
            octave_shift += int(np.ceil((midi_min - current_midi) / 12.0))
        elif current_midi > midi_max:
            octave_shift -= int(np.ceil((current_midi - midi_max) / 12.0))
        out_midi[frame] = midi[frame] + 12.0 * octave_shift

    result = f0.copy()
    result[voiced] = midi_to_hz(out_midi[voiced])
    return result
