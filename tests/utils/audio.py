r"""Audio helpers shared by tests."""

import numpy as np


def sin_wave(sampling_rate: int, duration: float, frequency: float = 440.0) -> np.ndarray:
    r"""Generate a mono sine wave.

    Args:
        sampling_rate: The number of samples per second.
        duration: The duration in seconds.
        frequency: The frequency of the sine wave in Hz.

    Returns:
        The waveform as a float32 array.
    """
    num_samples = int(duration * sampling_rate)
    t = np.arange(num_samples, dtype=np.float64) / sampling_rate
    return np.sin(2.0 * np.pi * frequency * t).astype(np.float32)
