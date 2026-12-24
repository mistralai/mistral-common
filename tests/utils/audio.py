r"""Audio helpers shared by tests."""

import base64
import io
import subprocess
import sys

import numpy as np
import soundfile as sf

from mistral_common.tokens.tokenizers.audio import Audio

_SAMPLING_RATE = 16_000

_SMALL_STACK_SCRIPT = """
import base64
import sys
import threading

from mistral_common.protocol.speech.request import SpeechRequest
from mistral_common.protocol.transcription.request import TranscriptionRequest
from mistral_common.tokens.tokenizers.audio import Audio

ogg = sys.stdin.read()
results = []
threading.stack_size(1024 * 1024)
thread = threading.Thread(target=lambda: results.append({expression}))
thread.start()
thread.join()
result = results[0]
sys.stdout.write(result if isinstance(result, str) else base64.b64encode(result.getvalue()).decode())
"""


def assert_long_ogg_survives(expression: str) -> None:
    r"""Check that re-encoding an Ogg clip larger than the thread stack keeps its samples.

    An encoder stack overflow kills the interpreter, so the conversion runs in a subprocess. The 1 MB thread stack
    makes 25 s of audio long enough on every platform.

    Args:
        expression: Python expression that converts `ogg`, a base64 string, to a base64 string or a `BytesIO`.
    """
    samples = 0.1 * np.sin(2 * np.pi * 220 * np.arange(25 * _SAMPLING_RATE, dtype=np.float32) / _SAMPLING_RATE)
    buffer = io.BytesIO()
    with sf.SoundFile(buffer, "w", samplerate=_SAMPLING_RATE, channels=1, format="OGG") as f:
        for start in range(0, len(samples), _SAMPLING_RATE):
            f.write(samples[start : start + _SAMPLING_RATE])

    result = subprocess.run(
        [sys.executable, "-c", _SMALL_STACK_SCRIPT.format(expression=expression)],
        input=base64.b64encode(buffer.getvalue()).decode(),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, (result.returncode, result.stderr)
    decoded = Audio.from_base64(result.stdout)
    assert decoded.format == "ogg"
    assert decoded.sampling_rate == _SAMPLING_RATE
    assert decoded.audio_array.shape == samples.shape
    assert np.sqrt(np.mean((decoded.audio_array - samples) ** 2)) < 1e-2
