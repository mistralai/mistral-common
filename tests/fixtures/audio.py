import numpy as np

from mistral_common.protocol.instruct.chunk import AudioChunk, AudioURL, AudioURLChunk
from mistral_common.tokens.tokenizers.audio import Audio


def get_dummy_audio_chunk() -> AudioChunk:
    sampling_rate = 16000
    # Deterministic non-silent waveform so resampling/padding paths produce non-trivial samples.
    rng = np.random.default_rng(0)
    audio_array = rng.uniform(low=-0.5, high=0.5, size=1600).astype(np.float32)

    audio = Audio(
        audio_array=audio_array,
        sampling_rate=sampling_rate,
        format="wav",
    )

    return AudioChunk(input_audio=audio.to_base64("wav"))


def get_dummy_audio_url_chunk() -> AudioURLChunk:
    audio_chunk = get_dummy_audio_chunk()
    return AudioURLChunk(audio_url=AudioURL(url=str(audio_chunk.input_audio)))
