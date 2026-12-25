import base64
import io
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from openai.types.audio.transcription_create_params import TranscriptionCreateParamsBase
from pydantic import ValidationError
from pydantic_extra_types.language_code import LanguageAlpha2

from mistral_common.exceptions import AudioDecodeException, InvalidRequestException
from mistral_common.protocol.transcription.request import StreamingMode, TranscriptionRequest
from mistral_common.tokens.tokenizers.audio import Audio
from tests.unit.protocol.audio_helpers import assert_audio_buffer, audio_bytes


@pytest.mark.parametrize(
    ("language", "stream"),
    [
        pytest.param(None, False, id="no-language-unstreamed"),
        pytest.param("en", False, id="english-unstreamed"),
        pytest.param("en", True, id="english-streamed-export"),
    ],
)
def test_transcription_request_openai_round_trip(
    audio_samples: np.ndarray, language: LanguageAlpha2 | None, stream: bool
) -> None:
    raw_audio = audio_bytes(samples=audio_samples, fmt="wav")
    canonical_audio = base64.b64encode(raw_audio).decode("ascii")
    request = TranscriptionRequest(
        audio=canonical_audio,
        language=language,
        model="model",
        random_seed=43,
        id="internal-id",
        max_tokens=80,
        strict_audio_validation=False,
        streaming=StreamingMode.ONLINE,
        target_streaming_delay_ms=150,
    )

    exported = request.to_openai(stream=stream)
    expected_fields = {
        "temperature": 0.7,
        "top_p": 1.0,
        "model": "model",
        "language": language,
        "seed": 43,
        "stream": stream,
    }
    assert {key: value for key, value in exported.items() if key != "file"} == expected_fields
    assert_audio_buffer(buffer=exported["file"], raw_audio=raw_audio, fmt="wav", samples=audio_samples)

    expected_import = TranscriptionRequest(
        audio=canonical_audio,
        language=language,
        model="model",
        random_seed=43,
        target_streaming_delay_ms=None,
        streaming=StreamingMode.DISABLED,
    )
    assert TranscriptionRequest.from_openai(exported) == expected_import
    assert TranscriptionRequest.from_openai(TranscriptionCreateParamsBase(**exported)) == expected_import  # type: ignore[typeddict-item]


@pytest.mark.parametrize(
    ("fmt", "representation"),
    [
        pytest.param("wav", "base64", id="wav-base64"),
        pytest.param("flac", "base64", id="flac-base64"),
        pytest.param("wav", "bytes", id="wav-bytes"),
        pytest.param("flac", "bytes", id="flac-bytes"),
    ],
)
def test_transcription_request_to_openai_preserves_buffer_and_from_openai_canonicalizes(
    audio_samples: np.ndarray, fmt: str, representation: str
) -> None:
    raw_audio = audio_bytes(samples=audio_samples, fmt=fmt)
    canonical_audio = base64.b64encode(raw_audio).decode("ascii")
    input_audio = canonical_audio if representation == "base64" else raw_audio
    request = TranscriptionRequest(audio=input_audio, model="model", language=None, target_streaming_delay_ms=None)

    exported = request.to_openai()

    assert {key: value for key, value in exported.items() if key != "file"} == {
        "temperature": 0.7,
        "top_p": 1.0,
        "model": "model",
        "language": None,
        "seed": None,
    }
    assert_audio_buffer(buffer=exported["file"], raw_audio=raw_audio, fmt=fmt, samples=audio_samples)
    assert TranscriptionRequest.from_openai(exported) == TranscriptionRequest(
        audio=canonical_audio, model="model", language=None, target_streaming_delay_ms=None
    )


@pytest.mark.parametrize("representation", ["base64", "bytes"])
def test_transcription_request_to_openai_names_extensible_wav_as_wav(representation: str) -> None:
    raw_audio = audio_bytes(samples=np.zeros(160, dtype=np.float32), fmt="WAVEX")
    audio = base64.b64encode(raw_audio).decode("ascii") if representation == "base64" else raw_audio
    file: object = TranscriptionRequest(audio=audio, language=None).to_openai()["file"]

    assert isinstance(file, io.BytesIO)
    assert file.name == "audio.wav"


def test_transcription_request_from_openai_multichannel_strict_option() -> None:
    samples = np.array([[0.5, -0.25], [-0.5, 0.25]], dtype=np.float32)
    raw_audio = audio_bytes(samples=samples, fmt="wav")
    request = TranscriptionRequest.from_openai({"file": io.BytesIO(raw_audio)})
    assert isinstance(request.audio, str)
    np.testing.assert_array_equal(Audio.from_base64(request.audio).audio_array, samples.mean(axis=1))
    with pytest.raises(AudioDecodeException, match=r"^Could not decode the audio: .* expected mono\.$"):
        TranscriptionRequest.from_openai({"file": io.BytesIO(raw_audio)}, strict=True)


def test_transcription_request_to_openai_rejects_invalid_audio_bytes() -> None:
    request = TranscriptionRequest(
        audio=b"not valid audio data", model="model", language=None, target_streaming_delay_ms=None
    )

    with pytest.raises(ValueError, match="Failed to detect audio format"):
        request.to_openai()


@pytest.mark.parametrize(
    "target_streaming_delay_ms",
    [
        pytest.param(-1, id="minus-one"),
        pytest.param(-80, id="minus-one-token"),
        pytest.param(-480, id="minus-default-delay"),
        pytest.param(-1000, id="large-negative"),
    ],
)
@pytest.mark.parametrize(
    "streaming",
    [StreamingMode.DISABLED, StreamingMode.OFFLINE, StreamingMode.ONLINE],
)
def test_transcription_request_rejects_negative_target_streaming_delay_ms(
    streaming: StreamingMode, target_streaming_delay_ms: int
) -> None:
    with pytest.raises(ValidationError, match="greater_than_equal"):
        TranscriptionRequest(
            audio="",
            language=None,
            streaming=streaming,
            target_streaming_delay_ms=target_streaming_delay_ms,
        )


@pytest.mark.parametrize(
    "target_streaming_delay_ms",
    [
        pytest.param(None, id="none"),
        pytest.param(0, id="zero"),
        pytest.param(480, id="positive"),
    ],
)
def test_transcription_request_accepts_non_negative_target_streaming_delay_ms(
    target_streaming_delay_ms: int | None,
) -> None:
    request = TranscriptionRequest(
        audio="",
        language=None,
        streaming=StreamingMode.ONLINE,
        target_streaming_delay_ms=target_streaming_delay_ms,
    )
    assert request.target_streaming_delay_ms == target_streaming_delay_ms


@pytest.mark.parametrize(
    "seed_value",
    [
        pytest.param(0, id="zero"),
        pytest.param(42, id="positive"),
    ],
)
def test_transcription_request_from_openai_preserves_random_seed(audio_samples: np.ndarray, seed_value: int) -> None:
    raw_audio = audio_bytes(samples=audio_samples, fmt="wav")
    request = TranscriptionRequest.from_openai(
        openai_request={"file": io.BytesIO(raw_audio), "random_seed": seed_value}
    )

    assert request.random_seed == seed_value


@pytest.mark.parametrize(
    ("seed", "random_seed"),
    [
        pytest.param(1, 2, id="both-ints"),
        pytest.param(None, 42, id="seed-none-random-seed-int"),
        pytest.param(42, None, id="seed-int-random-seed-none"),
    ],
)
def test_transcription_request_from_openai_rejects_both_seed_and_random_seed(
    audio_samples: np.ndarray, seed: int | None, random_seed: int | None
) -> None:
    raw_audio = audio_bytes(samples=audio_samples, fmt="wav")
    with pytest.raises(ValueError, match="Cannot specify both `seed` and `random_seed`"):
        TranscriptionRequest.from_openai(
            openai_request={"file": io.BytesIO(raw_audio), "seed": seed, "random_seed": random_seed}
        )


def test_transcription_request_json_serializes_bytes_as_base64() -> None:
    request = TranscriptionRequest(audio=b"RIFF\xff\xfb\xef", language=None)
    expected = TranscriptionRequest(audio=base64.b64encode(b"RIFF\xff\xfb\xef").decode("ascii"), language=None)

    assert TranscriptionRequest.model_validate_json(request.model_dump_json()) == expected


def test_transcription_request_from_openai_rejects_missing_file() -> None:
    with pytest.raises(InvalidRequestException, match="file must be provided for transcription requests."):
        TranscriptionRequest.from_openai({"model": "model"})


@pytest.mark.parametrize("representation", ["base64", "bytes"])
@pytest.mark.parametrize("subtype", ["PCM_24", "FLOAT"])
def test_transcription_request_preserves_mono_wav_subtype(representation: str, subtype: str) -> None:
    signal = np.array([2**-20, -(2**-20), 2**-19], dtype=np.float32)
    source = io.BytesIO()
    sf.write(file=source, data=signal, samplerate=16_000, format="WAV", subtype=subtype)
    source_bytes = source.getvalue()
    source_b64 = base64.b64encode(source_bytes).decode("ascii")

    request = TranscriptionRequest(
        audio=source_b64 if representation == "base64" else source_bytes,
        language=None,
        target_streaming_delay_ms=None,
    )
    exported = request.to_openai()
    with sf.SoundFile(exported["file"]) as exported_file:
        assert exported_file.subtype == subtype
        np.testing.assert_array_equal(exported_file.read(dtype="float32"), signal)

    imported = TranscriptionRequest.from_openai(openai_request={"file": io.BytesIO(source_bytes), "model": "model"})
    assert isinstance(imported.audio, str)
    with sf.SoundFile(io.BytesIO(base64.b64decode(imported.audio))) as imported_file:
        assert imported_file.subtype == subtype
        np.testing.assert_array_equal(imported_file.read(dtype="float32"), signal)


def test_transcription_request_from_openai_pcm24_stereo_strict_and_downmix() -> None:
    mono_expected = np.array([2**-20, -(2**-20), 2**-19], dtype=np.float32)
    stereo = np.stack([mono_expected, mono_expected], axis=1)
    source = io.BytesIO()
    sf.write(file=source, data=stereo, samplerate=16_000, format="WAV", subtype="PCM_24")
    source_bytes = source.getvalue()

    with pytest.raises(AudioDecodeException, match="expected mono"):
        TranscriptionRequest.from_openai(openai_request={"file": io.BytesIO(source_bytes)}, strict=True)

    imported = TranscriptionRequest.from_openai(openai_request={"file": io.BytesIO(source_bytes)}, strict=False)
    assert isinstance(imported.audio, str)
    with sf.SoundFile(io.BytesIO(base64.b64decode(imported.audio))) as imported_file:
        assert imported_file.channels == 1
        assert imported_file.subtype == "PCM_24"
        np.testing.assert_array_equal(imported_file.read(dtype="float32"), mono_expected)


def test_transcription_request_to_openai_raises_when_subtype_unwritable() -> None:
    audio = Audio(
        audio_array=np.zeros(16, dtype=np.float32), sampling_rate=16_000, format="mp3", subtype="MPEG_LAYER_II"
    )
    with (
        patch("mistral_common.protocol.transcription.request.Audio.from_base64", return_value=audio),
        pytest.raises((ValueError, sf.SoundFileError)),
    ):
        TranscriptionRequest(audio="dummy-b64", language=None, target_streaming_delay_ms=None).to_openai()
