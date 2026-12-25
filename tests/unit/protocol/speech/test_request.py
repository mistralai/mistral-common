import base64
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from mistral_common import imports
from mistral_common.exceptions import AudioDecodeException
from mistral_common.protocol.speech.request import SpeechRequest
from mistral_common.tokens.tokenizers.audio import Audio
from tests.unit.protocol.audio_helpers import assert_audio_buffer, audio_bytes


@pytest.mark.parametrize("buffering", [-1, 0])
def test_speech_request_from_openai_reads_open_binary_file(
    audio_samples: np.ndarray, tmp_path: Path, buffering: int
) -> None:
    raw_audio = audio_bytes(samples=audio_samples, fmt="wav")
    path = tmp_path / "reference.wav"
    path.write_bytes(raw_audio)
    expected = SpeechRequest.from_openai({"input": "Hello", "ref_audio": io.BytesIO(raw_audio)})

    with path.open("rb", buffering=buffering) as ref_audio:
        assert SpeechRequest.from_openai({"input": "Hello", "ref_audio": ref_audio}) == expected


def test_speech_request_from_openai_filters_instructions_and_decodes_reference_audio(audio_samples: np.ndarray) -> None:
    raw_audio = audio_bytes(samples=audio_samples, fmt="wav")
    incoming: dict[str, Any] = {
        "input": "Hello world",
        "model": "tts-1",
        "voice": "female",
        "ref_audio": io.BytesIO(raw_audio),
        "instructions": "Speak slowly",
    }
    imported = SpeechRequest.from_openai(incoming)

    assert imported == SpeechRequest(
        input="Hello world",
        model="tts-1",
        voice="female",
        ref_audio=base64.b64encode(raw_audio).decode("ascii"),
    )
    assert {key: value for key, value in incoming.items() if key != "ref_audio"} == {
        "input": "Hello world",
        "model": "tts-1",
        "voice": "female",
        "instructions": "Speak slowly",
    }
    assert isinstance(incoming["ref_audio"], io.BytesIO)
    assert incoming["ref_audio"].getvalue() == raw_audio
    assert isinstance(imported.ref_audio, str)
    decoded = Audio.from_base64(imported.ref_audio)
    assert decoded.format == "wav"
    assert decoded.sampling_rate == 16000
    np.testing.assert_allclose(decoded.audio_array, audio_samples, atol=1e-3)

    voice_object = {"input": "Hello", "voice": {"id": "custom-voice-123"}}
    assert SpeechRequest.from_openai(voice_object) == SpeechRequest(input="Hello", voice="custom-voice-123")
    assert voice_object == {"input": "Hello", "voice": {"id": "custom-voice-123"}}


@pytest.mark.parametrize("field", ["temperature", "top_p"])
def test_speech_request_from_openai_null_sampling_param_maps_to_default(field: str) -> None:
    request = SpeechRequest.from_openai({"input": "Hello", "voice": "female", field: None})

    assert request == SpeechRequest(input="Hello", voice="female")


@pytest.mark.parametrize(
    ("ref_audio", "strict"),
    [
        pytest.param(b"not valid audio data", False, id="undecodable"),
        pytest.param(audio_bytes(samples=np.zeros((1600, 2), dtype=np.float32), fmt="wav"), True, id="multichannel"),
    ],
)
def test_speech_request_from_openai_rejects_undecodable_reference_audio(ref_audio: bytes, strict: bool) -> None:
    with pytest.raises(AudioDecodeException, match=r"^Could not decode the audio"):
        SpeechRequest.from_openai({"input": "Hello world", "ref_audio": io.BytesIO(ref_audio)}, strict=strict)


def test_speech_request_from_openai_downmixes_multichannel() -> None:
    samples = np.array([[0.5, -0.25], [-0.5, 0.25]], dtype=np.float32)
    raw_audio = audio_bytes(samples=samples, fmt="wav")
    request = SpeechRequest.from_openai({"input": "Hello", "ref_audio": io.BytesIO(raw_audio)})
    assert isinstance(request.ref_audio, str)
    np.testing.assert_array_equal(Audio.from_base64(request.ref_audio).audio_array, samples.mean(axis=1))


@pytest.mark.parametrize(
    ("fmt", "representation"),
    [
        pytest.param("wav", "base64", id="wav-base64"),
        pytest.param("flac", "base64", id="flac-base64"),
        pytest.param("wav", "bytes", id="wav-bytes"),
        pytest.param("flac", "bytes", id="flac-bytes"),
    ],
)
def test_speech_request_to_openai_exports_reference_audio_and_from_openai_canonicalizes(
    audio_samples: np.ndarray, fmt: str, representation: str
) -> None:
    raw_audio = audio_bytes(samples=audio_samples, fmt=fmt)
    canonical_audio = base64.b64encode(raw_audio).decode("ascii")
    source_audio = canonical_audio if representation == "base64" else raw_audio
    request = SpeechRequest(input="Hello world", ref_audio=source_audio)

    exported = request.to_openai()

    assert {key: value for key, value in exported.items() if key != "ref_audio"} == {
        "temperature": 0.7,
        "top_p": 1.0,
        "model": None,
        "input": "Hello world",
        "voice": None,
        "seed": None,
    }
    assert_audio_buffer(buffer=exported["ref_audio"], raw_audio=raw_audio, fmt=fmt, samples=audio_samples)
    assert SpeechRequest.from_openai(exported) == SpeechRequest(input="Hello world", ref_audio=canonical_audio)


@pytest.mark.parametrize("representation", ["base64", "bytes"])
def test_speech_request_to_openai_names_extensible_wav_as_wav(representation: str) -> None:
    raw_audio = audio_bytes(samples=np.zeros(160, dtype=np.float32), fmt="WAVEX")
    audio = base64.b64encode(raw_audio).decode("ascii") if representation == "base64" else raw_audio

    assert SpeechRequest(input="Hello", ref_audio=audio).to_openai()["ref_audio"].name == "audio.wav"


def test_speech_request_to_openai_rejects_invalid_reference_audio_bytes() -> None:
    request = SpeechRequest(input="Hello world", ref_audio=b"not valid audio data")

    with pytest.raises(ValueError, match="Failed to detect audio format"):
        request.to_openai()


@pytest.fixture
def soundfile_not_installed(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(imports, "is_package_installed", lambda package_name: package_name != "soundfile")
    imports.assert_soundfile_installed.cache_clear()
    yield
    imports.assert_soundfile_installed.cache_clear()


@pytest.mark.usefixtures("soundfile_not_installed")
def test_speech_request_to_openai_voice_only_does_not_require_soundfile() -> None:
    request = SpeechRequest(input="Hello", voice="female", random_seed=3)

    assert request.to_openai() == {
        "temperature": 0.7,
        "top_p": 1.0,
        "model": None,
        "input": "Hello",
        "voice": "female",
        "seed": 3,
    }


@pytest.mark.usefixtures("soundfile_not_installed")
def test_speech_request_to_openai_reference_audio_requires_soundfile() -> None:
    request = SpeechRequest(input="Hello", ref_audio=b"not valid audio data")

    with pytest.raises(ImportError, match="soundfile"):
        request.to_openai()


def test_speech_request_to_openai_excludes_mistral_specific_fields() -> None:
    request = SpeechRequest(id="req-123", input="Hello world", voice="female", model="tts-1", max_tokens=128)

    openai_dict = request.to_openai()

    assert "id" not in openai_dict
    assert "max_tokens" not in openai_dict
    assert openai_dict["input"] == "Hello world"
    assert openai_dict["voice"] == "female"
    assert openai_dict["model"] == "tts-1"


@pytest.mark.parametrize(
    ("voice", "with_ref_audio", "seed"),
    [
        pytest.param("female", True, None, id="voice-and-reference"),
        pytest.param("female", False, 1234, id="voice-and-positive-seed"),
        pytest.param(None, True, 0, id="reference-and-zero-seed"),
    ],
)
def test_speech_request_openai_round_trip(
    audio_samples: np.ndarray, voice: str | None, with_ref_audio: bool, seed: int | None
) -> None:
    raw_audio = audio_bytes(samples=audio_samples, fmt="wav")
    canonical_audio = base64.b64encode(raw_audio).decode("ascii") if with_ref_audio else None
    original = SpeechRequest(
        input="Round trip test", ref_audio=canonical_audio, voice=voice, model="tts-1", random_seed=seed
    )

    exported = original.to_openai()

    assert {key: value for key, value in exported.items() if key != "ref_audio"} == {
        "temperature": 0.7,
        "top_p": 1.0,
        "model": "tts-1",
        "input": "Round trip test",
        "voice": voice,
        "seed": seed,
    }
    if with_ref_audio:
        assert_audio_buffer(buffer=exported["ref_audio"], raw_audio=raw_audio, fmt="wav", samples=audio_samples)
    else:
        assert "ref_audio" not in exported
    assert SpeechRequest.from_openai(exported) == SpeechRequest(
        input="Round trip test", ref_audio=canonical_audio, voice=voice, model="tts-1", random_seed=seed
    )


@pytest.mark.parametrize(
    "seed_value",
    [
        pytest.param(0, id="zero"),
        pytest.param(42, id="positive"),
    ],
)
def test_speech_request_from_openai_preserves_random_seed(seed_value: int) -> None:
    request = SpeechRequest.from_openai(openai_request={"input": "Hello", "voice": "female", "random_seed": seed_value})

    assert request.random_seed == seed_value


@pytest.mark.parametrize(
    ("seed", "random_seed"),
    [
        pytest.param(1, 2, id="both-ints"),
        pytest.param(None, 42, id="seed-none-random-seed-int"),
        pytest.param(42, None, id="seed-int-random-seed-none"),
    ],
)
def test_speech_request_from_openai_rejects_both_seed_and_random_seed(
    seed: int | None, random_seed: int | None
) -> None:
    with pytest.raises(ValueError, match="Cannot specify both `seed` and `random_seed`"):
        SpeechRequest.from_openai(
            openai_request={"input": "Hello", "voice": "female", "seed": seed, "random_seed": random_seed}
        )


@pytest.mark.parametrize(
    "voice_payload",
    [
        pytest.param({}, id="empty-dict"),
        pytest.param({"name": "secret-voice-name"}, id="missing-id-key"),
    ],
)
def test_speech_request_from_openai_rejects_voice_dict_without_id(voice_payload: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Voice object must contain an 'id' key") as exc_info:
        SpeechRequest.from_openai(openai_request={"input": "Hello", "voice": voice_payload})
    assert "secret-voice-name" not in str(exc_info.value)


def test_speech_request_json_serializes_bytes_as_base64() -> None:
    request = SpeechRequest(input="Hello", ref_audio=b"RIFF\xff\xfb\xef")
    expected = SpeechRequest(input="Hello", ref_audio=base64.b64encode(b"RIFF\xff\xfb\xef").decode("ascii"))

    assert SpeechRequest.model_validate_json(request.model_dump_json()) == expected


def test_speech_request_json_serializes_missing_reference_audio_as_null() -> None:
    assert SpeechRequest(input="Hello", voice="female").model_dump(mode="json")["ref_audio"] is None


@pytest.mark.parametrize("representation", ["base64", "bytes"])
@pytest.mark.parametrize("subtype", ["PCM_24", "FLOAT"])
def test_speech_request_preserves_mono_wav_subtype(representation: str, subtype: str) -> None:
    signal = np.array([2**-20, -(2**-20), 2**-19], dtype=np.float32)
    source = io.BytesIO()
    sf.write(file=source, data=signal, samplerate=16_000, format="WAV", subtype=subtype)
    source_bytes = source.getvalue()
    source_b64 = base64.b64encode(source_bytes).decode("ascii")

    request = SpeechRequest(input="Hello world", ref_audio=source_b64 if representation == "base64" else source_bytes)
    exported = request.to_openai()
    with sf.SoundFile(exported["ref_audio"]) as exported_file:
        assert exported_file.subtype == subtype
        np.testing.assert_array_equal(exported_file.read(dtype="float32"), signal)

    imported = SpeechRequest.from_openai(openai_request={"input": "Hello world", "ref_audio": io.BytesIO(source_bytes)})
    assert isinstance(imported.ref_audio, str)
    with sf.SoundFile(io.BytesIO(base64.b64decode(imported.ref_audio))) as imported_file:
        assert imported_file.subtype == subtype
        np.testing.assert_array_equal(imported_file.read(dtype="float32"), signal)


def test_speech_request_from_openai_pcm24_stereo_strict_and_downmix() -> None:
    mono_expected = np.array([2**-20, -(2**-20), 2**-19], dtype=np.float32)
    stereo = np.stack([mono_expected, mono_expected], axis=1)
    source = io.BytesIO()
    sf.write(file=source, data=stereo, samplerate=16_000, format="WAV", subtype="PCM_24")
    source_bytes = source.getvalue()

    with pytest.raises(AudioDecodeException, match="expected mono"):
        SpeechRequest.from_openai(
            openai_request={"input": "Hello world", "ref_audio": io.BytesIO(source_bytes)},
            strict=True,
        )

    imported = SpeechRequest.from_openai(
        openai_request={"input": "Hello world", "ref_audio": io.BytesIO(source_bytes)},
        strict=False,
    )
    assert isinstance(imported.ref_audio, str)
    with sf.SoundFile(io.BytesIO(base64.b64decode(imported.ref_audio))) as imported_file:
        assert imported_file.channels == 1
        assert imported_file.subtype == "PCM_24"
        np.testing.assert_array_equal(imported_file.read(dtype="float32"), mono_expected)


def test_speech_request_to_openai_raises_when_subtype_unwritable() -> None:
    audio = Audio(
        audio_array=np.zeros(16, dtype=np.float32), sampling_rate=16_000, format="mp3", subtype="MPEG_LAYER_II"
    )
    with (
        patch("mistral_common.protocol.speech.request.Audio.from_base64", return_value=audio),
        pytest.raises((ValueError, sf.SoundFileError)),
    ):
        SpeechRequest(input="Hello world", ref_audio="dummy-b64").to_openai()
